"""Small durable queue with a single OS-locked worker per data directory and optional remote compute workers.

SQLite stores serializable inputs and results. Recovery requires obtaining
the exclusive worker lock: a slow local job is never stolen because of a timeout.
Remote compute nodes use renewable leases; if a remote worker disconnects its
lease expires and the job automatically falls back to another node or the local server.
The handler reconciles its atomic commit receipt before replaying any work.
"""
from contextlib import contextmanager
import fcntl
import hashlib
import json
import logging
import os
from pathlib import Path
import sqlite3
import threading
import time
import uuid

from . import memory


log = logging.getLogger(__name__)
CANCELLED = 'JobCancelled'
# One account cannot fill the single worker's queue for everybody else; the
# original single-teacher workbench keeps its previous behaviour.
MAX_ACTIVE_PER_WORKSPACE = 4
REMOTE_NODE_TTL_SEC = 25.0
REMOTE_LEASE_SEC = 45.0


class JobCancelled(Exception):
    """Raised at the next stage boundary after a teacher cancels a job."""


def encode(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


def _remote_grace_sec():
    raw = os.environ.get('DIRMAP_REMOTE_GRACE_SEC', '2.0')
    try:
        return max(0., min(30., float(raw)))
    except ValueError:
        return 2.0


class JobQueue:
    def __init__(self, data, handler, poll_sec=.25, maintenance=None, maintenance_interval_sec=6*3600):
        self.root = Path(data)/'jobs'
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root/'queue.sqlite3'
        self.handler = handler
        self.poll_sec = poll_sec
        self.maintenance = maintenance
        self.maintenance_interval_sec = maintenance_interval_sec
        self.last_maintenance = None
        self.stop = threading.Event()
        self.wake = threading.Event()
        self.remote_wake = threading.Event()
        self.thread = None
        with self.database() as db:
            db.executescript('''
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY, kind TEXT NOT NULL, asset_id TEXT NOT NULL,
                    input_hash TEXT NOT NULL,
                    payload TEXT NOT NULL, inputs TEXT NOT NULL,
                    state TEXT NOT NULL CHECK(state IN ('queued','running','succeeded','failed')),
                    progress REAL NOT NULL DEFAULT 0, message TEXT, error TEXT,
                    attempts INTEGER NOT NULL DEFAULT 0, recovered INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL, started_at REAL, finished_at REAL,
                    result TEXT
                );
                CREATE UNIQUE INDEX IF NOT EXISTS active_input ON jobs(input_hash)
                    WHERE state IN ('queued','running');
                CREATE INDEX IF NOT EXISTS job_order ON jobs(state, created_at);
                CREATE TABLE IF NOT EXISTS submissions (
                    request_id TEXT PRIMARY KEY, job_id TEXT NOT NULL REFERENCES jobs(id),
                    kind TEXT NOT NULL, asset_id TEXT NOT NULL, payload TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS compute_nodes (
                    worker_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    cpu_count INTEGER NOT NULL,
                    ram_mib INTEGER NOT NULL,
                    platform TEXT NOT NULL,
                    implementation TEXT NOT NULL,
                    kinds TEXT NOT NULL,
                    busy_jobs INTEGER NOT NULL DEFAULT 0,
                    max_jobs INTEGER NOT NULL DEFAULT 1,
                    last_seen_at REAL NOT NULL
                );
            ''')
            # Older databases gain the cancellation, retention, workspace and
            # remote-worker lease columns. Another server process may be
            # upgrading the same file.
            db.execute('BEGIN IMMEDIATE')
            columns = {row['name'] for row in db.execute('PRAGMA table_info(jobs)')}
            for column in ('cancel_requested', 'result_pruned'):
                if column not in columns:
                    db.execute(f'ALTER TABLE jobs ADD COLUMN {column} INTEGER NOT NULL DEFAULT 0')
            for column, spec in (('worker_id', 'TEXT'), ('worker_name', 'TEXT'),
                                 ('lease_expires_at', 'REAL'), ('lease_token', 'TEXT')):
                if column not in columns:
                    db.execute(f'ALTER TABLE jobs ADD COLUMN {column} {spec}')
            for table in ('jobs', 'submissions'):
                if 'workspace' not in {row['name'] for row in db.execute(f'PRAGMA table_info({table})')}:
                    db.execute(f"ALTER TABLE {table} ADD COLUMN workspace TEXT NOT NULL DEFAULT ''")
            db.execute('COMMIT')

    @contextmanager
    def database(self):
        # Rollback journaling keeps this tiny local database self-contained.
        # No connection is shared across threads or inherited across forks.
        db = sqlite3.connect(self.path, timeout=10, isolation_level=None)
        db.row_factory = sqlite3.Row
        db.execute('PRAGMA foreign_keys=ON')
        try:
            yield db
        finally:
            db.close()

    @staticmethod
    def public(row, with_result=True):
        if row is None:
            return None
        result = {'id': row['id'], 'kind': row['kind'], 'assetId': row['asset_id'],
                  'state': row['state'], 'progress': row['progress'], 'message': row['message'],
                  'createdAt': row['created_at'], 'startedAt': row['started_at'],
                  'finishedAt': row['finished_at'], 'attempts': row['attempts'],
                  'recovered': bool(row['recovered'])}
        if row['worker_name']:
            result['workerName'] = row['worker_name']
        if row['error']:
            result['error'] = row['error']
        if row['error'] == CANCELLED:
            result['cancelled'] = True
        elif row['cancel_requested'] and row['state'] in ('queued', 'running'):
            result['cancelRequested'] = True
        if row['result_pruned']:
            result['resultPruned'] = True
        if with_result and row['result'] is not None:
            result['result'] = json.loads(row['result'])
        return result

    def get(self, job_id, workspace=None):
        """A job, only if it belongs to `workspace` when one is given."""
        with self.database() as db:
            row = db.execute('SELECT * FROM jobs WHERE id=?', (job_id,)).fetchone()
            return self.public(row if row is not None and workspace in (None, row['workspace']) else None)

    def raw_job(self, job_id):
        with self.database() as db:
            row = db.execute('SELECT * FROM jobs WHERE id=?', (job_id,)).fetchone()
            return dict(row) if row is not None else None

    def by_request(self, request_id, kind=None, asset_id=None, payload=None, workspace=None):
        if not request_id:
            return None
        with self.database() as db:
            entry = db.execute('SELECT * FROM submissions WHERE request_id=?', (request_id,)).fetchone()
            if not entry:
                return None
            if workspace is not None and entry['workspace'] != workspace:
                if kind is not None:
                    raise ValueError('同一提交标识不能用于不同的任务')
                return None
            if kind is not None and (entry['kind'], entry['asset_id'], entry['payload']) != (kind, asset_id, encode(payload)):
                raise ValueError('同一提交标识不能用于不同的任务')
            return self.public(db.execute('SELECT * FROM jobs WHERE id=?', (entry['job_id'],)).fetchone())

    def recent(self, asset_id=None, limit=20, workspace=None):
        with self.database() as db:
            clauses, args = [], []
            if asset_id:
                clauses.append('asset_id=?'); args.append(asset_id)
            if workspace is not None:
                clauses.append('workspace=?'); args.append(workspace)
            rows = db.execute('SELECT * FROM jobs'+(' WHERE '+' AND '.join(clauses) if clauses else '')+
                              " ORDER BY state IN ('queued','running') DESC, created_at DESC LIMIT ?",
                              [*args, min(200, max(1, limit))]).fetchall()
            return [self.public(row, with_result=False) for row in rows]

    def submit(self, kind, asset_id, payload, inputs, request_id=None, workspace=''):
        previous = self.by_request(request_id, kind, asset_id, payload, workspace)
        if previous:
            return previous
        # The original workbench keeps its fingerprints from before accounts.
        fingerprint = hashlib.sha256(encode([kind, asset_id, payload, inputs, *([workspace] if workspace else [])]).encode()).hexdigest()
        with self.database() as db:
            db.execute('BEGIN IMMEDIATE')
            # Recheck inside the transaction: two server processes can accept
            # the same network retry at precisely the same time.
            submission = db.execute('SELECT * FROM submissions WHERE request_id=?', (request_id,)).fetchone()
            if submission:
                if (submission['kind'], submission['asset_id'], submission['payload'], submission['workspace']) != (kind, asset_id, encode(payload), workspace):
                    raise ValueError('同一提交标识不能用于不同的任务')
                row = db.execute('SELECT * FROM jobs WHERE id=?', (submission['job_id'],)).fetchone()
            else:
                row = db.execute("SELECT * FROM jobs WHERE input_hash=? AND state IN ('queued','running')", (fingerprint,)).fetchone()
                if row is not None and row['cancel_requested']:
                    # Submitting identical work again means its result is
                    # still wanted; joining it must not inherit the cancel.
                    db.execute("UPDATE jobs SET cancel_requested=0,message='继续处理中' WHERE id=?", (row['id'],))
                    row = db.execute('SELECT * FROM jobs WHERE id=?', (row['id'],)).fetchone()
                if row is None and workspace:
                    active = db.execute("SELECT COUNT(*) FROM jobs WHERE workspace=? AND state IN ('queued','running')",
                                        (workspace,)).fetchone()[0]
                    if active >= MAX_ACTIVE_PER_WORKSPACE:
                        db.execute('ROLLBACK')
                        raise ValueError(f'已有 {active} 个任务在排队或处理中，请等它们完成后再提交')
                if row is None:
                    job_id = uuid.uuid4().hex[:16]
                    db.execute('''INSERT INTO jobs(id,kind,asset_id,input_hash,payload,inputs,state,created_at,workspace)
                                  VALUES(?,?,?,?,?,?,'queued',?,?)''',
                               (job_id, kind, asset_id, fingerprint, encode(payload), encode(inputs), time.time(), workspace))
                    row = db.execute('SELECT * FROM jobs WHERE id=?', (job_id,)).fetchone()
                if request_id:
                    db.execute('INSERT INTO submissions(request_id,job_id,kind,asset_id,payload,workspace) VALUES(?,?,?,?,?,?)',
                               (request_id, row['id'], kind, asset_id, encode(payload), workspace))
            db.execute('COMMIT')
        self.wake.set()
        self.remote_wake.set()
        return self.public(row)

    def cancel(self, job_id, workspace=None):
        """Stop queued work now and running work at its next stage boundary.

        A result committed before that boundary still succeeds: the map has
        already changed, so reporting the job as cancelled would be false.
        A recovered job may have committed before the restart; its handler
        reconciles the receipt first, then observes the request.
        """
        with self.database() as db:
            db.execute('BEGIN IMMEDIATE')
            row = db.execute('SELECT * FROM jobs WHERE id=?', (job_id,)).fetchone()
            if row is not None and workspace not in (None, row['workspace']):
                db.execute('ROLLBACK')
                return None
            if row is not None and row['state'] == 'queued' and not row['recovered']:
                db.execute("""UPDATE jobs SET state='failed',message='已取消',error=?,finished_at=? WHERE id=?""",
                           (CANCELLED, time.time(), job_id))
            elif row is not None and row['state'] in ('queued', 'running'):
                db.execute("""UPDATE jobs SET cancel_requested=1,message='正在取消，当前步骤结束后停止'
                              WHERE id=?""", (job_id,))
            row = db.execute('SELECT * FROM jobs WHERE id=?', (job_id,)).fetchone()
            db.execute('COMMIT')
        return self.public(row, with_result=False)

    # --- Remote compute worker coordination ---

    def heartbeat(self, worker_id, name, cpu_count, ram_mib, platform, implementation, kinds,
                  busy_jobs=0, max_jobs=1, now=None):
        now = time.time() if now is None else now
        with self.database() as db:
            db.execute('BEGIN IMMEDIATE')
            db.execute('''
                INSERT INTO compute_nodes(worker_id,name,cpu_count,ram_mib,platform,implementation,kinds,busy_jobs,max_jobs,last_seen_at)
                VALUES(?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(worker_id) DO UPDATE SET
                    name=excluded.name, cpu_count=excluded.cpu_count, ram_mib=excluded.ram_mib,
                    platform=excluded.platform, implementation=excluded.implementation, kinds=excluded.kinds,
                    busy_jobs=excluded.busy_jobs, max_jobs=excluded.max_jobs, last_seen_at=excluded.last_seen_at
            ''', (str(worker_id)[:64], str(name)[:80], max(1, int(cpu_count)), max(1, int(ram_mib)),
                  str(platform)[:64], str(implementation)[:80], encode(list(kinds)),
                  max(0, int(busy_jobs)), max(1, int(max_jobs)), now))
            db.execute('DELETE FROM compute_nodes WHERE last_seen_at < ?', (now-86400,))
            db.execute('COMMIT')

    def online_nodes(self, max_age_sec=REMOTE_NODE_TTL_SEC, now=None):
        now = time.time() if now is None else now
        with self.database() as db:
            rows = db.execute('SELECT * FROM compute_nodes WHERE last_seen_at >= ? ORDER BY cpu_count DESC, name',
                              (now-max_age_sec,)).fetchall()
            return [{
                'workerId': r['worker_id'], 'name': r['name'], 'cpuCount': r['cpu_count'],
                'ramMiB': r['ram_mib'], 'platform': r['platform'],
                'implementation': r['implementation'], 'kinds': json.loads(r['kinds']),
                'busyJobs': r['busy_jobs'], 'maxJobs': r['max_jobs'],
                'lastSeenSecAgo': round(max(0., now-r['last_seen_at']), 1),
            } for r in rows]

    def reap_expired_leases(self, now=None):
        now = time.time() if now is None else now
        with self.database() as db:
            db.execute('BEGIN IMMEDIATE')
            expired = db.execute(
                "SELECT id, cancel_requested FROM jobs WHERE state='running' AND worker_id IS NOT NULL AND lease_expires_at < ?",
                (now,)).fetchall()
            for row in expired:
                if row['cancel_requested']:
                    db.execute(
                        "UPDATE jobs SET state='failed',message='已取消',error=?,finished_at=?,worker_id=NULL,lease_expires_at=NULL,lease_token=NULL WHERE id=?",
                        (CANCELLED, now, row['id']))
                else:
                    db.execute(
                        """UPDATE jobs SET state='queued', recovered=1, progress=0,
                           worker_id=NULL, worker_name=NULL, lease_expires_at=NULL, lease_token=NULL,
                           message='远端算力节点离线，已自动转回队列' WHERE id=?""",
                        (row['id'],))
            db.execute('COMMIT')
        if expired:
            self.wake.set()
            self.remote_wake.set()
        return len(expired)

    def claim_remote(self, worker_id, worker_name, implementation, kinds, lease_sec=REMOTE_LEASE_SEC, now=None):
        now = time.time() if now is None else now
        allowed = set(kinds)
        if not allowed:
            return None
        self.reap_expired_leases(now)
        with self.database() as db:
            db.execute('BEGIN IMMEDIATE')
            rows = db.execute("SELECT * FROM jobs WHERE state='queued' ORDER BY created_at, id LIMIT 20").fetchall()
            chosen = None
            for row in rows:
                if row['kind'] not in allowed:
                    continue
                inputs = json.loads(row['inputs'])
                job_impl = inputs.get('implementation')
                if job_impl and job_impl != implementation:
                    continue
                chosen = row
                break
            if chosen is not None:
                token = uuid.uuid4().hex
                db.execute("""UPDATE jobs SET state='running', attempts=attempts+1,
                              started_at=?, progress=0, worker_id=?, worker_name=?,
                              lease_expires_at=?, lease_token=?, message=? WHERE id=?""",
                           (now, worker_id, worker_name, now+lease_sec, token,
                            f'已分配至算力节点 {worker_name}', chosen['id']))
                chosen = db.execute('SELECT * FROM jobs WHERE id=?', (chosen['id'],)).fetchone()
            db.execute('COMMIT')
            return dict(chosen) if chosen is not None else None

    def remote_progress(self, job_id, worker_id, lease_token, percent, message, lease_sec=REMOTE_LEASE_SEC, now=None):
        now = time.time() if now is None else now
        if not lease_token:
            return None
        with self.database() as db:
            db.execute('BEGIN IMMEDIATE')
            row = db.execute('SELECT state, worker_id, lease_token, cancel_requested FROM jobs WHERE id=?', (job_id,)).fetchone()
            if row is None or row['state'] != 'running' or row['worker_id'] != worker_id or row['lease_token'] != lease_token:
                db.execute('ROLLBACK')
                return None
            db.execute("""UPDATE jobs SET lease_expires_at=?,
                          progress=CASE WHEN cancel_requested=0 THEN ? ELSE progress END,
                          message=CASE WHEN cancel_requested=0 THEN ? ELSE message END
                          WHERE id=?""",
                       (now+lease_sec, max(0., min(100., float(percent))), str(message)[:200], job_id))
            cancelled = bool(row['cancel_requested'])
            db.execute('COMMIT')
            return {'ok': True, 'cancelRequested': cancelled}

    def remote_finish(self, job_id, worker_id, lease_token, *, result=None, error=None, message=None, cancelled=False, now=None):
        now = time.time() if now is None else now
        if not lease_token:
            return False
        with self.database() as db:
            db.execute('BEGIN IMMEDIATE')
            row = db.execute('SELECT state, worker_id, lease_token FROM jobs WHERE id=?', (job_id,)).fetchone()
            if row is None or row['state'] != 'running' or row['worker_id'] != worker_id or row['lease_token'] != lease_token:
                db.execute('ROLLBACK')
                return False
            if cancelled:
                db.execute("""UPDATE jobs SET state='failed', message='已取消', error=?,
                              finished_at=?, lease_expires_at=NULL, lease_token=NULL WHERE id=?""",
                           (CANCELLED, now, job_id))
            elif error is not None:
                db.execute("""UPDATE jobs SET state='failed', message=?, error=?,
                              finished_at=?, lease_expires_at=NULL, lease_token=NULL WHERE id=?""",
                           (str(message or error)[:500], str(error)[:120], now, job_id))
            else:
                db.execute("""UPDATE jobs SET state='succeeded', progress=100, result=?,
                              message='处理完成', finished_at=?, lease_expires_at=NULL, lease_token=NULL WHERE id=?""",
                           (encode(result), now, job_id))
            db.execute('COMMIT')
            return True

    def compact(self, keep_per_asset=20, keep_sec=30*86400, now=None):
        """Drop old result bodies; metadata stays visible in the history.

        The newest finished results of each map are kept regardless of age.
        Published courses copy their plan, so they never depend on these.
        """
        now = time.time() if now is None else now
        with self.database() as db:
            db.execute('BEGIN IMMEDIATE')
            rows = db.execute("""SELECT id FROM (SELECT id, finished_at, ROW_NUMBER() OVER (
                                     PARTITION BY workspace, asset_id ORDER BY finished_at DESC, id) AS position
                                 FROM jobs WHERE state IN ('succeeded','failed') AND result IS NOT NULL)
                                 WHERE position > ? AND finished_at < ?""", (keep_per_asset, now-keep_sec)).fetchall()
            db.executemany('UPDATE jobs SET result=NULL, result_pruned=1 WHERE id=?', [(row['id'],) for row in rows])
            db.execute('COMMIT')
            free = db.execute('PRAGMA freelist_count').fetchone()[0]*db.execute('PRAGMA page_size').fetchone()[0]
            if free > 8*1024*1024:
                try:
                    db.execute('VACUUM')
                except sqlite3.OperationalError:
                    pass  # a reader holds the file; the space is reused or freed next time
        return len(rows)

    def maintain(self):
        # Called only by the live worker between jobs.
        self.last_maintenance = time.monotonic()
        try:
            self.compact()
            if self.maintenance is not None:
                self.maintenance()
        except Exception:
            log.exception('Data retention pass failed; retrying at the next interval')

    def start(self):
        if self.thread is not None:
            return
        self.thread = threading.Thread(target=self.serve, name='dirmap-durable-worker', daemon=True)
        self.thread.start()

    def close(self):
        self.stop.set()
        self.wake.set()
        self.remote_wake.set()
        if self.thread is not None:
            self.thread.join()

    def recover(self):
        # Called only while holding the exclusive live worker descriptor.
        # Only recover locally owned running jobs; remote compute jobs are
        # tracked by renewable leases and recovered via reap_expired_leases().
        with self.database() as db:
            db.execute("""UPDATE jobs SET state='queued', recovered=1, progress=0,
                          worker_id=NULL, worker_name=NULL, lease_expires_at=NULL, lease_token=NULL,
                          message='服务恢复，正在核对原任务的提交结果'
                          WHERE state='running' AND worker_id IS NULL""")
        self.reap_expired_leases()

    def claim(self, now=None):
        now = time.time() if now is None else now
        self.reap_expired_leases(now)
        grace = _remote_grace_sec()
        with self.database() as db:
            db.execute('BEGIN IMMEDIATE')
            row = db.execute("SELECT * FROM jobs WHERE state='queued' ORDER BY created_at,id LIMIT 1").fetchone()
            if row:
                # Give online, compatible remote compute nodes with free slots a
                # brief grace window to claim heavy work before the local VM takes it.
                if grace > 0 and now-row['created_at'] < grace:
                    inputs = json.loads(row['inputs'])
                    job_impl = inputs.get('implementation')
                    nodes = db.execute('SELECT implementation, kinds, busy_jobs, max_jobs FROM compute_nodes WHERE last_seen_at >= ?',
                                       (now-REMOTE_NODE_TTL_SEC,)).fetchall()
                    for node in nodes:
                        if (row['kind'] in json.loads(node['kinds'])
                                and node['busy_jobs'] < node['max_jobs']
                                and (not job_impl or node['implementation'] == job_impl)):
                            db.execute('ROLLBACK')
                            return None
                db.execute("""UPDATE jobs SET state='running', attempts=attempts+1,
                              started_at=?, progress=0, worker_id=NULL, worker_name=NULL,
                              lease_expires_at=NULL, lease_token=NULL WHERE id=?""", (now, row['id']))
                row = db.execute('SELECT * FROM jobs WHERE id=?', (row['id'],)).fetchone()
            db.execute('COMMIT')
            return row

    def execute(self, row):
        def progress(percent, message):
            with self.database() as db:
                db.execute("UPDATE jobs SET progress=?,message=? WHERE id=? AND state='running' AND cancel_requested=0",
                           (max(0, min(100, float(percent))), str(message), row['id']))
                cancelled = db.execute('SELECT cancel_requested FROM jobs WHERE id=?', (row['id'],)).fetchone()[0]
            # A completion report is never interrupted; cancelling applies to
            # the work that remains.
            if cancelled and percent < 100:
                raise JobCancelled('任务已取消')
        envelope = {'id': row['id'], 'kind': row['kind'], 'assetId': row['asset_id'], 'workspace': row['workspace'],
                    'payload': json.loads(row['payload']), 'inputs': json.loads(row['inputs']),
                    'attempts': row['attempts'], 'recovered': bool(row['recovered'])}
        try:
            result = encode(self.handler(envelope, progress))
        except JobCancelled:
            with self.database() as db:
                db.execute("""UPDATE jobs SET state='failed',message='已取消',error=?,finished_at=? WHERE id=?""",
                           (CANCELLED, time.time(), row['id']))
        except Exception as exc:
            with self.database() as db:
                db.execute("""UPDATE jobs SET state='failed',message=?,error=?,finished_at=? WHERE id=?""",
                           (str(exc), type(exc).__name__, time.time(), row['id']))
        else:
            with self.database() as db:
                db.execute("""UPDATE jobs SET state='succeeded',progress=100,result=?,
                              message='处理完成',finished_at=? WHERE id=?""", (result, time.time(), row['id']))
        finally:
            # Large scratch arrays of this job are garbage now.
            memory.release()

    def serve(self):
        while not self.stop.is_set():
            with (self.root/'worker.lock').open('a+b') as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    self.stop.wait(self.poll_sec)
                    continue
                try:
                    self.recover()
                    while not self.stop.is_set():
                        row = self.claim()
                        if row:
                            self.execute(row)
                        elif (self.last_maintenance is None
                              or time.monotonic()-self.last_maintenance >= self.maintenance_interval_sec):
                            self.maintain()
                        else:
                            self.wake.wait(self.poll_sec)
                            self.wake.clear()
                except Exception:
                    # A database/filesystem failure does not erase a running
                    # job. Reacquire the lock and reconcile it on recovery.
                    log.exception('Task queue interrupted; retained durable job state')
            self.stop.wait(self.poll_sec)
