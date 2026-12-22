#!/usr/bin/env python3
"""Remote compute worker for DirMap.

Connects outbound to a DirMap server (over HTTPS or Tailscale), claims heavy
recognition / registration / graph / planning jobs, caches immutable inputs
by SHA-256, executes them with all local CPU cores and RAM, streams progress,
and uploads compact derived artifacts for atomic server-side commit.

Example:
  source tools/runtime-env.sh
  python3 -B tools/compute_worker.py --server https://85.211.195.104 --token "$DIRMAP_WORKER_TOKEN" --insecure
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import platform
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _total_ram_mib():
    if sys.platform == 'darwin':
        try:
            out = subprocess.check_output(['sysctl', '-n', 'hw.memsize'], text=True, timeout=3).strip()
            return max(256, int(out)//(1024*1024))
        except Exception:
            return 4096
    try:
        for line in Path('/proc/meminfo').read_text(encoding='utf-8').splitlines():
            if line.startswith('MemTotal:'):
                return max(256, int(line.split()[1])//1024)
    except OSError:
        pass
    return 4096


def _platform_label():
    sys_name = platform.system()
    machine = platform.machine()
    if sys_name == 'Darwin':
        try:
            brand = subprocess.check_output(['sysctl', '-n', 'machdep.cpu.brand_string'], text=True, timeout=3).strip()
            if brand:
                return f'macOS ({brand})'[:64]
        except Exception:
            pass
    return f'{sys_name} {machine}'[:64]


def _default_name():
    host = socket.gethostname().split('.')[0] or 'worker'
    return f'{host} ({os.cpu_count() or 1}c)'[:80]


def _file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(256*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _run_job_subprocess_entry(spec_path):
    """Child process entrypoint: execute one DirMap job in an isolated DIRMAP_DATA_DIR."""
    spec = json.loads(Path(spec_path).read_text(encoding='utf-8'))
    job = spec['job']
    out_result_path = Path(spec['resultPath'])
    out_bundle_path = Path(spec['bundlePath'])
    before_extras = set(spec.get('beforeExtras', []))

    from dirmap import service, store

    def progress(percent, message):
        line = json.dumps({'type': 'progress', 'progress': float(percent), 'message': str(message)}, ensure_ascii=False)
        print(f'__DIRMAP_EVENT__:{line}', flush=True)

    with store.using(job.get('workspace', store.LEGACY)):
        result = service._execute_operation(job, progress)
        asset_id = job['assetId']
        proj_dir = store.asset_dir(asset_id)
        state = store.get_state(asset_id)

        # Pack only derived artifacts + updated state.json + newly written plan/comparison JSONs.
        # Artifacts (PNG/JPG/NPZ/ZIP) are already compressed, so skip outer gzip CPU overhead;
        # transcode large display rasters (overlay.png, place-*.png, working.jpg) to compact WebP
        # (~3-8x smaller over slow uplinks) and omit terrain.png (reconstructed from blocked.png on server).
        import cv2
        webp_transport = {'overlay.png': 88, 'working.jpg': 86, **{p: 86 for p in store.PLACE_PREVIEWS}}
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode='w:') as archive:
            if state is not None:
                state_bytes = json.dumps(state, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode('utf-8')
                info = tarfile.TarInfo('state.json')
                info.size = len(state_bytes)
                archive.addfile(info, io.BytesIO(state_bytes))
                if job['kind'] in ('process', 'terrain', 'anchors', 'place'):
                    artifacts_map = state.get('artifacts') or {}
                    has_blocked = 'blocked.png' in artifacts_map and (proj_dir/artifacts_map['blocked.png']).is_file()
                    for name, rel in artifacts_map.items():
                        if name not in store.ARTIFACT_NAMES:
                            continue
                        if name == 'terrain.png' and has_blocked:
                            continue
                        src = proj_dir/rel
                        if not src.is_file():
                            continue
                        if name in webp_transport and src.stat().st_size > 256*1024:
                            img = cv2.imread(str(src), cv2.IMREAD_UNCHANGED if name.endswith('.png') else cv2.IMREAD_COLOR)
                            if img is not None:
                                ok, enc = cv2.imencode('.webp', img, [cv2.IMWRITE_WEBP_QUALITY, webp_transport[name]])
                                if ok and len(enc) < src.stat().st_size * 0.78:
                                    wb = enc.tobytes()
                                    w_info = tarfile.TarInfo(f'artifacts_webp/{name}')
                                    w_info.size = len(wb)
                                    archive.addfile(w_info, io.BytesIO(wb))
                                    continue
                        archive.add(str(src), arcname=f'artifacts/{name}')
            for item in proj_dir.iterdir():
                if not item.is_file():
                    continue
                if (item.name.startswith('plan-') or item.name.startswith('comparison-')) and item.name.endswith('.json'):
                    if item.name not in before_extras:
                        archive.add(str(item), arcname=f'extras/{item.name}')
        out_bundle_path.write_bytes(buf.getvalue())
        out_result_path.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False), encoding='utf-8')


class ComputeWorker:
    def __init__(self, server, token, *, name=None, concurrency=1, cache_dir=None, insecure=False, kinds=None):
        import httpx
        from dirmap import cluster, service
        self.server = server.rstrip('/')
        self.token = token
        self.worker_id = f'w-{socket.gethostname().split(".")[0][:16]}-{uuid.uuid4().hex[:8]}'
        self.name = (name or _default_name())[:80]
        self.concurrency = max(1, int(concurrency))
        self.cpu_count = os.cpu_count() or 2
        self.ram_mib = _total_ram_mib()
        self.platform = _platform_label()
        self.implementation = service.implementation_signature()
        self.kinds = list(kinds or cluster.OFFLOADABLE_KINDS)
        self.cache_root = Path(cache_dir or (Path.home()/'.cache'/'dirmap-worker'))
        self.blob_dir = self.cache_root/'blobs'
        self.dirmap_cache = self.cache_root/'cache'
        self.blob_dir.mkdir(parents=True, exist_ok=True)
        self.dirmap_cache.mkdir(parents=True, exist_ok=True)
        self.insecure = insecure
        self.client = httpx.Client(
            base_url=self.server,
            headers={'Authorization': f'Bearer {self.token}'},
            verify=not insecure,
            timeout=httpx.Timeout(connect=10.0, read=60.0, write=120.0, pool=10.0),
        )
        self.stop_event = threading.Event()
        self._busy_lock = threading.Lock()
        self._busy = 0
        self._blob_locks = {}
        self._blob_locks_guard = threading.Lock()

    def _node_payload(self):
        with self._busy_lock:
            busy = self._busy
        return {
            'workerId': self.worker_id,
            'name': self.name,
            'cpuCount': self.cpu_count,
            'ramMiB': self.ram_mib,
            'platform': self.platform,
            'implementation': self.implementation,
            'kinds': self.kinds,
            'busyJobs': busy,
            'maxJobs': self.concurrency,
        }

    def _ensure_blob(self, job_id, lease_token, entry, cancel_event):
        sha = entry['sha256']
        blob = self.blob_dir/sha
        if blob.is_file():
            return blob
        with self._blob_locks_guard:
            lock = self._blob_locks.setdefault(sha, threading.Lock())
        with lock:
            if blob.is_file():
                return blob
            tmp = self.blob_dir/f'.{sha}.{uuid.uuid4().hex}.tmp'
            try:
                with self.client.stream('GET', f'/api/cluster/worker/jobs/{job_id}/file',
                                        params={'workerId': self.worker_id, 'leaseToken': lease_token, 'key': entry['key']}) as resp:
                    resp.raise_for_status()
                    digest = hashlib.sha256()
                    with tmp.open('wb') as out:
                        for chunk in resp.iter_bytes(256*1024):
                            if cancel_event.is_set():
                                raise RuntimeError('任务已取消')
                            out.write(chunk)
                            digest.update(chunk)
                if digest.hexdigest() != sha:
                    raise ValueError(f'文件校验失败：{entry["relpath"]}')
                tmp.replace(blob)
                return blob
            finally:
                tmp.unlink(missing_ok=True)

    def _populate_workspace(self, data_dir, job_id, lease_token, files, cancel_event):
        entries = []
        for entry in files:
            rel = PurePosixPath(entry['relpath'])
            if rel.is_absolute() or '..' in rel.parts:
                raise ValueError(f'非法任务输入路径：{entry["relpath"]}')
            entries.append((entry, data_dir/rel))
        missing = [entry for entry, _ in entries if not (self.blob_dir/entry['sha256']).is_file()]
        if len(missing) > 1:
            with ThreadPoolExecutor(max_workers=min(4, len(missing))) as pool:
                list(pool.map(lambda e: self._ensure_blob(job_id, lease_token, e, cancel_event), missing))
        for entry, target in entries:
            if cancel_event.is_set():
                raise RuntimeError('任务已取消')
            blob = self._ensure_blob(job_id, lease_token, entry, cancel_event)
            target.parent.mkdir(parents=True, exist_ok=True)
            # Hard-link large immutable files; copy mutable JSON manifests.
            if target.suffix == '.json':
                shutil.copyfile(blob, target)
            else:
                try:
                    os.link(blob, target)
                except OSError:
                    shutil.copyfile(blob, target)

    def _report_progress(self, job_id, lease_token, pct, msg):
        try:
            resp = self.client.post(f'/api/cluster/worker/jobs/{job_id}/progress',
                                    json={'workerId': self.worker_id, 'leaseToken': lease_token,
                                          'progress': pct, 'message': msg})
            if resp.status_code == 200:
                return resp.json()
            if resp.status_code == 409:
                return {'leaseLost': True}
        except Exception:
            pass
        return {}

    def _execute_claimed(self, claimed):
        job = claimed['job']
        job_id = job['id']
        lease_token = claimed['leaseToken']
        started = time.perf_counter()
        print(f'[worker] claimed {job_id} ({job["kind"]} {job["assetId"]})', flush=True)
        state = {'pct': 2.0, 'msg': f'节点 {self.name} 正在同步输入文件', 'cancelled': False, 'lease_lost': False}
        proc_holder = {'proc': None}
        cancel_event = threading.Event()
        done_flag = threading.Event()

        def lease_keeper():
            # Runs continuously across input download, subprocess execution AND bundle upload.
            while not done_flag.wait(10.0):
                ack = self._report_progress(job_id, lease_token, state['pct'], state['msg'])
                if ack.get('cancelRequested') or ack.get('leaseLost'):
                    state['cancelled'] = bool(ack.get('cancelRequested'))
                    state['lease_lost'] = bool(ack.get('leaseLost'))
                    cancel_event.set()
                    proc = proc_holder['proc']
                    if proc is not None and proc.poll() is None:
                        proc.terminate()
                    return

        keeper = threading.Thread(target=lease_keeper, daemon=True)
        keeper.start()
        try:
            with tempfile.TemporaryDirectory(prefix=f'dirmap-job-{job_id}-') as tmp:
                tmp_path = Path(tmp)
                data_dir = tmp_path/'data'
                data_dir.mkdir()
                self._report_progress(job_id, lease_token, state['pct'], state['msg'])
                self._populate_workspace(data_dir, job_id, lease_token, claimed.get('files', []), cancel_event)
                ws = job.get('workspace', '')
                proj_dir = (data_dir/'workspaces'/ws/'projects'/job['assetId']) if ws else (data_dir/'projects'/job['assetId'])
                before_extras = [p.name for p in proj_dir.iterdir() if p.is_file() and p.name.endswith('.json')] if proj_dir.is_dir() else []

                result_path = tmp_path/'result.json'
                bundle_path = tmp_path/'bundle.tar.gz'
                spec_path = tmp_path/'spec.json'
                spec_path.write_text(json.dumps({
                    'job': job, 'resultPath': str(result_path),
                    'bundlePath': str(bundle_path), 'beforeExtras': before_extras,
                }, ensure_ascii=False), encoding='utf-8')

                env = os.environ.copy()
                env['DIRMAP_DATA_DIR'] = str(data_dir)
                env['DIRMAP_CACHE_DIR'] = str(self.dirmap_cache)
                env['PYTHONPATH'] = f'{ROOT}{os.pathsep}{env["PYTHONPATH"]}' if env.get('PYTHONPATH') else str(ROOT)
                # Scale worker threads dynamically: use all local CPU threads when
                # running one job, and split fairly when multiple slots are active.
                with self._busy_lock:
                    active_slots = max(1, self._busy)
                per_slot = max(2, self.cpu_count//active_slots)
                env.setdefault('DIRMAP_THREADS', str(min(16, per_slot)))
                env.setdefault('DIRMAP_OCR_WORKERS', str(min(16, per_slot)))
                # Prevent OpenBLAS/OMP from spawning 16 spin-wait threads inside each
                # Python worker thread during parallel registration/vision waves.
                env.setdefault('OPENBLAS_NUM_THREADS', '1')
                env.setdefault('OMP_NUM_THREADS', '1')
                env.setdefault('MKL_NUM_THREADS', '1')

                state.update(pct=5.0, msg=f'节点 {self.name} 正在计算')
                proc = subprocess.Popen(
                    [sys.executable, '-B', str(Path(__file__).resolve()), '--exec-job', str(spec_path)],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
                )
                proc_holder['proc'] = proc
                assert proc.stdout is not None
                for line in proc.stdout:
                    line = line.strip()
                    if line.startswith('__DIRMAP_EVENT__:'):
                        try:
                            ev = json.loads(line.split(':', 1)[1])
                            state['pct'] = float(ev.get('progress', state['pct']))
                            state['msg'] = str(ev.get('message', state['msg']))
                            ack = self._report_progress(job_id, lease_token, state['pct'], state['msg'])
                            if ack.get('cancelRequested') or ack.get('leaseLost'):
                                state['cancelled'] = bool(ack.get('cancelRequested'))
                                state['lease_lost'] = bool(ack.get('leaseLost'))
                                cancel_event.set()
                                proc.terminate()
                                break
                        except ValueError:
                            pass
                _, stderr = proc.communicate(timeout=30)

                if state['lease_lost']:
                    print(f'[worker] lease lost for {job_id}, dropping result', flush=True)
                    return
                if state['cancelled']:
                    self.client.post(f'/api/cluster/worker/jobs/{job_id}/fail',
                                     json={'workerId': self.worker_id, 'leaseToken': lease_token,
                                           'cancelled': True, 'message': '已取消'})
                    print(f'[worker] cancelled {job_id}', flush=True)
                    return
                if proc.returncode != 0 or not result_path.is_file():
                    err_msg = (stderr or '').strip().splitlines()[-1] if stderr else f'worker exited {proc.returncode}'
                    self.client.post(f'/api/cluster/worker/jobs/{job_id}/fail',
                                     json={'workerId': self.worker_id, 'leaseToken': lease_token,
                                           'error': 'RemoteExecutionError', 'message': err_msg[:450]})
                    print(f'[worker] failed {job_id}: {err_msg}', flush=True)
                    return

                state.update(pct=98.0, msg=f'节点 {self.name} 正在回传结果')
                self._report_progress(job_id, lease_token, state['pct'], state['msg'])
                result_text = result_path.read_text(encoding='utf-8')
                bundle_bytes = bundle_path.read_bytes() if bundle_path.is_file() else b''
                files_form = {'bundle': ('bundle.tar.gz', bundle_bytes, 'application/gzip')} if bundle_bytes else None
                resp = self.client.post(
                    f'/api/cluster/worker/jobs/{job_id}/complete',
                    data={'workerId': self.worker_id, 'leaseToken': lease_token, 'result': result_text},
                    files=files_form,
                )
                resp.raise_for_status()
                elapsed = time.perf_counter()-started
                print(f'[worker] completed {job_id} ({job["kind"]}) in {elapsed:.1f}s (upload {len(bundle_bytes)//1024} KiB)', flush=True)
        except Exception as exc:
            if state['cancelled']:
                try:
                    self.client.post(f'/api/cluster/worker/jobs/{job_id}/fail',
                                     json={'workerId': self.worker_id, 'leaseToken': lease_token,
                                           'cancelled': True, 'message': '已取消'})
                except Exception:
                    pass
                return
            if state['lease_lost']:
                return
            print(f'[worker] error on {job_id}: {exc}', flush=True)
            try:
                self.client.post(f'/api/cluster/worker/jobs/{job_id}/fail',
                                 json={'workerId': self.worker_id, 'leaseToken': lease_token,
                                       'error': type(exc).__name__, 'message': str(exc)[:450]})
            except Exception:
                pass
        finally:
            done_flag.set()
            keeper.join(timeout=2)

    def run_once(self, wait_sec=0.0):
        """Claim and execute at most one job synchronously (handy for tests & scripts)."""
        resp = self.client.post('/api/cluster/worker/claim', json={**self._node_payload(), 'waitSec': wait_sec})
        resp.raise_for_status()
        data = resp.json()
        if not data.get('claimed'):
            return False
        with self._busy_lock:
            self._busy += 1
        try:
            self._execute_claimed(data)
        finally:
            with self._busy_lock:
                self._busy -= 1
        return True

    def serve(self):
        print(f'[worker] {self.name} ({self.platform}, {self.cpu_count} CPUs, {self.ram_mib} MiB RAM) -> {self.server}', flush=True)
        print(f'[worker] id={self.worker_id} impl={self.implementation[:12]} concurrency={self.concurrency}', flush=True)
        backoff = 1.0
        with ThreadPoolExecutor(max_workers=self.concurrency) as pool:
            active = set()
            while not self.stop_event.is_set():
                active = {f for f in active if not f.done()}
                with self._busy_lock:
                    self._busy = len(active)
                if len(active) >= self.concurrency:
                    try:
                        self.client.post('/api/cluster/worker/heartbeat', json=self._node_payload())
                    except Exception:
                        pass
                    self.stop_event.wait(2.0)
                    continue
                try:
                    resp = self.client.post('/api/cluster/worker/claim',
                                            json={**self._node_payload(), 'waitSec': 3.0})
                    if resp.status_code in (401, 403, 503):
                        print(f'[worker] server rejected connection ({resp.status_code}): {resp.text[:200]}', flush=True)
                        self.stop_event.wait(min(30.0, backoff))
                        backoff = min(30.0, backoff*2)
                        continue
                    resp.raise_for_status()
                    data = resp.json()
                    backoff = 1.0
                    if data.get('claimed'):
                        fut = pool.submit(self._execute_claimed, data)
                        active.add(fut)
                    elif data.get('serverImplementation') and data['serverImplementation'] != self.implementation:
                        print(f'[worker] WARNING: code version mismatch (local={self.implementation[:12]} != server={data["serverImplementation"][:12]}); run git pull & restart worker', flush=True)
                        self.stop_event.wait(10.0)
                except Exception as exc:
                    print(f'[worker] connection error: {exc}; retrying in {backoff:.0f}s', flush=True)
                    self.stop_event.wait(backoff)
                    backoff = min(30.0, backoff*2)
        self.client.close()


def main():
    parser = argparse.ArgumentParser(description='DirMap remote compute worker')
    parser.add_argument('--server', help='DirMap server URL, e.g. https://85.211.195.104 or http://100.x.y.z:8765')
    parser.add_argument('--token', default=os.environ.get('DIRMAP_WORKER_TOKEN', ''), help='Shared DIRMAP_WORKER_TOKEN')
    parser.add_argument('--name', default=None, help='Display name for this compute node')
    parser.add_argument('--concurrency', type=int, default=1, help='Max concurrent heavy jobs (default: 1)')
    parser.add_argument('--cache-dir', default=None, help='Local content-addressed cache directory')
    parser.add_argument('--insecure', action='store_true', help='Skip TLS verification (for self-signed IP certs)')
    parser.add_argument('--exec-job', default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.exec_job:
        _run_job_subprocess_entry(args.exec_job)
        return

    if not args.server or not args.token:
        parser.error('--server and --token (or DIRMAP_WORKER_TOKEN) are required')

    worker = ComputeWorker(args.server, args.token, name=args.name,
                           concurrency=args.concurrency, cache_dir=args.cache_dir, insecure=args.insecure)
    def handle_signal(signum, frame):
        print('\n[worker] shutting down cleanly...', flush=True)
        worker.stop_event.set()
    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)
    worker.serve()


if __name__ == '__main__':
    main()
