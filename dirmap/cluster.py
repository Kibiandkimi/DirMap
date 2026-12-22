"""Pull-based distributed compute worker coordination for DirMap.

Remote machines (e.g. a multi-core laptop or Apple Silicon Mac over Tailscale
or HTTPS) authenticate with a shared bearer token, claim queued heavy jobs with
unique per-claim lease tokens, fetch only uncached content-addressed inputs,
execute the exact same DirMap service code with all local cores/RAM, stream
progress/cancellation heartbeats, and upload bounded derived artifacts for
atomic server-side commit.

If no remote worker is online—or if one disconnects mid-job—the lease expires
and the server's own local worker automatically finishes the job.
"""
import gzip
import hashlib
import hmac
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import tarfile
import tempfile

from . import accounts, comparisons, contours, elevation, service, sites, store

OFFLOADABLE_KINDS = (
    'process', 'terrain', 'anchors', 'place',
    'plan', 'auto_teams', 'choose_teams', 'refine_plan', 'confirm_plan',
)
STATE_MUTATING_KINDS = frozenset(('process', 'terrain', 'anchors', 'place'))
MAX_BUNDLE_BYTES = 128 * 1024 * 1024
MAX_UNPACKED_BYTES = 256 * 1024 * 1024
MAX_BUNDLE_MEMBERS = 64
_PLAN_FILE = re.compile(r'^(?:plan|comparison)-(?:[0-9a-f]{16}|[0-9a-f]{32})\.json$')


def worker_token():
    token = os.environ.get('DIRMAP_WORKER_TOKEN', '').strip()
    return token if len(token) >= 16 else ''


def enabled():
    return bool(worker_token())


def verify_token(authorization):
    expected = worker_token()
    if not expected or not authorization:
        return False
    prefix = 'Bearer '
    if not authorization.startswith(prefix):
        return False
    supplied = authorization[len(prefix):].strip()
    return hmac.compare_digest(supplied.encode('utf-8'), expected.encode('utf-8'))


def _manifest_path(job_id, lease_token):
    if not re.fullmatch(r'[0-9a-f]{8,32}', job_id or '') or not re.fullmatch(r'[0-9a-f]{16,64}', lease_token or ''):
        raise ValueError('任务或租约标识无效')
    path = store.DATA/'jobs'/'manifests'/f'{job_id}-{lease_token}.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _add_data_file(entries, seen_rel, path):
    path = Path(path)
    if not path.is_file():
        return
    try:
        rel = path.resolve().relative_to(store.DATA.resolve()).as_posix()
    except ValueError:
        return
    if rel in seen_rel or rel.startswith('jobs/') or rel.startswith('backups/'):
        return
    seen_rel.add(rel)
    sha = store.file_hash(path)
    key = hashlib.sha256(f'{rel}:{sha}'.encode('utf-8')).hexdigest()[:32]
    entries.append({'key': key, 'relpath': rel, 'sha256': sha, 'bytes': path.stat().st_size})


def _add_state_artifacts(entries, seen_rel, state, names=None):
    if not state:
        return
    root = store.asset_dir(state['assetId'])
    artifacts = state.get('artifacts') or {}
    wanted = set(names) if names is not None else set(store.ARTIFACT_NAMES)
    for name in sorted(wanted):
        if 'artifacts' in state:
            if name not in artifacts:
                continue
            rel = Path(artifacts[name])
            if not rel.is_absolute() and '..' not in rel.parts:
                _add_data_file(entries, seen_rel, root/rel)
        else:
            _add_data_file(entries, seen_rel, root/name)


def _add_snapshot_artifacts(entries, seen_rel, doc, elev_root):
    if not isinstance(doc, dict):
        return
    frozen = (doc.get('plan', doc.get('content', doc)).get('elevationSnapshot') or {})
    for item in frozen.get('models', []):
        art = item.get('artifact') if isinstance(item, dict) else None
        if art:
            _add_data_file(entries, seen_rel, elev_root/art)
    for item in (frozen.get('travel') or {}).get('models', []):
        art = item.get('artifact') if isinstance(item, dict) else None
        if art:
            _add_data_file(entries, seen_rel, elev_root/art)


def reconcile_recovered(queue, row):
    """If a recovered job already committed on disk before a crash, finish it immediately."""
    if not row.get('recovered'):
        return False
    with store.using(row['workspace']):
        committed = store.operation_result(row['asset_id'], row['id'])
    if committed is None:
        return False
    if row['kind'] in STATE_MUTATING_KINDS:
        try:
            with store.using(row['workspace']):
                with store.LOCK:
                    state = store.get_state(row['asset_id'])
                    owner = accounts.workspace_owner(store.current_workspace()) or {
                        'id': 'original-workbench', 'username': '原工作台'}
                    receipt = contours.sync_automatic(state, owner) if state else None
                    if receipt is not None:
                        store.save_state(row['asset_id'], state, row['id'])
                        committed = state
        except Exception:
            pass
    queue.remote_finish(row['id'], row['worker_id'], row['lease_token'], result=committed)
    return True


def build_job_manifest(job_row):
    """Build and persist the exact file manifest a remote worker needs for `job_row`."""
    kind = job_row['kind']
    asset_id = job_row['asset_id']
    workspace = job_row['workspace']
    lease_token = job_row['lease_token']
    payload = json.loads(job_row['payload'])
    inputs = json.loads(job_row['inputs'])
    entries, seen = [], set()
    with store.using(workspace):
        with store.LOCK:
            ws_root = store.workspace_root()
            _add_data_file(entries, seen, ws_root/'uploads.json')
            _add_data_file(entries, seen, ws_root/'sites.json')
            asset = store.get_asset(asset_id)
            state = store.get_state(asset_id)
            initial_stamp = list(service.editing_stamp(state))
            proj = store.asset_dir(asset_id)
            if not asset.get('builtin'):
                _add_data_file(entries, seen, proj/'source.img')
            _add_data_file(entries, seen, proj/'state.json')
            if state:
                if kind == 'process':
                    _add_state_artifacts(entries, seen, state, {'working.jpg', 'sheet-photos.zip', *store.PLACE_PREVIEWS})
                elif kind in ('terrain', 'anchors', 'place'):
                    _add_state_artifacts(entries, seen, state)
                else:
                    _add_state_artifacts(entries, seen, state, {'terrain.npz', 'working.jpg', 'blocked.png', 'terrain.png'})
                # Any map with transferred registration needs its base map's state
                # so `service.registration_stale` validates identically on workers.
                base_id = (state.get('quality') or {}).get('baseAssetId')
                if base_id and base_id != asset_id and store.valid_project(base_id):
                    _add_data_file(entries, seen, store.asset_dir(base_id)/'state.json')
            # Site reference files under store.DATA
            if kind in ('process', 'terrain', 'place'):
                site = sites.get(store.site_of(asset))
                for ref_path in sites.reference_paths(site):
                    _add_data_file(entries, seen, ref_path)
            # Same-site base maps for cross-map SIFT transfer during `process`
            if kind == 'process':
                site_id = store.site_of(asset)
                for other in store.catalog():
                    if other['id'] == asset_id or store.site_of(other) != site_id:
                        continue
                    other_state = store.get_state(other['id'])
                    if not other_state or not other_state.get('registration') or (other_state.get('quality') or {}).get('baseAssetId'):
                        continue
                    other_dir = store.asset_dir(other['id'])
                    _add_data_file(entries, seen, other_dir/'state.json')
                    if not other.get('builtin'):
                        _add_data_file(entries, seen, other_dir/'source.img')
                    _add_state_artifacts(entries, seen, other_state, {'working.jpg'})
            # Plan / comparison inputs & any frozen elevation/travel snapshots they reference
            elev_root = elevation.root()
            snapshot_docs = []
            if kind == 'choose_teams':
                if payload.get('comparisonId'):
                    comp_file = comparisons.path(asset_id, payload['comparisonId'])
                    _add_data_file(entries, seen, comp_file)
                    snapshot_docs.append(store.read_json(comp_file))
                if payload.get('confirmPlanId'):
                    plan_file = comparisons.plan_path(asset_id, payload['confirmPlanId'])
                    _add_data_file(entries, seen, plan_file)
                    snapshot_docs.append(store.read_json(plan_file))
            elif kind in ('refine_plan', 'confirm_plan'):
                if payload.get('planId'):
                    plan_file = comparisons.plan_path(asset_id, payload['planId'])
                    _add_data_file(entries, seen, plan_file)
                    plan_doc = store.read_json(plan_file)
                    snapshot_docs.append(plan_doc)
                    comp_ref = (plan_doc or {}).get('continuation') or {}
                    if comp_ref.get('id'):
                        comp_file = comparisons.path(asset_id, comp_ref['id'])
                        _add_data_file(entries, seen, comp_file)
                        snapshot_docs.append(store.read_json(comp_file))
            # Shared elevation & travel models for routing/planning
            if kind in ('plan', 'auto_teams', 'choose_teams', 'refine_plan', 'confirm_plan'):
                models_file = elev_root/'models.json'
                _add_data_file(entries, seen, models_file)
                models_doc = store.read_json(models_file, {})
                for region in models_doc.get('regions', []):
                    art = region.get('artifact')
                    if art:
                        _add_data_file(entries, seen, elev_root/art)
                for tm in models_doc.get('travelModels', []):
                    art = tm.get('artifact')
                    if art:
                        _add_data_file(entries, seen, elev_root/art)
                for doc in snapshot_docs:
                    _add_snapshot_artifacts(entries, seen, doc, elev_root)
    manifest = {
        'leaseToken': lease_token,
        'job': {
            'id': job_row['id'], 'kind': kind, 'assetId': asset_id, 'workspace': workspace,
            'payload': payload, 'inputs': inputs, 'attempts': job_row['attempts'],
            'recovered': bool(job_row['recovered']),
        },
        'initialEditingStamp': initial_stamp,
        'files': entries,
    }
    store.atomic_json(_manifest_path(job_row['id'], lease_token), manifest)
    return manifest


def resolve_job_file(queue, job_id, worker_id, lease_token, file_key):
    """Return an authorized file path belonging strictly to `(job_id, lease_token)`'s manifest."""
    if not lease_token:
        return None
    row = queue.raw_job(job_id)
    if (row is None or row['state'] != 'running'
            or row['worker_id'] != worker_id or row['lease_token'] != lease_token):
        return None
    try:
        manifest = store.read_json(_manifest_path(job_id, lease_token))
    except ValueError:
        return None
    if not manifest:
        return None
    entry = next((item for item in manifest.get('files', []) if item['key'] == file_key), None)
    if entry is None:
        return None
    rel = PurePosixPath(entry['relpath'])
    if rel.is_absolute() or '..' in rel.parts:
        return None
    target = (store.DATA/rel).resolve()
    try:
        target.relative_to(store.DATA.resolve())
    except ValueError:
        return None
    return target if target.is_file() else None


def cleanup_manifest(job_id, lease_token):
    try:
        _manifest_path(job_id, lease_token).unlink(missing_ok=True)
    except (OSError, ValueError):
        pass


def _decompress_bounded(archive_bytes, max_unpacked=None):
    """Bound the entire decompressed TAR stream (including PAX headers) before parsing."""
    limit = MAX_UNPACKED_BYTES if max_unpacked is None else max_unpacked
    if len(archive_bytes) > MAX_BUNDLE_BYTES:
        raise ValueError('回传产物超出大小限制')
    if archive_bytes.startswith(b'\x1f\x8b'):
        with gzip.GzipFile(fileobj=io.BytesIO(archive_bytes), mode='rb') as gz:
            raw = gz.read(limit+1)
        if len(raw) > limit:
            raise ValueError('回传产物解压后超出限制')
        return raw
    if len(archive_bytes) > limit:
        raise ValueError('回传产物解压后超出限制')
    return archive_bytes


def commit_remote_result(queue, job_id, worker_id, lease_token, result_payload, archive_bytes=b''):
    """Validate and atomically commit artifacts + result uploaded by a remote worker."""
    if not lease_token:
        raise ValueError('缺少任务租约令牌')
    row = queue.raw_job(job_id)
    if (row is None or row['state'] != 'running'
            or row['worker_id'] != worker_id or row['lease_token'] != lease_token):
        raise ValueError('任务租约已失效或已被重新分配')
    manifest = store.read_json(_manifest_path(job_id, lease_token))
    if not manifest:
        raise ValueError('缺少任务清单，拒绝提交结果')

    kind = row['kind']
    asset_id = row['asset_id']
    workspace = row['workspace']
    expected_stamp = tuple(manifest.get('initialEditingStamp', [0, 0]))

    raw_tar = _decompress_bounded(archive_bytes) if archive_bytes else b''

    with store.using(workspace):
        with tempfile.TemporaryDirectory(prefix='.remote-commit-', dir=store.asset_dir(asset_id)) as tmp:
            stage_dir = Path(tmp)/'artifacts'
            extras_dir = Path(tmp)/'extras'
            stage_dir.mkdir()
            extras_dir.mkdir()
            uploaded_state = None
            has_artifacts = False

            if raw_tar:
                with tarfile.open(fileobj=io.BytesIO(raw_tar), mode='r:') as archive:
                    member_count = 0
                    total_unpacked = 0
                    for member in archive:
                        member_count += 1
                        if member_count > MAX_BUNDLE_MEMBERS:
                            raise ValueError('回传产物文件数量超出限制')
                        if not member.isfile():
                            raise ValueError('回传产物包含非法条目')
                        total_unpacked += member.size
                        if member.size < 0 or total_unpacked > MAX_UNPACKED_BYTES:
                            raise ValueError('回传产物解压后超出限制')
                        pure = PurePosixPath(member.name)
                        if pure.is_absolute() or '..' in pure.parts or any(p in ('', '.') for p in pure.parts):
                            raise ValueError('回传产物路径无效')
                        if pure.parts == ('state.json',):
                            with archive.extractfile(member) as stream:
                                uploaded_state = json.loads(stream.read().decode('utf-8'))
                        elif len(pure.parts) == 2 and pure.parts[0] == 'artifacts' and pure.parts[1] in store.ARTIFACT_NAMES:
                            dest = stage_dir/pure.parts[1]
                            with archive.extractfile(member) as src, dest.open('xb') as dst:
                                dst.write(src.read())
                            has_artifacts = True
                        elif (len(pure.parts) == 2 and pure.parts[0] == 'artifacts_webp'
                              and pure.parts[1] in store.ARTIFACT_NAMES and pure.parts[1].endswith(('.png', '.jpg'))):
                            # Display rasters (overlay.png, place-*.png, working.jpg) are transported
                            # as compact WebP over slow uplinks and decoded cleanly on commit.
                            import cv2
                            import numpy as np
                            with archive.extractfile(member) as src:
                                raw_webp = src.read()
                            arr = np.frombuffer(raw_webp, dtype=np.uint8)
                            decoded = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED if pure.parts[1].endswith('.png') else cv2.IMREAD_COLOR)
                            if decoded is None:
                                raise ValueError(f'无法解码回传叠层：{pure.parts[1]}')
                            dest = stage_dir/pure.parts[1]
                            params = [cv2.IMWRITE_PNG_COMPRESSION, 3] if pure.parts[1].endswith('.png') else [cv2.IMWRITE_JPEG_QUALITY, 90]
                            if not cv2.imwrite(str(dest), decoded, params):
                                raise ValueError(f'无法写入回传叠层：{pure.parts[1]}')
                            has_artifacts = True
                        elif len(pure.parts) == 2 and pure.parts[0] == 'extras' and _PLAN_FILE.fullmatch(pure.parts[1]):
                            dest = extras_dir/pure.parts[1]
                            with archive.extractfile(member) as src, dest.open('xb') as dst:
                                dst.write(src.read())
                        else:
                            raise ValueError(f'回传产物包含不允许的文件：{member.name}')
            if has_artifacts and (stage_dir/'blocked.png').is_file() and not (stage_dir/'terrain.png').is_file():
                # Reconstruct terrain.png deterministically from blocked.png to save upload bytes.
                import cv2
                import numpy as np
                blocked = cv2.imread(str(stage_dir/'blocked.png'), cv2.IMREAD_GRAYSCALE)
                if blocked is not None:
                    overlay = np.zeros((*blocked.shape, 4), np.uint8)
                    overlay[blocked > 0] = [67, 66, 221, 125]
                    cv2.imwrite(str(stage_dir/'terrain.png'), overlay, [cv2.IMWRITE_PNG_COMPRESSION, 3])

            final_result = result_payload
            with store.LOCK:
                # Extend the lease atomically under store.LOCK so the reaper
                # cannot reassign this attempt while disk state is committed.
                ack = queue.remote_progress(job_id, worker_id, lease_token, 99, '正在提交计算结果', lease_sec=120.0)
                if ack is None:
                    raise ValueError('任务租约已失效，已放弃写入')
                if ack.get('cancelRequested'):
                    if queue.remote_finish(job_id, worker_id, lease_token, cancelled=True):
                        cleanup_manifest(job_id, lease_token)
                    return {'cancelled': True}
                current = store.get_state(asset_id)
                if kind in STATE_MUTATING_KINDS:
                    if service.editing_stamp(current) != expected_stamp:
                        raise ValueError('远端计算期间地图被修改，已保留最新修改；请重新提交任务')
                    if uploaded_state is None:
                        raise ValueError('缺少更新后的地图状态文件')
                    # Never trust client-supplied artifact paths; restage into a fresh immutable generation.
                    uploaded_state.pop('artifacts', None)
                    if current and kind != 'process' and 'artifacts' in current:
                        uploaded_state['artifacts'] = dict(current['artifacts'])
                    if has_artifacts:
                        store.stage_artifacts(uploaded_state, stage_dir, replace_all=(kind == 'process'))
                    store.save_state(asset_id, uploaded_state, operation_id=job_id)
                    service.forget_graph(asset_id)
                    final_result = uploaded_state
                else:
                    # Planning / comparison jobs: write saved plans/comparisons and update both graph hashes.
                    if current is None or service.editing_stamp(current) != expected_stamp:
                        raise ValueError('远端规划期间地图已更新，请重新生成路线')
                    proj_dir = store.asset_dir(asset_id)
                    for item in extras_dir.iterdir():
                        store.atomic_json(proj_dir/item.name, json.loads(item.read_text(encoding='utf-8')))
                    if uploaded_state:
                        if uploaded_state.get('graphHash'):
                            current['graphHash'] = uploaded_state['graphHash']
                        if uploaded_state.get('baseGraphHash'):
                            current['baseGraphHash'] = uploaded_state['baseGraphHash']
                    store.save_state(asset_id, current, operation_id=job_id, result=result_payload)

                if kind in STATE_MUTATING_KINDS:
                    try:
                        state = store.get_state(asset_id)
                        owner = accounts.workspace_owner(store.current_workspace()) or {
                            'id': 'original-workbench', 'username': '原工作台'}
                        receipt = contours.sync_automatic(state, owner) if state else None
                        if receipt is not None:
                            store.save_state(asset_id, state, job_id)
                            final_result = state
                    except Exception:
                        pass  # Committed map state stays authoritative even if contour sync skips.

                if not queue.remote_finish(job_id, worker_id, lease_token, result=final_result):
                    raise ValueError('提交完成状态时任务租约已失效')
                cleanup_manifest(job_id, lease_token)

            if kind in STATE_MUTATING_KINDS:
                try:
                    store.prune_artifacts(asset_id)
                except OSError:
                    pass
            return {'ok': True, 'jobId': job_id}


def status(queue):
    nodes = queue.online_nodes()
    impl = service.implementation_signature()
    compatible = [n for n in nodes if n['implementation'] == impl]
    return {
        'enabled': enabled(),
        'implementation': impl[:12],
        'online': len(nodes),
        'compatible': len(compatible),
        'totalCpus': sum(n['cpuCount'] for n in compatible),
        'totalRamMiB': sum(n['ramMiB'] for n in compatible),
        'nodes': [{**n, 'compatible': n['implementation'] == impl, 'implementation': n['implementation'][:12]} for n in nodes],
    }
