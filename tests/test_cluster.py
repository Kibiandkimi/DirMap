"""Tests for distributed compute worker coordination, auth, leases, fallback, and commit safety."""
import gzip
import io
import json
import tarfile
import time

import pytest
from fastapi.testclient import TestClient

from dirmap import app as app_module, cluster, elevation, jobs, service, store


def _make_queue(tmp_path, handler=None):
    return jobs.JobQueue(tmp_path, handler or (lambda job, progress: {'done': job['id']}), poll_sec=0.05)


def test_cluster_auth_disabled_and_enabled(monkeypatch, tmp_path):
    monkeypatch.setattr(store, 'DATA', tmp_path)
    monkeypatch.delenv('DIRMAP_WORKER_TOKEN', raising=False)
    assert not cluster.enabled()
    with TestClient(app_module.app) as client:
        r = client.post('/api/cluster/worker/heartbeat', json={
            'workerId': 'w-test-1', 'name': 'test', 'cpuCount': 4, 'ramMiB': 8192,
            'platform': 'Linux', 'implementation': service.implementation_signature(),
            'kinds': ['process'], 'busyJobs': 0, 'maxJobs': 1,
        })
        assert r.status_code == 503
        st = client.get('/api/cluster/status')
        assert st.status_code == 200
        assert st.json()['enabled'] is False

    monkeypatch.setenv('DIRMAP_WORKER_TOKEN', 'super-secret-worker-token-1234')
    assert cluster.enabled()
    with TestClient(app_module.app) as client:
        payload = {
            'workerId': 'w-test-1', 'name': 'MacBook-M4', 'cpuCount': 10, 'ramMiB': 16384,
            'platform': 'macOS (Apple M4)', 'implementation': service.implementation_signature(),
            'kinds': ['process', 'plan'], 'busyJobs': 0, 'maxJobs': 2,
        }
        assert client.post('/api/cluster/worker/heartbeat', json=payload).status_code == 401
        assert client.post('/api/cluster/worker/heartbeat', json=payload,
                           headers={'Authorization': 'Bearer wrong-token'}).status_code == 401
        ok = client.post('/api/cluster/worker/heartbeat', json=payload,
                         headers={'Authorization': 'Bearer super-secret-worker-token-1234'})
        assert ok.status_code == 200
        st = client.get('/api/cluster/status').json()
        assert st['enabled'] is True
        assert st['online'] == 1
        assert st['compatible'] == 1
        assert st['totalCpus'] == 10
        assert st['nodes'][0]['name'] == 'MacBook-M4'
        h = client.get('/api/health').json()
        assert h['computeNodes']['compatible'] == 1
        assert h['computeNodes']['totalCpus'] == 10


def test_remote_claim_lease_token_recovery_and_local_fallback(tmp_path, monkeypatch):
    monkeypatch.setenv('DIRMAP_REMOTE_GRACE_SEC', '1.0')
    q = _make_queue(tmp_path)
    impl = 'impl-hash-abcdef123456'
    now = time.time()
    q.heartbeat('w-mac', 'MacBook-M4', 10, 16384, 'macOS', impl, ['process'], busy_jobs=0, max_jobs=1, now=now)
    submitted = q.submit('process', 'szu-1', {}, {'implementation': impl})

    # During grace window with an idle compatible remote node, local claim defers.
    assert q.claim(now=now) is None

    # Remote node claims attempt 1 and gets a unique lease token.
    claimed1 = q.claim_remote('w-mac', 'MacBook-M4', impl, ['process'], lease_sec=5.0, now=now)
    assert claimed1 is not None
    token1 = claimed1['lease_token']
    assert token1 and len(token1) == 32
    assert q.get(submitted['id'])['workerName'] == 'MacBook-M4'

    # Local server restart recovery must NOT revoke a healthy remote lease!
    q.recover()
    assert q.get(submitted['id'])['state'] == 'running'

    # Progress requires matching worker_id AND lease_token.
    ack = q.remote_progress(submitted['id'], 'w-mac', token1, 40, '识别中', lease_sec=5.0, now=now + 1.0)
    assert ack == {'ok': True, 'cancelRequested': False}
    assert q.remote_progress(submitted['id'], 'w-mac', '0'*32, 50, 'bad-tok', now=now + 2.0) is None
    assert q.remote_progress(submitted['id'], 'w-other', token1, 50, 'spoof', now=now + 2.0) is None

    # Simulate remote node crash: after lease expires, reaper requeues the job.
    reaped = q.reap_expired_leases(now=now + 10.0)
    assert reaped == 1
    assert q.get(submitted['id'])['state'] == 'queued'
    assert q.get(submitted['id'])['recovered'] is True

    # Same worker reclaims attempt 2 with a NEW lease token; attempt 1's stale token is rejected!
    claimed2 = q.claim_remote('w-mac', 'MacBook-M4', impl, ['process'], lease_sec=5.0, now=now + 10.5)
    token2 = claimed2['lease_token']
    assert token2 != token1
    assert q.remote_finish(submitted['id'], 'w-mac', token1, result={'stale': True}, now=now + 11.0) is False
    assert q.get(submitted['id'])['state'] == 'running'

    # Expire attempt 2; once offline/past grace, local worker claims immediately.
    assert q.reap_expired_leases(now=now + 30.0) == 1
    local_row = q.claim(now=now + 40.0)
    assert local_row is not None and local_row['id'] == submitted['id']


def test_commit_security_pax_limit_hashes_and_stale_fail_isolation(tmp_path, monkeypatch):
    monkeypatch.setattr(store, 'DATA', tmp_path)
    q = _make_queue(tmp_path)
    asset = store.builtin_maps()[0]
    initial_state = {'assetId': asset['id'], 'name': asset['name'], 'filename': asset['filename'],
                     'sourceHash': asset['sha256'], 'width': 100, 'height': 100, 'version': 1,
                     'controls': [], 'edits': [], 'registration': None, 'quality': {'baseAssetId': 'szu-2'},
                     'reviewed': False, 'graphHash': 'old-g', 'baseGraphHash': 'old-base'}
    store.save_state(asset['id'], initial_state)
    store.save_state('szu-2', {**initial_state, 'assetId': 'szu-2', 'quality': None})

    # Add elevation & travel model artifacts to verify manifest includes both!
    elev = elevation.root()
    (elev/'models').mkdir(parents=True, exist_ok=True)
    (elev/'travel-models').mkdir(parents=True, exist_ok=True)
    (elev/'models'/'r1.npz').write_bytes(b'npz-data')
    (elev/'travel-models'/'t1.json').write_text('{}', encoding='utf-8')
    store.atomic_json(elev/'models.json', {
        'regions': [{'id': 'reg1', 'artifact': 'models/r1.npz'}],
        'travelModels': [{'regionId': 'reg1', 'artifact': 'travel-models/t1.json'}],
    })

    # 1. Verify manifest includes baseAssetId state + travelModels for `plan`
    p_sub = q.submit('plan', asset['id'], {'assetId': asset['id'], 'version': 1}, {'implementation': service.implementation_signature()})
    p_row = q.claim_remote('w-1', 'Node1', service.implementation_signature(), ['plan'])
    p_tok = p_row['lease_token']
    p_man = cluster.build_job_manifest(p_row)
    rels = {f['relpath'] for f in p_man['files']}
    assert 'projects/szu-2/state.json' in rels
    assert 'elevation/models/r1.npz' in rels
    assert 'elevation/travel-models/t1.json' in rels

    # 2. Verify PAX-metadata gzip bomb is bounded BEFORE tarfile parses headers
    monkeypatch.setattr(cluster, 'MAX_UNPACKED_BYTES', 8192)
    bomb_raw = io.BytesIO()
    with tarfile.open(fileobj=bomb_raw, mode='w', format=tarfile.PAX_FORMAT) as tar:
        info = tarfile.TarInfo('state.json')
        info.pax_headers = {'comment': 'X' * 32768}
        body = b'{}'
        info.size = len(body)
        tar.addfile(info, io.BytesIO(body))
    bomb_gz = gzip.compress(bomb_raw.getvalue())
    with pytest.raises(ValueError, match='超出限制'):
        cluster.commit_remote_result(q, p_row['id'], 'w-1', p_tok, {}, bomb_gz)
    monkeypatch.setattr(cluster, 'MAX_UNPACKED_BYTES', 256 * 1024 * 1024)

    # 3. Verify planning commit saves BOTH graphHash AND baseGraphHash!
    plan_state = {**initial_state, 'graphHash': 'new-weighted', 'baseGraphHash': 'new-base'}
    p_buf = io.BytesIO()
    with tarfile.open(fileobj=p_buf, mode='w:gz') as tar:
        sb = json.dumps(plan_state).encode('utf-8')
        si = tarfile.TarInfo('state.json'); si.size = len(sb)
        tar.addfile(si, io.BytesIO(sb))
    assert cluster.commit_remote_result(q, p_row['id'], 'w-1', p_tok, {'routes': []}, p_buf.getvalue())['ok'] is True
    saved = store.get_state(asset['id'])
    assert saved['graphHash'] == 'new-weighted'
    assert saved['baseGraphHash'] == 'new-base'

    # 4. Verify stale attempt-1 cannot delete attempt-2 manifest or overwrite teacher edits!
    a_sub = q.submit('anchors', asset['id'], {'version': 1}, {'implementation': service.implementation_signature()})
    r1 = q.claim_remote('w-1', 'Node1', service.implementation_signature(), ['anchors'], lease_sec=1.0, now=100.0)
    t1 = r1['lease_token']
    m1 = cluster.build_job_manifest(r1)
    assert cluster.resolve_job_file(q, r1['id'], 'w-1', t1, m1['files'][0]['key']).is_file()
    assert q.reap_expired_leases(now=105.0) == 1
    # Teacher edits map between attempt 1 and attempt 2
    store.save_state(asset['id'], {**saved, 'version': 2})
    r2 = q.claim_remote('w-1', 'Node1', service.implementation_signature(), ['anchors'], lease_sec=30.0, now=106.0)
    t2 = r2['lease_token']
    m2 = cluster.build_job_manifest(r2)
    # Stale attempt 1 rejected on file download, fail, AND commit; attempt 2's manifest remains intact!
    assert cluster.resolve_job_file(q, r1['id'], 'w-1', t1, m1['files'][0]['key']) is None
    assert q.remote_finish(r1['id'], 'w-1', t1, error='late') is False
    assert cluster.resolve_job_file(q, r2['id'], 'w-1', t2, m2['files'][0]['key']).is_file()
    with pytest.raises(ValueError, match='租约已失效'):
        cluster.commit_remote_result(q, r1['id'], 'w-1', t1, {}, p_buf.getvalue())

    # Path traversal inside uploaded tar bundle must be rejected!
    evil_buf = io.BytesIO()
    with tarfile.open(fileobj=evil_buf, mode='w:gz') as tar:
        data = b'evil'
        info = tarfile.TarInfo('../escape.txt'); info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    with pytest.raises(ValueError):
        cluster.commit_remote_result(q, r2['id'], 'w-1', t2, {}, evil_buf.getvalue())

    # Valid commit for attempt 2 succeeds cleanly (including WebP overlay transport & terrain.png reconstruction)!
    import cv2, numpy as np
    v3 = {**saved, 'version': 3}
    good_buf = io.BytesIO()
    with tarfile.open(fileobj=good_buf, mode='w:') as tar:
        sb = json.dumps(v3).encode('utf-8')
        si = tarfile.TarInfo('state.json'); si.size = len(sb)
        tar.addfile(si, io.BytesIO(sb))
        ov = np.zeros((32, 32, 4), dtype=np.uint8)
        ov[:, :, :] = (40, 180, 220, 255)
        ok, webp_ov = cv2.imencode('.webp', ov, [cv2.IMWRITE_WEBP_QUALITY, 88])
        assert ok
        oi = tarfile.TarInfo('artifacts_webp/overlay.png'); oi.size = len(webp_ov)
        tar.addfile(oi, io.BytesIO(webp_ov.tobytes()))
        blocked = np.zeros((32, 32), dtype=np.uint8)
        blocked[4:12, 4:12] = 255
        ok, png_b = cv2.imencode('.png', blocked)
        assert ok
        bi = tarfile.TarInfo('artifacts/blocked.png'); bi.size = len(png_b)
        tar.addfile(bi, io.BytesIO(png_b.tobytes()))
    assert cluster.commit_remote_result(q, r2['id'], 'w-1', t2, v3, good_buf.getvalue())['ok'] is True
    assert store.get_state(asset['id'])['version'] == 3
    ov_path = store.artifact_path(store.get_state(asset['id']), 'overlay.png')
    assert ov_path.is_file() and ov_path.read_bytes().startswith(b'\x89PNG')
    tp_path = store.artifact_path(store.get_state(asset['id']), 'terrain.png')
    assert tp_path.is_file() and tp_path.read_bytes().startswith(b'\x89PNG')

    # 5. Verify server-side reconciliation of already-committed recovered job!
    rec_sub = q.submit('anchors', asset['id'], {'version': 3}, {'implementation': service.implementation_signature()})
    rec_row = q.claim_remote('w-1', 'Node1', service.implementation_signature(), ['anchors'], lease_sec=1.0, now=200.0)
    # Simulate crash AFTER store.save_state committed receipt for rec_row['id']
    store.save_state(asset['id'], {**v3, 'version': 4}, operation_id=rec_row['id'])
    assert q.reap_expired_leases(now=210.0) == 1
    rec_row2 = q.claim_remote('w-2', 'Node2', service.implementation_signature(), ['anchors'], lease_sec=30.0, now=211.0)
    assert rec_row2['recovered'] == 1
    assert cluster.reconcile_recovered(q, rec_row2) is True
    assert q.get(rec_sub['id'])['state'] == 'succeeded'
    assert q.get(rec_sub['id'])['result']['version'] == 4
