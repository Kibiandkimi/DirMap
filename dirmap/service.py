"""Long-running image/graph work, versioned results, and course planning."""

from concurrent.futures import ThreadPoolExecutor
import copy
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import shutil
import threading
import time
import uuid
import tempfile
import zipfile

import cv2
import numpy as np

from .geometry import Frame, Registration, affine_points
from .access import AccessResolver
from .graph import build_graph, expand_route, plan_matrix
from .optimizer import solve, evaluate_routes
from .route_search import validate_sequences
from .route_scores import improves
from .schedule import apply_schedule
from .team_planning import recommend_teams
from .ocr import label_controls
from .registration import auto_register, extend_transfer_boundary, manual_register, recover_boundary_buildings, register_to_map, warp_overlay
from . import store, graph_cache, comparisons, layers, sites, elevation, elevation_routing, travel, legend as legend_rules, native
from .protocol import ROUTING_SCHEMA
from .images import read_map_image, _working_to_source
from . import photo_sheet
from .recognition import reconcile_controls
from .sheet import cartographic_image, link_photos, save_photos, reconcile_photos
from .network_registration import road_network_register
from . import global_registration
from .vision import TERRAIN_SCHEMA, analyze, colour_masks, read_image, save_analysis

GRAPH_CACHE = {}
GRAPH_LOCK = threading.RLock()
NAVIGATION_LOCK = threading.Lock()


def graph_key(asset_id):
    # Every workbench has its own szu-1; never serve another account's graph.
    return store.current_workspace(), asset_id


def forget_graph(asset_id):
    GRAPH_CACHE.pop(graph_key(asset_id), None)


@lru_cache(maxsize=1)
def implementation_signature():
    paths = sorted(Path(__file__).parent.glob('*.py'))+sorted(Path(__file__).parent.glob('*.cpp'))
    paths.append(Path(__file__).with_name('schemas.json'))
    return hashlib.sha256(b''.join(path.read_bytes() for path in paths)).hexdigest()


def job_inputs(kind, asset_id, payload=None):
    """Freeze the inputs which must not change while a job waits/restarts."""
    if kind == 'elevation_rebuild':
        return {'version': elevation.catalogue()['version'], 'schema': elevation.SCHEMA,
                'implementation': implementation_signature()}
    if kind == 'site_reference':
        site = sites.get(asset_id)
        return {'site': site['id'], 'bbox': site['bbox']}
    with store.LOCK:
        asset = store.get_asset(asset_id)
        state = store.get_state(asset_id)
        snapshot = {'sourceHash': asset['sha256'], 'version': (state or {}).get('version', 0),
                    'implementation': implementation_signature()}
        if state:
            snapshot['stateHash'] = hashlib.sha256(json.dumps({key: state.get(key) for key in
                ('registration', 'frame', 'controls', 'edits', 'surfaces', 'portals', 'terrainSchema', 'reviewed')}, sort_keys=True).encode()).hexdigest()
            terrain = store.artifact_path(state, 'terrain.npz')
            if terrain.exists():
                snapshot['terrainHash'] = store.file_hash(terrain)
        if kind == 'process':
            bases = {}
            for candidate in store.catalog():
                if candidate['id'] == asset_id or store.site_of(candidate) != store.site_of(asset):
                    continue
                base = store.get_state(candidate['id'])
                if base and base.get('registration'):
                    bases[candidate['id']] = [base['sourceHash'], registration_stamp(base)]
            snapshot['bases'] = bases
            site = sites.get(store.site_of(asset))
            snapshot['site'] = [site['id'], site['origin'], site.get('status')]
            snapshot['referenceHash'] = sites.reference_hash(site)
        elif state and (state.get('quality') or {}).get('baseAssetId'):
            base = store.get_state(state['quality']['baseAssetId'])
            snapshot['baseRegistration'] = registration_stamp(base) if base else None
        if kind == 'choose_teams':
            if not payload:
                raise ValueError('缺少分队比较记录')
            comparison = comparisons.load(asset_id, payload['comparisonId'], payload['comparisonToken'])
            snapshot['comparisonToken'] = comparison['token']
            if payload.get('confirmPlanId'):
                path = comparisons.plan_path(asset_id, payload['confirmPlanId'])
                if not path.exists():
                    raise ValueError('待核验的路线不存在，请重新选择方案')
                snapshot['selectedPlanHash'] = store.file_hash(path)
        if kind in ('refine_plan', 'confirm_plan'):
            if not payload:
                raise ValueError('缺少原路线标识')
            source = saved_plan(asset_id, payload['planId'])
            snapshot.update(sourcePlanHash=source['hash'], continuationToken=source['saved']['token'])
        return snapshot


def execute_job(job, progress):
    with store.using(job.get('workspace', store.LEGACY)):
        if job['kind'] == 'elevation_rebuild':
            if job['inputs']['implementation'] != implementation_signature() or job['inputs']['schema'] != elevation.SCHEMA:
                raise ValueError('重建程序已更新，请重建最新数据')
            # A community reconstruction is a request for the latest shared
            # observations. Coalesce intervening contributions instead of
            # rejecting every earlier contributor's queued job.
            for attempt in range(3):
                version = elevation.catalogue()['version']
                try:
                    return elevation.rebuild(version, progress, operation_id=job['id'])
                except elevation.Conflict:
                    if attempt == 2:
                        raise
                    progress(10, '又有新的轨迹，继续合并最新一批')
        if job['kind'] == 'site_reference':
            if job['inputs'] != job_inputs(job['kind'], job['assetId'], job['payload']):
                raise ValueError('等待期间场地范围已改变，请重新下载参照')
            return sites.fetch_reference(job['assetId'], progress)
        result = _execute_job(job, progress)
        if job['kind'] in ('process', 'terrain', 'anchors', 'place'):
            # This also runs when recovering an already committed map job.
            # The derived contribution is content-addressed, so a restart
            # cannot give the same printed contours another vote.
            from . import contours, accounts
            with store.LOCK:
                state = store.get_state(job['assetId'])
                owner = accounts.workspace_owner(store.current_workspace()) or {
                    'id': 'original-workbench', 'username': '原工作台'}
                receipt = contours.sync_automatic(state, owner) if state else None
                if receipt is not None:
                    store.save_state(job['assetId'], state, job['id'])
                    result = state
            if receipt is not None and elevation.public_status()['needsRebuild']:
                for attempt in range(3):
                    try:
                        elevation.rebuild(elevation.catalogue()['version'],
                            lambda p, m: progress(96+int(p*.03), '自动等高线 · '+m))
                        break
                    except elevation.Conflict:
                        if attempt == 2:
                            raise
        return result


def _execute_job(job, progress):
    asset_id, operation_id = job['assetId'], job['id']
    committed = store.operation_result(asset_id, operation_id)
    if committed is not None:
        progress(100, '已恢复原任务提交的结果')
        return committed
    if job['inputs'] != job_inputs(job['kind'], asset_id, job['payload']):
        raise ValueError('等待或恢复期间地图、参照或程序已更新；已保留最新修改，请重新提交任务')
    if job['attempts'] > 3:
        raise ValueError('任务已多次随服务中断，已保留已有结果；请检查服务后重新提交')
    try:
        result = _execute_operation(job, progress)
    except Exception:
        # Optional graph warming can fail after the manifest has committed.
        # Its receipt is authoritative; never misreport a saved map as lost.
        result = store.operation_result(asset_id, operation_id)
        if result is None:
            raise
    try:
        store.prune_artifacts(asset_id)
    except OSError:
        pass  # cleanup cannot undo an otherwise valid committed result
    return result


def _execute_operation(job, progress):
    asset_id, operation_id = job['assetId'], job['id']
    payload = job['payload']
    if job['kind'] == 'process':
        result = process_asset(asset_id, progress, expected_version=job['inputs']['version'], operation_id=operation_id,
                               preserve_registration=payload.get('preserveRegistration', False))
    elif job['kind'] == 'terrain':
        result = refresh_terrain(asset_id, payload['version'], progress, operation_id=operation_id)
    elif job['kind'] == 'anchors':
        progress(10, '校准同名点与生成地图叠层')
        result = apply_anchors(asset_id, payload['anchors'], payload['version'], operation_id=operation_id)
    elif job['kind'] == 'place':
        progress(10, '采用选定的候选位置并生成地图叠层')
        result = adopt_place(asset_id, payload['placeId'], payload['version'], operation_id=operation_id)
    elif job['kind'] == 'plan':
        result = plan_course(payload, progress, operation_id=operation_id)
    elif job['kind'] == 'auto_teams':
        result = plan_course(payload, progress, operation_id=operation_id, auto_teams=True)
    elif job['kind'] == 'choose_teams':
        result = choose_team_count(payload, progress, operation_id=operation_id)
    elif job['kind'] in ('refine_plan', 'confirm_plan'):
        result = continue_plan(payload, progress, operation_id=operation_id, confirm=job['kind'] == 'confirm_plan')
    else:
        raise ValueError('不支持的任务类型')
    return result


def reference(asset_id=None, state=None):
    """The OSM reference of a map's place, in that map's own local frame."""
    site_id = store.site_of(store.get_asset(asset_id)) if asset_id else store.DEFAULT_SITE
    return sites.reference(site_id, Frame.of(state) if state else None)


def registration_stamp(state):
    return hashlib.sha256(json.dumps({'registration': state.get('registration'), 'frame': state.get('frame')},
                                     sort_keys=True).encode()).hexdigest()


def editing_stamp(state):
    """Both geometry and independent height annotations can change during an image job."""
    state = state or {}
    return state.get('version', 0), state.get('contourRevision', 0)


def registration_stale(state):
    quality = state.get('quality') or {}
    base_id = quality.get('baseAssetId')
    if not base_id:
        return False
    base = store.get_state(base_id)
    return (not base or not base.get('registration') or base['sourceHash'] != quality.get('baseSourceHash')
            or registration_stamp(base) != quality.get('baseRegistrationHash'))


def process_asset(asset_id, progress=lambda p, m: None, expected_version=None, operation_id=None, preserve_edits=True,
                  preserve_registration=False):
    with store.LOCK:
        previous = store.get_state(asset_id)
        if expected_version is not None and (previous or {}).get('version', 0) != expected_version:
            raise ValueError('地图已更新，请刷新后重试')
    with tempfile.TemporaryDirectory(prefix='.processing-', dir=store.asset_dir(asset_id)) as directory:
        return _process_asset(asset_id, progress, Path(directory), previous, operation_id, preserve_edits, preserve_registration)


def read_working_image(asset, state=None):
    """Read the sheet in its saved working pixel frame (including photo enhancement & rotation)."""
    source_info = (state or {}).get('sourceImage') or {}
    if state is not None and (source_info.get('photoEnhanced') or source_info.get('autoRotationDeg')):
        try:
            working = store.artifact_path(state, 'working.jpg')
        except FileNotFoundError:
            working = None
        if working is not None and working.is_file():
            image = cv2.imread(str(working), cv2.IMREAD_COLOR)
            if image is not None and image.shape[1::-1] == (state['width'], state['height']):
                return image
    rotation = int(source_info.get('autoRotationDeg') or 0)
    size = (state['width'], state['height']) if state else None
    image, _ = read_map_image(asset['path'], size, extra_rotation=rotation)
    if source_info.get('photoEnhanced') and photo_sheet.is_photographed_sheet(image):
        image = photo_sheet.normalize_photographed_sheet(image)
    return image


def refresh_ocr(asset_id):
    state = store.get_state(asset_id)
    if not state:
        raise ValueError('请先识别地图')
    asset = store.get_asset(asset_id)
    if state['sourceHash'] != asset['sha256']:
        raise ValueError('原图已改变，请重新识别整图')
    before = copy.deepcopy(state)
    printed = bool((state.get('statistics') or {}).get('printedCourse') or ((state.get('sourceImage') or {}).get('photoEnhanced')))
    masks = colour_masks(cartographic_image(read_working_image(asset, state), state.get('sheetPhotos', [])), printed_course=printed)
    state['statistics']['ocr'] = label_controls(masks['purple'], state['controls'], masks['course_text'], masks['course_shades'])
    link_photos(state.get('sheetPhotos', []), state['controls'])
    if state == before:
        return state
    with store.LOCK:
        if editing_stamp(store.get_state(asset_id)) != editing_stamp(before):
            raise ValueError('识别编号期间地图被修改，已保留最新修改')
        state.update(version=before['version']+1, reviewed=False, graphHash=None, updatedAt=time.time())
        store.save_state(asset_id, state)
    forget_graph(asset_id)
    return state


def refresh_terrain(asset_id, expected_version=None, progress=lambda p, m: None, operation_id=None):
    """Upgrade source interpretation without replacing teacher edits or fits."""
    state = store.get_state(asset_id)
    if not state or not state.get('registration'):
        raise ValueError('请先完成地图配准')
    if expected_version is not None and state['version'] != expected_version:
        raise ValueError('地图已更新，请刷新后重试')
    asset = store.get_asset(asset_id)
    if state['sourceHash'] != asset['sha256']:
        raise ValueError('原图已改变，请重新识别整图')
    before = state['version']; before_stamp = editing_stamp(state); started = time.perf_counter()
    progress(10, '分离紫色课程标记，恢复被遮挡的水体、建筑与围墙')
    image = read_working_image(asset, state)
    photo_mode = True if (state.get('sourceImage') or {}).get('photoEnhanced') else None
    result = analyze(image, labeler=label_controls, photo_mode=photo_mode)
    state['sheetPhotos'] = reconcile_photos(result['sheetPhotos'], state.get('sheetPhotos', []), state['controls'])
    with tempfile.TemporaryDirectory(prefix='.terrain-', dir=store.asset_dir(asset_id)) as temporary:
        directory = Path(temporary)
        save_analysis(result, directory)
        save_photos(image, result['sheetPhotos'], directory)
        reg_obj = Registration.from_dict(state['registration'])
        terrain = cv2.imread(str(directory/'terrain.png'), cv2.IMREAD_UNCHANGED)
        if native.worker_threads(2) > 1:
            with ThreadPoolExecutor(max_workers=2) as pool:
                ov_fut = pool.submit(warp_overlay, image, reg_obj, directory/'overlay.png', frame=Frame.of(state))
                tw_fut = pool.submit(warp_overlay, terrain, reg_obj, directory/'terrain-warp.png', frame=Frame.of(state), max_side=1200, nearest=True)
                state['extent'] = ov_fut.result()
                tw_fut.result()
        else:
            state['extent'] = warp_overlay(image, reg_obj, directory/'overlay.png', frame=Frame.of(state))
            warp_overlay(terrain, reg_obj, directory/'terrain-warp.png', frame=Frame.of(state), max_side=1200, nearest=True)
        state['overlayScope'] = 'full-sheet'
        progress(65, '生成更新后的障碍图')
        for key in ('forbiddenPixelFraction', 'restoredCourseInkPixels', 'continuedBarrierPixels',
                    'continuedRoofPixels', 'staircaseCandidates', 'stairTreadPixels', 'pavedBoundaryPixels', 'lowerLevelHatchingPixels',
                    'pointSymbolCandidates', 'pointSymbolPixels', 'recoveredDarkInkPixels',
                    'canopyCandidates', 'canopyBoundaryPixels'):
            state['statistics'][key] = result['statistics'][key]
        state['terrainFeatures'] = result['terrainFeatures']
        state['contours'] = result['contours']
        state['statistics']['contourCandidates'] = len(result['contours'])
        state['statistics']['sheetPhotoCandidates'] = len(state['sheetPhotos'])
        state.update(terrainSchema=TERRAIN_SCHEMA, version=before+1, reviewed=False, graphHash=None,
                     updatedAt=time.time(), terrainProcessingElapsedSec=round(time.perf_counter()-started, 3))
        with store.LOCK:
            if editing_stamp(store.get_state(asset_id)) != before_stamp:
                raise ValueError('识别期间地图被修改，已保留最新修改，请重试')
            store.stage_artifacts(state, directory)
            store.save_state(asset_id, state, operation_id)
    forget_graph(asset_id)
    progress(90, '已保留点位及教师修正，旧路线已失效')
    del result, terrain  # the graph build below needs that memory
    get_graph(state)
    return state


def geographic_registration(image, result, reference, places=None):
    """Register a recognised sheet to its place's OSM reference, or refuse.

    Seeded fits (a lake, a large roof, a park outline) are fast but can lock
    onto a look-alike when a place is new. A global search proposes further
    poses, and every candidate is judged by how well the whole sheet agrees
    with the place at its final pose. A seeded result that agrees with the
    best-supported pose is kept, so maps that registered before keep their
    measured anchors. On a refusal that still fitted distinct places, these
    are appended to `places` as (support, registration, quality) for the
    teacher to choose from.
    """
    with global_registration.memoised(reference):
        return _geographic_registration(image, result, reference, places)


def _geographic_registration(image, result, reference, places):
    fast_fallback = result.pop('_fastFallback', None) if isinstance(result, dict) else None
    failures = []
    cartography = cartographic_image(image, result['sheetPhotos'])
    if result.get('cartographicMask') is not None:
        cartography = cartography.copy()
        cartography[~result['cartographicMask']] = 255
    from .registration_hints import correct_exposure, prepare_scale_hints
    image, cartography, result, exposure = correct_exposure(image, cartography, result)
    cartography, result, hints = prepare_scale_hints(cartography, result)

    def finished(reg, quality):
        if exposure is not None:
            quality = {**quality, 'exposureCorrection': exposure}
        return reg, quality, failures

    def accepted(reg, quality):
        # Every accepted fit ends with the whole sheet's linework: a
        # confirmed dense correction refines it, an unconfirmed one that
        # moves the sheet far refuses it (still offered for a choice).
        try:
            reg, quality = global_registration.dense_refinement(image, cartography, result, reference, reg, quality)
        except global_registration.UnreliablePose as exc:
            failures.append(str(exc))
            if places is not None:
                value, place, place_quality = exc.place
                places.append((value, place, finished(place, place_quality)[1]))
            return None, None, failures
        except Exception as exc:  # noqa: BLE001 - an unexpected fault must not cost the checked fit
            failures.append(f'整图线划核查出错，沿用已核查的配准：{type(exc).__name__}: {exc}'[:300])
        return finished(reg, quality)

    def unchecked(reg, quality):
        # Without the global comparison only the seeded fit's own checks
        # remain; its extrapolation across the sheet must still hold. A
        # refused seeded fit is still a fitted place a teacher can adopt;
        # no whole-sheet agreement was measured for it (support None).
        sheet = np.array([[0, 0], [result['width'], 0], [result['width'], result['height']], [0, result['height']]], float)
        reason = global_registration.acceptance_refusal(quality, sheet, matrix=reg.affine)
        if reason is not None:
            failures.append(reason)
            if places is not None:
                places.append((None, reg, finished(reg, quality)[1]))
            return None, None, failures
        return accepted(reg, quality)

    established = []

    def _run_auto():
        reg, quality = auto_register(result['features'], reference, result['width'], result['height'])
        if result['controls'] and not reg.forward([c['pixel'] for c in result['controls']])[1].all():
            reg, quality = recover_boundary_buildings(cartography, reg, quality, reference)
        return reg, quality

    def _run_road():
        reg, quality = road_network_register(cartography, reference, exposure_image=image)
        return recover_boundary_buildings(cartography, reg, quality, reference)

    parent_memo = getattr(global_registration._LOCAL, 'memo', None)

    def _run_evidence():
        prev = getattr(global_registration._LOCAL, 'memo', None)
        global_registration._LOCAL.memo = parent_memo
        try:
            global_registration.sheet_evidence(image, cartography, result)
        except Exception:
            pass
        finally:
            global_registration._LOCAL.memo = prev

    if (os.cpu_count() or 2) > 2 and native.worker_threads(4) > 1:
        with ThreadPoolExecutor(max_workers=3) as pool:
            auto_fut = pool.submit(_run_auto)
            road_fut = pool.submit(_run_road)
            ev_fut = pool.submit(_run_evidence)
            for fut in (auto_fut, road_fut):
                try:
                    established.append(fut.result())
                except ValueError as exc:
                    failures.append(str(exc))
            ev_fut.result()
    else:
        for fn in (_run_auto, _run_road):
            try:
                established.append(fn())
            except ValueError as exc:
                failures.append(str(exc))
    try:
        reg, quality = global_registration.register(
            image, cartography, result, reference, established=established, prepared_hints=hints,
            allow_turned=not bool(result.get('orientationConfirmed')),
            stop_before_expand=fast_fallback)
    except global_registration.NoEvidence as exc:
        # Nothing on the sheet can be compared with the place; only a
        # seeded result remains, as before the global check existed.
        failures.append(str(exc))
        return unchecked(*established[0]) if established else (None, None, failures)
    except global_registration.AmbiguousPlace as exc:
        failures.append(str(exc))
        if places is not None:
            for value, reg, quality in exc.places:
                if not quality.get('approximate') and not any(reg is candidate for candidate, _ in established):
                    reg, quality = recover_boundary_buildings(cartography, reg, quality, reference)
                places.append((value, reg, finished(reg, quality)[1]))
        return None, None, failures
    except ValueError as exc:
        failures.append(str(exc))
        return None, None, failures
    except Exception as exc:  # noqa: BLE001 - an unexpected fault must not cost the seeded result
        failures.append(f'全局核查出错，沿用原自动配准：{type(exc).__name__}: {exc}'[:300])
        return unchecked(*established[0]) if established else (None, None, failures)
    if not any(reg is candidate for candidate, _ in established):
        chosen = quality
        reg, quality = recover_boundary_buildings(cartography, reg, quality, reference)
        if 'extrapolationSpreadM' in quality and quality.get('p95ErrorM') != chosen.get('p95ErrorM'):
            # Recovered roofs re-measured the held-out error; the reported
            # P95 again includes the extrapolation estimate.
            quality = {**quality, 'heldOutP95ErrorM': quality['p95ErrorM'],
                       'p95ErrorM': round(float(np.hypot(quality['p95ErrorM'], quality['extrapolationSpreadM'])), 2)}
    return accepted(reg, quality)


def _process_asset(asset_id, progress, directory, previous, operation_id=None, preserve_edits=True, preserve_registration=False):
    started = time.perf_counter()
    asset = store.get_asset(asset_id)
    site = sites.get(store.site_of(asset))
    keep = bool(preserve_edits and previous and previous.get('sourceHash') == asset['sha256'])
    if preserve_registration:
        if not keep or not previous.get('registration'):
            raise ValueError('没有与当前原图匹配的校准，请先自动识别与配准')
        if registration_stale(previous):
            raise ValueError('基准图配准已变化，请先重新配准当前图幅')
    size = (previous['width'], previous['height']) if keep else None
    prev_source = (previous.get('sourceImage') or {}) if keep else {}
    prev_rotation = int(prev_source.get('autoRotationDeg') or 0)
    image, image_info = read_map_image(asset['path'], size, extra_rotation=prev_rotation)
    photo_mode = None
    if keep and prev_source.get('photoEnhanced'):
        photo_mode = True
        if photo_sheet.is_photographed_sheet(image):
            image = photo_sheet.normalize_photographed_sheet(image)
        image_info['photoEnhanced'] = True
    elif not keep:
        progress(5, '检查拍摄光照与纸张朝向')
        image, photo_meta = photo_sheet.prepare_photo_sheet(image)
        if photo_meta['photoEnhanced']:
            photo_mode = True
            image_info['photoEnhanced'] = True
            if photo_meta.get('orientationConfirmed'):
                image_info['orientationConfirmed'] = True
            rot = photo_meta['autoRotationDeg']
            if rot:
                image_info['autoRotationDeg'] = rot
                image_info['workingSize'] = [image.shape[1], image.shape[0]]
                ow, oh = image_info['orientedSourceSize']
                image_info['workingToSource'] = _working_to_source(ow, oh, image.shape[1], image.shape[0], rot)
    progress(10, '提取控制圈、建筑、水体与通行候选')
    result = analyze(image, labeler=label_controls, photo_mode=photo_mode)
    if image_info.get('orientationConfirmed'):
        result['orientationConfirmed'] = True
    result['sheetPhotos'] = reconcile_photos(result['sheetPhotos'], previous.get('sheetPhotos', []) if keep else [], result['controls'])
    need_working_jpg = bool(image_info['resized'] or image_info['exifOrientation'] != 1
                            or image_info.get('autoRotationDeg') or image_info.get('photoEnhanced')
                            or image_info.get('sourceFormat'))
    # Matching needs only the source image and observed features. Pop full-resolution
    # terrain arrays off `result`; on multi-core nodes write them concurrently while
    # geographic registration runs, whereas on 2-core low-RAM VMs flush first.
    save_payload = {
        'height': result['height'], 'width': result['width'],
        'blocked': result.pop('blocked'), 'costs': result.pop('costs'),
        'semantics': result.pop('semantics'),
    }
    result.pop('masks', None)
    photos_snapshot = copy.deepcopy(result['sheetPhotos'])

    def _flush_analysis_io():
        save_analysis(save_payload, directory)
        save_payload.clear()
        save_photos(image, photos_snapshot, directory)
        if need_working_jpg:
            cv2.imwrite(str(directory/'working.jpg'), image, [cv2.IMWRITE_JPEG_QUALITY, 88])

    frame = Frame.of(previous) if keep and previous.get('registration') else sites.frame(site)
    keep_registration = (keep and previous.get('registration') and
        (preserve_registration or (previous.get('quality') or {}).get('method') == 'reviewed_landmarks_mesh'
         or (previous.get('quality') or {}).get('method', '').startswith('manual')
         or (previous.get('quality') or {}).get('chosenPlace')))
    bases = [] if keep_registration else [a for a in store.catalog() if a['id'] != asset_id and store.site_of(a) == site['id']]
    pixels = [c['pixel'] for c in result['controls']]
    carto_img = cartographic_image(image, result['sheetPhotos'])

    # Pre-check cross-map SIFT against same-site registered base maps concurrently
    # with geographic registration when photo-enhanced or when bases exist:
    # - Direct geographic evidence still wins whenever the primary geographic pass succeeds.
    # - If the primary geographic pass fails on a photographed sheet and a verified
    #   same-site SIFT transfer already covers all controls with < 6 m error, stop
    #   before expanding 5 expensive fallback palette hypotheses (~60s saved).
    sift_candidates = []
    sift_lock = threading.Lock()
    sift_ready = threading.Event()
    sift_pool = None
    sift_future = None

    def _run_sift_bases():
        try:
            eligible_bases = []
            for base in bases:
                base_state = store.get_state(base['id'])
                if (not base_state or not base_state.get('registration')
                        or base_state['quality'].get('baseAssetId') or Frame.of(base_state) != frame):
                    continue
                eligible_bases.append((base, base_state))
            if not eligible_bases:
                return

            def _match_one(item):
                base, base_state = item
                same_pixels = (base_state['sourceHash'] == asset['sha256'] and
                    (base_state['width'], base_state['height']) == (result['width'], result['height']) and
                    (base_state.get('sourceImage') or {}).get('workingToSource') == image_info['workingToSource'])
                if same_pixels:
                    cand = Registration.from_dict(base_state['registration'])
                    q = copy.deepcopy(base_state['quality'])
                    q.update(method='same_image_registration', baseAssetId=base['id'], baseVersion=base_state['version'],
                             baseSourceHash=base_state['sourceHash'], baseRegistrationHash=registration_stamp(base_state),
                             inheritedGeographicP95M=base_state['quality'].get('p95ErrorM'),
                             validationScope='原文件与工作像素坐标完全一致，继承本工作台已有配准与误差统计；仍需现场核对。')
                    return (base, base_state, cand, q, True, None)
                try:
                    base_img = cartographic_image(read_working_image(base, base_state), base_state.get('sheetPhotos', []))
                    cand, info = register_to_map(carto_img, base_img, Registration.from_dict(base_state['registration']),
                                                 base['id'], base_state['quality'])
                    return (base, base_state, cand, info, False, None)
                except ValueError as exc:
                    return (base, base_state, None, None, False, str(exc))

            # Run SIFT matching across bases in parallel on multi-core nodes.
            if (os.cpu_count() or 2) > 2 and len(eligible_bases) > 1:
                with ThreadPoolExecutor(max_workers=min(4, len(eligible_bases))) as bpool:
                    out = list(bpool.map(_match_one, eligible_bases))
            else:
                out = [_match_one(item) for item in eligible_bases]
            with sift_lock:
                sift_candidates.extend(out)
        finally:
            sift_ready.set()

    def _has_verified_sift_transfer():
        if not bases:
            return False
        sift_ready.wait(timeout=15.0)
        with sift_lock:
            for _, _, cand, info, same_px, err in sift_candidates:
                if err is not None or cand is None or info is None:
                    continue
                if same_px:
                    return True
                if info.get('p95ErrorM', 99.) < 6 and (not pixels or cand.forward(pixels)[1].all()):
                    return True
        return False

    io_pool = None
    io_future = None
    if not keep_registration and native.worker_threads(4) > 1 and (os.cpu_count() or 2) > 2:
        io_pool = ThreadPoolExecutor(max_workers=1)
        io_future = io_pool.submit(_flush_analysis_io)
    else:
        _flush_analysis_io()
    if not keep_registration and bases and photo_mode and (os.cpu_count() or 2) > 2:
        sift_pool = ThreadPoolExecutor(max_workers=1)
        sift_future = sift_pool.submit(_run_sift_bases)
    reg, quality = None, None
    failures, places = [], []
    # Local metres of a kept fit stay in the frame they were measured in.
    try:
        progress(35, f'匹配{site["name"]}参照与同一场地的其他原图')
        if keep_registration:
            reg, quality = Registration.from_dict(previous['registration']), copy.deepcopy(previous['quality'])
        else:
            try:
                if sift_future is not None:
                    result['_fastFallback'] = _has_verified_sift_transfer
                reg, quality, failures = geographic_registration(image, result, sites.reference(site['id'], frame), places)
            except ValueError as exc:
                failures.append(str(exc))
            finally:
                result.pop('_fastFallback', None)
    finally:
        if io_future is not None:
            io_future.result()
        if io_pool is not None:
            io_pool.shutdown(wait=True)
        if sift_future is not None:
            sift_future.result()
        if sift_pool is not None:
            sift_pool.shutdown(wait=True)
    result.pop('cartographicMask', None)
    result.pop('orientationConfirmed', None)
    # Prefer direct geographic evidence. A low-resolution copy may inherit
    # more reliable detail from a higher-resolution source of the same map.
    incomplete_coverage = reg is None or not reg.forward(pixels)[1].all()
    geographic_quality = quality
    precomputed_sift = {base['id']: item for item in sift_candidates for base in (item[0],)}
    for base in bases:
        state = store.get_state(base['id'])
        if not state or not state.get('registration') or state['quality'].get('baseAssetId') or Frame.of(state) != frame:
            continue
        # A smaller sheet can still supply observed boundary detail. Do not
        # skip it when geographic matching leaves course targets outside the
        # measured hull; a transfer must still improve coverage and validate.
        if not incomplete_coverage and state['width']*state['height'] < image.shape[0]*image.shape[1]*1.5:
            continue
        try:
            # Duplicate imports share an exact, documented pixel frame. The
            # existing measured anchors remain evidence for these same pixels;
            # refinding SIFT features must not arbitrarily shrink that boundary.
            same_pixels = (state['sourceHash'] == asset['sha256'] and
                (state['width'], state['height']) == (result['width'], result['height']) and
                (state.get('sourceImage') or {}).get('workingToSource') == image_info['workingToSource'])
            if incomplete_coverage and same_pixels:
                candidate = Registration.from_dict(state['registration'])
                old_coverage = int(reg.forward(pixels)[1].sum()) if reg else 0
                if int(candidate.forward(pixels)[1].sum()) > old_coverage:
                    reg, quality = candidate, copy.deepcopy(state['quality'])
                    quality.update(method='same_image_registration', baseAssetId=base['id'], baseVersion=state['version'],
                        baseSourceHash=state['sourceHash'], baseRegistrationHash=registration_stamp(state),
                        inheritedGeographicP95M=state['quality'].get('p95ErrorM'),
                        validationScope='原文件与工作像素坐标完全一致，继承本工作台已有配准与误差统计；仍需现场核对。')
                    if reg.forward(pixels)[1].all():
                        break
            cached_sift = precomputed_sift.get(base['id'])
            if cached_sift is not None and not cached_sift[4]:
                if cached_sift[5] is not None:
                    raise ValueError(cached_sift[5])
                candidate, info = cached_sift[2], cached_sift[3]
            else:
                candidate, info = register_to_map(carto_img,
                                                   cartographic_image(read_working_image(base, state), state.get('sheetPhotos', [])), Registration.from_dict(state['registration']),
                                                   base['id'], state['quality'])
            candidate, info = extend_transfer_boundary(candidate, info, geographic_quality)
            old_coverage = int(reg.forward(pixels)[1].sum()) if reg else 0
            new_coverage = int(candidate.forward(pixels)[1].sum())
            better_coverage = new_coverage > old_coverage if incomplete_coverage and pixels else new_coverage >= old_coverage
            if info['p95ErrorM'] < 6 and better_coverage:
                reg, quality = candidate, info
                quality.update(baseVersion=state['version'], baseSourceHash=state['sourceHash'],
                               baseRegistrationHash=registration_stamp(state))
                if new_coverage == len(pixels):
                    break
        except ValueError as exc:
            failures.append(str(exc))
    state = {'assetId': asset_id, 'name': asset['name'], 'filename': asset['filename'], 'sourceHash': asset['sha256'],
             'width': result['width'], 'height': result['height'], 'controls': result['controls'], 'sourceImage': image_info,
             'sheetPhotos': result['sheetPhotos'],
             'contours': result['contours'],
             'statistics': result['statistics'], 'warnings': result['warnings'],
             'terrainFeatures': result['terrainFeatures'], 'edits': [], 'frame': frame.as_dict(), 'siteId': site['id'],
             'version': (previous or {}).get('version', 0)+1, 'updatedAt': time.time(),
             'reviewed': False, 'quality': quality, 'registration': reg.as_dict() if reg else None,
             'graphHash': None, 'failures': failures, 'terrainSchema': result['terrainSchema']}
    if keep:
        state['controls'], state['recognitionReview'] = reconcile_controls(result['controls'], previous)
        state['edits'] = copy.deepcopy(previous.get('edits', []))
        state['surfaces'] = copy.deepcopy(previous.get('surfaces', []))
        state['portals'] = copy.deepcopy(previous.get('portals', []))
        state['recognitionExclusions'] = copy.deepcopy(previous.get('recognitionExclusions', []))
        state['contourHeights'] = {key: value for key, value in previous.get('contourHeights', {}).items()
                                  if any(c['id'] == key for c in state['contours'])}
        state['contourIntervalM'] = previous.get('contourIntervalM')
        for key in ('contourRevision', 'contourHeightReference', 'contourRegistrationStamp'):
            if key in previous:
                state[key] = previous[key]
        link_photos(state['sheetPhotos'], state['controls'])
    if keep_registration:
        # Keep the serialized registration stamp too, so unchanged transforms
        # do not invalidate dependent sheets through int/float round-tripping.
        state['registration'] = copy.deepcopy(previous['registration'])
        if previous.get('registrationCandidates'):
            state['registrationCandidates'] = copy.deepcopy(previous['registrationCandidates'])
            for place in state['registrationCandidates']:
                shutil.copyfile(store.artifact_path(previous, place['preview']), directory/place['preview'])
        state['frame'] = copy.deepcopy(previous['frame'])
    if reg is not None:
        progress(60, '生成统一坐标叠层与目标点')
        terrain = cv2.imread(str(directory/'terrain.png'), cv2.IMREAD_UNCHANGED)
        if native.worker_threads(2) > 1:
            with ThreadPoolExecutor(max_workers=2) as pool:
                ov_fut = pool.submit(warp_overlay, image, reg, directory/'overlay.png', frame=frame)
                tw_fut = pool.submit(warp_overlay, terrain, reg, directory/'terrain-warp.png', frame=frame, max_side=1200, nearest=True)
                state['extent'] = ov_fut.result()
                tw_fut.result()
        else:
            state['extent'] = warp_overlay(image, reg, directory/'overlay.png', frame=frame)
            warp_overlay(terrain, reg, directory/'terrain-warp.png', frame=frame, max_side=1200, nearest=True)
        state['overlayScope'] = 'full-sheet'
        project_controls(state)
    elif places:
        progress(60, '生成候选位置的叠层预览')
        state['registrationCandidates'] = offered_places(image, places, frame, directory)
        state['warnings'].append(f'自动配准找到 {len(places)} 个吻合度相近的位置，请对照标准地图选定一处，或录入同名点。')
    else:
        state['warnings'].append('自动配准证据不足，请录入同名点后继续。')
    progress(90, '保存可复核结果')
    state['processingElapsedSec'] = round(time.perf_counter()-started, 3)
    # Generating a new source interpretation invalidates old route versions.
    forget_graph(asset_id)
    with store.LOCK:
        current = store.get_state(asset_id)
        if editing_stamp(current) != editing_stamp(previous):
            raise ValueError('处理期间地图被修改，已保留最新修改；请重新处理')
        store.stage_artifacts(state, directory, replace_all=True)
        store.save_state(asset_id, state, operation_id)
    if reg is not None:
        progress(95, '准备可复用的通行图')
        del result, image, terrain  # the graph build below needs that memory
        try:
            get_graph(state)
        except ValueError as exc:
            state['warnings'].append(f'通行图待核验：{exc}')
    state['processingElapsedSec'] = round(time.perf_counter()-started, 3)
    with store.LOCK:
        if editing_stamp(store.get_state(asset_id)) == editing_stamp(state):
            store.save_state(asset_id, state, operation_id)
    return state


LEGEND_TABLES = {}


def legend_table(state):
    """Which legend classes the mapped ground has and how much of each."""
    if state.get('terrainSchema') != TERRAIN_SCHEMA:
        raise ValueError('通行识别规则已更新，请先更新通行识别')
    key = store.current_workspace(), state['assetId'], state['version']
    if key not in LEGEND_TABLES:
        from .graph import apply_edits
        classes, metadata = sheet_legend(state)
        with np.load(store.artifact_path(state, 'terrain.npz')) as artifact:
            costs = artifact['costs']
            drawn = {kind: artifact[kind] for kind in ('building', 'water', 'vegetation', 'olive', 'paved', 'point_ink') if kind in artifact}
        ground, _ = apply_edits(costs, [edit for edit in state['edits'] if edit.get('surfaceId', 'ground') in ('ground', '*')])
        classes = legend_rules.ground_classes(classes, costs, ground)
        area = None
        if state.get('registration'):
            # Only the printed map counts, as for routing; not the page around it.
            reg = sheet_registration(state, drawn)
            if getattr(reg, 'domain', None) is not None:
                classes[np.asarray(reg.domain) == 0] = 0
            area = float(abs(np.linalg.det(reg.affine[:, :2])))
        while len(LEGEND_TABLES) >= 16:
            LEGEND_TABLES.pop(next(iter(LEGEND_TABLES)))
        LEGEND_TABLES[key] = legend_rules.table(classes, area, metadata['fixed'], metadata['colours'])
    table = copy.deepcopy(LEGEND_TABLES[key])
    # What recordings say about each class changes with every rebuild.
    evidence = (elevation.models().get('travelTransfer') or {}).get('classes') or {}
    for row in table['classes']:
        if row['id'] in evidence:
            row['learned'] = evidence[row['id']]
    return table


def legend_overlay(state, class_id):
    """Where one legend class lies, as an image over the standard map.

    The classes are derived, not drawn by anyone: before closing "white
    ground" a teacher should be able to see what that covers on this sheet.
    """
    item = next((entry for entry in legend_rules.CLASSES if entry['id'] == class_id), None)
    if item is None:
        raise ValueError('图例类别不存在')
    if not state.get('registration') or registration_stale(state):
        raise ValueError('请先完成地图配准')
    if state.get('terrainSchema') != TERRAIN_SCHEMA:
        raise ValueError('通行识别规则已更新，请先更新通行识别')
    terrain = store.artifact_path(state, 'terrain.npz')
    key = hashlib.sha256(json.dumps([legend_rules.CLASSIFIER, state['sourceHash'], store.file_hash(terrain), state['registration'],
                                     state['frame'], state['edits'], class_id], sort_keys=True).encode()).hexdigest()
    directory = graph_cache.directory().parent/'legend-overlays'
    path = directory/(key+'.png')
    if path.exists():
        return path
    from .graph import apply_edits
    classes, _ = sheet_legend(state)
    with np.load(terrain) as artifact:
        costs = artifact['costs']
    ground, _ = apply_edits(costs, [edit for edit in state['edits'] if edit.get('surfaceId', 'ground') in ('ground', '*')])
    mask = legend_rules.ground_classes(classes, costs, ground) == item['code']
    del classes, costs, ground
    image = np.zeros((*mask.shape, 4), np.uint8)
    image[mask] = (214, 48, 232, 190)  # a colour no legend class is printed in
    directory.mkdir(parents=True, exist_ok=True)
    temporary = directory/(key+'.tmp.png')
    try:
        # The same display mesh, and so the same extent, as the sheet's own overlays.
        warp_overlay(image, Registration.from_dict(state['registration']), temporary, frame=Frame.of(state), max_side=1000, nearest=True)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    for old in sorted(directory.glob('*.png'), key=lambda p: p.stat().st_mtime, reverse=True)[40:]:
        old.unlink(missing_ok=True)
    return path


def legend_sheets(region):
    """Registered maps over a terrain region, finest first, from every workbench.

    Only which legend class a recorded window crossed is taken from a map;
    the same printed sheet in several workbenches counts once.
    """
    west, south, east, north = region['bbox']
    found = {}
    for workspace in store.workspaces():
        with store.using(workspace):
            for asset in store.catalog():
                try:
                    state = store.get_state(asset['id']) if store.valid_project(asset['id']) else None
                    if (not state or not state.get('registration') or state.get('terrainSchema') != TERRAIN_SCHEMA
                            or state['sourceHash'] in found or registration_stale(state)):
                        continue
                    reg = Registration.from_dict(state['registration'])
                    corners = [[0, 0], [state['width']-1, 0], [state['width']-1, state['height']-1], [0, state['height']-1]]
                    lnglat = Frame.of(state).to_lnglat(affine_points(reg.affine, corners))
                    bbox = [*lnglat.min(axis=0).tolist(), *lnglat.max(axis=0).tolist()]
                    if bbox[0] > east or bbox[2] < west or bbox[1] > north or bbox[3] < south:
                        continue
                    terrain = store.artifact_path(state, 'terrain.npz')
                    key = hashlib.sha256(json.dumps([legend_rules.CLASSIFIER, state['sourceHash'], state['registration'],
                                                     store.file_hash(terrain)], sort_keys=True).encode()).hexdigest()
                except (OSError, ValueError, KeyError):
                    continue  # one unreadable project must not stop a shared rebuild
                def load(workspace=workspace, asset_id=asset['id'], bbox=bbox):
                    with store.using(workspace):
                        current = store.get_state(asset_id)
                        classes, _ = sheet_legend(current)
                        return {'classes': classes, 'registration': sheet_registration(current), 'frame': Frame.of(current), 'bbox': bbox}
                found[state['sourceHash']] = {'key': key, 'bbox': bbox, 'load': load,
                                              'scale': float(np.sqrt(abs(np.linalg.det(reg.affine[:, :2]))))}
    return sorted(found.values(), key=lambda sheet: (sheet['scale'], sheet['key']))


def sheet_registration(state, semantics=None):
    """The saved fit continued over the whole sheet, for placing and routing.

    With the recognised layers the routable area is the printed map itself:
    ground within a short walk of drawn features or of a matched landmark,
    so the white page margin is not a shortcut around the map.
    """
    measured = Registration.from_dict(state['registration'])
    reg = measured.for_sheet(state['width'], state['height'])
    if semantics:
        scale = float(np.sqrt(abs(np.linalg.det(measured.affine[:, :2]))))
        drawn = np.zeros((state['height'], state['width']), np.uint8)
        for kind in ('building', 'water', 'vegetation', 'olive', 'paved', 'point_ink'):
            if semantics.get(kind) is not None:
                drawn |= np.asarray(semantics[kind]) > 0
        # Isolated specks (page numbers, a title) do not make a map.
        drawn = cv2.morphologyEx(drawn, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        if len(measured.source) >= 3:
            cv2.fillConvexPoly(drawn, np.rint(cv2.convexHull(measured.source.astype(np.float32))).astype(np.int32), 1)
        small = cv2.resize(drawn, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA)
        reach = max(2, int(round(30/max(scale, .02)/4)))
        small = cv2.dilate(small, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*reach+1, 2*reach+1)))
        reg.domain = cv2.resize(small, (state['width'], state['height']), interpolation=cv2.INTER_NEAREST)
    return reg


def project_controls(state):
    if not state.get('registration'):
        return
    reg = sheet_registration(state)
    if not state['controls']:
        return
    world, inside = reg.forward([c['pixel'] for c in state['controls']])
    frame = Frame.of(state)
    for control, point, valid in zip(state['controls'], world, inside):
        control['lnglat'] = frame.to_lnglat(point).tolist() if valid else None
        control['calibrated'] = bool(valid)


def get_graph(state, use_elevation=True, elevation_snapshot=None, use_travel=True, travel_mode='walk', measured_only=False, legend=None):
    # Same lock order as publication; keep terrain and state from the same
    # atomic processing commit while constructing a new cached graph.
    with store.LOCK, GRAPH_LOCK:
        if state.get('terrainSchema') != TERRAIN_SCHEMA:
            raise ValueError('通行识别规则已更新，请先更新通行识别；旧结果不能用于规划')
        if registration_stale(state):
            raise ValueError('基准图配准已变化，请重新配准当前图幅')
        current = store.get_state(state['assetId'])
        if current and current['version'] != state['version']:
            raise ValueError('地图已更新，请刷新后重试')
        return _get_graph(state, use_elevation, elevation_snapshot, use_travel, travel_mode, measured_only, legend)


def _get_graph(state, use_elevation=True, elevation_snapshot=None, use_travel=True, travel_mode='walk', measured_only=False, legend=None):
    asset_id = state['assetId']
    frozen = elevation_snapshot if elevation_snapshot is not None else elevation_routing.snapshot(state, use_elevation, use_travel, travel_mode)
    if elevation_snapshot is not None and not elevation_routing.available(frozen):
        raise ValueError('这份路线所用的地形或速度快照已不可用，请重新生成路线')
    # Coefficients the recordings support are part of the frozen travel
    # snapshot; the plan's own rules take precedence over them.
    rules = legend_rules.effective(legend, (frozen.get('travel') or {}).get('legend'))
    tag = (frozen['revision'], frozen.get('gradeSchema'), (frozen.get('travel') or {}).get('revision'), (frozen.get('travel') or {}).get('mode'),
           legend_rules.revision(rules) if rules else None)
    cached = load_base_graph(state, measured_only)
    variants = cached['variants']
    if tag not in variants:
        # A course's frozen heights and the current shared terrain may both be
        # in use; each variant only adds its own edge costs to the flat graph.
        base = legend_rules.apply(cached['base'], ground_legend(state, cached), rules) if rules else cached['base']
        graph = elevation_routing.attach(base, state, frozen)
        graph = travel.attach(graph, base, frozen.get('travel'))
        graph.access_resolver = AccessResolver(graph, cached['registration'], cached['semantics']) if cached['semantics'] else None
        variants[tag] = graph
        while len(variants) > 2:
            variants.pop(next(iter(variants)))
    return variants[tag]


def load_base_graph(state, measured_only=False):
    """The map's own graph with its recognised layers, built or read once."""
    asset_id = state['assetId']
    cached = GRAPH_CACHE.get(graph_key(asset_id))
    if not cached or cached['version'] != state['version'] or cached['measuredOnly'] != measured_only:
        if not state.get('registration'):
            raise ValueError('请先完成地图配准')
        terrain_path = store.artifact_path(state, 'terrain.npz')
        cache_key = graph_cache.key(state, terrain_path, sheet=not measured_only)
        with np.load(terrain_path) as artifact:
            costs = artifact['costs']
            semantics = {kind: artifact[kind] for kind in ('building', 'water', 'point_ink', 'vegetation', 'restricted', 'lower_level', 'olive', 'paved', 'open_ground', 'prohibited') if kind in artifact}
        # Courses published before the whole sheet became routable keep the
        # graph they were issued with, limited to the matched landmarks.
        reg = Registration.from_dict(state['registration']) if measured_only else sheet_registration(state, semantics)
        graph = graph_cache.read(cache_key)
        if graph is None:
            graph = layers.build(costs, reg, state['sourceHash'], state['edits'], state.get('surfaces', []),
                                 state.get('portals', []), semantics.get('restricted'), step=4, lower_level=semantics.get('lower_level'))
            try:
                graph_cache.write(cache_key, graph)
            except OSError:
                pass  # a full/unwritable scratch volume must not lose a valid route
        # At most one native-pixel graph cached: bounded memory for three maps.
        GRAPH_CACHE.clear()
        cached = GRAPH_CACHE[graph_key(asset_id)] = {'version': state['version'], 'measuredOnly': measured_only, 'base': graph, 'registration': reg,
                                                      'semantics': semantics, 'variants': {}}
    return cached


def sheet_legend(state):
    """Legend class of every pixel of the recognised sheet, and what the table shows.

    Derived from the recognition already stored and the sheet's own colours;
    kept beside the graphs, so a restart does not read the image again.
    """
    terrain = store.artifact_path(state, 'terrain.npz')
    radii = [c['radiusPx'] for c in state.get('controls', []) if c.get('role', 'control') == 'control' and c.get('radiusPx')]
    radius = float(np.median(radii)) if radii else None
    key = hashlib.sha256(json.dumps([legend_rules.CLASSIFIER, state['sourceHash'], store.file_hash(terrain),
                                     state['width'], state['height'], round(radius, 1) if radius else None]).encode()).hexdigest()
    directory = graph_cache.directory().parent/'legend'
    path = directory/(key+'.npz')
    try:
        with np.load(path, allow_pickle=False) as data:
            return data['classes'], json.loads(str(data['metadata']))
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
        pass  # a lost scratch file is derived again
    with np.load(terrain) as artifact:
        costs = artifact['costs']
        masks = {kind: artifact[kind] for kind in ('paved', 'open_ground', 'stairs', 'lower_level',
                                                   'footpath', 'undergrowth', 'earth_bank') if kind in artifact}
        fixed = {item['id']: int(np.count_nonzero(artifact[item['id']])) for item in legend_rules.FIXED if item['id'] in artifact}
    image = read_working_image(store.get_asset(state['assetId']), state)
    classes = legend_rules.classify(costs, masks, image, radius=radius)
    metadata = {'colours': legend_rules.swatches(classes, image), 'fixed': fixed}
    del image, costs, masks
    try:
        directory.mkdir(parents=True, exist_ok=True)
        temporary = tempfile.NamedTemporaryFile(dir=directory, suffix='.tmp', delete=False)
        try:
            with temporary:
                graph_cache.save(temporary, classes=classes, metadata=json.dumps(metadata))
            Path(temporary.name).replace(path)
        finally:
            Path(temporary.name).unlink(missing_ok=True)
        # Small files; every registered sheet over a terrain region is read at each rebuild.
        for old in sorted(directory.glob('*.npz'), key=lambda p: p.stat().st_mtime, reverse=True)[60:]:
            old.unlink(missing_ok=True)
    except OSError:
        pass  # a full scratch volume must not block a route
    return classes, metadata


def ground_legend(state, cached):
    """The sheet's classes as this graph's ground has them, after teacher edits."""
    if 'classes' not in cached:
        classes, _ = sheet_legend(state)
        with np.load(store.artifact_path(state, 'terrain.npz')) as artifact:
            costs = artifact['costs']
        cached['classes'] = legend_rules.ground_classes(classes, costs, cached['base'].costs)
    return cached['classes']


def navigate_course(release, request):
    """Rejoin the published team's remaining order without storing location.

    A student's visit history must be a prefix of that team's course. Rejoin
    paths use exactly the same checked graph and confirmed approaches as the
    release. No nearest-road move is allowed through a wall/forbidden area.
    """
    if request['accuracyM'] > 20:
        raise ValueError('定位精度不足，请移至开阔处后重试')
    age = time.time()*1000-request['timestampMs']
    if age < -5000 or age > 20000:
        raise ValueError('定位已过期，请等待新的定位样本')
    published = release['plan']
    route = next((r for r in published['routes'] if r['teamId'] == request['teamId']), None)
    if route is None:
        raise ValueError('队伍不属于这份课程')
    completed = request['completedControlIds']
    if completed != route['controlIds'][:len(completed)]:
        raise ValueError('已完成点必须按本队课程顺序记录，不能跳过必到点')
    with NAVIGATION_LOCK:
        if time.time()*1000-request['timestampMs'] > 20000:
            raise ValueError('定位已过期，请等待新的定位样本')
        state = store.get_state(release['assetId'])
        if not state or state['version'] != release['version'] or not state['reviewed']:
            raise ValueError('课程已更新，请使用教师提供的新课程链接')
        # Courses published before shared heights keep their flat costs.
        measured_only = published.get('registrationScope') != 'sheet'
        graph = get_graph(state, elevation_snapshot=published.get('elevationSnapshot') or elevation_routing.snapshot(state, False),
                          measured_only=measured_only, legend=published['request'].get('legend'))
        if graph.content_hash != published['graphHash']:
            raise ValueError('通行图已更新，请使用教师提供的新课程链接')
        reg = Registration.from_dict(state['registration']) if measured_only else sheet_registration(state)
        frame = Frame.of(state)
        world = frame.to_local([request['lnglat']])
        pixel = reg.inverse(world)[0]
        if not np.isfinite(pixel).all():
            raise ValueError('当前位置超出已校准的课程范围')
        remaining = route['controlIds'][len(completed):]
        lookup = {c['id']: c for c in release['controls']}
        controls = [lookup[c] for c in remaining]
        team = next(t for t in published['request']['teams'] if t['id'] == route['teamId'])
        bundle = plan_matrix(graph, controls, pixel.tolist(), published['request']['finishPixel'], reg,
                             start_surface=request.get('surfaceId'), finish_surface=published['request'].get('finishSurfaceId'), frame=frame)
        if bundle['unresolved']:
            return {'status': 'NEEDS_REVIEW', 'unresolved': bundle['unresolved'],
                    'version': state['version'], 'graphHash': graph.content_hash, 'route': None}
        geometry = expand_route(graph, bundle, list(range(len(controls)+2)), frame)
        travel = geometry['travelWeightM']/team['speedMps']
        service_time = sum(c.get('serviceBaseSec', 5)+team['people']*c.get('servicePerPersonSec', 1) for c in controls)
        # Recheck after computation; a closure saved concurrently must not
        # publish one last navigation result using the previous graph.
        current = store.get_state(release['assetId'])
        if not current or current['version'] != state['version'] or not current['reviewed']:
            raise ValueError('计算期间课程已更新，请使用新的课程链接')
        return {'status': 'READY', 'version': state['version'], 'graphHash': graph.content_hash,
                'completedControlIds': completed, 'generatedAt': time.time(),
                'route': {**geometry, 'teamId': route['teamId'], 'people': team['people'],
                          'controlIds': remaining, 'travelSec': travel, 'serviceSec': service_time,
                          'durationSec': travel+service_time, 'departureSec': 0, 'finishSec': travel+service_time},
                'scope': '从当前位置到本队剩余点及终点的合法最短路；保持发布时的点位分配和访问顺序。'}


def solver_share(limit, preparation):
    """Seconds the optimiser gets out of a plan's budget.

    On the largest sheets the point-to-point paths alone take most of a
    five-second budget and left the optimiser a hundredth of a second: a
    legal but barely improved course. It now keeps at least two fifths of
    the budget (two seconds at most), even if the plan then takes a little
    longer than the budget says.
    """
    return max(min(2., .4*limit), limit-preparation-.65)


def saved_plan(asset_id, identifier):
    """Bind a stored plan to its immutable calculation and candidate."""
    with store.LOCK:
        path = comparisons.plan_path(asset_id, identifier)
        plan = store.read_json(path)
        if not plan or plan.get('id') != identifier or plan.get('assetId') != asset_id or not plan.get('routes'):
            raise ValueError('原路线不存在或没有可用方案，请重新生成')
        reference = plan.get('continuation')
        if not reference:
            raise ValueError('这份旧路线没有保留继续计算所需的数据，请重新生成')
        saved = comparisons.load(asset_id, reference['id'], reference['token'])
        request, original = plan['request'], comparisons.source_request(saved)
        item = saved['content']['candidates'].get(str(len(request['teams'])))
        if (not item or request['teams'] != item['teams'] or [r['order'] for r in plan['routes']] != item['orders']
                or plan['version'] != saved['content']['version'] or plan['graphHash'] != saved['content']['graphHash']
                or plan.get('routingSchema') != saved['content']['routingSchema']):
            raise ValueError('原路线与保存的计算记录不一致，请重新生成')
        defaults = {'mandatoryControlIds': [], 'mandatoryOrder': False, 'customRoutes': [],
                    'startSurfaceId': None, 'finishSurfaceId': None, 'legend': []}
        for key in ('assetId', 'controlIds', 'startPixel', 'finishPixel', 'mode', 'objective', *defaults):
            if request.get(key, defaults.get(key)) != original.get(key, defaults.get(key)):
                raise ValueError('原路线的课程规则已变化，请重新生成')
        return {'plan': plan, 'saved': saved, 'candidate': item, 'hash': store.file_hash(path)}


def continue_plan(payload, progress=lambda p, m: None, operation_id=None, confirm=False):
    source = saved_plan(payload['assetId'], payload['planId'])
    request = copy.deepcopy(source['plan']['request'])
    if not confirm:
        if request['version'] != payload['version']:
            raise ValueError('地图已更新，请重新生成后继续优化')
        if request['mode'] not in ('all_visit', 'split_coverage', 'mixed_coverage'):
            raise ValueError('固定或自定义点序没有可继续优化的访问顺序')
        request['timeLimitSec'] = payload['timeLimitSec']
    request['version'] = payload['version']
    source.update(confirm=confirm, payload=payload)
    return plan_course(request, progress, operation_id, continuing=source)


def choose_team_count(payload, progress=lambda p, m: None, operation_id=None):
    saved = comparisons.load(payload['assetId'], payload['comparisonId'], payload['comparisonToken'])
    content = saved['content']
    if not content.get('recommendation'):
        raise ValueError('这份路线不是队数比较，请先比较队数')
    candidate = content['candidates'].get(str(payload['teamCount']))
    if not candidate or len(candidate['teams']) != payload['teamCount']:
        raise ValueError('该队数不在原比较范围内，请重新比较')
    if not payload.get('confirmPlanId') and payload['version'] != content['version']:
        raise ValueError('这次比较所用地图已更新，请重新比较')
    original = content['recommendation']['sourceRequest']
    request = {key: original[key] for key in ('assetId', 'controlIds', 'startPixel', 'finishPixel', 'startSurfaceId', 'finishSurfaceId',
               'mode', 'objective', 'timeLimitSec', 'mandatoryControlIds', 'mandatoryOrder', 'useElevation', 'useLearnedSpeed', 'travelMode', 'legend') if key in original}
    request.update(version=payload['version'], teams=copy.deepcopy(candidate['teams']))
    return plan_course(request, progress, operation_id, selection={'saved': saved, 'payload': payload, 'candidate': candidate})


def plan_course(request, progress=lambda p, m: None, operation_id=None, auto_teams=False, selection=None, continuing=None):
    started = time.perf_counter()
    state = store.get_state(request['assetId'])
    if not state:
        raise ValueError('请先识别地图')
    if request.get('version') != state['version']:
        raise ValueError('地图已更新，请刷新后重新规划')
    lookup = {c['id']: c for c in state['controls']}
    ids = request['controlIds']
    if len(set(ids)) != len(ids) or any(i not in lookup for i in ids):
        raise ValueError('目标点重复或不存在')
    controls = [lookup[i] for i in ids]
    if not controls:
        raise ValueError('请至少选择一个目标')
    if any(c.get('role', 'control') != 'control' or c['state'] == 'rejected' for c in controls):
        raise ValueError('路线目标不能包含起终点符号或已排除的候选')
    confirm_choice = bool(selection and selection['payload'].get('confirmPlanId'))
    confirm_saved = bool(continuing and continuing['confirm'])
    if confirm_choice:
        previous = store.read_json(comparisons.plan_path(state['assetId'], selection['payload']['confirmPlanId']))
        chosen = (previous or {}).get('teamRecommendation') or {}
        if (chosen.get('selectionMode') != 'teacher' or chosen.get('comparisonId') != selection['payload']['comparisonId']
                or chosen.get('comparisonToken') != selection['payload']['comparisonToken']
                or chosen.get('selectedCount') != selection['payload']['teamCount']):
            raise ValueError('待发布路线与所选比较方案不一致')
    if confirm_choice or confirm_saved:
        required = {c['id'] for c in state['controls'] if c.get('required') and c.get('role', 'control') == 'control'}
        if not state['reviewed'] or required != set(ids) or any(c['state'] != 'accepted' or not c.get('calibrated') for c in controls):
            raise ValueError('请先核验所选课程目标，再恢复要发布的方案')
    progress(10, '建立保留细墙的通行图')
    # Restoring or continuing a saved calculation reuses its height snapshot;
    # a shared-terrain update since then does not change that calculation.
    origin = selection['saved'] if selection else continuing['saved'] if continuing else None
    graph = get_graph(state, use_elevation=request.get('useElevation', True),
                      use_travel=request.get('useLearnedSpeed', True), travel_mode=request.get('travelMode', 'walk'),
                      elevation_snapshot=(origin or {}).get('content', {}).get('elevationSnapshot'), legend=request.get('legend'))
    reg = sheet_registration(state)
    progress(40, '计算必到点之间的合法最短路')
    frame = Frame.of(state)
    # A first plan always yields a route: a target no rule can place goes to
    # the nearest reachable ground and is listed for correction. Restoring a
    # stored calculation must reproduce it instead.
    bundle = plan_matrix(graph, controls, request['startPixel'], request['finishPixel'], reg,
                         metric='distance' if request['objective'] == 'min_distance' else 'time',
                         start_surface=request.get('startSurfaceId'), finish_surface=request.get('finishSurfaceId'), frame=frame,
                         estimates=not (selection or continuing))
    plan_id = operation_id or uuid.uuid4().hex[:16]
    if bundle['unresolved']:
        if selection or continuing:
            raise ValueError('原方案的点位已不可达，请重新核对并比较')
        return {'id': plan_id, 'assetId': state['assetId'], 'request': request,
                'routingSchema': ROUTING_SCHEMA, 'status': 'NEEDS_REVIEW', 'unresolved': bundle['unresolved'],
                'routes': [], 'graphHash': graph.content_hash, 'version': state['version'],
                'approaches': bundle.get('approaches', [])}
    progress(65, '复核原方案并保留当前队数' if continuing else '复核已比较的点序与路线' if selection else '优化队伍分配与访问顺序')
    preparation_elapsed = time.perf_counter()-started
    # Graphs are prepared with the map. Include reloading and the point matrix
    # in the class's calculation budget; keep room to expand and save paths.
    solver_budget = solver_share(request.get('timeLimitSec', 5), preparation_elapsed)
    comparison_to_save = None
    geometries = {}
    def expand_result(value):
        for route, team in zip(value['routes'], request['teams']):
            order = tuple(route['order'])
            if order not in geometries:
                geometries[order] = expand_route(graph, bundle, route['order'], frame)
            route.update(geometries[order])
            route['travelSec'] = route['travelWeightM']/team['speedMps']
        value['rendezvous'] = apply_schedule(value['routes'], controls, request['teams'], request.get('mandatoryControlIds', []))
        return comparisons.route_metrics(value)

    def restore_candidate(item):
        mandatory_ids = request.get('mandatoryControlIds', [])
        node_ids = {c['id']: i+1 for i, c in enumerate(controls)}
        mandatory = tuple(node_ids[c] for c in mandatory_ids)
        validate_sequences(item['orders'], len(controls), len(request['teams']), request['mode'], mandatory,
                           mandatory if request.get('mandatoryOrder') else ())
        proof = copy.deepcopy(item['proof'])
        return evaluate_routes(bundle['matrix'], controls, request['teams'], copy.deepcopy(item['orders']),
            request['mode'], request['objective'], mandatory_ids, request.get('mandatoryOrder', False),
            proven=proof['globalOptimalityProven'], algorithm=proof['algorithm'], proof_details=proof)
    if auto_teams:
        metrics = {}
        def measure(candidate, teams):
            for route, team in zip(candidate['routes'], teams):
                legs = []
                for a, b in zip(route['order'], route['order'][1:]):
                    if (a, b) not in metrics:
                        path = graph.expand(bundle['parents'][a], bundle['nodes'][a], bundle['nodes'][b])
                        lengths = weights = 0.
                        if len(path) > 1:
                            lengths = float(graph.lengths[path[:-1], path[1:]].sum())
                            weights = float(graph.weights[path[:-1], path[1:]].sum())
                        metrics[a, b] = {'distanceM': lengths+float(bundle['connectors'][a]+bundle['connectors'][b]),
                                         'travelWeightM': weights+float(bundle['connectorOutWeights'][a]+bundle['connectorInWeights'][b]),
                                         'pathHash': comparisons.path_fingerprint(path)}
                    legs.append(metrics[a, b])
                route['legs'] = legs
                route['distanceM'] = sum(leg['distanceM'] for leg in legs)
                route['travelSec'] = sum(leg['travelWeightM'] for leg in legs)/team['speedMps']
            candidate['rendezvous'] = apply_schedule(candidate['routes'], controls, teams, request.get('mandatoryControlIds', []))
            return {'latestFinishSec': max(r['finishSec'] for r in candidate['routes']),
                    'totalFinishSec': sum(r['finishSec'] for r in candidate['routes']),
                    'totalDistanceM': sum(r['distanceM'] for r in candidate['routes']),
                    'totalWaitSec': sum(r['waitSec'] for r in candidate['routes'])}
        result, chosen_teams = recommend_teams(bundle['matrix'], controls, request, solver_budget, measure, progress)
        comparison_to_save = comparisons.create(state, request, result, bundle, metrics, plan_id,
                                                 graph.content_hash, implementation_signature(), graph.elevation_snapshot)
        result['teamRecommendation'] = comparisons.public(comparison_to_save, len(chosen_teams), 'automatic')
        request = {key: request[key] for key in ('assetId', 'version', 'controlIds', 'startPixel', 'finishPixel', 'startSurfaceId', 'finishSurfaceId',
                   'mode', 'objective', 'timeLimitSec', 'mandatoryControlIds', 'mandatoryOrder', 'useElevation', 'useLearnedSpeed', 'travelMode', 'legend') if key in request}
        request['teams'] = chosen_teams
    elif selection:
        saved, candidate = selection['saved'], selection['candidate']
        comparisons.verify_and_restore(saved, state, graph, bundle, implementation_signature())
        mandatory_ids = request.get('mandatoryControlIds', [])
        node_ids = {c['id']: i+1 for i, c in enumerate(controls)}
        mandatory = tuple(node_ids[c] for c in mandatory_ids)
        validate_sequences(candidate['orders'], len(controls), len(request['teams']), request['mode'], mandatory,
                           mandatory if request.get('mandatoryOrder') else ())
        proof = copy.deepcopy(candidate['proof'])
        proof['scope'] += ' 沿用同次比较的分队、点序与证明；本次只复核并恢复路线，未重新优化。'
        proof['reusedComparisonId'] = saved['content']['id']
        result = evaluate_routes(bundle['matrix'], controls, request['teams'], candidate['orders'],
            request['mode'], request['objective'], mandatory_ids, request.get('mandatoryOrder', False),
            proven=proof['globalOptimalityProven'], algorithm=proof['algorithm'], proof_details=proof)
        if confirm_choice:
            comparison_to_save = comparisons.revalidated_copy(saved, state, plan_id)
            saved = comparison_to_save
        result['teamRecommendation'] = comparisons.public(saved, len(request['teams']), 'teacher')
        if candidate.get('refinement'):
            result['refinement'] = copy.deepcopy(candidate['refinement'])
    elif continuing:
        saved, item = continuing['saved'], continuing['candidate']
        comparisons.verify_and_restore(saved, state, graph, bundle, implementation_signature())
        baseline = restore_candidate(item)
        before = expand_result(baseline)
        stored = comparisons.route_metrics(continuing['plan'])
        if any(abs(value-stored[key]) > max(1e-5, abs(value)*1e-10) for key, value in before.items()) \
                or any(a['geometry'] != b['geometry'] for a, b in zip(baseline['routes'], continuing['plan']['routes'])):
            raise ValueError('原路线与当前复核结果不一致，请重新生成')
        result = baseline
        if confirm_saved:
            solver_budget = 0
            if item.get('refinement'):
                result['refinement'] = copy.deepcopy(item['refinement'])
            comparison_to_save = comparisons.revalidated_copy(saved, state, plan_id)
        else:
            attempted = not baseline['proof']['globalOptimalityProven']
            if attempted:
                preparation_elapsed = time.perf_counter()-started
                solver_budget = solver_share(request['timeLimitSec'], preparation_elapsed)
                progress(70, f'保持 {len(request["teams"])} 队，继续优化当前路线')
                candidate = solve(bundle['matrix'], controls, request['teams'], request['mode'], request['objective'], solver_budget,
                    mandatory_ids=request.get('mandatoryControlIds'), mandatory_order=request.get('mandatoryOrder', False),
                    initial_sequences=item['orders'])
                after = expand_result(candidate)
                old_value, new_value = comparisons.objective_value(before, request['objective']), comparisons.objective_value(after, request['objective'])
                same_orders = [r['order'] for r in candidate['routes']] == item['orders']
                if improves(new_value, old_value) or (same_orders and not improves(old_value, new_value)):
                    result = candidate
            else:
                solver_budget = 0
            after = comparisons.route_metrics(result)
            result['refinement'] = {'sourcePlanId': continuing['plan']['id'], 'budgetSec': request['timeLimitSec'],
                'before': before, 'after': after, 'attempted': attempted,
                'improved': improves(comparisons.objective_value(after, request['objective']), comparisons.objective_value(before, request['objective'])),
                'round': (item.get('refinement') or {}).get('round', 0)+1}
            comparison_to_save = comparisons.refined_copy(saved, state, plan_id, result, request, graph, bundle)
        if saved['content'].get('recommendation'):
            mode = (continuing['plan'].get('teamRecommendation') or {}).get('selectionMode', 'automatic') if confirm_saved else 'teacher'
            result['teamRecommendation'] = comparisons.public(comparison_to_save, len(request['teams']), mode)
    else:
        result = solve(bundle['matrix'], controls, request['teams'], request['mode'], request['objective'], solver_budget,
                       mandatory_ids=request.get('mandatoryControlIds'), mandatory_order=request.get('mandatoryOrder', False),
                       custom_routes=request.get('customRoutes'))
    expand_result(result)
    if selection:
        row = next(r for r in selection['saved']['content']['recommendation']['candidates'] if r['teamCount'] == len(request['teams']))
        observed = {'latestFinishSec': max(r['finishSec'] for r in result['routes']),
                    'totalFinishSec': sum(r['finishSec'] for r in result['routes']),
                    'totalDistanceM': sum(r['distanceM'] for r in result['routes']),
                    'totalWaitSec': sum(r['waitSec'] for r in result['routes'])}
        if any(abs(value-row[key]) > max(1e-5, abs(value)*1e-10) for key, value in observed.items()):
            raise ValueError('复核后的路线指标与原比较不一致，请重新比较')
    if not (auto_teams or selection or continuing):
        paths = comparisons.used_paths(graph, bundle, [r['order'] for r in result['routes']])
        metrics = {tuple(map(int, key.split(':'))): {'pathHash': value} for key, value in paths.items()}
        comparison_to_save = comparisons.create(state, request, result, bundle, metrics, plan_id,
                                                 graph.content_hash, implementation_signature(), graph.elevation_snapshot)
    context = comparison_to_save or (selection['saved'] if selection else None)
    result['continuation'] = comparisons.reference(context)
    result.update(id=plan_id, assetId=state['assetId'], version=state['version'], graphHash=graph.content_hash,
                  baseGraphHash=graph.base_content_hash, elevationSnapshot=graph.elevation_snapshot,
                  routingSchema=ROUTING_SCHEMA, registrationScope='sheet',
                  request=request, draft=not state['reviewed'] or any(c['state'] != 'accepted' or not c.get('calibrated') for c in controls), createdAt=time.time(),
                  approaches=bundle.get('approaches', []), movedEndpoints=bundle.get('moved', []),
                  graphStatistics={'nodes': len(graph.pixels), 'edges': graph.weights.nnz,
                                   'components': int(graph.component_count), 'gridStepPx': graph.step,
                                   'fineGridStepPx': 1 if graph.adaptive else graph.step})
    result['proof']['graphHash'] = graph.content_hash
    result['targetSurfaces'] = {endpoint['id']: endpoint.get('surfaceId', 'ground') for endpoint in bundle['endpoints']}
    result['surfaces'] = [{key: graph.surface_info(identifier)[key] for key in ('id', 'label', 'level', 'accepted')}
                          for identifier in getattr(graph, 'surface_order', ['ground'])
                          if graph.surface_info(identifier).get('accepted', True)]
    for route in result['routes']:
        for stop in route.get('stops', []):
            stop['surfaceId'] = result['targetSurfaces'][stop['controlId']]
    result['preparationSec'] = round(preparation_elapsed, 3)
    result['proof']['solverBudgetSec'] = 0 if selection or confirm_saved else round(solver_budget, 3)
    result['planningElapsedSec'] = round(time.perf_counter()-started, 3)
    if any(a['automatic'] for a in result['approaches']):
        result['draft'] = True
        result['proof']['scope'] += ' 自动建议的到访位置尚待核验；最优性针对当前选定位置。'
    with store.LOCK:
        current = store.get_state(state['assetId'])
        if current['version'] != state['version']:
            raise ValueError('计算期间地图已更新，请重新规划')
        if selection:
            comparisons.load(state['assetId'], selection['payload']['comparisonId'], selection['payload']['comparisonToken'])
        if continuing:
            latest = saved_plan(state['assetId'], continuing['plan']['id'])
            if latest['hash'] != continuing['hash'] or latest['saved']['token'] != continuing['saved']['token']:
                raise ValueError('继续计算期间原路线记录已变化，请重新选择')
            if comparisons.model_inputs(current, ids) != comparisons.model_inputs(state, ids):
                raise ValueError('继续计算期间地图输入已变化，请重新生成')
        if (confirm_choice or confirm_saved) and not current['reviewed']:
            raise ValueError('课程核验状态已改变，请重新核验')
        current['graphHash'] = graph.content_hash
        current['baseGraphHash'] = graph.base_content_hash
        if comparison_to_save:
            store.atomic_json(comparisons.path(state['assetId'], comparison_to_save['content']['id']), comparison_to_save)
        store.atomic_json(store.asset_dir(state['assetId'])/f'plan-{plan_id}.json', result)
        store.save_state(state['assetId'], current, operation_id, result)
    return result


def offered_places(image, places, frame, directory):
    """Previews of the refused registration's distinct places, best first."""
    items = list(enumerate(places[:len(store.PLACE_PREVIEWS)]))

    def _render(entry):
        index, (value, reg, quality) = entry
        extent = warp_overlay(image, reg, directory/store.PLACE_PREVIEWS[index], frame=frame, max_side=900)
        return {'id': f'place-{index+1}', 'support': None if value is None else round(float(value), 4), 'method': quality.get('method'),
                'p95ErrorM': quality.get('p95ErrorM'), 'thinValidation': bool(quality.get('thinValidation')),
                'approximate': bool(quality.get('approximate')),
                'extent': extent,
                'preview': store.PLACE_PREVIEWS[index], 'registration': reg.as_dict(), 'quality': quality}

    workers = native.worker_threads(4)
    if workers > 1 and len(items) > 1:
        with ThreadPoolExecutor(max_workers=min(workers, len(items))) as pool:
            return list(pool.map(_render, items))
    return [_render(item) for item in items]


def adopt_place(asset_id, place_id, expected_version=None, operation_id=None):
    """Apply the place a teacher picked among the refused registration's candidates.

    The fit and its held-out check are the automatic ones; only the choice
    between places supported almost equally well comes from the teacher.
    """
    state = store.get_state(asset_id)
    if not state:
        raise ValueError('请先分析原图')
    if expected_version is not None and state['version'] != expected_version:
        raise ValueError('地图已更新，请刷新后重新选择')
    offered = state.get('registrationCandidates') or []
    place = next((p for p in offered if p['id'] == place_id), None)
    if place is None:
        raise ValueError('候选位置已失效，请重新识别与配准')
    quality = copy.deepcopy(place['quality'])
    quality.update(state='needs_review', chosenPlace={'id': place_id, 'support': place['support'], 'offered': len(offered)},
                   validationScope=f'自动配准找到 {len(offered)} 个吻合度相近的位置，由教师对照标准地图选定此处；'
                                   +quality.get('validationScope', ''))
    return _apply_registration(asset_id, state, Registration.from_dict(place['registration']), quality, operation_id,
                               '选择期间地图被修改，已保留最新修改')


def apply_anchors(asset_id, anchors, expected_version=None, operation_id=None):
    state = store.get_state(asset_id)
    if not state:
        raise ValueError('请先分析原图')
    if expected_version is not None and state['version'] != expected_version:
        raise ValueError('地图已更新，请刷新后重新校准')
    for anchor in anchors:
        x, y = anchor['pixel']
        if not 0 <= x < state['width'] or not 0 <= y < state['height']:
            raise ValueError('同名点超出原图范围')
    reg, quality = manual_register(anchors, Frame.of(state))
    return _apply_registration(asset_id, state, reg, quality, operation_id, '校准期间地图被修改，已保留最新修改')


def _apply_registration(asset_id, state, reg, quality, operation_id, conflict):
    frame = Frame.of(state)
    image = read_working_image(store.get_asset(asset_id), state)
    state['registration'] = reg.as_dict()
    state['quality'] = quality
    if not quality.get('chosenPlace'):
        state.pop('registrationCandidates', None)
        if 'artifacts' in state:
            for name in store.PLACE_PREVIEWS:
                state['artifacts'].pop(name, None)
    initial_stamp = editing_stamp(state)
    with tempfile.TemporaryDirectory(prefix='.anchors-', dir=store.asset_dir(asset_id)) as temporary:
        directory = Path(temporary)
        terrain = cv2.imread(str(store.artifact_path(state, 'terrain.png')), cv2.IMREAD_UNCHANGED)
        if native.worker_threads(2) > 1:
            with ThreadPoolExecutor(max_workers=2) as pool:
                ov_fut = pool.submit(warp_overlay, image, reg, directory/'overlay.png', frame=frame)
                tw_fut = pool.submit(warp_overlay, terrain, reg, directory/'terrain-warp.png', frame=frame, max_side=1200, nearest=True)
                state['extent'] = ov_fut.result()
                tw_fut.result()
        else:
            state['extent'] = warp_overlay(image, reg, directory/'overlay.png', frame=frame)
            warp_overlay(terrain, reg, directory/'terrain-warp.png', frame=frame, max_side=1200, nearest=True)
        state['overlayScope'] = 'full-sheet'
        state['version'] += 1
        state['reviewed'] = False
        state['graphHash'] = None
        project_controls(state)
        with store.LOCK:
            if editing_stamp(store.get_state(asset_id)) != initial_stamp:
                raise ValueError(conflict)
            store.stage_artifacts(state, directory)
            store.save_state(asset_id, state, operation_id)
    forget_graph(asset_id)
    return state
