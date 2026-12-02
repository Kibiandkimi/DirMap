"""Immutable learned travel models and their application to legal path edges."""
from collections import OrderedDict
import copy
import hashlib
import threading

import numpy as np
from scipy.sparse import csr_matrix

from . import store, travel_model
from .elevation_model import fingerprint
from .geometry import Frame

SCHEMA = travel_model.SCHEMA
_models = OrderedDict()
_lock = threading.RLock()


def rebuild(tracks, regions, previous, progress=lambda *args: None, sheets_for=None, shared=None):
    """Travel models of every place, and what was carried between them.

    A place's own corridors and, with enough recordings, its own grade
    response are learned as before. What the recordings of all places
    together say about grade and about each legend class is checked on
    recordings left out, and offered to the places short of their own.
    """
    from . import elevation, transfer
    if sheets_for is None:
        from .service import legend_sheets as sheets_for
    groups, sheets, own = {}, {}, {}
    for region in regions:
        groups[region['id']] = [t for t in tracks if t['id'] in region['trackIds'] and t.get('kind') != 'contours']
        sheets[region['id']] = sheets_for(region)
        own[region['id']] = fingerprint({'schema': SCHEMA, 'height': region['fingerprint'],
            'tracks': [[t['id'], t.get('activity', 'auto'),
                        hashlib.sha256(np.nan_to_num(np.asarray(t.get('times', []), float), nan=-1).astype('<f8').tobytes()
                                       +np.asarray(t.get('breaks', []), '<i4').tobytes()).hexdigest()] for t in sorted(groups[region['id']], key=lambda t: t['id'])]})
    # What one place may borrow depends on every place and on the maps over them.
    everything = fingerprint({'transfer': transfer.SCHEMA, 'places': sorted(own.values()),
                              'sheets': sorted({sheet['key'] for found in sheets.values() for sheet in found})})
    signatures = {region['id']: fingerprint({'own': own[region['id']], 'all': everything}) for region in regions}
    kept = [next((r for r in previous if r.get('inputSignature') == signatures[region['id']] and r['regionId'] == region['id']), None) for region in regions]
    if shared and shared.get('signature') == everything and all(old and (elevation.root()/old['artifact']).is_file() for old in kept):
        return kept, shared
    collected, models = {}, {}
    for index, region in enumerate(regions):
        progress(86+int(6*index/max(1, len(regions))), f'整理区域 {index+1} 的移动片段与所在地面')
        frame = Frame.of(region)
        rows, summaries = travel_model.collect(groups[region['id']], frame, elevation.Sampler([region]), region['bbox'])
        foot = [r for r in rows if travel_model.learning_mode(r['mode']) == 'foot' and r['confidence'] > 0]
        for row, ground in zip(foot, transfer.ground_of(foot, frame, sheets[region['id']])):
            row['ground'] = ground
        collected[region['id']] = rows
        models[region['id']] = travel_model.build(groups[region['id']], frame, bbox=region['bbox'], collected=(rows, summaries))
    progress(93, '校正个人配速，检验可迁移的坡度与图例通行效率')
    grades = {mode: transfer.grade_transfer(collected, mode) for mode in travel_model.MODES}
    for region in regions:
        for mode, profile in models[region['id']]['profiles'].items():
            transfer.use_grade(profile, grades[mode], region['id'])
    classes = transfer.class_transfer(collected, {identifier: model['profiles']['foot']['coefficients'] for identifier, model in models.items()})
    learned = transfer.learned_rules(classes)
    shared = {'schema': transfer.SCHEMA, 'signature': everything, 'legend': learned, 'classes': classes,
              'grade': {mode: {key: value for key, value in grade.items() if key != 'schema'} for mode, grade in grades.items()},
              'sheets': len({sheet['key'] for found in sheets.values() for sheet in found})}
    refs = []
    for region in regions:
        model = models[region['id']]
        # The checked class coefficients travel with every place's model, so a
        # course keeps the ones it was planned with.
        model['legend'] = learned
        digest = fingerprint(model)
        artifact = 'travel-models/'+digest+'.json'
        store.atomic_json(elevation.root()/artifact, model)
        profiles = {mode: {k: v for k, v in profile.items() if k not in ('paceMps', 'corridors')}
                    | {'corridorCount': len(profile['corridors'])} for mode, profile in model['profiles'].items()}
        refs.append({'regionId': region['id'], 'name': region['name'], 'bbox': region['bbox'],
                     'schema': SCHEMA, 'fingerprint': digest, 'inputSignature': signatures[region['id']], 'artifact': artifact,
                     'profiles': profiles, 'tracks': model['tracks'], 'activityCounts': model['activityCounts']})
    return refs, shared


def learned_legend(enabled=True):
    """Legend coefficients the recordings support, for plans that learn from tracks."""
    from . import elevation
    if not enabled:
        return {}
    shared = elevation.models().get('travelTransfer') or {}
    return dict(shared.get('legend') or {}) if shared.get('schema') else {}


def snapshot(state, enabled=True, mode='foot'):
    from . import elevation
    mode = travel_model.learning_mode(mode)
    ids = {r['id'] for r in elevation.relevant(state)} if enabled else set()
    refs = [{k: r[k] for k in ('artifact', 'fingerprint', 'bbox', 'profiles')}
            for r in elevation.models().get('travelModels', []) if r['regionId'] in ids and r.get('schema') == SCHEMA]
    legend = learned_legend(enabled)
    return {'enabled': enabled, 'mode': mode, 'schema': SCHEMA, 'models': refs, **({'legend': legend} if legend else {}),
            'revision': fingerprint({'schema': SCHEMA, 'mode': mode, 'models': [r['fingerprint'] for r in refs],
                                     **({'legend': legend} if legend else {})}) if enabled else 'disabled'}


def available(frozen):
    from . import elevation
    return all((elevation.root()/r['artifact']).is_file() for r in (frozen or {}).get('models', []))


def diagnostics(region_id, track_id=None):
    """Chart data from the actual fitted artifact, optionally scoped to a source."""
    from . import elevation
    region = elevation.region(region_id)
    record = next((r for r in elevation.models().get('travelModels', []) if r['regionId'] == region_id), None)
    if record is None:
        return {'regionId': region_id, 'profiles': {}, 'tracks': []}
    if track_id is not None and track_id not in region['trackIds']:
        raise ValueError('这条轨迹未参与该地区的当前地形')
    model = store.read_json(elevation.root()/record['artifact'])
    profiles = {}
    for mode, profile in model['profiles'].items():
        prediction = travel_model.Predictor(model, mode)
        grades = np.linspace(-.2, .2, 41)
        factors = np.exp(prediction.grade_cost(grades))
        fallback = np.exp(travel_model.grade_log_cost(grades, profile.get('priorCoefficients', travel_model.PRIOR)))
        low, high = profile['gradeRange']
        corridors = [c for c in profile['corridors'] if track_id is None or track_id in c.get('trackIds', [])]
        episodes = [{'id': k, 'trackId': k.rsplit(':', 1)[0], 'paceMps': v} for k, v in profile.get('paceMps', {}).items()
                    if track_id is None or k.rsplit(':', 1)[0] == track_id]
        profiles[mode] = {k: v for k, v in profile.items() if k not in ('paceMps', 'corridors')}
        profiles[mode].update(corridorCount=len(corridors), episodes=episodes,
            gradeCurve=[{'grade': round(float(g), 3), 'timeFactor': round(float(f), 4), 'baselineFactor': round(float(b), 4),
                         'learned': bool(prediction.grade_known and low <= g <= high)} for g, f, b in zip(grades, factors, fallback)],
            corridors=[{**c, 'coordinates': prediction.frame.to_lnglat([c['start'], c['end']]).tolist(),
                        'efficiency': round(float(np.exp(-c['logFactor'])), 4)} for c in corridors])
    return {'regionId': region_id, 'fingerprint': record['fingerprint'], 'selectedTrackId': track_id,
            'profiles': profiles, 'tracks': [t for t in model['tracks'] if track_id is None or t['id'] == track_id]}


def load(record, mode):
    from . import elevation
    path = elevation.root()/record['artifact']
    key = str(path.resolve()), record['fingerprint'], mode
    with _lock:
        # A cached predictor must not hide a deleted frozen artifact.
        if not path.is_file():
            raise ValueError('这份路线所用的速度学习快照已不可用，请重新生成路线')
        if key not in _models:
            model = store.read_json(path)
            if not model or model.get('schema') not in travel_model.READABLE or fingerprint(model) != record['fingerprint']:
                raise ValueError('速度学习快照不完整，请重新生成路线')
            _models[key] = travel_model.Predictor(model, mode)
        _models.move_to_end(key)
        while len(_models) > 6:
            _models.popitem(last=False)
        return _models[key]


def edge_factors(graph, starts, ends, grades, base_factors, fixed=None):
    """Integrate local costs along long shortcuts, including uncovered pieces.

    `fixed` marks edges whose ground the plan's legend settings re-costed:
    a corridor learned on other days does not overrule today's coefficient.
    """
    starts, ends = np.asarray(starts), np.asarray(ends)
    prior = travel_model.prior_for(getattr(graph, 'travel_snapshot', {}).get('mode', 'walk'))
    factors = np.asarray(base_factors)*np.exp(travel_model.grade_log_cost(grades, prior))
    coverage = np.zeros(len(starts))
    predictors = getattr(graph, 'travel_predictors', [])
    if not any(p.grade_known or p.tree is not None for p in predictors) or not len(starts):
        return factors, coverage
    for first in range(0, len(starts), 10000):
        last = min(len(starts), first+10000)
        a, b = starts[first:last], ends[first:last]
        length = np.linalg.norm(b-a, axis=1)
        count = np.maximum(1, np.ceil(length/10).astype(int))
        ids = np.repeat(np.arange(len(a)), count)
        prefix = np.repeat(np.r_[0, np.cumsum(count)[:-1]], count)
        fractions = (np.arange(len(ids))-prefix)/count[ids]
        start = a[ids]+(b-a)[ids]*fractions[:, None]
        end = a[ids]+(b-a)[ids]*(fractions+1/count[ids])[:, None]
        start_ll, end_ll = graph.elevation_frame.to_lnglat(start), graph.elevation_frame.to_lnglat(end)
        middle = (start_ll+end_ll)/2
        g = np.asarray(grades)[first:last][ids]
        base = np.asarray(base_factors)[first:last][ids]
        held = None if fixed is None else np.asarray(fixed)[first:last][ids]
        values = base*np.exp(travel_model.grade_log_cost(g, prior))
        known, assigned = np.zeros(len(ids), bool), np.zeros(len(ids), bool)
        for predictor in predictors:
            bounds = predictor.model.get('bbox')
            inside = ~assigned
            if bounds:
                inside &= (middle[:, 0] >= bounds[0]) & (middle[:, 1] >= bounds[1]) & (middle[:, 0] <= bounds[2]) & (middle[:, 1] <= bounds[3])
            if not inside.any():
                continue
            values[inside], known[inside], _ = predictor.predict(predictor.frame.to_local(start_ll[inside]),
                predictor.frame.to_local(end_ll[inside]), g[inside], base[inside], None if held is None else held[inside])
            assigned |= inside
        factors[first:last] = np.bincount(ids, values, minlength=len(a))/count
        coverage[first:last] = np.bincount(ids, known.astype(float), minlength=len(a))/count
    return factors, coverage


def attach(graph, base, frozen):
    graph.travel_snapshot = copy.deepcopy(frozen or {'enabled': False})
    graph.travel_predictors = []
    if not frozen or not frozen.get('enabled') or not frozen.get('models'):
        return graph
    if frozen.get('schema') not in travel_model.READABLE:
        raise ValueError('速度学习方法已更新，请重新生成路线')
    graph.travel_predictors = [load(r, frozen['mode']) for r in frozen['models']]
    if not any(p.grade_known or p.tree is not None or
               not np.array_equal(p.profile.get('priorCoefficients', travel_model.PRIOR), travel_model.PRIOR)
               for p in graph.travel_predictors):
        graph.content_hash = hashlib.sha256((graph.content_hash+frozen['revision']+frozen['schema']).encode()).hexdigest()
        return graph
    starts = np.repeat(np.arange(len(graph.local)), np.diff(base.weights.indptr))
    ends = base.weights.indices
    selected = np.ones(len(starts), bool)
    if getattr(graph, 'node_surfaces', None) is not None:
        ground = graph.surface_order.index('ground')
        selected &= (graph.node_surfaces[starts] == ground) & (graph.node_surfaces[ends] == ground)
    indices = np.flatnonzero(selected)
    values = graph.weights.data.copy()
    changed = getattr(base, 'legend_changed', None)
    for first in range(0, len(indices), 30000):
        idx = indices[first:first+30000]
        a, b, length = starts[idx], ends[idx], base.lengths.data[idx]
        grades = np.full(len(a), np.nan)
        heights = getattr(graph, 'elevation_node_heights', None)
        if heights is not None:
            grades = np.clip((heights[b]-heights[a])/np.maximum(length, .01), -1., 1.)
        factors, _ = edge_factors(graph, graph.local[a], graph.local[b], grades,
                                 base.weights.data[idx]/np.maximum(length, .01), None if changed is None else changed[idx])
        values[idx] = np.where(length > .01, length*factors, values[idx])
    graph.weights = csr_matrix((values, base.weights.indices, base.weights.indptr), shape=base.weights.shape)
    graph.content_hash = hashlib.sha256((graph.content_hash+frozen['revision']+frozen['schema']).encode()).hexdigest()
    return graph


def connector_weights(graph, positions, nodes, surfaces, lengths, base_weights, fallback):
    if not getattr(graph, 'travel_predictors', []):
        return fallback
    from .elevation_routing import local_heights
    grades = np.full(len(nodes), np.nan)
    if getattr(graph, 'elevation_node_heights', None) is not None:
        grades = np.clip((graph.elevation_node_heights[nodes]-local_heights(graph, positions, surfaces))/np.maximum(lengths, .01), -1., 1.)
    base = base_weights/np.maximum(lengths, .01)
    outward, _ = edge_factors(graph, positions, graph.local[nodes], grades, base)
    inward, _ = edge_factors(graph, graph.local[nodes], positions, -grades, base)
    ground = (np.asarray(surfaces) == 'ground') & (lengths > .01)
    if getattr(graph, 'node_surfaces', None) is not None:
        ground &= graph.node_surfaces[nodes] == graph.surface_order.index('ground')
    return np.where(ground, lengths*outward, fallback[0]), np.where(ground, lengths*inward, fallback[1])


def profile(graph, positions, surfaces):
    frozen = getattr(graph, 'travel_snapshot', {})
    if not frozen.get('enabled'):
        return None
    positions = np.asarray(positions).reshape(-1, 2)
    length = np.linalg.norm(np.diff(positions, axis=0), axis=1)
    _, coverage = edge_factors(graph, positions[:-1], positions[1:], np.full(len(length), np.nan), np.ones(len(length)))
    ground = (np.asarray(surfaces[:-1]) == 'ground') & (np.asarray(surfaces[1:]) == 'ground')
    known = float(np.sum(length*coverage*ground))
    total = float(length.sum())
    grade_learned = False
    predictors = getattr(graph, 'travel_predictors', [])
    if getattr(graph, 'elevation_node_heights', None) is not None and any(p.grade_known for p in predictors):
        from .elevation_routing import local_heights
        height = local_heights(graph, positions, surfaces)
        grade_learned = bool(np.any(np.isfinite(height[:-1]) & np.isfinite(height[1:]) & ground & (length > .01)))
    transferred = grade_learned and not any(p.profile.get('gradeLearned') for p in predictors)
    return {'enabled': True, 'mode': frozen['mode'], 'modelRevision': frozen['revision'],
            'coverageFraction': round(known/total, 4) if total else 0.,
            'learnedDistanceM': round(known, 1), 'fallbackDistanceM': round(max(0., total-known), 1),
            'gradeLearned': grade_learned, 'gradeTransferred': transferred, 'movingTimeOnly': True,
            'status': 'learned' if known > 0 or grade_learned else 'insufficient_data'}
