"""Carry what recordings taught in one place to places with few or none.

Two things transfer: how pace responds to grade, and how fast each legend
class is walked. Neither is taken on trust. A response fitted without a
place must predict that place's own recordings better than the reference
formula before any place short of tracks uses it, and a place whose few
recordings clearly disagree keeps the reference.
"""
from collections import defaultdict
import math

import numpy as np

from . import legend, travel_model

SCHEMA = 'cross-region-transfer-v1'
MIN_HELD_OUT = 30     # windows with a known grade before a place counts as evidence
MIN_EPISODE = 5       # windows in one stretch of steady pace for its residuals to mean anything
MIN_GAIN = .01        # share by which the held-out error has to fall
HALF_WIDTH_M = 8.     # a phone's position is this uncertain; so is which ground it was on
PURITY = .85
MIN_CLASS_WINDOWS = 12
FOLDS = 5


def _of_mode(rows, mode):
    return [r for r in rows if travel_model.learning_mode(r['mode']) == mode and r['confidence'] > 0]


def _tagged(rows_by_region, skip=None):
    return [{**r, 'region': region} for region, rows in rows_by_region.items() if region != skip for r in rows]


def grade_residuals(rows, coefficients):
    """|log pace - grade response - the stretch's own pace| for windows that can be judged."""
    by_episode = defaultdict(list)
    for index, row in enumerate(rows):
        if row['grade'] is not None:
            by_episode[row['episode']].append(index)
    chosen, values, groups = [], [], []
    for episode, ids in by_episode.items():
        if len(ids) < MIN_EPISODE:
            continue
        grade = np.array([rows[i]['grade'] for i in ids])
        pace = np.log([rows[i]['seconds']/rows[i]['distance'] for i in ids])-travel_model.grade_log_cost(grade, coefficients)
        chosen.extend(ids); values.extend(np.abs(pace-np.median(pace))); groups.extend([episode]*len(ids))
    return np.array(chosen, int), np.array(values), groups


def _compare(rows, reference, candidate):
    """Held-out error of two responses on the same windows, and whether the difference is clear."""
    ids, before, groups = grade_residuals(rows, reference)
    _, after, _ = grade_residuals(rows, candidate)
    if len(ids) < MIN_HELD_OUT:
        return None
    difference = after-before
    # Windows of one stretch share its pace and its mistakes: judge by stretch.
    means = np.array([np.mean([d for d, g in zip(difference, groups) if g == group]) for group in dict.fromkeys(groups)])
    spread = float(np.std(means, ddof=1)/math.sqrt(len(means))) if len(means) >= 3 else float(np.std(difference, ddof=1)/math.sqrt(len(difference))*2)
    return {'observations': int(len(ids)), 'tracks': len({rows[i]['track'] for i in ids}),
            'priorError': round(float(before.mean()), 5), 'transferError': round(float(after.mean()), 5),
            'changeFraction': round(float(difference.mean()/max(before.mean(), 1e-9)), 4),
            'contradicts': bool(difference.mean() > 0 and difference.mean() > 2*spread)}


def _folds(rows):
    """Recordings dealt into a few groups, the same way every time."""
    tracks = sorted({r['track'] for r in rows})
    return [set(tracks[index::FOLDS]) for index in range(min(FOLDS, len(tracks)))]


def grade_transfer(rows_by_region, mode):
    """One grade response for places without their own, and how it was checked.

    With recordings in several places each place is predicted by a fit that
    never saw it. With recordings in one place only, recordings are left
    out a fifth at a time instead; that says the response holds for unseen
    walks there, not that it travels, and the result says so.
    """
    mode = travel_model.learning_mode(mode)
    prior = travel_model.prior_for(mode)
    rows_by_region = {region: _of_mode(rows, mode) for region, rows in rows_by_region.items()}
    everything = _tagged(rows_by_region)
    pooled = travel_model.fit_profile(everything, mode)
    result = {'schema': SCHEMA, 'mode': mode, 'status': 'insufficient_data', 'coefficients': prior.tolist(), 'gradeRange': [0., 0.],
              'priorCoefficients': prior.tolist(), 'tracks': pooled['tracks'], 'observations': pooled['observations'],
              'regions': sum(bool(rows) for rows in rows_by_region.values()), 'heldOut': [], 'validation': None}
    if not pooled['gradeLearned']:
        return result
    result.update(coefficients=pooled['coefficients'], gradeRange=pooled['gradeRange'])
    held = []
    for region, rows in rows_by_region.items():
        if not rows:
            continue
        others = travel_model.fit_profile(_tagged(rows_by_region, skip=region), mode)
        if not others['gradeLearned']:
            continue
        score = _compare(rows, prior, others['coefficients'])
        if score:
            held.append({'regionId': region, **score})
    method = 'leave_one_place_out'
    if len(held) < 2:
        # One place carries the data: leave its recordings out in turn.
        method, held = 'leave_recordings_out', []
        source = max(rows_by_region, key=lambda region: len(rows_by_region[region]))
        rows = rows_by_region[source]
        totals = defaultdict(float)
        for fold in _folds(rows):
            fitted = travel_model.fit_profile([{**r, 'region': source} for r in rows if r['track'] not in fold], mode)
            score = _compare([r for r in rows if r['track'] in fold], prior, fitted['coefficients']) if fitted['gradeLearned'] else None
            if score:
                for key in ('priorError', 'transferError'):
                    totals[key] += score[key]*score['observations']
                totals['observations'] += score['observations']; totals['tracks'] += score['tracks']; totals['folds'] += 1
        if totals['folds'] >= 3:
            held = [{'regionId': source, 'observations': int(totals['observations']), 'tracks': int(totals['tracks']),
                     'priorError': round(totals['priorError']/totals['observations'], 5),
                     'transferError': round(totals['transferError']/totals['observations'], 5),
                     'changeFraction': round((totals['transferError']-totals['priorError'])/max(totals['priorError'], 1e-9), 4),
                     'contradicts': False}]
    if not held:
        result['status'] = 'not_validated'
        return result
    count = sum(item['observations'] for item in held)
    before = sum(item['priorError']*item['observations'] for item in held)/count
    after = sum(item['transferError']*item['observations'] for item in held)/count
    better = after <= (1-MIN_GAIN)*before
    result.update(status=('validated' if method == 'leave_one_place_out' else 'validated_in_one_place') if better else 'not_validated',
                  heldOut=held, validation={'method': method, 'regions': len(held), 'observations': count,
                                            'priorError': round(before, 5), 'transferError': round(after, 5),
                                            'changeFraction': round((after-before)/max(before, 1e-9), 4)})
    return result


def use_grade(profile, transfer, region_id):
    """Give a place short of its own evidence the checked response; say what happened either way."""
    summary = {key: transfer[key] for key in ('status', 'coefficients', 'gradeRange', 'tracks', 'observations', 'regions', 'validation')}
    own = next((item for item in transfer['heldOut'] if item['regionId'] == region_id), None)
    if own and (transfer.get('validation') or {}).get('method') == 'leave_one_place_out':
        summary['heldOut'] = {key: own[key] for key in ('observations', 'tracks', 'priorError', 'transferError', 'changeFraction', 'contradicts')}
    if profile.get('gradeLearned'):
        summary['used'], summary['reason'] = False, 'learned_here'
    elif transfer['status'] not in ('validated', 'validated_in_one_place'):
        summary['used'], summary['reason'] = False, transfer['status']
    elif summary.get('heldOut', {}).get('contradicts'):
        summary['used'], summary['reason'] = False, 'local_recordings_disagree'
    else:
        summary['used'], summary['reason'] = True, transfer['status']
        profile.update(coefficients=list(transfer['coefficients']), gradeRange=list(transfer['gradeRange']),
                       gradeTransferred=True, status='transferred')
    profile['transfer'] = summary
    return profile


def ground_of(rows, frame, sheets):
    """Which legend class each window was walked on, where that can be told.

    A window counts for a class only if nearly all walkable ground within a
    phone's position error of its line is that class. Someone on a path
    beside a lawn is otherwise counted as crossing the lawn, and every slow
    ground looks fast. `sheets` are registered maps, finest first, each with
    its `bbox` and either its `classes`, `registration` and `frame` or a
    `load` function returning them.
    """
    names = {item['code']: item['id'] for item in legend.CLASSES}
    result = [None]*len(rows)
    if not rows or not sheets:
        return result
    lnglat = frame.to_lnglat(np.array([[r['start'], r['end']] for r in rows]).reshape(-1, 2)).reshape(-1, 2, 2)
    along = np.linspace(0, 1, 9)[None, :, None, None]
    across = np.linspace(-HALF_WIDTH_M, HALF_WIDTH_M, 5)[None, None, :, None]
    pending = np.ones(len(rows), bool)
    for sheet in sheets:
        west, south, east, north = sheet['bbox']
        inside = np.flatnonzero(pending & (lnglat[:, :, 0].min(axis=1) >= west) & (lnglat[:, :, 0].max(axis=1) <= east)
                                & (lnglat[:, :, 1].min(axis=1) >= south) & (lnglat[:, :, 1].max(axis=1) <= north))
        if not len(inside):
            continue
        # A sheet's class raster is read only if some window lies on it.
        sheet = sheet['load']() if 'load' in sheet else sheet
        ends = sheet['frame'].to_local(lnglat[inside].reshape(-1, 2)).reshape(-1, 2, 2)
        a, direction = ends[:, 0], ends[:, 1]-ends[:, 0]
        normal = np.column_stack((-direction[:, 1], direction[:, 0]))/np.maximum(np.linalg.norm(direction, axis=1), 1e-9)[:, None]
        world = a[:, None, None, :]+direction[:, None, None, :]*along+normal[:, None, None, :]*across
        samples = world.shape[1]*world.shape[2]
        pixels = sheet['registration'].inverse(world.reshape(-1, 2)).reshape(len(inside), samples, 2)
        height, width = sheet['classes'].shape
        x, y = np.rint(np.nan_to_num(pixels[:, :, 0], nan=-1)).astype(int), np.rint(np.nan_to_num(pixels[:, :, 1], nan=-1)).astype(int)
        whole = np.isfinite(pixels).all(axis=(1, 2)) & (x >= 0).all(axis=1) & (y >= 0).all(axis=1) & (x < width).all(axis=1) & (y < height).all(axis=1)
        if not whole.any():
            continue
        codes = sheet['classes'][y[whole], x[whole]].astype(np.int64)
        counts = np.bincount((np.arange(len(codes))[:, None]*256+codes).ravel(), minlength=len(codes)*256).reshape(len(codes), 256)
        walkable = counts[:, 1:255].sum(axis=1)
        top = counts[:, 1:255].argmax(axis=1)+1
        pure = (walkable > 0) & (counts[:, 0] <= .35*samples) & (counts[np.arange(len(codes)), top] >= PURITY*walkable)
        for index, code, yes in zip(inside[whole], top, pure):
            if yes and int(code) in names:
                result[index] = names[int(code)]
        pending[inside[whole]] = False
    return result


def _class_samples(rows_by_region, coefficients):
    """Each class window's log pace against paved windows of the same stretch."""
    samples = defaultdict(list)
    for region, rows in rows_by_region.items():
        by_episode = defaultdict(list)
        for row in rows:
            if row.get('ground') and row['grade'] is not None:
                by_episode[row['episode']].append(row)
        for items in by_episode.values():
            pace = np.log([r['seconds']/r['distance'] for r in items])-travel_model.grade_log_cost(
                np.array([r['grade'] for r in items]), coefficients.get(region, travel_model.PRIOR))
            paved = [p for p, r in zip(pace, items) if r['ground'] == 'paved']
            if len(paved) < 3:
                continue
            reference = float(np.median(paved))
            for value, row in zip(pace, items):
                if row['ground'] != 'paved':
                    samples[row['ground']].append((float(value-reference), row['track'], region))
    return samples


def _class_estimate(items, default):
    """Median over recordings of each recording's median, drawn toward the map's own value."""
    tracks = sorted({track for _, track, _ in items})
    medians = [float(np.median([value for value, track, _ in items if track == name])) for name in tracks]
    weight = len(tracks)/(len(tracks)+2.)
    return weight*float(np.median(medians))+(1-weight)*math.log(default)


def class_transfer(rows_by_region, coefficients=None, mode='foot'):
    """How fast each legend class is walked, relative to paving, with its check.

    The recognised map's coefficient stays unless recordings from at least
    three people-or-days agree on another one that predicts the recordings
    left out better.
    """
    mode = travel_model.learning_mode(mode)
    rows_by_region = {region: _of_mode(rows, mode) for region, rows in rows_by_region.items()}
    samples = _class_samples(rows_by_region, coefficients or {})
    result = {}
    for item in legend.CLASSES:
        identifier, default = item['id'], item['default']
        if identifier == 'paved':
            continue
        items = samples.get(identifier, [])
        tracks = sorted({track for _, track, _ in items})
        regions = sorted({region for _, _, region in items})
        entry = {'defaultFactor': default, 'windows': len(items), 'tracks': len(tracks), 'regions': len(regions),
                 'status': 'insufficient_data', 'factor': None}
        result[identifier] = entry
        if len(tracks) < travel_model.MIN_TRACKS or len(items) < MIN_CLASS_WINDOWS:
            continue
        estimate = _class_estimate(items, default)
        factor = round(float(np.clip(math.exp(estimate), legend.MIN_FACTOR, 4.)), 2)
        # Leave places out when there are several, recordings otherwise.
        groups = [[region] for region in regions] if len(regions) >= 2 else [[track] for track in tracks]
        position = 2 if len(regions) >= 2 else 1
        before = after = count = 0.
        for group in groups:
            training = [sample for sample in items if sample[position] not in group]
            held = [sample for sample in items if sample[position] in group]
            if len({track for _, track, _ in training}) < 2 or not held:
                continue
            fitted = _class_estimate(training, default)
            values = np.array([value for value, _, _ in held])
            before += float(np.abs(values-math.log(default)).sum()); after += float(np.abs(values-fitted).sum()); count += len(held)
        entry.update(factor=factor, heldOut={'method': 'leave_one_place_out' if len(regions) >= 2 else 'leave_recordings_out',
                                              'windows': int(count), 'priorError': round(before/max(count, 1), 5),
                                              'transferError': round(after/max(count, 1), 5)})
        if count < MIN_CLASS_WINDOWS:
            entry['status'] = 'not_validated'
        elif abs(factor-default) < .05:
            entry['status'] = 'confirms_map'
        else:
            entry['status'] = 'validated' if after <= (1-MIN_GAIN)*before else 'not_validated'
    return result


def learned_rules(classes):
    """The checked coefficients, as legend rules a plan starts from."""
    return {identifier: entry['factor'] for identifier, entry in (classes or {}).items() if entry.get('status') == 'validated'}
