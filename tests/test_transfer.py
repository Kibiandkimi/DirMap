"""What recordings in one place may teach another, and the checks before it is used."""
import math

import numpy as np
import pytest

from dirmap import legend, transfer, travel_model
from dirmap.geometry import Frame, Registration

TRUTH = [1.5, 1., 5.]  # unlike the reference: climbing costs less, gentle descents cost time


def recording(track, coefficients=TRUTH, pace=1.3, count=40, seed=0, origin=(0., 0.), mode='foot', noise=.03, grades=.08):
    rng = np.random.default_rng(seed)
    rows = []
    for index in range(count):
        grade = float(rng.uniform(-grades, grades))
        seconds = 25./pace*math.exp(travel_model.grade_log_cost([grade], coefficients)[0]+rng.normal(0, noise))
        start = [origin[0]+index*25., origin[1]]
        rows.append({'start': start, 'end': [start[0]+25., start[1]], 'distance': 25., 'seconds': float(seconds), 'time': index*20.,
                     'episode': f'{track}:1', 'track': track, 'grade': grade, 'mode': mode, 'confidence': 1.})
    return rows


def place(name, tracks, **options):
    return [row for index in range(tracks) for row in recording(f'{name}{index}', seed=sum(map(ord, name))*10+index, pace=1.+.2*index,
                                                                origin=(0., 40.*index), **options)]


def test_a_response_is_checked_on_places_it_never_saw_before_it_travels():
    rows = {'a': place('a', 4), 'b': place('b', 4), 'c': place('c', 1)}
    result = transfer.grade_transfer(rows, 'foot')
    assert result['status'] == 'validated' and result['validation']['method'] == 'leave_one_place_out'
    assert result['validation']['regions'] == 3 and result['validation']['changeFraction'] < -.1
    # The gentle-descent term has the least data and stays nearest the reference.
    assert result['coefficients'] == pytest.approx(TRUTH, abs=1.)
    assert abs(result['coefficients'][0]-TRUTH[0]) < .4 and abs(result['coefficients'][2]-TRUTH[2]) < .8
    assert {item['regionId'] for item in result['heldOut']} == {'a', 'b', 'c'}
    assert all(item['transferError'] < item['priorError'] and not item['contradicts'] for item in result['heldOut'])
    assert result['tracks'] == 9 and result['regions'] == 3


def test_a_place_short_of_tracks_borrows_and_a_place_with_its_own_keeps_them():
    rows = {'a': place('a', 4), 'b': place('b', 4), 'c': place('c', 1)}
    result = transfer.grade_transfer(rows, 'foot')
    lone = transfer.use_grade(travel_model.fit_profile(rows['c'], 'foot'), result, 'c')
    assert lone['status'] == 'transferred' and lone['gradeTransferred'] and not lone['gradeLearned']
    assert lone['coefficients'] == result['coefficients'] and lone['gradeRange'] == result['gradeRange']
    assert lone['transfer']['used'] and lone['transfer']['heldOut']['observations'] == 40
    assert lone['priorCoefficients'] == travel_model.PRIOR.tolist()
    own = travel_model.fit_profile(rows['a'], 'foot')
    learned = list(own['coefficients'])
    transfer.use_grade(own, result, 'a')
    assert own['gradeLearned'] and not own.get('gradeTransferred') and own['coefficients'] == learned
    assert own['transfer'] == {**own['transfer'], 'used': False, 'reason': 'learned_here'}
    # No recordings at all: nothing local to object, the checked response is used.
    empty = transfer.use_grade(travel_model.fit_profile([], 'foot'), result, 'elsewhere')
    assert empty['gradeTransferred'] and 'heldOut' not in empty['transfer']


def test_recordings_that_follow_the_reference_do_not_replace_it():
    rows = {'a': place('a', 4, coefficients=travel_model.PRIOR), 'b': place('b', 4, coefficients=travel_model.PRIOR)}
    result = transfer.grade_transfer(rows, 'foot')
    assert result['status'] == 'not_validated' and result['validation']['changeFraction'] > -transfer.MIN_GAIN
    profile = transfer.use_grade(travel_model.fit_profile([], 'foot'), result, 'elsewhere')
    assert not profile.get('gradeTransferred') and profile['coefficients'] == travel_model.PRIOR.tolist()
    assert profile['transfer']['used'] is False and profile['transfer']['reason'] == 'not_validated'


def test_a_place_whose_own_walks_clearly_disagree_keeps_the_reference():
    rows = {'a': place('a', 4), 'b': place('b', 4),
            'steep': [row for index in range(2) for row in recording(f'steep{index}', coefficients=travel_model.PRIOR, seed=50+index,
                                                                     count=60, noise=.01, origin=(0., 40.*index))]}
    result = transfer.grade_transfer(rows, 'foot')
    assert result['status'] == 'validated'
    steep = next(item for item in result['heldOut'] if item['regionId'] == 'steep')
    assert steep['contradicts'] and steep['transferError'] > steep['priorError']
    profile = transfer.use_grade(travel_model.fit_profile(rows['steep'], 'foot'), result, 'steep')
    assert not profile.get('gradeTransferred') and profile['transfer']['reason'] == 'local_recordings_disagree'
    assert profile['coefficients'] == travel_model.PRIOR.tolist()


def test_one_place_alone_is_checked_on_recordings_left_out_and_says_so():
    result = transfer.grade_transfer({'a': place('a', 8), 'empty': []}, 'foot')
    assert result['status'] == 'validated_in_one_place' and result['validation']['method'] == 'leave_recordings_out'
    assert result['validation']['changeFraction'] < -.1
    profile = transfer.use_grade(travel_model.fit_profile([], 'foot'), result, 'empty')
    assert profile['gradeTransferred'] and profile['transfer']['reason'] == 'validated_in_one_place'
    # Too little anywhere: nothing to offer.
    nothing = transfer.grade_transfer({'a': place('a', 2)}, 'foot')
    assert nothing['status'] == 'insufficient_data' and nothing['coefficients'] == travel_model.PRIOR.tolist()
    # Cycling has its own response and its own evidence.
    assert transfer.grade_transfer({'a': place('a', 8)}, 'bicycle')['status'] == 'insufficient_data'


def test_a_borrowed_response_is_used_within_its_grades_and_continues_like_the_reference_beyond():
    rows = {'a': place('a', 4), 'b': place('b', 4)}
    result = transfer.grade_transfer(rows, 'foot')
    profile = transfer.use_grade(travel_model.fit_profile([], 'foot'), result, 'elsewhere')
    model = {'frame': Frame().as_dict(), 'profiles': {'foot': profile}}
    predictor = travel_model.Predictor(model, 'foot')
    assert predictor.grade_known
    low, high = profile['gradeRange']
    inside = np.array([low/2, high/2])
    np.testing.assert_allclose(predictor.grade_cost(inside), travel_model.grade_log_cost(inside, profile['coefficients']))
    beyond = np.array([high+.1, high+.2])
    step = np.diff(predictor.grade_cost(beyond))[0]
    assert step == pytest.approx(np.diff(travel_model.grade_log_cost(beyond, travel_model.PRIOR))[0])
    plain = travel_model.Predictor({'frame': Frame().as_dict(), 'profiles': {'foot': travel_model.fit_profile([], 'foot')}}, 'foot')
    assert not plain.grade_known
    np.testing.assert_allclose(plain.grade_cost(inside), travel_model.grade_log_cost(inside, travel_model.PRIOR))


def sheet():
    """Paving in the west, light green in the east, a building strip in the north; one metre a pixel."""
    classes = np.full((200, 200), legend.BY_ID['paved']['code'], np.uint8)
    classes[:, 100:] = legend.BY_ID['green']['code']
    classes[:30] = 0
    corners = np.array([[0., 0.], [199., 0.], [199., 199.], [0., 199.]])
    affine = [[1., 0., 0.], [0., -1., 199.]]
    registration = Registration(affine, corners, corners @ np.array(affine)[:, :2].T+np.array(affine)[:, 2])
    frame = Frame()
    lnglat = frame.to_lnglat(registration.forward(corners)[0])
    return {'classes': classes, 'registration': registration, 'frame': frame,
            'bbox': [*lnglat.min(axis=0), *lnglat.max(axis=0)], 'scale': 1., 'key': 'sheet'}


def window(x0, y0, x1, y1, **extra):
    """A window given in sheet pixels (y down), stored as the model does: local metres."""
    return {'start': [x0, 199.-y0], 'end': [x1, 199.-y1], 'distance': math.hypot(x1-x0, y1-y0), **extra}


def test_ground_is_named_only_where_the_whole_neighbourhood_is_one_class():
    rows = [window(20, 100, 50, 100), window(140, 100, 170, 100), window(92, 60, 92, 90), window(60, 100, 130, 100),
            window(20, 33, 60, 33), window(180, 150, 230, 150), window(20, 180, 60, 180)]
    assert transfer.ground_of(rows, Frame(), [sheet()]) == ['paved', 'green', None, None, None, None, 'paved']
    assert transfer.ground_of(rows, Frame(), []) == [None]*7
    loads = []
    lazy = {key: value for key, value in sheet().items() if key in ('bbox', 'scale', 'key')}
    lazy['load'] = lambda: loads.append(1) or sheet()
    assert transfer.ground_of(rows[:2], Frame(), [lazy]) == ['paved', 'green'] and loads == [1]
    far = [{**rows[0], 'start': [5000., 5000.], 'end': [5030., 5000.]}]
    assert transfer.ground_of(far, Frame(), [lazy]) == [None] and loads == [1]  # never read for a walk elsewhere


def walk(track, slowdown, ground='green', count=10, seed=0, pace=1.3):
    rng = np.random.default_rng(seed)
    rows = []
    for index in range(2*count):
        on_class = index >= count
        rows.append({'start': [index*25., 0.], 'end': [index*25.+25., 0.], 'distance': 25.,
                     'seconds': 25./pace*(slowdown if on_class else 1.)*math.exp(rng.normal(0, .03)), 'time': index*20.,
                     'episode': f'{track}:1', 'track': track, 'grade': 0., 'mode': 'foot', 'confidence': 1.,
                     'ground': ground if on_class else 'paved'})
    return rows


def test_a_class_coefficient_needs_three_recordings_and_must_beat_the_map_on_walks_left_out():
    rows = {'a': [row for index in range(3) for row in walk(f'a{index}', 1.2, seed=index, pace=1.+.2*index)],
            'b': [row for index in range(2) for row in walk(f'b{index}', 1.2, seed=10+index)]}
    result = transfer.class_transfer(rows)
    green = result['green']
    assert green['status'] == 'validated' and green['tracks'] == 5 and green['regions'] == 2 and green['windows'] == 50
    assert green['heldOut']['method'] == 'leave_one_place_out' and green['heldOut']['transferError'] < green['heldOut']['priorError']
    # Five recordings pull most of the way from the map's 1.5 to the walked 1.2.
    assert 1.2 < green['factor'] < 1.32
    assert transfer.learned_rules(result) == {'green': green['factor']}
    assert result['stairs'] == {'defaultFactor': 1.7, 'windows': 0, 'tracks': 0, 'regions': 0, 'status': 'insufficient_data', 'factor': None}
    assert 'paved' not in result
    two = transfer.class_transfer({'a': [row for index in range(2) for row in walk(f'a{index}', 1.2, seed=index)]})
    assert two['green']['status'] == 'insufficient_data' and two['green']['tracks'] == 2 and transfer.learned_rules(two) == {}


def test_walks_that_agree_with_the_map_or_with_each_other_too_little_change_nothing():
    agree = transfer.class_transfer({'a': [row for index in range(4) for row in walk(f'a{index}', 1.5, seed=index)]})
    assert agree['green']['status'] == 'confirms_map' and transfer.learned_rules(agree) == {}
    # Every recording says something else: the left-out ones are not predicted better.
    scattered = transfer.class_transfer({'a': [row for index, slow in enumerate((.8, 3.2, 1.0, 2.8)) for row in walk(f'a{index}', slow, seed=index)]})
    assert scattered['green']['status'] in ('not_validated', 'confirms_map') and transfer.learned_rules(scattered) == {}
    # A stretch without paved windows of its own has no reference pace.
    lonely = [dict(row, ground='green') for index in range(4) for row in walk(f'a{index}', 1.2, seed=index)]
    assert transfer.class_transfer({'a': lonely})['green']['windows'] == 0


def test_learned_coefficients_are_the_starting_point_and_a_teacher_rule_wins():
    learned = {'green': 1.3}
    assert legend.effective([], learned) == [{'classId': 'green', 'factor': 1.3}]
    assert legend.effective([], {}) == [] and legend.effective(None, None) == []
    # Asking for what the plan would use anyway is no rule; asking for the map's own value is one.
    assert legend.normalise([{'classId': 'green', 'factor': 1.3}], learned) == []
    back = legend.normalise([{'classId': 'green', 'factor': 1.5}], learned)
    assert back == [{'classId': 'green', 'factor': 1.5}] and legend.effective(back, learned) == []
    assert legend.effective([{'classId': 'green', 'forbidden': True}], learned) == [{'classId': 'green', 'forbidden': True}]
    assert legend.effective([{'classId': 'stairs', 'factor': 3}], learned) == [{'classId': 'green', 'factor': 1.3}, {'classId': 'stairs', 'factor': 3.}]
    table = legend.table(np.full((4, 4), legend.BY_ID['green']['code'], np.uint8), learned={'green': {'status': 'validated', 'factor': 1.3}})
    assert next(row for row in table['classes'] if row['id'] == 'green')['learned'] == {'status': 'validated', 'factor': 1.3}


def hill(x):
    return 3.*np.sin(x/40.)


def walked(identifier, frame, pace, y=0., length=1200., response=TRUTH):
    """One second per sample along a line over the hill; speed follows `response`."""
    x, t, xs, ts = 0., 0., [], []
    while x < length:
        xs.append(x); ts.append(t)
        grade = (hill(x+1)-hill(x-1))/2
        x += pace*math.exp(-travel_model.grade_log_cost([grade], response)[0]); t += 1.
    xs = np.array(xs)
    lnglat = frame.to_lnglat(np.column_stack((xs, np.full(len(xs), y))))
    return {'id': identifier, 'activity': 'walk', 'kind': None, 'points': np.column_stack((lnglat, hill(xs))),
            'times': 1.7e9+np.array(ts), 'breaks': np.array([0], np.int32)}


def test_rebuild_gives_a_place_with_one_walk_the_response_checked_in_the_others(tmp_path, monkeypatch):
    from dirmap import elevation, store, travel
    monkeypatch.setattr(store, 'DATA', tmp_path)
    class Terrain:
        def __init__(self, records):
            self.frame = Frame.of(records[0])
        def sample(self, lnglat):
            return hill(self.frame.to_local(lnglat)[:, 0])
    monkeypatch.setattr(elevation, 'Sampler', Terrain)
    regions, tracks = [], []
    for index, (name, count) in enumerate((('a', 4), ('b', 4), ('c', 1))):
        frame = Frame(113.9+.05*index, 22.5)
        group = [walked(f'{name}{k}', frame, 1.1+.15*k, y=30.*k) for k in range(count)]
        low, high = frame.to_lnglat([[-50., -50.], [1300., 200.]])
        regions.append({'id': name, 'name': name, 'frame': frame.as_dict(), 'bbox': [low[0], low[1], high[0], high[1]],
                        'trackIds': [t['id'] for t in group], 'fingerprint': 'height-'+name})
        tracks.extend(group)
    asked = []
    refs, shared = travel.rebuild(tracks, regions, [], sheets_for=lambda region: asked.append(region['id']) or [])
    assert asked == ['a', 'b', 'c'] and shared['sheets'] == 0 and shared['legend'] == {}
    foot = shared['grade']['foot']
    assert foot['status'] == 'validated' and foot['validation']['method'] == 'leave_one_place_out' and foot['validation']['changeFraction'] < -.05
    by_place = {ref['regionId']: ref['profiles']['foot'] for ref in refs}
    assert by_place['a']['gradeLearned'] and by_place['a']['transfer']['reason'] == 'learned_here'
    lone = by_place['c']
    assert lone['status'] == 'transferred' and lone['gradeTransferred'] and lone['coefficients'] == foot['coefficients']
    assert lone['transfer']['used'] and lone['transfer']['heldOut']['tracks'] == 1
    model = store.read_json(elevation.root()/refs[2]['artifact'])
    assert model['schema'] == travel.SCHEMA and model['legend'] == {} and travel_model.Predictor(model, 'foot').grade_known
    assert all(ref['schema'] == travel.SCHEMA for ref in refs)
    # Nothing changed: the stored models and the stored check are reused as they are.
    again, same = travel.rebuild(tracks, regions, refs, sheets_for=lambda region: [], shared=shared)
    assert again == refs and same is shared
    # A new walk anywhere may change what every place borrows, so all are refitted.
    more = walked('c1', Frame.of(regions[2]), 1.4, y=30.)
    regions[2] = {**regions[2], 'trackIds': ['c0', 'c1']}
    changed, other = travel.rebuild([*tracks, more], regions, refs, sheets_for=lambda region: [], shared=shared)
    assert other['signature'] != shared['signature']
    assert [ref['inputSignature'] for ref in changed] != [ref['inputSignature'] for ref in refs]
