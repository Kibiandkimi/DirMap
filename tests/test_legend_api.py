"""One plan's legend coefficients through planning, publication and rerouting."""
import numpy as np
import pytest

from dirmap import service, store
from dirmap.geometry import Frame, Registration
from test_api import automatic_request, client, navigation_request, request as plan_request, wait_job


def grass_map(accept=True):
    """Two paved strips joined by grass in the middle and by a paved detour on the right."""
    state = store.get_state('szu-1')
    costs = np.zeros((41, 41), np.float32)
    costs[2:10, 2:39] = costs[30:39, 2:39] = 1.
    costs[10:30, 30:39] = 1.
    costs[10:30, 2:26] = 1.5
    np.savez_compressed(store.asset_dir('szu-1')/'terrain.npz', costs=costs, paved=costs == 1., open_ground=costs == 1.)
    state['controls'][0].update(pixel=[6, 34], state='accepted' if accept else 'candidate')
    if accept:
        state.update(reviewed=True, review={'registrationChecked': True, 'controlsChecked': True, 'passagesChecked': True})
    service.project_controls(state)
    store.save_state('szu-1', state)
    service.GRAPH_CACHE.clear(); service.LEGEND_TABLES.clear()
    return state


def plan(client, legend=None, **changes):
    payload = {**plan_request(), 'useElevation': False, 'useLearnedSpeed': False, **changes}
    if legend is not None:
        payload['legend'] = legend
    job = wait_job(client, client.post('/api/plans', json=payload).json()['id'])
    assert job['state'] == 'succeeded', job
    return job['result']


def pixels_of(route, state):
    reg = Registration.from_dict(state['registration'])
    return reg.inverse(Frame().to_local(route['geometry']))


def test_table_lists_what_the_sheet_has(client):
    grass_map()
    table = client.get('/api/maps/szu-1/legend').json()
    rows = {row['id']: row for row in table['classes']}
    assert rows['green']['defaultFactor'] == 1.5 and rows['green']['pixels'] == 20*24 and rows['green']['adjustable']
    assert rows['paved']['pixels'] > 0 and rows['stairs']['pixels'] == 0
    assert table['minFactor'] == .5 and table['maxFactor'] == 10
    assert sum(row['share'] for row in table['classes'] if row['adjustable']) == pytest.approx(1, abs=1e-3)


def test_plans_differ_by_their_legend_rules_and_keep_the_map_hash(client):
    state = grass_map()
    usual = plan(client)
    slow = plan(client, [{'classId': 'green', 'factor': 6}])
    closed = plan(client, [{'classId': 'green', 'forbidden': True}])
    same = plan(client, [{'classId': 'green', 'factor': 1.5}])
    assert usual['request']['legend'] == same['request']['legend'] == [] and same['graphHash'] == usual['graphHash']
    assert slow['request']['legend'] == [{'classId': 'green', 'factor': 6.}]
    assert closed['request']['legend'] == [{'classId': 'green', 'forbidden': True}]
    assert len({usual['graphHash'], slow['graphHash'], closed['graphHash']}) == 3
    assert usual['baseGraphHash'] == slow['baseGraphHash'] == closed['baseGraphHash']
    # Straight across the grass as recognised; around it once it is slow or closed.
    assert pixels_of(usual['routes'][0], state)[:, 0].max() < 28
    for changed in (slow, closed):
        assert pixels_of(changed['routes'][0], state)[:, 0].max() > 30
        assert changed['routes'][0]['distanceM'] > usual['routes'][0]['distanceM']+20
    graph = service.get_graph(store.get_state('szu-1'), use_elevation=False, use_travel=False, legend=closed['request']['legend'])
    geometry = pixels_of(closed['routes'][0], state)
    assert all(graph.clear_segment(a, b) for a, b in zip(geometry, geometry[1:]))


def test_invalid_rules_are_refused_before_a_job_is_queued(client):
    grass_map()
    for legend in ([{'classId': 'water', 'factor': 2}], [{'classId': 'green', 'factor': 50}], [{'classId': 'green'}],
                   [{'classId': 'green', 'factor': 2, 'forbidden': True}],
                   [{'classId': 'green', 'factor': 2}, {'classId': 'green', 'factor': 3}]):
        assert client.post('/api/plans', json={**plan_request(), 'legend': legend}).status_code == 422


def test_a_published_course_reroutes_with_its_own_rules_and_is_not_superseded_by_other_plans(client):
    state = grass_map()
    closed = plan(client, [{'classId': 'green', 'forbidden': True}])
    assert closed['draft'] is False
    response = client.post('/api/releases', json={'assetId': 'szu-1', 'planId': closed['id']})
    assert response.status_code == 200, response.text
    release_id = response.json()['id']
    # Another teacher calculation with other rules afterwards.
    plan(client, [{'classId': 'green', 'factor': 2}])
    plan(client)
    release = client.get(f'/api/releases/{release_id}').json()
    assert release['superseded'] is False and release['plan']['request']['legend'] == [{'classId': 'green', 'forbidden': True}]
    reg = Registration.from_dict(state['registration'])
    rejoin = client.post(f'/api/releases/{release_id}/navigate', json=navigation_request(reg, [20, 6])).json()
    assert rejoin['status'] == 'READY' and rejoin['graphHash'] == closed['graphHash']
    assert reg.inverse(Frame().to_local(rejoin['route']['geometry']))[:, 0].max() > 30
    # Standing on the closed grass is a position the course cannot route from.
    on_grass = client.post(f'/api/releases/{release_id}/navigate', json=navigation_request(reg, [14, 20])).json()
    assert on_grass['status'] == 'NEEDS_REVIEW'


def test_team_comparison_and_its_chosen_count_keep_the_rules(client):
    grass_map()
    payload = {**automatic_request(), 'useElevation': False, 'useLearnedSpeed': False, 'legend': [{'classId': 'green', 'forbidden': True}]}
    compared = wait_job(client, client.post('/api/plans/auto-teams', json=payload).json()['id'])
    assert compared['state'] == 'succeeded', compared
    result = compared['result']
    assert result['request']['legend'] == [{'classId': 'green', 'forbidden': True}]
    recommendation = result['teamRecommendation']
    chosen = wait_job(client, client.post('/api/plans/choose-team-count', json={'assetId': 'szu-1', 'version': 1,
        'comparisonId': recommendation['comparisonId'], 'comparisonToken': recommendation['comparisonToken'],
        'teamCount': recommendation['candidates'][0]['teamCount']}).json()['id'])
    assert chosen['state'] == 'succeeded', chosen
    assert chosen['result']['request']['legend'] == [{'classId': 'green', 'forbidden': True}]
    assert chosen['result']['graphHash'] == result['graphHash']


def test_a_class_can_be_shown_over_the_map(client):
    import cv2
    grass_map()
    response = client.get('/assets/maps/szu-1/legend/green.png?v=1')
    assert response.status_code == 200 and response.headers['content-type'] == 'image/png'
    image = cv2.imdecode(np.frombuffer(response.content, np.uint8), cv2.IMREAD_UNCHANGED)
    assert image.shape[2] == 4
    covered = image[..., 3] > 0
    # The grass is 20 x 24 of the sheet's 41 x 41 pixels, in the west.
    assert covered.mean() == pytest.approx(20*24/41**2, rel=.2)
    columns = np.flatnonzero(covered.any(axis=0))
    assert columns.max() < image.shape[1]*.7
    assert client.get('/assets/maps/szu-1/legend/green.png?v=1').content == response.content
    paved = cv2.imdecode(np.frombuffer(client.get('/assets/maps/szu-1/legend/paved.png').content, np.uint8), cv2.IMREAD_UNCHANGED)
    assert not ((paved[..., 3] > 0) & covered).any()
    assert client.get('/assets/maps/szu-1/legend/water.png').status_code == 422
    assert client.get('/assets/maps/szu-1/legend/green.png?v=9').status_code == 409
    assert client.get('/assets/maps/nothing/legend/green.png').status_code in (404, 422)


def test_app_shell_and_service_worker_revalidate_on_reload(client):
    from dirmap.app import DIST
    if not DIST.exists():
        pytest.skip('built web/dist not present')
    for path in ('/', '/index.html', '/sw.js'):
        response = client.get(path)
        assert response.status_code == 200
        assert 'no-cache' in response.headers.get('cache-control', '')

