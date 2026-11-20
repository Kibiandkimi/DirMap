import numpy as np

from dirmap.access import AccessResolver
from dirmap.geometry import Registration, affine_points
from dirmap.graph import build_graph, expand_route, plan_matrix

AFFINE = [[.5, .02, -20], [.01, -.5, 44.5]]


def landmarks():
    # Matched landmarks cover only the middle of a 100×90 sheet.
    source = [[35, 30], [65, 30], [65, 60], [35, 60], [50, 45]]
    target = affine_points(AFFINE, source); target[-1] += [.6, -.4]
    return Registration(AFFINE, source, target, regularization=0)


def test_whole_sheet_registration_keeps_the_measured_fit_and_places_the_rest():
    measured = landmarks()
    saved = measured.as_dict()
    sheet = measured.for_sheet(100, 90)
    inside = np.array([[40., 35.], [50., 45.], [64., 59.]])
    np.testing.assert_allclose(sheet.forward(inside)[0], measured.forward(inside)[0], atol=1e-9)
    outside = np.array([[0., 0.], [99., 0.], [99., 89.], [0., 89.], [5., 70.]])
    assert not measured.forward(outside)[1].any()
    world, valid = sheet.forward(outside)
    assert valid.all()
    # The continuation fades into the global fit instead of jumping to it.
    assert np.linalg.norm(world-affine_points(AFFINE, outside), axis=1).max() < 1
    np.testing.assert_allclose(sheet.inverse(world), outside, atol=1e-6)
    assert (sheet.pieces(np.vstack((inside, outside))) >= 0).all()
    assert sheet.as_dict() == saved == measured.as_dict()


def test_target_outside_the_matched_landmarks_is_routed_on_the_whole_sheet():
    measured = landmarks()
    costs = np.ones((90, 100), np.float32)
    costs[:, 50] = 0; costs[40:44, 50] = 1  # a wall across the sheet with one gate
    control = {'id': 'far', 'pixel': [90, 80], 'radiusPx': 6}
    limited = build_graph(costs, measured, 'sheet-fixture', step=4)
    assert plan_matrix(limited, [control], [40, 40], [40, 40], measured)['unresolved']
    sheet = measured.for_sheet(100, 90)
    graph = build_graph(costs, sheet, 'sheet-fixture', step=4)
    assert graph.content_hash != limited.content_hash
    bundle = plan_matrix(graph, [control], [5, 5], [5, 5], sheet)
    assert not bundle['unresolved']
    route = expand_route(graph, bundle, [0, 1, 2])
    crossings = [graph.pixels[[a, b]] for a, b in route['edgeIds'] if (graph.pixels[a][0]-50)*(graph.pixels[b][0]-50) < 0]
    assert crossings and all(((39 <= ends[:, 1]) & (ends[:, 1] <= 44)).any() for ends in crossings)


def test_page_margin_outside_the_printed_map_is_not_routable():
    sheet = landmarks().for_sheet(100, 90)
    sheet.domain = np.zeros((90, 100), np.uint8); sheet.domain[10:80, 10:90] = 1
    graph = build_graph(np.ones((90, 100), np.float32), sheet, 'sheet-fixture', step=4)
    assert (graph.owner[:10] < 0).all() and (graph.owner[:, 90:] < 0).all() and (graph.owner[12:78, 12:88] >= 0).all()


def uncertain_building():
    pixels = [[0, 0], [99, 0], [99, 89], [0, 89]]
    affine = [[.5, 0, 0], [0, -.5, 44.5]]
    reg = Registration(affine, pixels, affine_points(affine, pixels), regularization=0)
    masks = {k: np.zeros((90, 100), np.uint8) for k in ('building', 'water', 'point_ink', 'vegetation', 'restricted')}
    masks['building'][30:60, 40:70] = 1
    costs = np.where(masks['building'] > 0, 0, 1).astype(np.float32)
    graph = build_graph(costs, reg, 'estimate-fixture', step=4)
    graph.access_resolver = AccessResolver(graph, reg, masks)
    return graph, reg


def test_first_plan_routes_to_an_estimated_arrival_and_keeps_the_choices_for_review():
    graph, reg = uncertain_building()
    control = {'id': 'pavilion', 'pixel': [55, 45], 'radiusPx': 20}
    before = graph.costs.copy()
    assert plan_matrix(graph, [control], [15, 45], [15, 45], reg)['unresolved']
    bundle = plan_matrix(graph, [control], [15, 45], [15, 45], reg, estimates=True)
    assert not bundle['unresolved']
    approach, = bundle['approaches']
    assert approach['automatic'] and approach['estimated'] and approach['method'] == 'nearest_reachable'
    assert approach['reason'] and len(approach['choices']) >= 2 and np.linalg.norm(np.subtract(approach['pixel'], approach['choices'][0]['pixel'])) <= 3
    assert approach['targetPixel'] == [55, 45] and 'approachPixel' not in control
    np.testing.assert_array_equal(graph.costs, before)
    route = expand_route(graph, bundle, [0, 1, 2])
    assert all(graph.weights[a, b] > 0 for a, b in route['edgeIds'])


def test_estimated_arrival_stays_on_the_network_the_course_starts_from():
    graph, reg = uncertain_building()
    # A walled courtyard in the building: closer to the circle, unreachable.
    costs = graph.costs.copy(); costs[42:48, 52:58] = 1
    sealed = build_graph(costs, reg, 'estimate-fixture', step=4)
    sealed.access_resolver = AccessResolver(sealed, reg, graph.access_resolver.semantics)
    control = {'id': 'pavilion', 'pixel': [55, 49], 'radiusPx': 6}
    bundle = plan_matrix(sealed, [control], [15, 45], [15, 45], reg, estimates=True)
    assert not bundle['unresolved']
    node = bundle['nodes'][1]
    assert sealed.components[node] == sealed.components[bundle['nodes'][0]]
    assert not (42 <= sealed.pixels[node][1] < 48 and 52 <= sealed.pixels[node][0] < 58)


def test_start_chosen_inside_an_obstacle_moves_to_the_nearest_ground():
    graph, reg = uncertain_building()
    control = {'id': 'c', 'pixel': [15, 45], 'radiusPx': 6}
    assert plan_matrix(graph, [control], [45, 45], [45, 45], reg)['unresolved']
    bundle = plan_matrix(graph, [control], [45, 45], [45, 45], reg, estimates=True)
    assert not bundle['unresolved'] and {m['id'] for m in bundle['moved']} == {'start', 'finish'}
    assert all(m['offsetM'] < 5 for m in bundle['moved'])
