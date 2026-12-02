import cv2
import numpy as np
import pytest

from dirmap import elevation_routing, layers, legend
from dirmap.geometry import Frame, Registration
from dirmap.graph import apply_edits, build_graph, expand_route, plan_matrix


def registration(width, height):
    corners = np.array([[0., 0.], [width-1., 0.], [width-1., height-1.], [0., height-1.]])
    return Registration([[1., 0., 0.], [0., 1., 0.]], corners, corners)


def meadow():
    """A paved road around a square of grass, with stairs as a second shortcut."""
    costs = np.zeros((80, 80), np.float32)
    costs[8:72, 8:72] = 1.5                      # grass
    costs[8:16, 8:72] = costs[64:72, 8:72] = 1.  # two roads joined ...
    costs[8:72, 8:16] = 1.                       # ... by a road on the left
    costs[16:64, 60:66] = 1.7                    # and by stairs on the right
    masks = {'paved': costs == 1., 'open_ground': costs == 1., 'stairs': costs == np.float32(1.7)}
    classes = legend.classify(costs, masks)
    graph = build_graph(costs, registration(80, 80), 'meadow')
    return costs, classes, graph


def cost_between(graph, a, b):
    distance, _ = graph.shortest_paths([graph.snap(a)], targets=[graph.snap(b)])
    return float(distance[0, graph.snap(b)])


def test_classes_follow_the_recognised_layers_and_edits_are_set_apart():
    costs, classes, graph = meadow()
    code = {item['id']: item['code'] for item in legend.CLASSES}
    assert classes[40, 40] == code['green'] and classes[10, 40] == code['paved'] and classes[40, 62] == code['stairs']
    assert classes[2, 2] == 0
    edited, _ = apply_edits(costs, [{'kind': 'open', 'pixels': [[40, 40]], 'radiusPx': 3, 'cost': 1.},
                                    {'kind': 'close', 'pixels': [[40, 10]], 'radiusPx': 2}])
    ground = legend.ground_classes(classes, costs, edited)
    assert ground[40, 40] == legend.EDITED and ground[10, 40] == 0 and ground[40, 30] == code['green']


def test_no_rules_or_default_values_are_the_map_itself():
    _, classes, graph = meadow()
    assert legend.apply(graph, classes, []) is graph
    assert legend.apply(graph, classes, [{'classId': 'green', 'factor': 1.5}, {'classId': 'paved', 'factor': 1.}]) is graph
    assert legend.normalise([{'classId': 'stairs', 'factor': 1.7}]) == []


def test_a_coefficient_changes_only_edges_on_that_ground_and_keeps_the_map_hash():
    _, classes, graph = meadow()
    slow = legend.apply(graph, classes, [{'classId': 'green', 'factor': 4.5}])
    assert slow.base_content_hash == graph.content_hash and slow.content_hash != graph.content_hash
    np.testing.assert_array_equal(slow.weights.indices, graph.weights.indices)
    ratio = slow.weights.data/graph.weights.data
    assert ratio.min() == 1 and ratio.max() == pytest.approx(3.)
    # Along the road nothing changed; across the grass it is three times as slow.
    assert cost_between(slow, [10, 10], [70, 10]) == pytest.approx(cost_between(graph, [10, 10], [70, 10]))
    assert cost_between(slow, [30, 38], [30, 44]) == pytest.approx(3*cost_between(graph, [30, 38], [30, 44]), rel=1e-6)
    # Far enough across, the road around is now the better way.
    assert cost_between(slow, [30, 20], [30, 60]) < 3*cost_between(graph, [30, 20], [30, 60])
    assert abs(slow.weights-slow.weights.T).max() < 1e-12
    # The map's own graph is untouched.
    assert graph.weights.data.max() <= graph.lengths.data.max()*1.7+1e-9 and not hasattr(graph, 'legend_rules')


def test_the_best_route_goes_around_ground_made_slow():
    _, classes, graph = meadow()
    reg = registration(80, 80)
    direct = expand_route(graph, plan_matrix(graph, [], [40, 12], [40, 68], reg), [0, 1])
    slow = legend.apply(graph, classes, [{'classId': 'green', 'factor': 6.}])
    around = expand_route(slow, plan_matrix(slow, [], [40, 12], [40, 68], reg), [0, 1])
    assert direct['distanceM'] < 62 < around['distanceM']
    assert max(abs(x-40) for x, _ in direct['localGeometry']) < 6
    assert min(x for x, _ in around['localGeometry']) < 16 or max(x for x, _ in around['localGeometry']) > 58


def test_forbidden_ground_is_closed_for_edges_arrivals_and_checks():
    _, classes, graph = meadow()
    closed = legend.apply(graph, classes, [{'classId': 'green', 'forbidden': True}, {'classId': 'stairs', 'forbidden': True}])
    assert closed.weights.nnz < graph.weights.nnz and closed.lengths.nnz == closed.weights.nnz
    np.testing.assert_array_equal(closed.weights.indices, closed.lengths.indices)
    assert closed.cost_at([40, 40]) == 0 and closed.cost_at([10, 40]) == 1
    assert closed.node_at([40, 40]) is None and closed.node_at([10, 40]) is not None
    assert not closed.clear_segment([40, 12], [40, 68]) and graph.clear_segment([40, 12], [40, 68])
    # No remaining edge touches closed ground.
    rows = np.repeat(np.arange(len(closed.pixels)), np.diff(closed.weights.indptr))
    for a, b in list(zip(rows, closed.weights.indices))[::7]:
        assert closed.clear_segment(closed.pixels[a], closed.pixels[b])
    # The roads are still joined on the left, and only there.
    reg = registration(80, 80)
    route = expand_route(closed, plan_matrix(closed, [], [60, 12], [60, 68], reg), [0, 1])
    assert min(x for x, _ in route['localGeometry']) < 16
    assert all(closed.cost_at(np.rint(p)) > 0 for p in route['localGeometry'])
    with pytest.raises(ValueError):
        closed.snap([40, 40], max_distance_px=3)


def test_closing_one_kind_of_ground_leaves_the_other_shortcut():
    _, classes, graph = meadow()
    reg = registration(80, 80)
    no_grass = legend.apply(graph, classes, [{'classId': 'green', 'forbidden': True}])
    route = expand_route(no_grass, plan_matrix(no_grass, [], [62, 12], [62, 68], reg), [0, 1])
    assert max(abs(x-62.5) for x, _ in route['localGeometry']) <= 3.5  # straight down the stairs
    assert route['travelWeightM'] == pytest.approx(route['distanceM']+.7*48, abs=4)


def test_rules_are_validated_and_canonical():
    assert legend.normalise([{'classId': 'stairs', 'forbidden': True}, {'classId': 'paved', 'factor': 1.234}]) == [
        {'classId': 'paved', 'factor': 1.23}, {'classId': 'stairs', 'forbidden': True}]
    assert legend.revision([{'classId': 'green', 'factor': 2}]) == legend.revision([{'classId': 'green', 'factor': 2.0, 'forbidden': False}])
    assert legend.revision([{'classId': 'green', 'factor': 2}]) != legend.revision([{'classId': 'green', 'forbidden': True}])
    for bad in ([{'classId': 'water', 'factor': 2}], [{'classId': 'green', 'factor': 0.1}], [{'classId': 'green', 'factor': float('nan')}],
                [{'classId': 'green', 'factor': 2}, {'classId': 'green', 'forbidden': True}], [{'classId': 'green'}]):
        with pytest.raises(ValueError):
            legend.normalise(bad)
    assert legend.describe([{'classId': 'stairs', 'forbidden': True}, {'classId': 'green', 'factor': 2.5}]) == '浅绿植被 ×2.5、台阶禁行'


def test_line_work_takes_the_class_of_the_ground_it_crosses():
    costs = np.ones((60, 60), np.float32)
    costs[:, 30:] = 1.5
    image = np.full((60, 60, 3), 255, np.uint8)
    image[:, 30:] = (150, 235, 170)       # light green
    image[20:23, :] = (40, 116, 188)      # a brown contour across both
    costs[20:23, :] = 1.
    masks = {'paved': np.zeros((60, 60), bool), 'open_ground': costs == 1.}
    masks['open_ground'][20:23, :] = False
    classes = legend.classify(costs, masks, image)
    code = {item['id']: item['code'] for item in legend.CLASSES}
    assert set(np.unique(classes[20:23, 34:])) == {code['green']}
    assert set(np.unique(classes[20:23, :26])) == {code['white']}
    graph = build_graph(costs, registration(60, 60), 'contour')
    closed = legend.apply(graph, classes, [{'classId': 'green', 'forbidden': True}])
    # The contour is no path through the closed vegetation.
    assert closed.cost_at([45, 21]) == 0 and closed.cost_at([10, 21]) > 0


def test_colours_separate_yellow_open_land_white_ground_and_canopies():
    costs = np.ones((40, 120), np.float32)
    image = np.full((40, 120, 3), 255, np.uint8)
    image[:, 30:60] = (120, 208, 253)     # yellow open land
    image[:, 60:90] = (204, 222, 242)     # tan paving
    image[:, 90:] = (216, 216, 216)       # light grey canopy
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    paved = (hsv[..., 0] <= 30) & (hsv[..., 1] >= 12) & (hsv[..., 1] <= 110) & (hsv[..., 2] >= 205)
    classes = legend.classify(costs, {'paved': paved, 'open_ground': np.ones(costs.shape, bool)}, image)
    code = {item['id']: item['code'] for item in legend.CLASSES}
    assert [int(classes[20, x]) for x in (15, 45, 75, 105)] == [code['white'], code['open'], code['paved'], code['lower']]
    colours = legend.swatches(classes, image)
    assert colours['open'] == '#fdd078' and colours['white'] == '#ffffff'
    table = legend.table(classes, area_per_pixel=.25, fixed={'building': 12}, colours=colours)
    rows = {row['id']: row for row in table['classes']}
    assert rows['open']['share'] == pytest.approx(.25) and rows['open']['areaM2'] == 300 and rows['open']['color'] == '#fdd078'
    assert rows['building'] == {'id': 'building', 'label': '建筑', 'color': '#8d8d8d', 'adjustable': False, 'pixels': 12, 'areaM2': 3.}


def test_elevation_variant_keeps_the_map_hash_below_a_legend_variant():
    _, classes, graph = meadow()
    slow = legend.apply(graph, classes, [{'classId': 'green', 'factor': 3.}])
    flat = elevation_routing.attach(slow, {'frame': Frame().as_dict()}, {'enabled': False, 'revision': 'disabled'})
    assert flat.base_content_hash == graph.content_hash and flat.content_hash == slow.content_hash


def test_upper_surfaces_and_portals_are_not_touched_by_ground_rules():
    costs = np.zeros((40, 60), np.float32)
    costs[18:22, 4:56] = 1.5
    surfaces = [{'id': 'bridge', 'label': '桥', 'level': 1, 'accepted': True}]
    edits = [{'kind': 'open', 'surfaceId': 'bridge', 'pixels': [[30, 4], [30, 36]], 'radiusPx': 2, 'cost': 1.}]
    portals = [{'id': 'p', 'fromSurface': 'ground', 'toSurface': 'bridge', 'pixel': [30, 20], 'radiusPx': 3, 'lengthM': 2., 'costFactor': 1., 'accepted': True}]
    graph = layers.build(costs, registration(60, 40), 'layers', edits, surfaces, portals)
    classes = legend.ground_classes(legend.classify(costs, {}), costs, graph.costs)
    slow = legend.apply(graph, classes, [{'classId': 'green', 'factor': 3.}])
    ground = graph.surface_order.index('ground')
    rows = np.repeat(np.arange(len(graph.pixels)), np.diff(graph.weights.indptr))
    upper = (graph.node_surfaces[rows] != ground) | (graph.node_surfaces[graph.weights.indices] != ground)
    np.testing.assert_array_equal(slow.weights.data[upper], graph.weights.data[upper])
    assert np.all(slow.weights.data[~upper] >= graph.weights.data[~upper]) and slow.weights.data[~upper].max() > graph.weights.data[~upper].max()
    assert slow.surface_data['bridge'] is graph.surface_data['bridge']
    closed = legend.apply(graph, classes, [{'classId': 'green', 'forbidden': True}])
    assert all(closed.edge_valid(a, b) for a, b in closed.portal_edges)
    assert closed.node_at([10, 20]) is None and closed.node_at([30, 10], surface_id='bridge') is not None


def test_a_colour_cast_of_the_scan_does_not_change_the_classes():
    costs = np.ones((60, 160), np.float32)
    image = np.full((60, 160, 3), 255, np.uint8)
    image[:, 40:80] = (120, 208, 253)     # yellow open land
    image[:, 80:120] = (204, 222, 242)    # tan paving
    image[:, 120:] = (216, 216, 216)      # light grey canopy
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    masks = {'paved': (hsv[..., 0] <= 30) & (hsv[..., 1] >= 12) & (hsv[..., 1] <= 110) & (hsv[..., 2] >= 205) & (hsv[..., 2] < 255),
             'open_ground': np.ones(costs.shape, bool)}
    clean = legend.classify(costs, masks, image)
    for cast in ((.93, .98, 1.), (1., .97, .92), (.95, .95, .95)):   # cream paper, bluish paper, a dim scan
        tinted = np.clip(image.astype(np.float32)*np.array(cast), 0, 255).astype(np.uint8)
        assert (legend.classify(costs, masks, tinted) == clean).mean() > .99, cast
    assert legend.neutral(image) is image
    # A sheet with no paper showing is left as it is.
    full = np.full((40, 40, 3), (120, 208, 253), np.uint8)
    assert legend.neutral(full) is full


def test_one_green_is_one_class_however_dark_it_is_printed_and_distinct_greens_are_separate():
    rng = np.random.default_rng(3)
    def greens(*parts, fringe=0, below=1.):
        # Anti-aliased edges are every shade between paper and the full tone.
        return np.concatenate([*[rng.normal(centre, .02, count) for centre, count in parts], rng.uniform(.02, below, fringe)]).clip(0, 1)
    # The same symbol at 35% on one sheet and 68% on another, each with its pale print fringe.
    assert legend.green_levels(greens((.35, 8000), fringe=1800, below=.33)) == []
    assert legend.green_levels(greens((.68, 8000), fringe=3500, below=.66)) == []
    three = legend.green_levels(greens((.27, 1500), (.52, 6000), (.87, 1600)))
    assert len(three) == 2 and .3 < three[0] < .47 and .6 < three[1] < .82
    two = legend.green_levels(greens((.3, 5000), (.8, 3000)))
    assert len(two) == 1 and .4 < two[0] < .7
    # A third green on a twentieth of the vegetation is not a class of its own.
    assert len(legend.green_levels(greens((.27, 4500), (.52, 5000), (.87, 400)))) == 1
    assert legend.green_levels(greens((.5, 300))) == []


def test_a_sheet_with_three_greens_can_close_the_densest_alone():
    costs = np.full((60, 180), 1.5, np.float32)
    image = np.zeros((60, 180, 3), np.uint8)
    image[:, :60] = (185, 244, 196)      # 30% green
    image[:, 60:120] = (112, 234, 133)   # 60% green
    image[:, 120:] = (25, 221, 57)       # full green
    image[:4] = 255                      # paper
    costs[:4] = 1.
    classes = legend.classify(costs, {'paved': np.zeros(costs.shape, bool), 'open_ground': costs == 1.}, image)
    code = {item['id']: item['code'] for item in legend.CLASSES}
    assert [int(classes[30, x]) for x in (30, 90, 150)] == [code['green'], code['green2'], code['green3']]
    graph = build_graph(costs, registration(180, 60), 'greens')
    closed = legend.apply(graph, classes, [{'classId': 'green3', 'forbidden': True}, {'classId': 'green2', 'factor': 2.5}])
    assert closed.cost_at([150, 30]) == 0 and closed.cost_at([90, 30]) == 2.5 and closed.cost_at([30, 30]) == 1.5
    assert legend.describe([{'classId': 'green3', 'forbidden': True}, {'classId': 'green2', 'factor': 2.5}]) == '中绿植被 ×2.5、浓绿植被禁行'
    # The same vegetation all in one print density stays the single class.
    image[:, 60:] = (185, 244, 196)
    single = legend.classify(costs, {'paved': np.zeros(costs.shape, bool), 'open_ground': costs == 1.}, image)
    assert set(np.unique(single[4:])) == {code['green']}


def test_a_contour_through_the_densest_green_is_not_a_path_once_that_green_is_closed():
    costs = np.full((80, 180), 1.5, np.float32)
    image = np.zeros((80, 180, 3), np.uint8)
    image[:, :60] = (185, 244, 196)
    image[:, 60:120] = (112, 234, 133)
    image[:, 120:] = (25, 221, 57)
    image[:4] = 255; costs[:4] = 1.
    # A brown contour with a paler, greenish edge runs the length of the sheet.
    image[39:41] = (40, 116, 188); costs[39:41] = 1.
    image[38, 120:] = image[41, 120:] = (70, 190, 110)
    masks = {'paved': np.zeros(costs.shape, bool), 'open_ground': np.zeros(costs.shape, bool)}
    masks['open_ground'][:4] = True
    classes = legend.classify(costs, masks, image)
    code = {item['id']: item['code'] for item in legend.CLASSES}
    assert set(np.unique(classes[34:46, 124:176])) == {code['green3']}
    assert set(np.unique(classes[39:41, 64:116])) == {code['green2']} and set(np.unique(classes[39:41, 4:56])) == {code['green']}
    graph = build_graph(costs, registration(180, 80), 'contour-greens')
    closed = legend.apply(graph, classes, [{'classId': 'green3', 'forbidden': True}])
    assert all(closed.cost_at([x, y]) == 0 for x in range(124, 176, 4) for y in range(34, 46))
    assert closed.cost_at([90, 40]) > 0
