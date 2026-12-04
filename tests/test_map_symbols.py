"""Unit and integration tests for undergrowth, earth banks, footpaths and semi-open land."""
import math

import cv2
import numpy as np
import pytest

from dirmap import legend
from dirmap.earth_banks import detect_earth_banks
from dirmap.footpaths import detect_footpaths
from dirmap.geometry import Registration
from dirmap.graph import build_graph, expand_route, plan_matrix
from dirmap.undergrowth import detect_undergrowth
from dirmap.vision import analyze


def _registration(width, height):
    corners = np.array([[0., 0.], [width-1., 0.], [width-1., height-1.], [0., height-1.]])
    return Registration([[1., 0., 0.], [0., 1., 0.]], corners, corners)


def _draw_undergrowth(image, x0, y0, x1, y1, period=6, width=2, colour=(115, 225, 115), bg=None):
    if bg is not None:
        image[y0:y1, x0:x1] = bg
    for x in range(x0, x1, period):
        image[y0:y1, x:min(x1, x+width)] = colour


def _draw_earth_bank(image, x0, x1, y, tick_step=10, tick_len=7, side=1, colour=(40, 112, 185)):
    cv2.line(image, (x0, y), (x1, y), colour, 2, lineType=cv2.LINE_AA)
    for x in range(x0+tick_step//2, x1-tick_step//2+1, tick_step):
        cv2.line(image, (x, y), (x, y+side*tick_len), colour, 2, lineType=cv2.LINE_AA)


def _draw_footpath(image, points, dash=12, gap=6, thickness=2, colour=(35, 35, 35)):
    pts = np.asarray(points, float)
    for a, b in zip(pts, pts[1:]):
        vec = b-a
        total = float(np.linalg.norm(vec))
        if total < 1:
            continue
        unit = vec/total
        pos = 0.
        while pos < total:
            end = min(total, pos+dash)
            if end-pos >= 4:
                p0 = tuple(np.rint(a+unit*pos).astype(int))
                p1 = tuple(np.rint(a+unit*end).astype(int))
                cv2.line(image, p0, p1, colour, thickness, lineType=cv2.LINE_AA)
            pos += dash+gap


def test_undergrowth_detects_sparse_and_dense_stripes_and_ignores_solid_green_and_noise():
    image = np.full((220, 320, 3), 255, np.uint8)
    # 409 dense stripes on white, 407 sparse stripes on yellow, solid green, and two lone bars.
    _draw_undergrowth(image, 20, 30, 100, 150, period=5, width=2)
    _draw_undergrowth(image, 120, 30, 210, 150, period=10, width=2, bg=(120, 212, 253))
    image[30:150, 230:300] = (115, 225, 115)  # solid green
    image[170:210, 40:42] = (115, 225, 115)   # only two stripes: not an area
    image[170:210, 48:50] = (115, 225, 115)
    mask = detect_undergrowth(image)
    # Both striped areas are solid (both green stripes and white/yellow gaps inside them).
    assert mask[45:135, 30:90].mean() > 230
    assert mask[45:135, 130:200].mean() > 230
    assert not mask[30:150, 232:298].any()
    assert not mask[165:215, 30:65].any()
    # Survives JPEG 55 compression.
    jpg = cv2.imdecode(cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 55])[1], cv2.IMREAD_COLOR)
    mask_jpg = detect_undergrowth(legend.neutral(jpg))
    assert mask_jpg[45:135, 30:90].mean() > 170
    assert mask_jpg[45:135, 130:200].mean() > 200


def test_earth_banks_separate_ticked_banks_from_smooth_contours_and_black_fences():
    image = np.full((220, 260, 3), 255, np.uint8)
    # Real brown earth bank at y=60.
    _draw_earth_bank(image, 30, 220, 60, tick_step=12, tick_len=7, side=1)
    # Smooth brown contour at y=120 with a single slope tag: NOT an earth bank.
    cv2.line(image, (30, 120), (220, 120), (40, 112, 185), 2, lineType=cv2.LINE_AA)
    cv2.line(image, (125, 120), (125, 126), (40, 112, 185), 2, lineType=cv2.LINE_AA)
    # Black fence with ticks over tan paving at y=175: NOT a brown earth bank.
    image[160:195, 25:230] = (204, 222, 242)
    cv2.line(image, (30, 175), (220, 175), (30, 30, 30), 2, lineType=cv2.LINE_AA)
    for x in range(36, 216, 12):
        cv2.line(image, (x, 175), (x, 182), (30, 30, 30), 2, lineType=cv2.LINE_AA)
    mask, count = detect_earth_banks(image, radius=30.)
    assert count >= 1
    assert mask[58:63, 50:200].mean() > 240
    assert not mask[110:135, 30:220].any()
    assert not mask[160:195, 30:220].any()


def test_footpaths_detect_dashed_trails_and_reject_solid_road_edges_dots_and_stairs():
    image = np.full((240, 300, 3), 255, np.uint8)
    # Real curved dashed footpath across green ground.
    image[20:110, 20:280] = (140, 232, 150)
    _draw_footpath(image, [(30, 65), (140, 60), (260, 72)], dash=14, gap=6, thickness=3)
    # Solid thin diagonal paved-road border: MUST NOT become a footpath.
    pts = np.array([[30, 185], [220, 130], [225, 146], [35, 201]], np.int32)
    cv2.fillPoly(image, [pts], (204, 222, 242))
    cv2.line(image, (30, 185), (220, 130), (45, 45, 45), 1, lineType=cv2.LINE_AA)
    cv2.line(image, (35, 201), (225, 146), (45, 45, 45), 1, lineType=cv2.LINE_AA)
    # Row of small square canopy dots: MUST NOT become a footpath.
    for x in range(40, 160, 10):
        image[218:221, x:x+3] = (30, 30, 30)
    # Parallel stair treads stacked side by side: MUST NOT become a footpath.
    for y in range(160, 220, 6):
        cv2.line(image, (245, y), (265, y), (30, 30, 30), 2)
    dashes, corridor, chains = detect_footpaths(image, radius=32.)
    assert chains >= 1
    assert dashes[55:80, 40:250].any()
    assert corridor[60:72, 40:250].mean() > 90
    # Solid road edge, dots and parallel treads are untouched.
    assert not corridor[130:205, 40:215].any()
    assert not corridor[212:228, 35:165].any()
    assert not corridor[155:225, 240:270].any()


def test_analyze_and_legend_integrate_footpath_undergrowth_earth_bank_and_semi_open():
    # A clean synthetic map with green, undergrowth, a footpath cutting through
    # undergrowth, a brown earth bank, a brown contour over green, a real olive
    # forbidden patch, and dotted yellow semi-open land.
    image = np.full((260, 300, 3), 255, np.uint8)
    # Left half: solid green with a brown contour crossing it (must stay passable).
    image[20:130, 15:145] = (140, 232, 150)
    cv2.line(image, (15, 75), (145, 75), (40, 112, 185), 2, lineType=cv2.LINE_AA)
    # Small real olive forbidden patch (must stay blocked).
    image[30:55, 25:55] = (25, 180, 164)
    # Right half: vertical-stripe undergrowth with a dashed black footpath straight across it.
    _draw_undergrowth(image, 155, 20, 285, 130, period=6, width=2)
    _draw_footpath(image, [(150, 75), (290, 75)], dash=14, gap=8, thickness=3)
    # Lower-left: brown earth bank spanning x=20..140 at y=185.
    _draw_earth_bank(image, 20, 140, 185, tick_step=11, tick_len=7, side=1)
    # Lower-right: semi-open land (yellow with regular white dots).
    image[155:240, 165:285] = (112, 212, 255)
    for y in range(165, 235, 12):
        for x in range(175, 278, 12):
            cv2.circle(image, (x+(6 if (y//12) % 2 else 0), y), 2, (255, 255, 255), -1)

    result = analyze(image, labeler=None)
    costs, sem = result['costs'], result['semantics']
    # Real olive patch stays blocked; brown contour across green is not a blocked olive wall.
    assert np.all(costs[36:49, 31:49] == 0)
    assert np.all(costs[72:79, 70:120] > 0)
    # Footpath dashes across undergrowth are unblocked and cost 1.0 (faster than 1.5 undergrowth).
    assert np.all(costs[75, 165:275] == 1.0)
    assert sem['footpath'][75, 165:275].all()
    # Undergrowth off the footpath gets uniform 1.5 cost across stripes and gaps.
    assert np.all(costs[35:60, 175:265] == 1.5)
    assert sem['undergrowth'][35:60, 175:265].all()
    # Earth bank gets cost 2.0 and semantics mask.
    assert np.all(costs[185, 40:120] == 2.0)
    assert sem['earth_bank'][185, 40:120].all()

    code = {item['id']: item['code'] for item in legend.CLASSES}
    classes = legend.classify(costs, sem, image)
    assert classes[75, 220] == code['footpath']
    assert classes[45, 220] == code['undergrowth']
    assert classes[185, 80] == code['earth_bank']
    assert classes[195, 220] == code['semi_open']

    # Routing check 1: forbidding undergrowth closes the undergrowth but keeps the footpath open!
    graph = build_graph(costs, _registration(300, 260), 'symbols')
    no_ug = legend.apply(graph, classes, [{'classId': 'undergrowth', 'forbidden': True}])
    assert no_ug.cost_at([220, 45]) == 0
    assert no_ug.cost_at([220, 75]) == 1.0
    route = expand_route(no_ug, plan_matrix(no_ug, [], [160, 75], [280, 75], _registration(300, 260)), [0, 1])
    assert max(abs(y-75) for _, y in route['localGeometry']) <= 4.

    # Routing check 2: forbidding earth_bank blocks crossing y=185 directly, forcing a detour around it!
    no_eb = legend.apply(graph, classes, [{'classId': 'earth_bank', 'forbidden': True}])
    assert not no_eb.clear_segment([80, 165], [80, 210])
    detour = expand_route(no_eb, plan_matrix(no_eb, [], [80, 165], [80, 210], _registration(300, 260)), [0, 1])
    assert detour['distanceM'] > 80

    # Backward compatibility: older terrain.npz without the new semantics keys still classifies from image!
    legacy_sem = {k: sem[k] for k in ('paved', 'open_ground', 'stairs', 'lower_level') if k in sem}
    legacy_classes = legend.classify(costs, legacy_sem, image)
    assert legacy_classes[45, 220] == code['undergrowth']
    assert legacy_classes[185, 80] == code['earth_bank']
    assert legacy_classes[75, 220] == code['footpath']
    assert legacy_classes[195, 220] == code['semi_open']
