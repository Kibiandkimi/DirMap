import copy

import cv2
import numpy as np
import pytest

from dirmap.recognition import reconcile_controls
from dirmap.vision import colour_masks, detect_controls, refine_circle


def test_circle_centerline_refinement_is_independent_of_hough_bias_and_crossing_ink():
    ink = np.zeros((200, 240), np.uint8)
    expected = np.array([122.3, 101.7])
    cv2.circle(ink, tuple(np.rint(expected*16).astype(int)), round(39.4*16), 255, 3, cv2.LINE_AA, 4)
    cv2.line(ink, (130, 120), (220, 180), 255, 3, cv2.LINE_AA)
    for bias in ((-2, -1), (2, 1), (0, 0)):
        point, radius = refine_circle(ink, (expected+bias).tolist(), 40.4)
        np.testing.assert_allclose(point, expected, atol=.15)
        assert abs(radius-39.4) < .15


def test_photo_colours_and_page_margins_do_not_define_control_scale():
    image = np.full((1600, 2200, 3), 250, np.uint8)
    expected = [(500, 500), (1000, 800), (1450, 1100)]
    for i, point in enumerate(expected):
        cv2.circle(image, point, 16, (190, 35, 165), 2, cv2.LINE_AA)
        cv2.putText(image, str(31+i), (point[0]+20, point[1]-10), cv2.FONT_HERSHEY_SIMPLEX, .8, (190, 35, 165), 2)
    image[80:240, 70:250] = [95, 115, 105]
    cv2.circle(image, (140, 150), 21, (145, 100, 135), 7)  # photographed decoration
    for size in ((2200, 1600), (1100, 800)):
        resized = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        masks = colour_masks(resized)
        controls = detect_controls(masks['course_ink'])
        assert len(controls) == 3
        scale = size[0]/2200
        for point, control in zip(expected, controls):
            np.testing.assert_allclose(np.array(control['pixel'])/scale, point, atol=3)


def test_reanalysis_keeps_teacher_point_and_removes_only_unconfirmed_false_candidates():
    manual = {'id': 'manual-43', 'label': '43', 'pixel': [100, 100], 'radiusPx': 20,
              'state': 'accepted', 'role': 'control', 'required': True, 'approachPixel': [99, 100]}
    previous = {'controls': [manual,
        {'id': 'old-false', 'label': '起点', 'pixel': [10, 10], 'radiusPx': 12, 'state': 'candidate', 'role': 'start', 'labelSource': 'course_symbol'},
        {'id': 'old-31', 'label': '31', 'pixel': [170, 80], 'radiusPx': 20, 'state': 'candidate', 'labelSource': 'tesseract', 'required': False}]}
    before = copy.deepcopy(previous)
    detected = [dict(manual, id='c1', pixel=[101, 100], radiusPx=17, state='candidate'),
                {'id': 'c2', 'label': '31', 'pixel': [170, 81], 'radiusPx': 20, 'state': 'candidate', 'required': True}]
    result, report = reconcile_controls(detected, previous)
    assert next(c for c in result if c['label'] == '43') == manual
    assert next(c for c in result if c['label'] == '31')['id'] == 'old-31'
    assert next(c for c in result if c['label'] == '31')['required'] is False
    assert len(result) == 2 and previous == before
    assert report['preservedTeacherControls'] == ['manual-43']


def test_deleted_automatic_candidate_is_not_resurrected():
    point = {'id': 'c1', 'label': '31', 'pixel': [100, 100], 'radiusPx': 20, 'state': 'candidate'}
    result, _ = reconcile_controls([point], {'controls': [], 'recognitionExclusions': [point]})
    assert not result


def test_overprinted_circles_over_colour_and_under_black_paths_are_found():
    # Forest-style maps print the course with the overprint effect: the
    # magenta multiplies the ground, red over yellow open land and nearly
    # black where it crosses a black path.
    ground = np.full((900, 1200, 3), 255, np.uint8)
    ground[:, 600:] = (60, 190, 250)                       # yellow open land (BGR)
    cv2.line(ground, (300, 120), (300, 780), (25, 25, 25), 4)   # a black path
    for x in range(640, 1180, 26):
        cv2.circle(ground, (x, 300), 4, (255, 255, 255), -1)    # scattered dots
    ink = np.full_like(ground, 255)
    centres = [(276, 450), (880, 300), (900, 650)]
    for centre in centres:
        cv2.circle(ink, centre, 24, (140, 0, 230), 3, cv2.LINE_AA)
    image = (ground.astype(np.uint16)*ink//255).astype(np.uint8)
    masks = colour_masks(image)
    assert len(detect_controls(masks['course_ink'])) < 3
    controls = detect_controls(masks['course_ink'], image)
    assert len(controls) == 3
    for centre, control in zip(sorted(centres, key=lambda p: (p[1], p[0])), controls):
        np.testing.assert_allclose(control['pixel'], centre, atol=2.5)


@pytest.mark.parametrize('rotation,radius,gap', [(0, 18, 48), (45, 24, 54), (135, 32, 48),
                                                (225, 24, 54), (300, 18, 48)])
def test_circle_cut_to_show_ground_detail_uses_the_other_circles_print_scale(rotation, radius, gap):
    image = np.full((500, 700, 3), 255, np.uint8)
    ink = (170, 0, 230)
    centers = [(100, 100), (300, 100), (500, 100)]
    for center in centers:
        cv2.circle(image, center, radius, ink, 2, cv2.LINE_AA)
    partial = (300, 300)
    cv2.ellipse(image, partial, (radius, radius), rotation, gap/2, 360-gap/2, ink, 2, cv2.LINE_AA)
    mask = colour_masks(image)['course_ink']
    assert len(detect_controls(mask)) == 3  # Complete-ring detection alone misses it.
    found = detect_controls(mask, image)
    assert len(found) == 4
    for point in [*centers, partial]:
        assert min(np.linalg.norm(np.array(c['pixel'])-point) for c in found) < 2.5


def test_partial_circle_needs_independent_complete_circles_and_rejects_other_arcs():
    image = np.full((550, 850, 3), 255, np.uint8)
    ink = (170, 0, 230)
    # Several Hough votes from the same incomplete ring are not a scale reference.
    cv2.ellipse(image, (400, 350), (24, 24), 30, 28, 332, ink, 2, cv2.LINE_AA)
    assert not detect_controls(colour_masks(image)['course_ink'], image)
    for center in [(150, 100), (400, 100), (650, 100)]:
        cv2.circle(image, center, 24, ink, 2, cv2.LINE_AA)
    # C-shaped ink, a half circle and a different-size incomplete circle.
    cv2.ellipse(image, (150, 350), (24, 24), 0, 55, 305, ink, 2, cv2.LINE_AA)
    cv2.ellipse(image, (650, 350), (24, 24), 0, 0, 180, ink, 2, cv2.LINE_AA)
    cv2.ellipse(image, (650, 450), (38, 38), 0, 28, 332, ink, 2, cv2.LINE_AA)
    found = detect_controls(colour_masks(image)['course_ink'], image)
    assert len(found) == 4
    assert min(np.linalg.norm(np.array(c['pixel'])-[400, 350]) for c in found) < 2.5


def test_pale_patterns_over_green_and_black_lines_are_not_overprinted_ink():
    from dirmap.vision import overprinted_course_ink
    image = np.full((300, 300, 3), (150, 220, 150), np.uint8)   # green
    for x in range(0, 300, 9):
        cv2.line(image, (x, 0), (x, 299), (200, 200, 200), 2)   # pale stripes
    cv2.line(image, (0, 150), (299, 160), (20, 20, 20), 3)      # black path
    cv2.putText(image, '12', (100, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (20, 20, 20), 3)
    assert not overprinted_course_ink(image).any()


def town_sheet():
    """Open parkland with an old town of grey roofs printed against it, and a title beside both."""
    image = np.full((900, 1200, 3), 255, np.uint8)
    cv2.rectangle(image, (60, 60), (760, 420), (125, 220, 156), -1)
    for y in range(432, 830, 50):
        for x in range(60, 750, 70):
            cv2.rectangle(image, (x, y), (x+60, y+40), (150, 150, 150), -1)
    park = [(200, 150), (450, 300), (650, 120)]
    town = [(170, 560), (430, 690), (640, 800), (300, 790)]
    stray = [(1000, 200), (830, 120)]  # a title's ring-like character; a caption box against the map
    for point in park+town+stray:
        cv2.circle(image, point, 20, (190, 35, 165), 3, cv2.LINE_AA)
    cv2.rectangle(image, (790, 80), (870, 160), (190, 35, 165), 3)
    return image, park, town, stray


def test_targets_among_grey_roofs_are_on_the_map_and_a_title_ring_is_not():
    from dirmap.network_registration import map_footprint
    from dirmap.vision import rings_on_map
    image, park, town, stray = town_sheet()
    rings = [{'pixel': [float(x), float(y)], 'radiusPx': 20.} for x, y in park+town+stray]
    hull = map_footprint(image).astype(np.float32)
    # The open land alone would leave the whole town out.
    assert all(cv2.pointPolygonTest(hull, (float(x), float(y)), True) < -30 for x, y in town)
    inside, outside = rings_on_map(image, rings)
    assert [tuple(map(int, c['pixel'])) for c in inside] == park+town
    assert [tuple(map(int, c['pixel'])) for c in outside] == stray


def test_numbering_readmits_targets_beside_the_map_but_no_stray_ring():
    from dirmap.vision import numbered_rings
    ink = np.zeros((700, 1000), np.uint8)
    places = {'far-36': (100, 100, 20), 'far-52': (300, 100, 20), 'far-40': (500, 100, 20), 'unread': (700, 100, 20),
              'small-37': (100, 300, 12), 'again-33': (300, 300, 20), 'taken-38': (500, 300, 20), 'double-a': (700, 300, 20),
              'double-b': (860, 300, 20)}
    for x, y, radius in places.values():
        cv2.circle(ink, (x, y), radius, 255, 3, cv2.LINE_AA)
    outside = [{'id': name, 'pixel': [float(x), float(y)], 'radiusPx': float(radius), 'label': '', 'labelSource': 'unread',
                'state': 'candidate'} for name, (x, y, radius) in places.items()]
    controls = [{'id': f'c{n}', 'label': str(n), 'labelSource': 'tesseract', 'role': 'control', 'radiusPx': 20.,
                 'pixel': [50.*(n-30), 600.], 'labelPixelBox': [50*(n-30)+25, 560, 50*(n-30)+60, 585]} for n in range(31, 36)]
    controls[2]['labelPixelBox'] = [525, 255, 560, 280]  # the number a stray ring would also read
    photos = [{'id': 'photo-1', 'label': '52'}, {'id': 'photo-2', 'label': '31'}]
    reads = {'far-36': '36', 'far-52': '52', 'far-40': '40', 'small-37': '37', 'again-33': '33', 'taken-38': '38',
             'double-a': '39', 'double-b': '39'}

    def labeler(purple, rings, text):
        for ring in rings:
            if ring['id'] in reads:
                x, y = ring['pixel']
                ring.update(label=reads[ring['id']], labelSource='tesseract', labelConfidence=.95,
                            labelPixelBox=[x+25, y-45, x+60, y-20])
    masks = {'course_ink': ink, 'purple': ink, 'course_text': ink}
    back = numbered_rings(outside, controls, photos, masks, labeler)
    # 36 continues the numbering and 52 has a reference card. 40 has neither,
    # 37 is not this sheet's ring size, 33 is on the map already, 38 would
    # take a map target's own number and 39 is printed beside two rings.
    assert sorted(ring['id'] for ring in back) == ['far-36', 'far-52']
    assert all(ring['role'] == 'control' and ring['labelPixelBox'][0] > ring['pixel'][0] for ring in back)

    def unused(*arguments):
        raise AssertionError('every card has its target and no number is skipped: nothing to look for')
    assert numbered_rings(outside, controls, [{'id': 'photo-2', 'label': '31'}], masks, unused) == []
    controls[0]['labelSource'] = controls[1]['labelSource'] = controls[2]['labelSource'] = 'unread'
    assert numbered_rings(outside, controls, photos, masks, unused) == []  # too few numbers read to speak of a sequence


def test_a_sheet_with_reference_cards_keeps_its_targets_in_the_grey_town():
    from dirmap.vision import analyze
    image, park, town, stray = town_sheet()
    rng = np.random.default_rng(3)
    for row in range(3):
        for column, tone in enumerate(((70, 120, 170), (160, 150, 80))):
            x, y = 810+column*180, 330+row*150
            image[y:y+140, x:x+170] = np.clip(np.asarray(tone)+rng.integers(-28, 29, (140, 170, 3)), 0, 255).astype(np.uint8)
    result = analyze(image)
    assert len(result['sheetPhotos']) == 6
    found = sorted(tuple(int(round(v)) for v in c['pixel']) for c in result['controls'])
    assert len(found) == len(park+town)
    assert all(min(np.hypot(x-px, y-py) for px, py in found) < 3 for x, y in park+town)


def test_an_album_cell_inferred_from_the_layout_is_map_when_a_course_ring_lies_in_it():
    from dirmap.vision import cells_on_the_map
    image = np.full((700, 1100, 3), 255, np.uint8)
    rng = np.random.default_rng(13)
    purple = (190, 35, 165)
    boxes = {'map': [60, 60, 260, 220], 'card': [300, 60, 500, 220], 'found': [540, 60, 740, 220]}
    for name, (x0, y0, x1, y1) in boxes.items():
        tone = (125, 220, 156) if name == 'map' else (150, 120, 80)
        image[y0:y1, x0:x1] = np.clip(np.asarray(tone)+rng.integers(-28, 29, (y1-y0, x1-x0, 3)), 0, 255).astype(np.uint8)
    cv2.circle(image, (160, 140), 20, purple, 3, cv2.LINE_AA)   # a target on the stretch of map
    cv2.circle(image, (640, 140), 20, purple, 3, cv2.LINE_AA)   # a ring inside a card found as a picture: not this rule's business
    cv2.putText(image, '38', (440, 205), cv2.FONT_HERSHEY_SIMPLEX, 1., purple, 2, cv2.LINE_AA)  # the loops of an 8 are no course ring
    controls = [{'pixel': [float(x), 500.], 'radiusPx': 20.} for x in (200, 500, 800)]
    photos = [{'id': 'photo-1', 'pixelBox': boxes['map'], 'layoutRecovered': True},
              {'id': 'photo-2', 'pixelBox': boxes['card'], 'layoutRecovered': True},
              {'id': 'photo-3', 'pixelBox': boxes['found'], 'layoutRecovered': False}]
    assert [photo['id'] for photo in cells_on_the_map(image, photos, controls)] == ['photo-1']
    assert cells_on_the_map(image, photos, controls[:2]) == []  # too few rings to know this sheet's ring size
