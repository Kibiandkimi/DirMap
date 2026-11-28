from pathlib import Path

import cv2
import numpy as np
import pytest

from dirmap.sheet import photo_regions, numbered_panels, fill_panel_gaps, label_last_photo, cartographic_image, link_photos, reconcile_photos, save_photos, archived_photo
from dirmap.images import read_map_image
from dirmap.vision import colour_masks


def album():
    image = np.full((640, 1100, 3), 255, np.uint8)
    rng = np.random.default_rng(7)
    boxes = []
    for row in range(3):
        for col in range(2):
            x, y, w, h = 660+col*180, 70+row*160, 170, 140
            photo = rng.integers(40, 205, (h, w, 3), dtype=np.uint8)
            if row == 1 and col == 1:
                photo[:] = [110, 70, 40]  # a low-texture blue sign
                cv2.putText(photo, 'GATE', (8, 60), cv2.FONT_HERSHEY_SIMPLEX, .7, (235, 235, 235), 2)
            image[y:y+h, x:x+w] = photo
            boxes.append([x, y, x+w, y+h])
    cv2.rectangle(image, (50, 50), (560, 580), (125, 220, 156), -1)
    cv2.line(image, (110, 510), (490, 100), (207, 222, 245), 12)
    return image, boxes


def overlap(a, b):
    intersection = max(0, min(a[2], b[2])-max(a[0], b[0]))*max(0, min(a[3], b[3])-max(a[1], b[1]))
    return intersection/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-intersection)


@pytest.mark.parametrize('separate_numbers', [True, False])
def test_faint_joined_card_gutters_need_repeated_sizes_and_a_number_on_each_photo(separate_numbers):
    image = np.full((900, 1400, 3), 255, np.uint8)
    rng = np.random.default_rng(127)
    boxes = []
    for index in range(7):
        x, y, w, h = 30+index*180, 60, 170, 140
        grey = rng.integers(40, 205, (h, w), dtype=np.uint8)
        image[y:y+h, x:x+w] = grey[:, :, None]
        if separate_numbers or index not in (1, 4):
            cv2.putText(image, str(31+index), (x+w-44, y+h-12), cv2.FONT_HERSHEY_SIMPLEX,
                        .9, (202, 49, 189), 2, cv2.LINE_AA)
        boxes.append([x, y, x+w, y+h])
    # Compression spoils about one third of two gutters, joining each pair
    # into a wide photographic component. Three single cards remain as size
    # evidence, but they no longer form an adjacent group on their own.
    for index in (1, 4):
        x = boxes[index][2]
        image[60:200:3, x:x+10] = 130
    photos = photo_regions(image)
    if separate_numbers:
        assert len(photos) == 7
        assert all(max(overlap(box, p['pixelBox']) for p in photos) > .85 for box in boxes)
    else:
        # A wide scene with one number must not be turned into two photos.
        assert photos == []


def test_photo_layout_recovers_simple_signs_and_preserves_source_coordinates(tmp_path):
    image, expected = album(); original = image.copy()
    photos = photo_regions(image)
    assert len(photos) == 6
    assert all(max(overlap(box, p['pixelBox']) for p in photos) > .9 for box in expected)
    cartography = cartographic_image(image, photos)
    np.testing.assert_array_equal(original, image)
    np.testing.assert_array_equal(cartography[300, 300], image[300, 300])
    assert np.all(cartography[100, 700] == 255)
    save_photos(image, photos, tmp_path)
    assert archived_photo(tmp_path/'sheet-photos.zip', photos[0]['id']).startswith(b'\xff\xd8')


@pytest.mark.parametrize('gap', ['photograph', 'map', 'control'])
def test_regular_album_gaps_recover_photos_without_crop_boxes_over_a_map_or_control(gap):
    image = np.full((1100, 800, 3), 255, np.uint8)
    rng = np.random.default_rng(61)
    boxes = [[80, 40+i*150, 250, 180+i*150] for i in range(6)]
    for left, top, right, bottom in boxes:
        grey = rng.integers(40, 205, (bottom-top, right-left), dtype=np.uint8)
        image[top:bottom, left:right] = grey[:, :, None]
    controls = []
    if gap == 'map':
        image[190:330, 80:250] = (125, 220, 156)
        cv2.line(image, (95, 200), (220, 310), (207, 222, 245), 9)
    elif gap == 'control':
        controls = [{'pixel': [165, 260], 'radiusPx': 20}]
        cv2.circle(image, (165, 260), 20, (202, 49, 189), 3)
    known = [{'id': f'photo-{i}', 'pixelBox': boxes[i], 'label': None} for i in (0, 3, 4, 5)]
    completed = fill_panel_gaps(image, known, controls)
    expected = boxes if gap == 'photograph' else [box for i, box in enumerate(boxes) if i != 1]
    assert len(completed) == len(expected)
    assert all(max(overlap(box, p['pixelBox']) for p in completed) > .85 for box in expected)


def test_repeated_courts_roofs_and_hatching_on_a_real_map_are_not_an_album():
    image, _ = read_map_image(Path(__file__).resolve().parents[1]/'image_1791593207568.jpg')
    assert photo_regions(image) == []


def test_photo_links_follow_labels_and_manual_edits_survive_redetection():
    controls = [{'id': 'a', 'label': '31'}, {'id': 'b', 'label': '42'}]
    old = [{'id': 'photo-7', 'pixelBox': [10, 20, 80, 90], 'label': '42', 'labelSource': 'manual'}]
    photos = reconcile_photos([{'id': 'photo-1', 'pixelBox': [11, 20, 80, 91], 'label': '31', 'labelSource': 'tesseract'}], old, controls)
    assert photos[0]['id'] == 'photo-7' and photos[0]['controlId'] == 'b'
    controls[0]['label'] = '42'
    link_photos(photos, controls)
    assert photos[0]['controlId'] is None


def test_card_numbers_recover_isolated_panels_but_not_printed_instructions():
    image = np.full((900, 1400, 3), 255, np.uint8)
    rng = np.random.default_rng(81)
    purple = (202, 49, 189)
    boxes = [[600+i*185, 220, 770+i*185, 360] for i in range(4)] + [[30, 610, 200, 750], [1080, 610, 1250, 750]]
    for i, (x0, y0, x1, y1) in enumerate(boxes):
        grey = rng.integers(40, 205, (y1-y0, x1-x0), dtype=np.uint8)
        image[y0:y1, x0:x1] = grey[:, :, None]
        cv2.putText(image, str(31+i), (x1-45, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 1., purple, 2, cv2.LINE_AA)
    controls = [{'pixel': [300, 400], 'radiusPx': 22}, {'pixel': [550, 520], 'radiusPx': 22}, {'pixel': [900, 500], 'radiusPx': 22}]
    for control in controls:
        cv2.circle(image, tuple(control['pixel']), 22, purple, 3)
    cv2.rectangle(image, (0, 0), (550, 65), (200, 165, 10), -1)
    cv2.putText(image, '31', (330, 90), cv2.FONT_HERSHEY_SIMPLEX, 1., purple, 2, cv2.LINE_AA)
    cv2.putText(image, '41', (330, 128), cv2.FONT_HERSHEY_SIMPLEX, 1., purple, 2, cv2.LINE_AA)
    cv2.rectangle(image, (50, 140), (540, 200), (200, 165, 10), -1)
    cv2.putText(image, '51', (330, 224), cv2.FONT_HERSHEY_SIMPLEX, 1., purple, 2, cv2.LINE_AA)
    cv2.putText(image, '61', (330, 258), cv2.FONT_HERSHEY_SIMPLEX, 1., purple, 2, cv2.LINE_AA)
    initial = photo_regions(image)
    completed = numbered_panels(image, initial, controls)
    assert len(completed) == 6
    assert all(max(overlap(box, p['pixelBox']) for p in completed) > .8 for box in boxes)
    assert all(p['pixelBox'][1] > 160 for p in completed)


def test_park_and_campus_olive_are_restricted_but_bright_green_is_traversable():
    # Sampled from the real park's olive areas and its three vegetation inks.
    image = np.array([[[24, 178, 161], [25, 175, 167], [78, 201, 187], [20, 100, 120],
                      [112, 232, 128], [24, 216, 48], [176, 240, 192]]], np.uint8)
    masks = colour_masks(image)
    np.testing.assert_array_equal(masks['olive'][0] > 0, [True, True, True, True, False, False, False])
    assert np.all(masks['green'][0, 4:] > 0)


def framed_album(pale):
    # Cards share course-coloured frame rules, as on a printed course sheet.
    image = np.full((760, 900, 3), 255, np.uint8)
    rng = np.random.default_rng(19)
    purple = (202, 49, 189)
    boxes = [[60+col*184, 60+row*154, 240+col*184, 210+row*154] for row in range(4) for col in range(2)]
    for x0, y0, x1, y1 in boxes:
        image[y0:y1, x0:x1] = rng.integers(40, 205, (y1-y0, x1-x0, 3), dtype=np.uint8)
        cv2.rectangle(image, (x0-3, y0-3), (x1+2, y1+2), purple, 2)
    for index, side in pale.items():
        x0, y0, x1, y1 = boxes[index]
        if side == 'top':
            image[y0:y0+34, x0:x1] = 250  # overcast sky
        else:
            image[y0:y1, x1-30:x1] = 250  # a whitewashed wall
    return image, boxes


def test_pale_photo_margins_inside_a_frame_are_not_cut_off_as_gutter():
    image, boxes = framed_album({3: 'top', 6: 'right'})
    photos = photo_regions(image)
    assert len(photos) == 8
    assert all(max(overlap(box, p['pixelBox']) for p in photos) > .93 for box in boxes)


def test_a_card_that_really_is_narrower_keeps_its_own_edges():
    image, boxes = framed_album({})
    x0, y0, x1, y1 = boxes[7]
    image[y0-6:y1+6, x0-6:x1+6] = 255
    boxes[7] = [x0, y0, x1-34, y1]
    image[y0:y1, x0:x1-34] = np.random.default_rng(3).integers(40, 205, (y1-y0, x1-x0-34, 3), dtype=np.uint8)
    cv2.rectangle(image, (x0-3, y0-3), (x1-34+2, y1+2), (202, 49, 189), 2)
    photos = photo_regions(image)
    assert max(overlap(boxes[7], p['pixelBox']) for p in photos) > .93


def test_card_numbers_are_found_when_the_second_digit_sits_higher():
    image = np.full((900, 1400, 3), 255, np.uint8)
    rng = np.random.default_rng(81)
    purple = (202, 49, 189)
    boxes = [[600+i*185, 220, 770+i*185, 360] for i in range(4)] + [[30, 610, 200, 750], [1080, 610, 1250, 750]]
    for i, (x0, y0, x1, y1) in enumerate(boxes):
        grey = rng.integers(40, 205, (y1-y0, x1-x0), dtype=np.uint8)
        image[y0:y1, x0:x1] = grey[:, :, None]
        cv2.putText(image, '3', (x1-45, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 1., purple, 2, cv2.LINE_AA)
        cv2.putText(image, str(1+i), (x1-24, y1-12), cv2.FONT_HERSHEY_SIMPLEX, 1., purple, 2, cv2.LINE_AA)
    controls = [{'pixel': [300, 400], 'radiusPx': 22}, {'pixel': [550, 520], 'radiusPx': 22}, {'pixel': [900, 500], 'radiusPx': 22}]
    for control in controls:
        cv2.circle(image, tuple(control['pixel']), 22, purple, 3)
    completed = numbered_panels(image, photo_regions(image), controls)
    assert len(completed) == 6
    assert all(max(overlap(box, p['pixelBox']) for p in completed) > .8 for box in boxes)


def test_only_a_single_leftover_card_takes_the_single_leftover_number():
    controls = [{'id': f'c{n}', 'label': str(n), 'role': 'control'} for n in range(31, 36)]
    photos = [{'id': f'photo-{n}', 'label': str(n), 'labelSource': 'tesseract'} for n in range(31, 35)]
    photos.append({'id': 'photo-9', 'label': '3', 'labelSource': 'tesseract', 'labelConfidence': .96})
    label_last_photo(photos, controls)
    assert photos[-1]['label'] == '35' and photos[-1]['labelSource'] == 'elimination' and photos[-1]['labelConfidence'] < .6
    photos[-1].update(label=None, labelSource='unread'); photos[0].update(label=None, labelSource='unread')
    label_last_photo(photos, controls)
    assert photos[0]['label'] is None and photos[-1]['label'] is None  # two leftovers: order would be a guess
    photos[0].update(label='31'); del photos[1]
    label_last_photo(photos, controls)
    assert photos[-1]['label'] is None  # a card is undetected, so the spare number may be its own


TONES = [(70, 120, 170), (160, 150, 80), (60, 90, 60), (90, 140, 170), (150, 120, 80), (100, 160, 120)]


def numbered_album(rng, purple=(202, 49, 189)):
    """Six equal cards with gutters and their numbers, as an album already found."""
    image = np.full((900, 1400, 3), 255, np.uint8)
    boxes = [[60+col*180, 60+row*150, 230+col*180, 200+row*150] for row in range(3) for col in range(2)]
    for index, box in enumerate(boxes):
        paint_card(image, box, TONES[index], rng, str(31+index), purple)
    return image, boxes


def paint_card(image, box, tone, rng, number, purple=(202, 49, 189), joined=False):
    x0, y0, x1, y1 = box
    noise = rng.integers(-28, 29, (y1-y0, x1-x0, 3))
    image[y0:y1, x0:x1] = np.clip(np.asarray(tone)+noise, 0, 255).astype(np.uint8)
    if joined:
        # A bold 4 runs into the digit beside it: the number prints as one blob.
        for shift, digit in zip((0, 15), number):
            cv2.putText(image, digit, (x1-45+shift, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 1., purple, 3, cv2.LINE_AA)
    else:
        cv2.putText(image, number, (x1-45, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 1., purple, 2, cv2.LINE_AA)


def course_circles(image, purple=(202, 49, 189)):
    controls = [{'pixel': [700, 150], 'radiusPx': 22}, {'pixel': [900, 300], 'radiusPx': 22}, {'pixel': [1100, 150], 'radiusPx': 22}]
    for control in controls:
        cv2.circle(image, tuple(control['pixel']), 22, purple, 3)
    return controls


def test_a_number_whose_digits_touch_still_names_its_card():
    rng = np.random.default_rng(11)
    image, boxes = numbered_album(rng)
    lone = [[520, 620, 690, 760], [1080, 620, 1250, 760]]
    paint_card(image, lone[0], (90, 140, 170), rng, '44', joined=True)
    paint_card(image, lone[1], (150, 120, 80), rng, '34', joined=True)
    controls = course_circles(image)
    found = photo_regions(image)
    assert len(found) == 6  # the two cards standing alone are no album by layout
    completed = numbered_panels(image, found, controls)
    assert len(completed) == 8
    assert all(max(overlap(box, p['pixelBox']) for p in completed) > .9 for box in boxes+lone)


def test_cards_printed_edge_to_edge_are_parted_where_the_pictures_change():
    rng = np.random.default_rng(23)
    image, boxes = numbered_album(rng)
    strip = [[700+index*170, 500, 870+index*170, 640] for index in range(3)]
    for index, (box, tone) in enumerate(zip(strip, ((70, 120, 170), (160, 150, 80), (60, 90, 60)))):
        paint_card(image, box, tone, rng, str(37+index))
    # A pale strip of sky just inside the middle card looks like a gutter
    # beside the real edge, where the two pictures meet without one.
    x0, y0, x1, y1 = strip[1]
    image[y0+8:y1-34, x0+8:x0+20] = 252
    controls = course_circles(image)
    found = photo_regions(image)
    assert len(found) == 6
    completed = numbered_panels(image, found, controls)
    assert len(completed) == 9
    assert all(max(overlap(box, p['pixelBox']) for p in completed) > .95 for box in strip)


def test_a_card_cut_short_under_an_open_sky_ends_where_its_row_does():
    rng = np.random.default_rng(31)
    image, boxes = numbered_album(rng)
    row = [[700, 500, 870, 640], [880, 500, 1050, 640]]
    paint_card(image, row[0], (70, 120, 170), rng, '37')
    paint_card(image, row[1], (160, 150, 80), rng, '38')
    image[500:552, 880:1050] = 253  # more than a third of the card is overcast sky
    controls = course_circles(image)
    known = [{'id': f'photo-{index+1}', 'pixelBox': box, 'label': None} for index, box in enumerate(boxes)]
    known.append({'id': 'photo-7', 'pixelBox': [880, 552, 1050, 640], 'label': None})
    completed = numbered_panels(image, known, controls)
    assert len(completed) == 8
    assert all(max(overlap(box, p['pixelBox']) for p in completed) > .93 for box in row)


def test_a_course_number_without_a_card_claims_the_card_that_prints_it(monkeypatch):
    # Cards of mixed formats printed edge to edge, as on the campus sheets:
    # nothing but two gutters stands behind a plain sign in their corner.
    image = np.full((900, 1400, 3), 255, np.uint8)
    rng = np.random.default_rng(47)
    purple = (202, 49, 189)
    boxes = [[60+col*180, 60+row*(150+20*col), 230+col*180, 200+row*(150+20*col)+25*col] for row in range(3) for col in range(2)]
    for index, box in enumerate(boxes):
        paint_card(image, box, TONES[index], rng, str(31+index))
    sign, beside, below = [700, 500, 870, 640], [870, 500, 1040, 640], [700, 640, 870, 780]
    image[500:640, 700:870] = (110, 70, 40)
    cv2.putText(image, 'GATE', (712, 560), cv2.FONT_HERSHEY_SIMPLEX, .7, (235, 235, 235), 2)
    cv2.putText(image, '37', (825, 630), cv2.FONT_HERSHEY_SIMPLEX, 1., purple, 2, cv2.LINE_AA)
    image[500:640, 870:1040] = (105, 75, 45)   # a neighbour of nearly the same blue
    image[640:780, 700:870] = (115, 66, 38)
    # The same number in the printed instructions, on paper, is no card.
    cv2.putText(image, '37', (1200, 860), cv2.FONT_HERSHEY_SIMPLEX, 1., purple, 2, cv2.LINE_AA)
    controls = course_circles(image)
    found = photo_regions(image)
    assert len(found) == 6
    assert len(numbered_panels(image, found, controls)) == 6  # layout alone does not vouch for the sign

    def read(image, photos, controls=()):
        for photo in photos:
            photo.update(label='37', labelSource='tesseract')
    monkeypatch.setattr('dirmap.sheet.label_photos', read)
    assert len(numbered_panels(image, found, controls, {'40'})) == 6  # some other number is wanted
    completed = numbered_panels(image, found, controls, {'37'})
    assert len(completed) == 7 and completed[-1]['label'] == '37'
    assert overlap(sign, completed[-1]['pixelBox']) > .8


def test_a_targets_own_number_and_a_number_in_a_line_of_text_propose_no_card():
    rng = np.random.default_rng(53)
    purple = (202, 49, 189)
    image, boxes = numbered_album(rng)
    # A stretch of map whose edges and a pale road happen to lie where the
    # sides of a card would: all that is missing is that it is not a card.
    image[480:800, 700:1300] = np.clip(np.asarray((125, 220, 156))+rng.integers(-28, 29, (320, 600, 3)), 0, 255).astype(np.uint8)
    image[612:624, 700:1300] = 255
    controls = course_circles(image)+[{'pixel': [905, 590], 'radiusPx': 22}]
    cv2.circle(image, (905, 590), 22, purple, 3)
    cv2.putText(image, '47', (832, 600), cv2.FONT_HERSHEY_SIMPLEX, 1., purple, 2, cv2.LINE_AA)  # printed to the left of its ring
    # The numbers of a printed list, just below the album and in line with its gutter.
    for index, number in enumerate(('31', '32', '33')):
        cv2.putText(image, number, (130+index*60, 565), cv2.FONT_HERSHEY_SIMPLEX, 1., purple, 2, cv2.LINE_AA)
    found = photo_regions(image)
    assert len(found) == 6
    completed = numbered_panels(image, found, controls)
    assert len(completed) == 6, [p['pixelBox'] for p in completed[6:]]
    # The same number standing alone in the corner of a picture is a card's.
    lone = [1080, 630, 1250, 770]
    paint_card(image, lone, (150, 120, 80), rng, '48')
    completed = numbered_panels(image, photo_regions(image), controls)
    assert len(completed) == 7 and overlap(lone, completed[-1]['pixelBox']) > .9


def test_the_page_between_two_albums_in_one_column_is_not_a_gap_in_either():
    image = np.full((1750, 800, 3), 255, np.uint8)
    rng = np.random.default_rng(67)
    boxes = [[80, 40+row*150, 250, 180+row*150] for row in (0, 1, 2, 8, 9, 10)]
    for left, top, right, bottom in boxes:
        grey = rng.integers(40, 205, (bottom-top, right-left), dtype=np.uint8)
        image[top:bottom, left:right] = grey[:, :, None]
    # Map printed in the column between them, starting one pitch below the upper album.
    image[490:1230, 80:250] = np.clip(np.asarray((125, 220, 156))+rng.integers(-28, 29, (740, 170, 3)), 0, 255).astype(np.uint8)
    known = [{'id': f'photo-{index+1}', 'pixelBox': box, 'label': None} for index, box in enumerate(boxes)]
    assert len(fill_panel_gaps(image, known, [])) == 6


def test_small_card_numbers_are_read_from_shades_and_one_number_stays_on_one_card(monkeypatch):
    from dirmap import sheet
    monkeypatch.setenv('DIRMAP_TESSERACT', 'test-shades')
    rng = np.random.default_rng(71)
    image, boxes = numbered_album(rng)
    centre = lambda box: np.array([box[2]-25., box[3]-20.])

    def reader(readings):
        def read(mask, executable, output, offset=(0, 0), scale=1, psm=11, smooth=0):
            box = next(box for box in boxes if box[0]-3 <= offset[0] <= box[2] and box[1]-3 <= offset[1] <= box[3])
            options = readings.get(boxes.index(box), {})
            # The cut mask holds only ink or paper; the smooth rendering has shades between.
            found = options.get('shades' if np.any((mask > 0) & (mask < 255)) else 'mask')
            return [{'label': found[0], 'confidence': found[1], 'center': centre(box),
                     'box': [box[2]-45, box[3]-32, box[2]-5, box[3]-8]}] if found else []
        return read

    def labels(readings, controls=()):
        photos = [{'id': f'photo-{index+1}', 'pixelBox': box, 'label': None, 'labelSource': 'unread'} for index, box in enumerate(boxes)]
        monkeypatch.setattr(sheet, 'number_words', reader(readings))
        sheet.label_photos(image, photos, controls)
        return [photo['label'] for photo in photos]

    sure = {index: {'mask': (str(31+index), 96.)} for index in range(6)}
    assert labels(sure) == ['31', '32', '33', '34', '35', '36']
    # Nothing read from the ragged mask, or only a doubtful number: the shades decide.
    assert labels({**sure, 2: {'shades': ('33', 91.)}})[2] == '33'
    assert labels({**sure, 2: {'mask': ('38', 73.), 'shades': ('33', 92.)}})[2] == '33'
    assert labels({**sure, 2: {'mask': ('38', 73.), 'shades': ('39', 70.)}})[2] is None   # two doubtful readings that differ
    assert labels({**sure, 2: {'mask': ('33', 73.)}})[2] == '33'                         # a lone doubtful reading stands, as before
    # The same number on two cards: the doubtful one is taken back, two sure ones are left for the teacher.
    assert labels({**sure, 2: {'mask': ('35', 73.)}}) == ['31', '32', None, '34', '35', '36']
    assert labels({**sure, 2: {'mask': ('35', 93.)}}) == ['31', '32', '35', '34', '35', '36']
    # Half a number, however clearly read, is not a number of a map whose targets all have two digits.
    targets = [{'id': f'c{n}', 'label': str(n), 'role': 'control', 'pixel': [700.+n, 700.], 'radiusPx': 20.} for n in range(31, 37)]
    assert labels({**sure, 2: {'mask': ('3', 96.)}})[2] == '3'
    assert labels({**sure, 2: {'mask': ('3', 96.)}}, targets)[2] is None
    assert labels({**sure, 2: {'mask': ('3', 96.), 'shades': ('33', 88.)}}, targets)[2] == '33'
