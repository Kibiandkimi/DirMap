import os
import shutil
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from dirmap import store
from dirmap import ocr as ocr_module
from dirmap.ocr import label_controls
from dirmap.vision import analyze, read_image


def test_empty_ocr_output_does_not_count_old_numbers_or_overwrite_teacher_labels(monkeypatch):
    monkeypatch.setenv('DIRMAP_TESSERACT', 'test-no-digits')
    monkeypatch.setattr('dirmap.ocr.subprocess.run', lambda *a, **k: SimpleNamespace(stdout='level\ttext\tconf\n'))
    controls = [
        {'id': 'auto', 'pixel': [20, 20], 'radiusPx': 6, 'label': '31', 'labelSource': 'tesseract', 'labelConfidence': .98, 'state': 'candidate'},
        {'id': 'manual', 'pixel': [50, 20], 'radiusPx': 6, 'label': '老师的编号', 'labelSource': 'manual', 'state': 'candidate'},
        {'id': 'accepted', 'pixel': [50, 50], 'radiusPx': 6, 'label': '40', 'labelSource': 'tesseract', 'state': 'accepted'},
    ]
    result = label_controls(np.zeros((80, 80), np.uint8), controls)
    assert result['recognized'] == 0 and result['preserved'] == 2
    assert controls[0]['labelSource'] == 'unread' and 'labelConfidence' not in controls[0]
    assert controls[1]['label'] == '老师的编号' and controls[2]['label'] == '40'


@pytest.mark.parametrize('label', ['6', '36'])
def test_confident_digit_fragment_uses_adjacent_printed_glyphs_without_inventing_a_prefix(label, monkeypatch):
    monkeypatch.setenv('DIRMAP_TESSERACT', 'test-partial-number')
    mask = np.zeros((220, 300), np.uint8)
    cv2.circle(mask, (100, 115), 23, 255, 2)
    digit = np.zeros_like(mask)
    cv2.putText(digit, '6', (154, 80), cv2.FONT_HERSHEY_SIMPLEX, 1., 255, 2)
    mask |= digit
    if label == '36':
        cv2.putText(mask, '3', (130, 80), cv2.FONT_HERSHEY_SIMPLEX, 1., 255, 2)
    y, x = np.nonzero(digit)
    box = [int(x.min()), int(y.min()), int(x.max()+1), int(y.max()+1)]
    def partial_global(image, *args, **kwargs):
        if image.shape == mask.shape:
            return [{'label': '6', 'confidence': 97., 'box': box,
                     'center': np.array([(box[0]+box[2])/2, (box[1]+box[3])/2])}]
        # A close crop resolves the full number, but the algorithm may only
        # request it when the extra printed glyph is actually present.
        return [{'label': '36', 'confidence': 96., 'box': [131, 58, 176, 82],
                 'center': np.array([153.5, 70.])}]
    monkeypatch.setattr(ocr_module, 'number_words', partial_global)
    controls = [{'id': 'c1', 'pixel': [100, 115], 'radiusPx': 23, 'label': '待核',
                 'labelSource': 'unread', 'state': 'candidate', 'role': 'control'}]
    label_controls(mask, controls)
    assert controls[0]['label'] == label


@pytest.mark.skipif(not (os.environ.get('DIRMAP_TESSERACT') or shutil.which('tesseract')), reason='Actual low-resolution OCR requires optional Tesseract')
def test_low_resolution_sheet_numbers_are_recovered_from_fresh_detections():
    image = read_image(store.get_asset('szu-2')['path'])
    result = analyze(image)
    assert all(c['label'].startswith('待核') for c in result['controls'] if c['role'] == 'control')
    ocr = label_controls(result['masks']['purple'], result['controls'], result['masks']['course_text'])
    assert ocr['recognized'] == 6 and ocr['preserved'] == 0
    assert sorted(c['label'] for c in result['controls'] if c['role'] == 'control') == [str(i) for i in range(31, 37)]


def test_two_targets_given_one_number_are_parted_by_a_second_reading_of_the_same_digits(monkeypatch):
    monkeypatch.setenv('DIRMAP_TESSERACT', 'test-two-readings')
    saturated, broad = np.zeros((300, 600), np.uint8), np.zeros((300, 600), np.uint8)
    for x in (100, 400):
        cv2.circle(saturated, (x, 150), 22, 255, 3); cv2.circle(broad, (x, 150), 22, 255, 3)
    broad[10:14, 10:14] = 255  # the two masks differ, so both are read

    def word(label, confidence, x):
        return {'label': label, 'confidence': confidence, 'box': [x+26, 110, x+60, 135], 'center': np.array([x+43., 122.5])}

    def read(mask, *args, **kwargs):
        if mask.shape != saturated.shape:
            return []
        # Compression fringes turn the first target's 5 into a 6 in the broad ink only.
        return [word('61', 93., 100), word('61', 97., 400)] if mask[10, 10] else [word('51', 88., 100), word('61', 96., 400)]
    monkeypatch.setattr(ocr_module, 'number_words', read)
    controls = [{'id': name, 'pixel': [x, 150], 'radiusPx': 22, 'label': '待核', 'labelSource': 'unread', 'state': 'candidate',
                 'role': 'control'} for name, x in (('a', 100), ('b', 400))]
    label_controls(broad, controls, saturated)
    assert [c['label'] for c in controls] == ['51', '61']
    assert not any(c.get('labelAmbiguous') for c in controls)
    # With nothing else read for either target the collision stays, flagged for the teacher.
    monkeypatch.setattr(ocr_module, 'number_words', lambda mask, *a, **k: [word('61', 93., 100), word('61', 97., 400)] if mask.shape == saturated.shape else [])
    for control in controls:
        control.update(label='待核', labelSource='unread')
    label_controls(broad, controls, saturated)
    assert [c['label'] for c in controls] == ['61', '61'] and all(c['labelAmbiguous'] for c in controls)


def test_a_neighbours_sure_number_does_not_stand_in_for_a_second_look_at_this_target(monkeypatch):
    monkeypatch.setenv('DIRMAP_TESSERACT', 'test-neighbour')
    mask = np.zeros((300, 400), np.uint8)
    cv2.circle(mask, (150, 120), 20, 255, 3); cv2.circle(mask, (150, 205), 20, 255, 3)
    cv2.putText(mask, '40', (105, 95), cv2.FONT_HERSHEY_SIMPLEX, .7, 255, 2)   # up and left of the first ring
    cv2.putText(mask, '32', (112, 180), cv2.FONT_HERSHEY_SIMPLEX, .7, 255, 2)  # the second ring's, within reach of the first

    def read(crop, executable, output, offset=(0, 0), scale=1, psm=11, smooth=0):
        if crop.shape == mask.shape:   # the pass over the whole sheet reads only the lower number
            return [{'label': '32', 'confidence': 96., 'box': [112, 163, 140, 181], 'center': np.array([126., 172.])}]
        x, y = offset
        if x <= 105 and y <= 80 and x+crop.shape[1] >= 133 and y+crop.shape[0] >= 96:
            return [{'label': '40', 'confidence': 93., 'box': [105, 78, 133, 96], 'center': np.array([119., 87.])}]
        return []
    monkeypatch.setattr(ocr_module, 'number_words', read)
    controls = [{'id': name, 'pixel': [150, y], 'radiusPx': 20, 'label': '待核', 'labelSource': 'unread', 'state': 'candidate',
                 'role': 'control'} for name, y in (('upper', 120), ('lower', 205))]
    label_controls(mask, controls)
    assert [c['label'] for c in controls] == ['40', '32']
