"""Optional Tesseract number recognition; uncertain labels stay reviewable."""

import csv
import io
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

import cv2
import numpy as np

from .symbols import course_ink_mask


def number_words(mask, executable, output, offset=(0, 0), scale=1, psm=11, smooth=0):
    border = 16
    crop = cv2.copyMakeBorder(255-mask, border, border, border, border, cv2.BORDER_CONSTANT, value=255)
    if scale != 1:
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    if smooth:
        crop = cv2.GaussianBlur(crop, (0, 0), smooth)
    cv2.imwrite(str(output), crop)
    try:
        process = subprocess.run([executable, str(output), 'stdout', '--psm', str(psm),
                                   '-c', 'tessedit_char_whitelist=0123456789-', 'tsv'],
                                  capture_output=True, text=True, timeout=8)
    except (OSError, subprocess.TimeoutExpired):
        return []
    words = []
    for row in csv.DictReader(io.StringIO(process.stdout), delimiter='\t'):
        text = row.get('text', '').strip()
        confidence = float(row.get('conf', -1))
        label = re.fullmatch(r'(?:[1-9]-)?([1-9]\d{0,2})', text)
        # Course maps number controls 1, 2, 3...; a lone digit is
        # also what a stroke fragment reads as, so it needs more.
        if not label or confidence < (80 if len(label.group(1)) == 1 else 65):
            continue
        center = np.array([offset[0]-border+(int(row['left'])+int(row['width'])/2)/scale,
                           offset[1]-border+(int(row['top'])+int(row['height'])/2)/scale])
        box = [offset[0]-border+int(row['left'])/scale, offset[1]-border+int(row['top'])/scale,
               offset[0]-border+(int(row['left'])+int(row['width']))/scale,
               offset[1]-border+(int(row['top'])+int(row['height']))/scale]
        words.append({'label': label.group(1), 'confidence': confidence, 'center': center, 'box': box})
    return words

def label_controls(purple, controls, text_ink=None, shades=None):
    executable = os.environ.get('DIRMAP_TESSERACT') or shutil.which('tesseract')
    if not executable or not controls:
        return {'available': bool(executable), 'recognized': 0, 'method': 'tesseract_global_and_digit_crops'}
    eligible = {c['id'] for c in controls if c.get('role', 'control') == 'control' and c.get('state') != 'accepted'
                and c.get('labelSource') in ('unread', 'tesseract')}
    # A fresh OCR pass must not count labels left over from an earlier run.
    # Explicit teacher labels and accepted targets are kept separately.
    for index, control in enumerate(controls):
        if control['id'] in eligible:
            control.update(label=f'待核{index+1}', labelSource='unread')
            control.pop('labelConfidence', None)
            control.pop('labelPixelBox', None)
            control.pop('labelAmbiguous', None)
    height, width = purple.shape
    # Saturated course text separates bold numbers from pale restriction
    # hatching. Keep the broad purple mask for terrain and circle detection.
    text_ink = purple if text_ink is None else text_ink
    clean = text_ink.copy()
    broad_clean = purple.copy()
    strokes_removed = cv2.bitwise_and(text_ink, cv2.bitwise_not(course_ink_mask(purple, controls)))
    broad_strokes_removed = cv2.bitwise_and(purple, cv2.bitwise_not(course_ink_mask(purple, controls)))
    for c in controls:
        cv2.circle(clean, tuple(np.rint(c['pixel']).astype(int)), round(c['radiusPx']*1.2), 0, -1)
        cv2.circle(broad_clean, tuple(np.rint(c['pixel']).astype(int)), round(c['radiusPx']*1.2), 0, -1)
    with tempfile.TemporaryDirectory(prefix='dirmap-ocr-') as temporary:
        output = Path(temporary)/'numbers.png'

        def recognize(mask, offset=(0, 0), scale=1, psm=11):
            return number_words(mask, executable, output, offset, scale, psm)

        def glyph_rows(mask, point, radius):
            x0, y0 = np.maximum(0, np.floor(point-radius*5).astype(int))
            x1, y1 = np.minimum([width, height], np.ceil(point+radius*5).astype(int))
            crop = mask[y0:y1, x0:x1]
            _, _, stats, _ = cv2.connectedComponentsWithStats((crop > 0).astype(np.uint8), connectivity=8)
            glyphs = [s[:4] for s in stats[1:] if radius*.25 <= s[3] <= radius*1.8
                      and radius*.06 <= s[2] <= radius*2 and s[4] >= max(4, radius*radius*.035)]
            rows, used = [], set()
            for i, box in sorted(enumerate(glyphs), key=lambda item: item[1][0]):
                if i in used:
                    continue
                x, y, w, h = box
                row = [box]; used.add(i)
                right = x+w
                for j, other in sorted(enumerate(glyphs), key=lambda item: item[1][0]):
                    xx, yy, ww, hh = other
                    if j in used or not 0 <= xx-right <= max(h, hh)*.7:
                        continue
                    if abs(yy+hh/2-y-h/2) > max(h, hh)*.35 or not .55 <= hh/h <= 1.8:
                        continue
                    row.append(other); used.add(j); right = xx+ww
                left, top = np.min(np.array(row)[:, :2], axis=0)
                right, bottom = np.max(np.array(row)[:, :2]+np.array(row)[:, 2:], axis=0)
                if .45 <= (right-left)/max(1, bottom-top) <= 4:
                    rows.append((int(left+x0), int(top+y0), int(right+x0), int(bottom+y0)))
            rows.sort(key=lambda b: np.linalg.norm(np.array([(b[0]+b[2])/2, (b[1]+b[3])/2])-point))
            return rows[:8]

        readings = {}
        normal = [c for c in controls if c.get('role', 'control') == 'control']
        global_words = recognize(clean)
        if not np.array_equal(clean, broad_clean):
            global_words += recognize(broad_clean)
        for control in controls:
            if control['id'] not in eligible:
                continue
            point, radius = np.asarray(control['pixel']), control['radiusPx']
            words = global_words.copy()

            def own(word):
                # Within reach of this ring and nearer to it than to any other.
                # The sure number of a neighbouring target is not a reading
                # of this one: counting it left this target's own number,
                # where the first pass missed it, without a second look.
                return (np.linalg.norm(word['center']-point) < radius*4.8 and
                        min(normal, key=lambda c: np.linalg.norm(word['center']-c['pixel'])/c['radiusPx'])['id'] == control['id'])
            nearby = [word for word in words if own(word)]
            # A confident single digit can still be only the visible end of
            # a number. If separate, aligned glyph ink extends its box, read
            # that complete row before trusting the fragment. Removing just
            # circle strokes keeps this evidence, unlike erasing the disk.
            single = [word for word in nearby if len(word['label']) == 1 and word['confidence'] > 90]
            if single:
                for mask in (strokes_removed, broad_strokes_removed):
                    for left, top, right, bottom in glyph_rows(mask, point, radius):
                        h = bottom-top
                        supported = False
                        for word in single:
                            a, b, c, d = word['box']; wh = d-b
                            overlap = min(bottom, d)-max(top, b)
                            if (.7*wh <= h <= wh*1.4 and overlap >= wh*.7
                                    and left <= word['center'][0] <= right
                                    and right-left >= c-a+wh*.3
                                    and (left < a-wh*.2 or right > c+wh*.2)):
                                supported = True; break
                        if supported:
                            words += [word for word in recognize(mask[top:bottom, left:right], (left, top),
                                      scale=max(2, 48/h), psm=7) if len(word['label']) > 1 and word['confidence'] >= 85]
            if not any(word['confidence'] > 90 for word in nearby):
                for factor in (3, 4.5):
                    x0, y0 = np.maximum(0, np.floor(point-radius*factor).astype(int))
                    x1, y1 = np.minimum([width, height], np.ceil(point+radius*factor).astype(int))
                    words += recognize(clean[y0:y1, x0:x1], (x0, y0), scale=2)
                x0, y0 = np.maximum(0, np.floor(point+[radius*.35, -radius*3.6]).astype(int))
                x1, y1 = np.minimum([width, height], np.ceil(point+[radius*3.2, -radius*.35]).astype(int))
                if x1 > x0 and y1 > y0:
                    words += recognize(clean[y0:y1, x0:x1], (x0, y0), scale=3, psm=7)
                # A numeral often touches a circle. Erasing the whole disk
                # destroys that numeral, so retry actual glyph rows from the
                # original ink and a stroke-only mask, keeping full geometry.
                for mask in (text_ink, strokes_removed, purple, broad_strokes_removed):
                    if x1 > x0 and y1 > y0:
                        words += recognize(mask[y0:y1, x0:x1], (x0, y0), scale=4, psm=7)
                        # An upper crop can contain a second row of unrelated
                        # hatching. Sparse-text mode plus a small opening
                        # separates the digits from circle remnants/JPEG ink.
                        opened = cv2.morphologyEx(mask[y0:y1, x0:x1], cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
                        words += recognize(opened, (x0, y0), scale=4, psm=11)
                    for left, top, right, bottom in glyph_rows(mask, point, radius):
                        words += recognize(mask[top:bottom, left:right], (left, top), scale=max(2, 48/(bottom-top)), psm=7)
                if shades is not None and not any(word['confidence'] > 90 and own(word) for word in words):
                    # Digits some sixteen pixels tall on a recompressed copy
                    # are ragged once cut to a mask. Their shades of ink,
                    # enlarged and smoothed, keep the strokes: read the rows
                    # of glyphs nearest this ring from those instead.
                    for mask in (strokes_removed, broad_strokes_removed):
                        for left, top, right, bottom in glyph_rows(mask, point, radius)[:3]:
                            left, top = max(0, left-3), max(0, top-3)
                            words += number_words(shades[top:bottom+3, left:right+3], executable, output, (left, top),
                                                  scale=64/max(1, bottom-top-3), psm=7, smooth=1.2)
            options = []
            for word in words:
                dist = np.linalg.norm(word['center']-point)
                if dist > radius*4.8 or not own(word):
                    continue
                score = (100-word['confidence'])/8+dist/max(1, radius)
                options.append((score, word['label'], word['confidence'], word['box']))
            # A lone digit beside a longer number is a fragment of it.
            if any(len(option[1]) > 1 for option in options):
                options = [option for option in options if len(option[1]) > 1]
            if options:
                _, label, confidence, box = min(options)
                control.update(label=label, labelSource='tesseract', labelConfidence=round(confidence/100, 3), labelPixelBox=box)
                readings[control['id']] = options
    # A number is printed once on a map. Compression can make the broad ink
    # of a 5 read as a 6 with more confidence than the clean reading: where
    # two targets end up with one number, a target whose own digits were also
    # read as a number no target has takes that reading. The less certain
    # target goes first, and a number only one target claims is never moved.
    taken = {c['label'] for c in controls}
    for control in sorted((c for c in controls if c['id'] in readings), key=lambda c: c['labelConfidence']):
        label, place = control['label'], control['labelPixelBox']
        if sum(c['label'] == label for c in controls) < 2:
            continue
        spare = [option for option in readings[control['id']] if option[1] not in taken
                 and min(place[2], option[3][2])-max(place[0], option[3][0]) > .5*(place[2]-place[0])
                 and min(place[3], option[3][3])-max(place[1], option[3][1]) > .5*(place[3]-place[1])]
        if spare:
            _, label, confidence, box = min(spare)
            control.update(label=label, labelConfidence=round(confidence/100, 3), labelPixelBox=box)
            taken.add(label)
    counts = {}
    for c in controls:
        counts[c['label']] = counts.get(c['label'], 0)+1
    for c in controls:
        if counts[c['label']] > 1:
            c['labelAmbiguous'] = True
    return {'available': True, 'recognized': sum(c.get('labelSource') == 'tesseract' and c['id'] in eligible for c in controls),
            'preserved': sum(c.get('role', 'control') == 'control' and c['id'] not in eligible for c in controls),
            'method': 'tesseract_global_and_digit_crops'}
