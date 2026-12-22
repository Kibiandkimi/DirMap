"""Optional Tesseract number recognition; uncertain labels stay reviewable."""

from concurrent.futures import ThreadPoolExecutor
import csv
import io
import os
import re
import shutil
import subprocess

import cv2
import numpy as np

from .symbols import course_ink_mask


def _ocr_workers():
    raw = os.environ.get('DIRMAP_OCR_WORKERS') or os.environ.get('DIRMAP_THREADS')
    cpus = os.cpu_count() or 2
    if raw:
        try:
            return max(1, min(16, int(raw)))
        except ValueError:
            pass
    return max(1, min(12, cpus))


def number_words(mask, executable, output=None, offset=(0, 0), scale=1, psm=11, smooth=0):
    if mask.size == 0 or not np.any(mask):
        return []
    border = 16
    crop = cv2.copyMakeBorder(255-mask, border, border, border, border, cv2.BORDER_CONSTANT, value=255)
    if scale != 1:
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    if smooth:
        crop = cv2.GaussianBlur(crop, (0, 0), smooth)
    ok, encoded = cv2.imencode('.png', crop)
    if not ok:
        return []
    env = {**os.environ, 'OMP_THREAD_LIMIT': '1'}
    try:
        process = subprocess.run([executable, 'stdin', 'stdout', '--psm', str(psm),
                                   '-c', 'tessedit_char_whitelist=0123456789-', 'tsv'],
                                  input=encoded.tobytes(), capture_output=True, timeout=8, env=env)
    except (OSError, subprocess.TimeoutExpired):
        return []
    words = []
    raw_out = process.stdout
    stdout = raw_out if isinstance(raw_out, str) else raw_out.decode('utf-8', errors='replace')
    for row in csv.DictReader(io.StringIO(stdout), delimiter='\t'):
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
    same_ink = text_ink is purple or np.array_equal(text_ink, purple)
    clean = text_ink.copy()
    broad_clean = clean if same_ink else purple.copy()
    course_strokes = course_ink_mask(purple, controls)
    not_course = cv2.bitwise_not(course_strokes)
    strokes_removed = cv2.bitwise_and(text_ink, not_course)
    broad_strokes_removed = strokes_removed if same_ink else cv2.bitwise_and(purple, not_course)
    for c in controls:
        center = tuple(np.rint(c['pixel']).astype(int))
        rad = round(c['radiusPx']*1.2)
        cv2.circle(clean, center, rad, 0, -1)
        if not same_ink:
            cv2.circle(broad_clean, center, rad, 0, -1)

    def recognize(mask, offset=(0, 0), scale=1, psm=11):
        return number_words(mask, executable, None, offset, scale, psm)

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

    normal = [c for c in controls if c.get('role', 'control') == 'control']
    workers = _ocr_workers()
    if same_ink or workers == 1:
        global_words = recognize(clean)
        if not same_ink:
            global_words += recognize(broad_clean)
    else:
        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(recognize, clean)
            f2 = pool.submit(recognize, broad_clean)
            global_words = f1.result()+f2.result()

    fallback_masks = (text_ink, strokes_removed) if same_ink else (text_ink, strokes_removed, purple, broad_strokes_removed)
    stroke_masks = (strokes_removed,) if same_ink else (strokes_removed, broad_strokes_removed)

    def read_one(control):
        point, radius = np.asarray(control['pixel']), control['radiusPx']
        words = global_words.copy()
        seen_crops = set()

        def recognize_unique(mask_crop, offset=(0, 0), scale=1, psm=11):
            key = (offset, round(float(scale), 2), psm, mask_crop.shape, mask_crop.tobytes())
            if key in seen_crops:
                return []
            seen_crops.add(key)
            return recognize(mask_crop, offset, scale, psm)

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
            for mask in stroke_masks:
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
                        words += [word for word in recognize_unique(mask[top:bottom, left:right], (left, top),
                                  scale=max(2, 48/h), psm=7) if len(word['label']) > 1 and word['confidence'] >= 85]
        if not any(word['confidence'] > 90 for word in nearby):
            for factor in (3, 4.5):
                x0, y0 = np.maximum(0, np.floor(point-radius*factor).astype(int))
                x1, y1 = np.minimum([width, height], np.ceil(point+radius*factor).astype(int))
                words += recognize_unique(clean[y0:y1, x0:x1], (x0, y0), scale=2)
            x0, y0 = np.maximum(0, np.floor(point+[radius*.35, -radius*3.6]).astype(int))
            x1, y1 = np.minimum([width, height], np.ceil(point+[radius*3.2, -radius*.35]).astype(int))
            if x1 > x0 and y1 > y0:
                words += recognize_unique(clean[y0:y1, x0:x1], (x0, y0), scale=3, psm=7)
            # A numeral often touches a circle. Erasing the whole disk
            # destroys that numeral, so retry actual glyph rows from the
            # original ink and a stroke-only mask, keeping full geometry.
            for mask in fallback_masks:
                if x1 > x0 and y1 > y0:
                    words += recognize_unique(mask[y0:y1, x0:x1], (x0, y0), scale=4, psm=7)
                    # An upper crop can contain a second row of unrelated
                    # hatching. Sparse-text mode plus a small opening
                    # separates the digits from circle remnants/JPEG ink.
                    opened = cv2.morphologyEx(mask[y0:y1, x0:x1], cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
                    words += recognize_unique(opened, (x0, y0), scale=4, psm=11)
                for left, top, right, bottom in glyph_rows(mask, point, radius):
                    words += recognize_unique(mask[top:bottom, left:right], (left, top), scale=max(2, 48/(bottom-top)), psm=7)
            if shades is not None and not any(word['confidence'] > 90 and own(word) for word in words):
                # Digits some sixteen pixels tall on a recompressed copy
                # are ragged once cut to a mask. Their shades of ink,
                # enlarged and smoothed, keep the strokes: read the rows
                # of glyphs nearest this ring from those instead.
                seen_shade = set()
                for mask in stroke_masks:
                    for left, top, right, bottom in glyph_rows(mask, point, radius)[:3]:
                        box_key = (left, top, right, bottom)
                        if box_key in seen_shade:
                            continue
                        seen_shade.add(box_key)
                        l0, t0 = max(0, left-3), max(0, top-3)
                        words += number_words(shades[t0:bottom+3, l0:right+3], executable, None, (l0, t0),
                                              scale=64/max(1, bottom-t0-3), psm=7, smooth=1.2)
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
        return control['id'], options

    eligible_controls = [c for c in controls if c['id'] in eligible]
    # Flatten OCR crops across all eligible controls into one shared worker pool
    # so one difficult control with 15 fallback crops never stalls the pipeline.
    if workers > 1 and eligible_controls:
        def _own_for(control, point, radius, word):
            return (np.linalg.norm(word['center']-point) < radius*4.8 and
                    min(normal, key=lambda c: np.linalg.norm(word['center']-c['pixel'])/c['radiusPx'])['id'] == control['id'])

        crop_jobs = {}  # key -> (mask_crop, offset, scale, psm, smooth)
        per_control_phase1 = {}  # cid -> list of (key, filter_mode)
        for control in eligible_controls:
            cid = control['id']
            point, radius = np.asarray(control['pixel']), control['radiusPx']
            nearby = [word for word in global_words if _own_for(control, point, radius, word)]
            seen_local = set()
            refs = []

            def enqueue(mask_crop, offset=(0, 0), scale=1, psm=11, smooth=0, mode='all'):
                if mask_crop.size == 0 or not np.any(mask_crop):
                    return
                key = (offset, round(float(scale), 2), psm, round(float(smooth), 2), mask_crop.shape, mask_crop.tobytes())
                if key in seen_local:
                    return
                seen_local.add(key)
                if key not in crop_jobs:
                    crop_jobs[key] = (mask_crop, offset, scale, psm, smooth)
                refs.append((key, mode))

            single = [word for word in nearby if len(word['label']) == 1 and word['confidence'] > 90]
            if single:
                for mask in stroke_masks:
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
                            enqueue(mask[top:bottom, left:right], (left, top), scale=max(2, 48/h), psm=7, mode='multi85')
            needs_fallback = not any(word['confidence'] > 90 for word in nearby)
            if needs_fallback:
                for factor in (3, 4.5):
                    x0, y0 = np.maximum(0, np.floor(point-radius*factor).astype(int))
                    x1, y1 = np.minimum([width, height], np.ceil(point+radius*factor).astype(int))
                    enqueue(clean[y0:y1, x0:x1], (x0, y0), scale=2)
                x0, y0 = np.maximum(0, np.floor(point+[radius*.35, -radius*3.6]).astype(int))
                x1, y1 = np.minimum([width, height], np.ceil(point+[radius*3.2, -radius*.35]).astype(int))
                if x1 > x0 and y1 > y0:
                    enqueue(clean[y0:y1, x0:x1], (x0, y0), scale=3, psm=7)
                for mask in fallback_masks:
                    if x1 > x0 and y1 > y0:
                        enqueue(mask[y0:y1, x0:x1], (x0, y0), scale=4, psm=7)
                        opened = cv2.morphologyEx(mask[y0:y1, x0:x1], cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
                        enqueue(opened, (x0, y0), scale=4, psm=11)
                    for left, top, right, bottom in glyph_rows(mask, point, radius):
                        enqueue(mask[top:bottom, left:right], (left, top), scale=max(2, 48/(bottom-top)), psm=7)
            per_control_phase1[cid] = (refs, needs_fallback)

        def _run_job(item):
            key, (mask_crop, offset, scale, psm, smooth) = item
            return key, number_words(mask_crop, executable, None, offset, scale, psm, smooth)

        phase1_words = {}
        if crop_jobs:
            with ThreadPoolExecutor(max_workers=min(workers, len(crop_jobs))) as pool:
                for key, found in pool.map(_run_job, crop_jobs.items()):
                    phase1_words[key] = found

        # Phase 2: shades fallback only for controls still lacking a >90 reading.
        shade_jobs = {}
        per_control_shade = {}
        per_control_words = {}
        for control in eligible_controls:
            cid = control['id']
            point, radius = np.asarray(control['pixel']), control['radiusPx']
            refs, needs_fallback = per_control_phase1[cid]
            words = global_words.copy()
            for key, mode in refs:
                found = phase1_words.get(key, ())
                if mode == 'multi85':
                    words += [w for w in found if len(w['label']) > 1 and w['confidence'] >= 85]
                else:
                    words += found
            per_control_words[cid] = words
            if needs_fallback and shades is not None and not any(w['confidence'] > 90 and _own_for(control, point, radius, w) for w in words):
                seen_shade = set()
                srefs = []
                for mask in stroke_masks:
                    for left, top, right, bottom in glyph_rows(mask, point, radius)[:3]:
                        box_key = (left, top, right, bottom)
                        if box_key in seen_shade:
                            continue
                        seen_shade.add(box_key)
                        l0, t0 = max(0, left-3), max(0, top-3)
                        crop = shades[t0:bottom+3, l0:right+3]
                        scale = 64/max(1, bottom-t0-3)
                        skey = ('shade', l0, t0, right+3, bottom+3, round(float(scale), 3))
                        if skey not in shade_jobs:
                            shade_jobs[skey] = (crop, (l0, t0), scale, 7, 1.2)
                        srefs.append(skey)
                if srefs:
                    per_control_shade[cid] = srefs

        if shade_jobs:
            with ThreadPoolExecutor(max_workers=min(workers, len(shade_jobs))) as pool:
                shade_out = dict(pool.map(_run_job, shade_jobs.items()))
            for cid, srefs in per_control_shade.items():
                for skey in srefs:
                    per_control_words[cid] += shade_out.get(skey, ())

        results = []
        for control in eligible_controls:
            cid = control['id']
            point, radius = np.asarray(control['pixel']), control['radiusPx']
            options = []
            for word in per_control_words[cid]:
                dist = np.linalg.norm(word['center']-point)
                if dist > radius*4.8 or not _own_for(control, point, radius, word):
                    continue
                score = (100-word['confidence'])/8+dist/max(1, radius)
                options.append((score, word['label'], word['confidence'], word['box']))
            if any(len(option[1]) > 1 for option in options):
                options = [option for option in options if len(option[1]) > 1]
            results.append((cid, options))
    else:
        results = [read_one(c) for c in eligible_controls]
    readings = {}
    by_id = {c['id']: c for c in eligible_controls}
    for cid, options in results:
        if options:
            _, label, confidence, box = min(options)
            by_id[cid].update(label=label, labelSource='tesseract', labelConfidence=round(confidence/100, 3), labelPixelBox=box)
            readings[cid] = options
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
