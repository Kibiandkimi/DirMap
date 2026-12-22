"""Separate photographic control cards from the cartographic part of a sheet.

Pictures have continuous colour texture inside rectangular panels; map fill,
letters and contour strokes do not. Gutters can be white or course-coloured.
All boxes are returned in the working-image pixel frame, without changing it.
"""
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
import os
from pathlib import Path
import shutil
import tempfile
import zipfile

from .ocr import _ocr_workers, number_words


def _course_hue(image, controls, scale=1.):
    colours = []
    angles = np.arange(128)*2*np.pi/128
    directions = np.column_stack((np.cos(angles), np.sin(angles)))
    for control in controls:
        pixels = (np.asarray(control['pixel'])+directions*control['radiusPx'])*scale
        x, y = np.rint(pixels).astype(int).T
        keep = (x >= 0) & (x < image.shape[1]) & (y >= 0) & (y < image.shape[0])
        colours.extend(image[y[keep], x[keep]].tolist())
    if not colours:
        return None
    values = cv2.cvtColor(np.asarray(colours, np.uint8).reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3)
    keep = (values[:, 0] >= 120) & (values[:, 0] <= 175) & (values[:, 1] >= 100) & (values[:, 2] >= 100)
    return float(np.median(values[keep, 0])) if keep.sum() >= 32 else None


def _texture(image):
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    step = 24
    ny, nx = lab.shape[0]//step, lab.shape[1]//step
    if ny == 0 or nx == 0:
        return 0.
    q = (lab[:ny*step, :nx*step] >> 4).astype(np.int32)
    codes = (q[:, :, 0] << 8) | (q[:, :, 1] << 4) | q[:, :, 2]
    blocks = codes.reshape(ny, step, nx, step).transpose(0, 2, 1, 3).reshape(ny*nx, step*step)
    blocks = np.sort(blocks, axis=1)
    n_pix = float(step*step)
    scores = np.empty(len(blocks), dtype=np.float64)
    for i, row in enumerate(blocks):
        changes = np.flatnonzero(row[1:] != row[:-1])+1
        counts = np.diff(np.concatenate(([0], changes, [step*step])))
        p = counts/n_pix
        scores[i] = -float(np.sum(p*np.log2(p)))
    return float(np.median(scores))


def _adjacent_panels(candidates):
    photos = []
    for candidate in candidates:
        x0, y0, x1, y1 = candidate['box']
        peers = [p for p in candidates if .72 < (p['box'][2]-p['box'][0])/(x1-x0) < 1.4
                 and .65 < (p['box'][3]-p['box'][1])/(y1-y0) < 1.55]
        if sum(p['texture'] >= 2.8 for p in peers) >= 3:
            photos.append(candidate)
    groups, remaining = [], set(range(len(photos)))
    while remaining:
        group, pending = [], [remaining.pop()]
        while pending:
            index = pending.pop(); group.append(index)
            a = photos[index]['box']; aw, ah = a[2]-a[0], a[3]-a[1]
            for other in list(remaining):
                b = photos[other]['box']; bw, bh = b[2]-b[0], b[3]-b[1]
                overlap_x = min(a[2], b[2])-max(a[0], b[0])
                overlap_y = min(a[3], b[3])-max(a[1], b[1])
                across = overlap_y >= .65*min(ah, bh) and -max(12, min(aw, bw)*.16) <= overlap_x <= 0
                down = overlap_x >= .65*min(aw, bw) and -max(12, min(ah, bh)*.16) <= overlap_y <= 0
                if (across or down) and .7 < aw/bw < 1.4 and .65 < ah/bh < 1.55:
                    remaining.remove(other); pending.append(other)
        if len(group) >= 3 and sum(photos[i]['texture'] >= 2.8 for i in group) >= 2:
            groups.extend(group)
    return [photos[i] for i in groups]


def _split_joined_panels(candidates, separator, purple, image):
    """Recover faint gutters only with repeated card sizes and separate labels.

    JPEG blending can join two cards into one wide component. Do not lower
    the general gutter threshold: a panoramic photograph or a white sign
    within it should stay whole. Each proposed child needs its own small
    course-coloured number in the lower corner as well as photo texture.
    """
    def has_number(box):
        x0, y0, x1, y1 = box; w, h = x1-x0, y1-y0
        crop = purple[y0+round(h*.55):y1, x0+round(w*.35):x1].astype(np.uint8)
        _, _, stats, _ = cv2.connectedComponentsWithStats(crop, 8)
        glyphs = [s for s in stats[1:] if h*.07 < s[3] < h*.35 and .1 < s[2]/s[3] < 1.2 and s[4] > s[3]*s[3]*.07]
        return any(-a[3]*.15 <= b[0]-a[0]-a[2] <= a[3]*.75 and
                   abs(b[1]+b[3]/2-a[1]-a[3]/2) < a[3]*.3 and .8 < b[3]/a[3] < 1.25
                   for a in glyphs for b in glyphs if a is not b)

    result = []
    for candidate in candidates:
        x0, y0, x1, y1 = candidate['box']; w, h = x1-x0, y1-y0
        widths = [p['box'][2]-p['box'][0] for p in candidates if p['texture'] >= 2.8
                  and .8 < (p['box'][3]-p['box'][1])/h < 1.25
                  and .27 < (p['box'][2]-p['box'][0])/w < .65]
        if len(widths) < 3:
            result.append(candidate); continue
        typical = max(widths, key=lambda width: sum(.85 < other/width < 1.18 for other in widths))
        peers = [width for width in widths if .85 < width/typical < 1.18]
        count = round(w/float(np.median(peers)))
        if len(peers) < 3 or count not in (2, 3) or abs(w/count-np.median(peers)) > np.median(peers)*.16:
            result.append(candidate); continue
        values = separator[y0:y1, x0:x1].mean(axis=0)
        cuts = [0]
        for i in range(1, count):
            expected = w*i/count
            positions = np.arange(max(cuts[-1]+1, round(expected-w/count*.1)), min(w, round(expected+w/count*.1)+1))
            chosen = int(positions[np.argmax(values[positions]-np.abs(positions-expected)*.002)])
            if values[chosen] < .5:
                break
            cuts.append(chosen)
        if len(cuts) != count:
            result.append(candidate); continue
        cuts.append(w)
        children = []
        for left, right in zip(cuts[:-1], cuts[1:]):
            box = [x0+left, y0, x0+right, y1]
            texture = _texture(image[y0:y1, box[0]:box[2]])
            if texture < 1.3 or not has_number(box):
                break
            children.append({'box': box, 'texture': texture})
        result.extend(children if len(children) == count else [candidate])
    return result


def _restore_cut_edges(photos, separator, purple, limit=.3):
    """Give back the pale margin of a card that was mistaken for its gutter.

    Sky, a white wall or a road marking at the rim of a photograph looks like
    paper, so the card comes out short and its printed number can be cut off.
    The album's own card size bounds the repair. A course-coloured frame rule
    is direct evidence of the edge; without one, an edge shared with other
    cards of the same row or column is used. Otherwise the box is left alone.
    `limit` is the largest share of a card that may have been lost this way.
    """
    for photo in photos:
        box = photo['box']
        for axis in (0, 1):
            across = 1-axis
            extent = box[across+2]-box[across]
            peers = [p['box'] for p in photos if p is not photo
                     and .8 < (p['box'][across+2]-p['box'][across])/extent < 1.25]
            if len(peers) < 3:
                continue
            typical = float(np.median([p[axis+2]-p[axis] for p in peers]))
            slack = typical*.04
            for side in (axis, axis+2):
                reach = typical-(box[axis+2]-box[axis])
                if not slack < reach < typical*limit:
                    break
                sign = -1 if side == axis else 1
                limit = separator.shape[across]
                found = None
                for offset in range(1, int(reach+slack)+1):
                    position = box[side]+sign*offset-(side != axis)
                    if not 0 <= position < limit:
                        break
                    line = purple[position, box[0]:box[2]] if axis else purple[box[1]:box[3], position]
                    if line.mean() >= .8:
                        found = box[side]+sign*(offset-1)
                        break
                if found is None:
                    aligned = [p[side] for p in peers if slack < sign*(p[side]-box[side]) <= reach+slack
                               and abs(p[axis+2]-p[axis]-typical) < slack]
                    found = min(aligned, key=lambda value: abs(value-box[side])) if aligned else None
                if found is not None:
                    box[side] = int(found)
    return photos


def photo_regions(image):
    height, width = image.shape[:2]
    scale = min(1., 1920/max(width, height))
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else image
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    b, g, r = (a.astype(np.int16) for a in cv2.split(small))
    white = (hsv[:, :, 1] < 35) & (hsv[:, :, 2] > 208)
    purple = (r-g > 22) & (b-g > 18) & (r > 85) & (b > 75)
    separator = white | purple
    contours, _ = cv2.findContours((~separator).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    minimum = max(40, min(small.shape[:2])*.046)

    def split(box):
        x, y, w, h = box
        area = separator[y:y+h, x:x+w]
        candidates = []
        for axis, values in ((0, area.mean(axis=1)), (1, area.mean(axis=0))):
            margin = int(minimum)
            if len(values) <= 2*margin:
                continue
            index = int(np.argmax(values[margin:-margin]))+margin
            if values[index] >= .74:
                candidates.append((float(values[index]), axis, index))
        if not candidates:
            return [box]
        _, axis, index = max(candidates)
        children = ((x, y, w, index), (x, y+index+1, w, h-index-1)) if axis == 0 else (
            (x, y, index, h), (x+index+1, y, w-index-1, h))
        return [part for child in children for part in split(child)]

    candidates = []
    for contour in contours:
        box = tuple(int(v) for v in cv2.boundingRect(contour))
        x, y, w, h = box
        if min(w, h) < minimum or cv2.contourArea(contour) < w*h*.58:
            continue
        for bx, by, bw, bh in split(box):
            if not .55 < bw/bh < 2.6 or bw*bh > small.shape[0]*small.shape[1]*.09:
                continue
            # Cutting a large component along its gutters also leaves pieces
            # that are paper with lettering on it. On a compressed copy the
            # fringes of that lettering are as varied as a photograph.
            if separator[by:by+bh, bx:bx+bw].mean() > .65:
                continue
            texture = _texture(small[by:by+bh, bx:bx+bw])
            if texture < 1.3:
                continue
            candidates.append({'box': [bx, by, bx+bw, by+bh], 'texture': texture})
    # Fragmented white signs can produce overlapping parent/child rectangles.
    distinct = []
    for candidate in sorted(candidates, key=lambda p: -(p['box'][2]-p['box'][0])*(p['box'][3]-p['box'][1])):
        x0, y0, x1, y1 = candidate['box']
        if any(max(0, min(x1, p['box'][2])-max(x0, p['box'][0])) *
               max(0, min(y1, p['box'][3])-max(y0, p['box'][1])) >
               .65*(x1-x0)*(y1-y0) for p in distinct):
            continue
        distinct.append(candidate)
    candidates = distinct
    # A solitary textured building or hill is not enough to identify an album.
    # Repeated panel sizes provide independent layout evidence.
    # A map also contains textured rectangles (courts, hatching, roofs).
    # Cards must form an adjacent album, not just have similar sizes at
    # unrelated places on the page.
    photos = _adjacent_panels(candidates)
    if not photos:
        photos = _adjacent_panels(_split_joined_panels(candidates, separator, purple, small))
    photos = _restore_cut_edges(photos, separator, purple)
    # Low-texture signs and adjoining cards may have no closed nonwhite
    # component. Recover cells only in an observed repeated panel layout,
    # with straight gutters on all sides and photographic content inside.
    for seed in list(photos):
        x0, y0, x1, y1 = seed['box']
        w, h = x1-x0, y1-y0
        peers = [p for p in photos if .8 < (p['box'][2]-p['box'][0])/w < 1.25
                 and .8 < (p['box'][3]-p['box'][1])/h < 1.25
                 and abs(p['box'][0]-x0) < w*4.2 and abs(p['box'][1]-y0) < h*8]
        if len(peers) < 4:
            continue

        def intervals(axis, tolerance):
            groups = []
            for p in sorted(peers, key=lambda p: p['box'][axis]):
                start, end = p['box'][axis], p['box'][axis+2]
                group = next((g for g in groups if abs(np.median([q[0] for q in g])-start) < tolerance), None)
                if group is None:
                    groups.append([(start, end)])
                else:
                    group.append((start, end))
            return [(int(round(np.median([q[0] for q in g]))), max(q[1] for q in g)) for g in groups]

        for left, right in intervals(0, w*.18):
            for top, bottom in intervals(1, h*.18):
                if any(abs((p['box'][0]+p['box'][2]-left-right)/2) < w*.4 and
                       abs((p['box'][1]+p['box'][3]-top-bottom)/2) < h*.4 for p in photos):
                    continue
                if not (0 <= left < right <= small.shape[1] and 0 <= top < bottom <= small.shape[0]):
                    continue
                pad = max(4, round(min(w, h)*.06))
                edges = [separator[max(0, top-pad):min(small.shape[0], top+pad+1), left:right].mean(axis=1).max(),
                         separator[max(0, bottom-pad):min(small.shape[0], bottom+pad+1), left:right].mean(axis=1).max(),
                         separator[top:bottom, max(0, left-pad):min(small.shape[1], left+pad+1)].mean(axis=0).max(),
                         separator[top:bottom, max(0, right-pad):min(small.shape[1], right+pad+1)].mean(axis=0).max()]
                gutters = (min(edges) >= .58 and np.mean(edges) >= .8) or (
                    min(sorted(edges)[1:]) >= .9 and np.mean(sorted(edges)[1:]) >= .95)
                texture = _texture(small[top:bottom, left:right])
                gutters |= min(edges) >= .35 and np.mean(edges) >= .75 and texture >= 2.8
                if not gutters or separator[top:bottom, left:right].mean() > .65:
                    continue
                if texture >= 1.1 or (min(edges) >= .95 and separator[top:bottom, left:right].mean() < .25):
                    photos.append({'box': [left, top, right, bottom], 'texture': texture, 'layoutRecovered': True})
    photos = [{'pixelBox': [int(round(v/scale)) for v in p['box']],
               'confidence': round(min(.98, .76+max(0, p['texture']-2.8)*.12), 3),
               'layoutRecovered': p.get('layoutRecovered', False)} for p in photos]
    photos.sort(key=lambda p: (p['pixelBox'][1], p['pixelBox'][0]))
    for index, photo in enumerate(photos):
        photo.update(id=f'photo-{index+1}', label=None, labelSource='unread')
    return photos


def cartographic_image(image, photos):
    """Mask photo pixels for recognition, retaining the original coordinate frame."""
    if not photos:
        return image
    result = image.copy()
    mask = photograph_mask(image.shape, photos)
    result[cv2.dilate(mask, np.ones((5, 5), np.uint8)) > 0] = 255
    return result


def fill_panel_gaps(image, photos, controls=()):
    """Fill interior album gaps after card labels have supplied more panels.

    Two observed row/column steps establish a pitch. Only gaps bracketed by
    actual photographs are considered; blank paper and cartography still
    need independent photographic texture and at least three frame edges.
    """
    if len(photos) < 4:
        return photos
    factor = min(1., 1920/max(image.shape[:2]))
    small = cv2.resize(image, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA) if factor < 1 else image
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    b, g, r = (v.astype(np.int16) for v in cv2.split(small))
    purple = (r-g > 22) & (b-g > 18) & (r > 85) & (b > 75)
    separator = purple | ((hsv[:, :, 1] < 35) & (hsv[:, :, 2] > 208))
    boxes = [np.asarray(p['pixelBox'])*factor for p in photos]
    for _ in range(2):
        proposals, seen = [], set()
        for axis in (0, 1):
            across = 1-axis
            for box in boxes:
                size = box[2:]-box[:2]
                peers = [i for i, p in enumerate(boxes) if np.all((p[2:]-p[:2])/size > .8)
                         and np.all((p[2:]-p[:2])/size < 1.25)
                         and abs((p[across]+p[across+2]-box[across]-box[across+2])/2) < size[across]*.15]
                key = axis, tuple(peers)
                if len(peers) < 4 or key in seen:
                    continue
                seen.add(key)
                family = np.array([boxes[i] for i in peers])
                size = np.median(family[:, 2:]-family[:, :2], axis=0)
                positions = np.sort(family[:, axis])
                steps = np.diff(positions)
                steps = steps[(steps > size[axis]*.8) & (steps < size[axis]*1.5)]
                if len(steps) < 2 or np.ptp(steps) > size[axis]*.15:
                    continue
                pitch = float(np.median(steps))
                for position in positions:
                    for sign in (-1, 1):
                        following = position+sign*pitch
                        if following <= positions[0]+size[axis]*.4 or following >= positions[-1]-size[axis]*.4:
                            continue
                        # A gap is one or two missing cards in a row. The stretch
                        # of page between two albums that happen to share a
                        # column is not a gap, however regular their pitch, and
                        # it is usually map.
                        beyond = (positions-following)*sign
                        if beyond[beyond > size[axis]*.4].min(initial=np.inf) > pitch*2.2:
                            continue
                        start = np.median(family[:, :2], axis=0); start[axis] = following
                        proposals.append(np.rint(np.r_[start, start+size]).astype(int))
        added = 0
        for initial in proposals:
            center = (initial[:2]+initial[2:])/2
            if any(np.all(center >= p[:2]) and np.all(center <= p[2:]) for p in boxes):
                continue
            if np.any(initial[:2] < 0) or np.any(initial[2:] > small.shape[1::-1]):
                continue
            left, top, right, bottom = initial; w, h = right-left, bottom-top
            fitted, edges = [], []
            for axis, value, span in ((0, left, w), (1, top, h), (0, right, w), (1, bottom, h)):
                positions = np.arange(max(0, round(value-span*.1)), min(small.shape[1-axis], round(value+span*.1)+1))
                values = separator[top:bottom, positions].mean(axis=0) if axis == 0 else separator[positions, left:right].mean(axis=1)
                best = int(np.argmax(values-np.abs(positions-value)*.002))
                fitted.append(int(positions[best])); edges.append(float(values[best]))
            x0, y0, x1, y1 = fitted
            if not (.8*w < x1-x0 < 1.2*w and .8*h < y1-y0 < 1.2*h) or sum(v >= .65 for v in edges) < 3:
                continue
            if any(x0-c['radiusPx']*factor*1.2 <= c['pixel'][0]*factor <= x1+c['radiusPx']*factor*1.2
                   and y0-c['radiusPx']*factor*1.2 <= c['pixel'][1]*factor <= y1+c['radiusPx']*factor*1.2 for c in controls):
                continue
            crop = small[y0:y1, x0:x1].copy(); crop[purple[y0:y1, x0:x1]] = 255
            # Compression noise alone lifts the texture of blank paper beside a
            # sliver of map over the line; a card is filled with its picture.
            printed = ((hsv[y0:y1, x0:x1, 2] < 248) | (hsv[y0:y1, x0:x1, 1] > 20)) & ~purple[y0:y1, x0:x1]
            if _texture(crop) < 1.3 or printed.mean() < .4:
                continue
            identifier = 1
            while any(p['id'] == f'photo-{identifier}' for p in photos):
                identifier += 1
            photos.append({'id': f'photo-{identifier}', 'pixelBox': [int(round(v/factor)) for v in fitted],
                           'layoutRecovered': True, 'confidence': .78, 'label': None, 'labelSource': 'unread'})
            boxes.append(np.asarray(fitted, float)); added += 1
        if not added:
            break
    return photos


def _edge_steps(area):
    """How much of a straight boundary separates two pictures, per position.

    Photographs printed side by side leave no gutter, yet nearly every
    stretch of their common edge parts different colours. `area` is laid out
    with the candidate boundaries as columns. Texture inside one photograph
    averages out over a block, and a pole or a horizon crosses only part of
    a side. Entry c scores the boundary just before column c: the share of
    eight blocks that change across it, or zero unless most of them do.
    """
    change = np.zeros((8, area.shape[1]), np.float32)
    if area.shape[0] >= 16 and area.shape[1] >= 4:
        blocks = np.stack([part.mean(axis=0) for part in np.array_split(area.astype(np.float32), 8)])
        before, after = (blocks[:, :-3]+blocks[:, 1:-2])/2, (blocks[:, 2:-1]+blocks[:, 3:])/2
        change[:, 2:-1] = np.abs(after-before).sum(axis=2)
    share = (change > 45).mean(axis=0)
    return np.where((share >= .75) & (np.median(change, axis=0) >= 80), share, 0.)


def _settle_pair(positions, evidence, start, size, slack):
    """The two opposite sides, one card apart, that the page supports best."""
    low, high = positions
    span = high[None, :]-low[:, None]
    score = (evidence[0][:, None]+evidence[1][None, :]-.01*np.abs(span-size)/slack
             -.002*(np.abs(low-start[0])[:, None]+np.abs(high-start[1])[None, :]))
    score[np.abs(span-size) > slack] = -np.inf
    if not np.isfinite(score).any():
        return None
    return np.unravel_index(int(np.argmax(score)), score.shape)


def numbered_panels(image, photos, controls, wanted=None):
    """Complete less regular albums using their repeated printed card labels.

    Some cards touch the map, or two photographs have no white gutter. A
    known album supplies label size and panel proportions; standalone labels
    of that size propose additional crops. A crop must have photographic
    content and rectangular edges, and cannot overlap a course circle.

    Map fills are as textured as photographs, so what tells a card from a
    stretch of map is its sides. A side counts when a gutter or the edge of
    another picture runs along it. In an album of equal cards the two sides
    of a pair are also one card apart, which decides between a real edge and
    a pale sky or a white sign that only looks like a gutter.

    `wanted` are course numbers still without a card once everything has been
    read. For those the printed number is itself the evidence: a label that
    reads as one of them, is not the map's own label of that target and has
    picture content and two sides behind it is that target's card.
    """
    if len(photos) < 3:
        return photos
    factor = min(1., 1920/max(image.shape[:2]))
    small = cv2.resize(image, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA) if factor < 1 else image
    b, g, r = (v.astype(np.int16) for v in cv2.split(small))
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hue = _course_hue(small, controls, factor)
    purple = (r-g > 22) & (b-g > 18) & (r > 85) & (b > 75)
    if hue is not None:
        purple &= np.abs(hsv[:, :, 0].astype(float)-hue) <= 9
    separator = purple | ((hsv[:, :, 1] < 35) & (hsv[:, :, 2] > 208))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(purple.astype(np.uint8), 8)
    boxes = [np.array(photo['pixelBox'])*factor for photo in photos]
    heights = []
    for x0, y0, x1, y1 in boxes:
        for x, y, w, h, area in stats[1:]:
            if (x >= x0+(x1-x0)*.4 and x+w <= x1+2 and y >= y0+(y1-y0)*.6 and y+h <= y1+2
                    and (y1-y0)*.09 < h < (y1-y0)*.4 and .1 < w/h < 1.1 and area > h*h*.07):
                heights.append(h)
    if len(heights) < 3:
        return photos
    typical = max(heights, key=lambda h: (sum(abs(value-h) < h*.12 for value in heights), h))
    # Retain large photographic purple objects; only text-sized components
    # are excluded from the texture evidence below.
    text_parts = np.array([False]+[typical*.6 <= s[3] <= typical*1.8 and s[2] < s[3]*2 for s in stats[1:]])
    typography = text_parts[labels]
    glyphs = [s[:4] for s in stats[1:] if typical*.8 <= s[3] <= typical*1.22 and .1 < s[2]/s[3] < 1.1 and s[4] > s[3]*s[3]*.07]
    groups, used = [], set()
    # Seed each number with its leftmost digit. Reading top-first starts at
    # the second digit whenever it sits a pixel higher, and the number is lost.
    for i, (x, y, w, h) in sorted(enumerate(glyphs), key=lambda item: (item[1][0], item[1][1])):
        if i in used:
            continue
        row = [(x, y, w, h)]; used.add(i); end = x+w
        for j, (xx, yy, ww, hh) in sorted(enumerate(glyphs), key=lambda item: item[1][0]):
            if j not in used and -h*.15 <= xx-end <= h*.75 and abs(yy+hh/2-y-h/2) <= h*.25:
                row.append((xx, yy, ww, hh)); used.add(j); end = xx+ww
        if 2 <= len(row) <= 3:
            rect = np.asarray(row)
            left, top = rect[:, :2].min(axis=0)
            right, bottom = (rect[:, :2]+rect[:, 2:]).max(axis=0)
            groups.append(np.array([left, top, right, bottom], float))
    examples, widths = [], []
    for photo, box in zip(photos, boxes):
        options = [group for group in groups if group[0] > box[0]+(box[2]-box[0])*.4 and group[2] <= box[2]+2
                   and group[1] > box[1]+(box[3]-box[1])*.6 and group[3] <= box[3]+2]
        if options:
            group = min(options, key=lambda g: np.linalg.norm(box[2:]-g[2:]))
            photo['numberPixelBox'] = [int(round(v/factor)) for v in group]
            examples.append([*(box[2:]-box[:2]), *np.maximum(2, box[2:]-group[2:])])
            widths.append(group[2]-group[0])
    if len(examples) < 2:
        return photos
    # A bold 4 touches the digit beside it, and the pair prints as one blob
    # too wide for a digit: as tall as the digits and as wide as the numbers
    # already read on this sheet, it is a number all the same.
    groups += [np.array([x, y, x+w, y+h], float) for x, y, w, h, area in stats[1:]
               if typical*.8 <= h <= typical*1.22 and w >= h*1.1 and min(widths)*.85 <= w <= max(widths)*1.15 and area > w*h*.2]
    panel_w, panel_h, pad_x, pad_y = np.median(examples, axis=0)
    sizes = np.asarray(examples)[:, :2]
    # One card size throughout, or an album of mixed formats?
    uniform = len(examples) >= 4 and bool(np.all(np.mean(np.abs(sizes/[panel_w, panel_h]-1) <= .03, axis=0) >= .8))
    claimed = [np.array(c['labelPixelBox'])*factor for c in controls if c.get('labelPixelBox')] if wanted is not None else []
    wanted = set(wanted or ())
    # A card's number stands alone in its corner. The number of a target is
    # printed beside its ring, and each ring has one: the nearest within the
    # reach its number is read at. Left in, such a number proposes a card on
    # the map that blanks out both the map and the number.
    centres = np.array([(group[:2]+group[2:])/2 for group in groups]).reshape(-1, 2)
    pairs = sorted((float(np.hypot(*(centre-np.asarray(control['pixel'])*factor))), ring, index)
                   for ring, control in enumerate(controls) for index, centre in enumerate(centres))
    rings, beside_ring = set(), set()
    for distance, ring, index in pairs:
        if distance <= controls[ring]['radiusPx']*factor*4.8 and ring not in rings and index not in beside_ring:
            rings.add(ring); beside_ring.add(index)
    lettering = [part[:4] for part in stats[1:] if typical*.6 <= part[3] <= typical*1.8]

    def in_a_line(group):
        # A number in a list or a telephone number has more lettering beside it.
        left, top, right, bottom = group
        height = bottom-top
        for x, y, w, h in lettering:
            if (x >= left-1 and x+w <= right+1 and y >= top-1 and y+h <= bottom+1) or abs(y+h/2-(top+bottom)/2) > height*.5:
                continue  # one of its own digits, or on another line
            gap = left-(x+w) if x+w/2 < (left+right)/2 else x-right
            if -height*.2 <= gap <= height*1.5:
                return True
        return False

    for index, group in enumerate(groups):
        middle = (group[:2]+group[2:])/2
        if any(np.all(middle >= box[:2]) and np.all(middle <= box[2:]) for box in boxes):
            continue
        if index in beside_ring or in_a_line(group):
            continue
        if any(np.all(middle >= box[:2]-2) and np.all(middle <= box[2:]+2) for box in claimed):
            continue  # the number printed beside a target on the map
        w, h = panel_w, panel_h  # label font size can change independently
        right, bottom = group[2:]+[pad_x, pad_y]
        initial = np.rint([right-w, bottom-h, right, bottom]).astype(int)
        if np.any(initial[:2] < 0) or np.any(initial[2:] > small.shape[1::-1]):
            continue  # infer a complete card, not a clipped piece of a title
        initial[:2] = np.maximum(0, initial[:2]); initial[2:] = np.minimum(small.shape[1::-1], initial[2:])
        left, top, right, bottom = initial
        if right <= left or bottom <= top:
            continue
        fitted, edges, windows, gutters = [], [], [], []
        for side, (axis, value, span) in enumerate(((0, left, w), (1, top, h), (0, right, w), (1, bottom, h))):
            lo = max(0, int(value-span*.12)); hi = min(small.shape[1-axis]-1, int(value+span*.12))
            positions = np.arange(lo, hi+1)
            if side == 2:
                positions = positions[positions >= group[2]+2]
            elif side == 3:
                positions = positions[positions >= group[3]+2]
            if not len(positions):
                break
            values = separator[top:bottom, positions].mean(axis=0) if axis == 0 else separator[positions, left:right].mean(axis=1)
            best = int(np.argmax(values-np.abs(positions-value)*.002))
            fitted.append(int(positions[best])); edges.append(float(values[best]))
            windows.append(positions); gutters.append(values)
        if len(fitted) != 4:
            continue
        support = list(edges)
        for axis in (0, 1) if uniform else ():
            size, pair = (w, h)[axis], (axis, axis+2)
            slack = max(2., size*.03)
            weakest = min(edges[side] for side in pair)
            if weakest >= .55 and abs(fitted[axis+2]-fitted[axis]-size) <= slack:
                continue
            evidence = []
            for side in pair:
                first, last = windows[side][0], windows[side][-1]
                area = (small[top:bottom, max(0, first-2):last+3] if axis == 0
                        else small[max(0, first-2):last+3, left:right].transpose(1, 0, 2))
                steps = np.zeros(len(windows[side]))
                changes = _edge_steps(area)[first-max(0, first-2):][:len(steps)]
                steps[:len(changes)] = changes
                evidence.append(np.maximum(gutters[side], steps))
            chosen = _settle_pair([windows[side] for side in pair], evidence, [initial[side] for side in pair], size, slack)
            if chosen is None or (weakest >= .9 and min(along[index] for along, index in zip(evidence, chosen)) < .9):
                continue  # two clear gutters: a card of another format, not a misfit
            for side, along, index in zip(pair, evidence, chosen):
                fitted[side] = int(windows[side][index])
                # A side the page supported before the two were settled stays supported.
                support[side] = max(float(along[index]), edges[side] if edges[side] >= .55 else 0.)
                edges[side] = float(gutters[side][index])
        x0, y0, x1, y1 = fitted
        if not (.65*w < x1-x0 < 1.35*w and .65*h < y1-y0 < 1.35*h):
            continue
        # A card does not cover a course ring. The numbers beside the rings
        # were set aside above, so only half a ring of margin is kept: a
        # target can stand right at the corner of a card printed against the
        # map, and a wider margin lost that card whenever its edge was fitted
        # a few pixels out.
        if any(x0-c['radiusPx']*factor*.5 <= c['pixel'][0]*factor <= x1+c['radiusPx']*factor*.5 and
               y0-c['radiusPx']*factor*.5 <= c['pixel'][1]*factor <= y1+c['radiusPx']*factor*.5 for c in controls):
            continue
        # Large printed instructions and a coloured page banner can look
        # textured too. Course typography is not photographic evidence.
        clean = small[y0:y1, x0:x1].copy()
        course_ink = typography[y0:y1, x0:x1]
        clean[course_ink] = 255
        texture = _texture(clean)
        content = ((hsv[y0:y1, x0:x1, 2] < 248) | (hsv[y0:y1, x0:x1, 1] > 20)) & ~course_ink
        sides = sum(v >= .55 for v in support)
        if content.mean() < .4:
            continue
        box = np.array(fitted, float)
        if any(max(0, min(box[2], p[2])-max(box[0], p[0]))*max(0, min(box[3], p[3])-max(box[1], p[1])) >
               .5*(box[2]-box[0])*(box[3]-box[1]) for p in boxes):
            continue
        card = {'id': f'photo-{len(photos)+1}', 'pixelBox': [int(round(v/factor)) for v in fitted],
                'numberPixelBox': [int(round(v/factor)) for v in group],
                'confidence': .78, 'layoutRecovered': True, 'label': None, 'labelSource': 'unread'}
        if not ((sides >= 3 and texture >= 1.) or (sides >= 2 and texture >= 2.6)):
            if sides < 2 or not wanted:
                continue
            label_photos(image, [card], controls)
            if card['label'] not in wanted:
                continue
        wanted.discard(card['label'])
        boxes.append(box)
        photos.append(card)
    if uniform:
        # Only now are a short card's neighbours known. Under an open sky
        # nearly half a card can pass for paper; the row it stands in shows
        # where it really ends.
        cards = [{'box': [int(round(v)) for v in box]} for box in boxes]
        before = [list(card['box']) for card in cards]
        _restore_cut_edges(cards, separator, purple, .45)
        for photo, card, old in zip(photos, cards, before):
            if card['box'] != old:
                photo['pixelBox'] = [int(round(v/factor)) for v in card['box']]
    return photos


def photograph_mask(shape, photos):
    mask = np.zeros(shape[:2], np.uint8)
    for photo in photos:
        x0, y0, x1, y1 = photo['pixelBox']
        mask[y0:y1, x0:x1] = 255
    return mask


def label_photos(image, photos, controls=()):
    """Read the printed card number, independently of the map's control order."""
    executable = os.environ.get('DIRMAP_TESSERACT') or shutil.which('tesseract')
    if not executable or not photos:
        return
    hue = _course_hue(image, controls)
    normal = [c for c in controls if c.get('role', 'control') == 'control']
    known = {c.get('label') for c in normal}
    known = known if len(known) == len(normal) and len(normal) >= 3 and all(isinstance(s, str) and s.isdigit() for s in known) else None
    # A reading shorter than every number on the map is a piece of one: "3"
    # where the cards run from 31 to 62 is a 33 or a 35 that lost a digit.
    # This holds however many of the map's own numbers are still unread.
    numbers = [c['label'] for c in normal if isinstance(c.get('label'), str) and c['label'].isdigit()]
    shortest = min(map(len, numbers)) if len(numbers) >= 3 else 1

    def plausible(words):
        words = [word for word in words if len(word['label']) >= shortest]
        return [word for word in words if word['label'] in known or word['confidence'] >= 90] if known else words
    pending, examples = [], {}

    def _read_card(photo):
        x0, y0, x1, y1 = photo['pixelBox']
        w, h = x1-x0, y1-y0
        # Course numbers are commonly overprinted in a lower corner.
        # Keep a little of the gutter, where other sheets put captions.
        left, top = max(0, x0), max(0, y0+round(h*.5))
        right, bottom = min(image.shape[1], x1+2), min(image.shape[0], y1+round(h*.08))
        if photo.get('numberPixelBox'):
            nx0, ny0, nx1, ny1 = photo['numberPixelBox']
            margin = max(3, round((ny1-ny0)*.12))
            left, top = max(0, nx0-margin), max(0, ny0-margin)
            right, bottom = min(image.shape[1], nx1+margin), min(image.shape[0], ny1+margin)
        crop = image[top:bottom, left:right]
        b, g, r = (v.astype(np.int16) for v in cv2.split(crop))
        ink = (r-g > 22) & (b-g > 18) & (r > 85) & (b > 75)
        broad = ink.astype(np.uint8)*255
        if hue is not None:
            ink &= np.abs(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)[:, :, 0].astype(float)-hue) <= 9
        ink = ink.astype(np.uint8)*255
        # Remove only long rules, never a digit's shorter upright stroke.
        for kernel in (np.ones((1, max(20, round(w*.7))), np.uint8), np.ones((max(20, round(h*.32)), 1), np.uint8)):
            ink &= cv2.bitwise_not(cv2.morphologyEx(ink, cv2.MORPH_OPEN, kernel))
        count, components, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
        keep = np.array([False]+[s[2] >= max(2, h*.025) and h*.07 <= s[3] <= h*.32 and s[4] >= h*.15 for s in stats[1:]])
        ink = keep[components].astype(np.uint8)*255
        words = plausible(number_words(ink, executable, None, (left, top), scale=max(1, 180/max(1, ink.shape[1]))))
        if not words:
            ys, xs = np.nonzero(ink)
            if not len(xs):
                return photo, None, (), None
            xa, xb, ya, yb = xs.min(), xs.max()+1, ys.min(), ys.max()+1
            words = plausible(number_words(ink[ya:yb, xa:xb], executable, None, (left+xa, top+ya),
                                           scale=max(1, 48/(yb-ya)), psm=7))
        if not words and photo.get('numberPixelBox'):
            # Hue can shift along a thin, translucent serif over a photo.
            # Its measured text box permits a wider colour retry without
            # collecting similarly coloured decoration elsewhere.
            words = plausible(number_words(broad, executable, None, (left, top), scale=1.5, psm=7))
        if not any(word['confidence'] >= 85 for word in words) and ink.any():
            # On a small or heavily compressed copy the digits are some
            # twenty pixels tall. Cut to a mask they come out ragged and
            # read as nothing, or as another number at low confidence. The
            # same pixels as shades of ink, enlarged and smoothed, still
            # show the strokes a person reads without effort.
            ys, xs = np.nonzero(ink)
            xa, xb = max(0, xs.min()-4), xs.max()+5
            ya, yb = max(0, ys.min()-4), ys.max()+5
            shades = np.clip((np.minimum(r-g, b-g)[ya:yb, xa:xb]-12)*(255/70), 0, 255).astype(np.uint8)
            smooth = plausible(number_words(shades, executable, None, (left+xa, top+ya),
                                            scale=72/max(1, ys.max()+1-ys.min()), psm=7, smooth=1.2))
            if smooth and words and not {word['label'] for word in smooth} & {word['label'] for word in words}:
                # Two uncertain readings that differ: only a sure one stands.
                words = [word for word in smooth if word['confidence'] >= 85]
            elif smooth and not words:
                words = smooth
        words = [p for p in words if x0 <= p['center'][0] <= x1 and y0 <= p['center'][1] <= y1+h*.08]
        labels = {p['label'] for p in words}
        if len(labels) == 1:
            word = max(words, key=lambda p: p['confidence'])
            update = {'label': word['label'], 'labelSource': 'tesseract', 'labelConfidence': round(word['confidence']/100, 3)}
            xa, ya, xb, yb = np.rint(np.array(word['box'])-[left, top, left, top]).astype(int)
            glyphs = _glyphs(ink[max(0, ya):yb, max(0, xa):xb])
            pairs = list(zip(word['label'], glyphs)) if len(glyphs) == len(word['label']) else ()
            return photo, update, pairs, None
        return photo, None, (), _glyphs(ink)

    workers = _ocr_workers()
    if workers > 1 and len(photos) > 1:
        with ThreadPoolExecutor(max_workers=min(workers, len(photos))) as pool:
            card_results = list(pool.map(_read_card, photos))
    else:
        card_results = [_read_card(photo) for photo in photos]
    for photo, update, pairs, pending_glyphs in card_results:
        if update is not None:
            photo.update(update)
            for digit, glyph in pairs:
                examples.setdefault(digit, []).append(glyph)
        elif pending_glyphs is not None:
            pending.append((photo, pending_glyphs))
    # Printed card numbers share a typeface. When OCR is uncertain, use
    # glyphs it confidently read elsewhere on this sheet, not sequential
    # numbering or a guessed association with the nearest control.
    for photo, glyphs in pending:
        if not 1 <= len(glyphs) <= 3 or len(examples) < 5:
            continue
        digits, confidence = [], []
        for glyph in glyphs:
            scores = sorted(((max(_glyph_score(glyph, other) for other in templates), digit)
                             for digit, templates in examples.items()), reverse=True)
            if scores[0][0] < .86 or scores[0][0]-scores[1][0] < .08:
                break
            confidence.append(scores[0][0]); digits.append(scores[0][1])
        if len(digits) == len(glyphs) >= shortest and digits[0] != '0':
            photo.update(label=''.join(digits), labelSource='sheet_glyphs', labelConfidence=round(min(confidence), 3))
    # A number is printed on one card. Where two cards read alike, the less
    # certain reading is the mistaken one; unread, it is at least not shown
    # to a student as the photograph of another target.
    read = {}
    for photo in photos:
        if photo.get('label') and photo.get('labelSource') in ('tesseract', 'sheet_glyphs'):
            read.setdefault(photo['label'], []).append(photo)
    for same in read.values():
        for photo in sorted(same, key=lambda photo: -photo.get('labelConfidence', 0))[1:]:
            if photo.get('labelConfidence', 0) < .85:
                photo.update(label=None, labelSource='unread')
                photo.pop('labelConfidence', None)


def label_last_photo(photos, controls):
    """Give the one unnumbered card the one course number that has no card.

    A sheet prints a card per control, so a single leftover on each side is
    not a guess about reading order. A partly cut number ("4" for "40")
    counts as unread. Low confidence marks it for the teacher's review.
    """
    known = [c['label'] for c in controls if c.get('role', 'control') == 'control' and c.get('state') != 'rejected']
    if len(known) < 3 or len(set(known)) != len(known) or not all(isinstance(s, str) and s.isdigit() for s in known):
        return
    unread = [p for p in photos if p.get('label') not in known and p.get('labelSource') != 'manual']
    spare = set(known)-{p.get('label') for p in photos}
    if len(unread) == 1 and len(spare) == 1 and len(photos) == len(known):
        unread[0].update(label=spare.pop(), labelSource='elimination', labelConfidence=.5)


def _glyphs(ink):
    if not ink.size:
        return []
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    glyphs = []
    for index, (x, y, w, h, area) in sorted(enumerate(stats[1:], 1), key=lambda item: item[1][0]):
        if area < 6 or h < 5 or w < 2 or w > h*1.15:
            continue
        crop = (labels[y:y+h, x:x+w] == index).astype(np.uint8)
        shape = (max(1, round(w*32/h)), 32)
        resized = cv2.resize(crop, shape, interpolation=cv2.INTER_NEAREST)
        canvas = np.zeros((36, 44), np.uint8)
        left = (44-shape[0])//2
        canvas[2:34, left:left+shape[0]] = resized
        glyphs.append(canvas)
    return glyphs


def _glyph_score(a, b):
    return max(float(2*np.sum(a & np.roll(b, (dy, dx), (0, 1)))/max(1, int(a.sum())+int(b.sum())))
               for dx in (-1, 0, 1) for dy in (-1, 0, 1))


def link_photos(photos, controls):
    for photo in photos:
        matches = [c['id'] for c in controls if c['label'] == photo.get('label')
                   and c.get('role', 'control') == 'control' and c.get('state') != 'rejected']
        photo['controlId'] = matches[0] if len(matches) == 1 else None


def reconcile_photos(photos, previous, controls):
    used = set()
    for photo in photos:
        matches = [(float(np.linalg.norm(np.array(p['pixelBox'])-photo['pixelBox'])), p)
                   for p in previous if p['id'] not in used]
        if matches:
            distance, old = min(matches, key=lambda item: item[0])
            if distance < 20:
                photo['id'] = old['id']; used.add(old['id'])
                if old.get('labelSource') == 'manual':
                    photo.update(label=old['label'], labelSource='manual')
                continue
        photo['id'] = ''
    reserved = {p['id'] for p in previous} | used
    for photo in photos:
        if not photo['id']:
            index = 1
            while f'photo-{index}' in reserved:
                index += 1
            photo['id'] = f'photo-{index}'; reserved.add(photo['id'])
    for old in previous:
        if old['id'] not in used and old.get('labelSource') == 'manual':
            photos.append(dict(old))
    link_photos(photos, controls)
    return photos


def photo_jpeg(image, photo):
    x0, y0, x1, y1 = photo['pixelBox']
    crop = image[max(0, y0):min(image.shape[0], y1), max(0, x0):min(image.shape[1], x1)]
    if not crop.size:
        raise ValueError('参考照片超出原图')
    ratio = min(1., 960/max(crop.shape[:2]))
    if ratio < 1:
        crop = cv2.resize(crop, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode('.jpg', crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        raise ValueError('无法读取参考照片')
    return encoded.tobytes()


def save_photos(image, photos, directory):
    # JPEG cards are much smaller than another full-resolution sheet. The
    # API can serve a grid without decoding the large image for every tile.
    with zipfile.ZipFile(Path(directory)/'sheet-photos.zip', 'w') as archive:
        for photo in photos:
            archive.writestr(f'{photo["id"]}.jpg', photo_jpeg(image, photo))


def archived_photo(path, photo_id):
    try:
        with zipfile.ZipFile(path) as archive:
            return archive.read(f'{photo_id}.jpg')
    except (OSError, KeyError, zipfile.BadZipFile):
        raise ValueError('参考照片不可用，请更新识别') from None
