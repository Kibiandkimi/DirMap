"""Legend classes of the walkable ground and one plan's coefficients for them.

The recognised map says where walking is possible and how hard each kind of
ground is. A plan may change those coefficients or close a kind of ground
for one calculation ("no stairs today", "grass is slow after rain") without
touching the map: the map's own graph, its hash and every published course
stay as they are. Ground the map shows as forbidden cannot be opened here;
that is a correction of the map and belongs to the passage editor.
"""
from concurrent.futures import ThreadPoolExecutor
import copy
import hashlib
import json

import cv2
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from . import native
from .earth_banks import detect_earth_banks
from .footpaths import detect_footpaths
from .graph import segment_pixels
from .undergrowth import detect_undergrowth

SCHEMA = 'legend-coefficients-v1'
# How pixels are sorted into classes; part of every cached class raster's name.
CLASSIFIER = 'sheet-colours-v5-symbols'
MIN_FACTOR, MAX_FACTOR = .5, 10.
EDITED = 255

# Codes are stored in rasters. `default` is the cost the recogniser gives the
# class, so a plan without rules is exactly the map as recognised.
CLASSES = (
    {'id': 'paved', 'code': 1, 'label': '铺装地面与道路', 'symbol': '浅棕/橙棕铺装', 'default': 1., 'color': '#ecd4ac'},
    {'id': 'footpath', 'code': 10, 'label': '小径', 'symbol': '黑色虚线：无铺装小径、林间小路', 'default': 1., 'color': '#555555'},
    {'id': 'open', 'code': 2, 'label': '开阔地（黄色）', 'symbol': '黄色：草坪、空旷地', 'default': 1., 'color': '#ffd470'},
    {'id': 'semi_open', 'code': 13, 'label': '稀树空旷地', 'symbol': '黄底白点：稀疏乔木或灌木空旷地', 'default': 1., 'color': '#ffe194'},
    {'id': 'white', 'code': 7, 'label': '白色区域', 'symbol': '白色：好跑树林或未着色地面', 'default': 1., 'color': '#ffffff'},
    {'id': 'undergrowth', 'code': 12, 'label': '矮植被', 'symbol': '绿色竖条纹：通视性好的矮植被', 'default': 1.5, 'color': '#9ae68f'},
    {'id': 'green', 'code': 3, 'label': '浅绿植被', 'symbol': '绿色：可通行植被', 'default': 1.5, 'color': '#b9e39a'},
    # Only on sheets printed in two or three distinct greens; the recogniser
    # passes all of them at one cost, so that is their default here too.
    {'id': 'green2', 'code': 8, 'label': '中绿植被', 'symbol': '较深的绿：规范中为难行植被', 'default': 1.5, 'color': '#86d970'},
    {'id': 'green3', 'code': 9, 'label': '浓绿植被', 'symbol': '最深的绿：规范中多为不可通行植被，请对照现场', 'default': 1.5, 'color': '#3fc22a'},
    {'id': 'earth_bank', 'code': 11, 'label': '土崖（土坎）', 'symbol': '棕色带短齿线：陡坡、土坎', 'default': 2., 'color': '#b86b35'},
    {'id': 'stairs', 'code': 4, 'label': '台阶', 'symbol': '台阶（短横纹）', 'default': 1.7, 'color': '#b48a5a'},
    {'id': 'lower', 'code': 5, 'label': '架空层与有顶通道', 'symbol': '灰白斜纹或浅灰', 'default': 1., 'color': '#d4d6da'},
    {'id': 'other', 'code': 6, 'label': '其他可通行地面', 'symbol': '未归入以上类别', 'default': 1., 'color': '#e6e6e6'},
)
# Shown so the table accounts for the whole sheet. They stay closed.
FIXED = (
    {'id': 'building', 'label': '建筑', 'color': '#8d8d8d'},
    {'id': 'water', 'label': '水体', 'color': '#6cc3ec'},
    {'id': 'vegetation', 'label': '不可通行植被（深绿）', 'color': '#3f8f4f'},
    {'id': 'olive', 'label': '禁入区（橄榄绿）', 'color': '#a4b419'},
    {'id': 'prohibited', 'label': '紫色禁区与未识别油墨', 'color': '#b455c8'},
    {'id': 'point_ink', 'label': '围墙、栏杆、石崖与黑色符号', 'color': '#222222'},
)
BY_ID = {item['id']: item for item in CLASSES}
ORDER = tuple(item['id'] for item in CLASSES)


def _semi_open(hue, saturation, value, free, radius=None):
    """ISSprOM 402/404 semi-open land: yellow open ground with a regular white dot grid."""
    height, width = hue.shape
    scale = float(radius) if radius is not None else max(12., float(np.sqrt(height*width))/85.)
    yellow = free & (hue >= 16) & (hue <= 34) & (saturation >= 65) & (value >= 220)
    if not yellow.any():
        return np.zeros((height, width), bool)
    ys, xs = np.nonzero(yellow)
    dot_close = min(17, max(9, int(round(scale*.35)) | 1))
    span = min(23, max(13, int(round(scale*.55)) | 1))
    pad = span+2
    y0, y1 = max(0, int(ys.min())-pad), min(height, int(ys.max())+pad+1)
    x0, x1 = max(0, int(xs.min())-pad), min(width, int(xs.max())+pad+1)
    del ys, xs
    sub_y = yellow[y0:y1, x0:x1]
    closed = cv2.morphologyEx(sub_y.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((dot_close, dot_close), np.uint8)) > 0
    holes = closed & ~sub_y & free[y0:y1, x0:x1] & (saturation[y0:y1, x0:x1] < 55) & (value[y0:y1, x0:x1] >= 220)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(holes.astype(np.uint8), 8)
    max_side = min(18, max(10, int(round(scale*.42))))
    max_area = max_side*max_side
    keep_dot = np.zeros(count, bool)
    for index in range(1, count):
        _, _, cw, ch, area = stats[index]
        if 4 <= area <= max_area and max(cw, ch) <= max_side and max(cw, ch) <= min(cw, ch)*2.2 and area >= cw*ch*.45:
            keep_dot[index] = True
    dots = keep_dot[labels]
    if not dots.any():
        return np.zeros((height, width), bool)
    grown = cv2.dilate(dots.astype(np.uint8), np.ones((span, span), np.uint8))
    groups, group_labels, group_stats, _ = cv2.connectedComponentsWithStats(grown, connectivity=8)
    pairs = group_labels[dots].astype(np.int64)*(count+1)+labels[dots]
    pairs.sort()
    unique = pairs[np.r_[True, pairs[1:] != pairs[:-1]]]
    counts = np.bincount(unique // (count+1), minlength=groups)
    sub_h, sub_v = hue[y0:y1, x0:x1], value[y0:y1, x0:x1]
    keep_group = np.zeros(groups, bool)
    for group_id in np.flatnonzero(counts >= 4):
        if group_id == 0:
            continue
        gx, gy, gw, gh, _ = group_stats[group_id]
        region_yellow = (group_labels[gy:gy+gh, gx:gx+gw] == group_id) & sub_y[gy:gy+gh, gx:gx+gw]
        if int(np.count_nonzero(region_yellow)) < 20:
            continue
        # Guard against orange-brown earth bank edges (H ~ 14, V ~ 208).
        if float(np.median(sub_h[gy:gy+gh, gx:gx+gw][region_yellow])) >= 17.5 and float(np.median(sub_v[gy:gy+gh, gx:gx+gw][region_yellow])) >= 225.:
            keep_group[group_id] = True
    result = np.zeros((height, width), bool)
    result[y0:y1, x0:x1] = keep_group[group_labels] & closed
    return result


def classify(costs, semantics, image=None, radius=None):
    """One code per pixel of the recognised sheet; 0 where nobody may walk.

    The recognised layers say what is paving, pale ground, stairs, lower
    levels, footpaths, undergrowth or earth banks. The sheet's own colours then
    separate yellow open land, dotted semi-open land, white ground, light grey
    canopies and multi-level greens, and recover undergrowth, earth banks and
    footpaths on already-recognised sheets whose terrain artifact predates them.
    Line work lying across an area (a contour, a print fringe, course ink) takes
    the class of that area: closing grass must not leave its contour lines open
    as paths.
    """
    costs = np.asarray(costs)
    code = {item['id']: item['code'] for item in CLASSES}
    result = np.zeros(costs.shape, np.uint8)
    free = costs > 0
    result[free] = code['other']
    def mask(name):
        value = semantics.get(name)
        return None if value is None else np.asarray(value) > 0
    paved, pale, stairs, lower = (mask(name) for name in ('paved', 'open_ground', 'stairs', 'lower_level'))
    footpath, undergrowth, earth_bank = (mask(name) for name in ('footpath', 'undergrowth', 'earth_bank'))
    if image is None:
        if pale is not None:
            result[free & pale] = code['open']
        if paved is not None:
            result[free & paved] = code['paved']
    else:
        image = neutral(image)
        hue, saturation, value = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2HSV))
        areal = free & ((pale if pale is not None else False) | (paved if paved is not None else False))
        # A canopy is an area. The grey print fringe of a black line is not,
        # and closing canopies must not narrow every gate by a pixel a side.
        result[areal & _solid((saturation < 25) & (value >= 196) & (value < 235), 5)] = code['lower']
        result[areal & (saturation < 12) & (value >= 235)] = code['white']
        blue, green_channel, red = cv2.split(image)
        if paved is not None:
            tan = areal & paved
            # The pale edge of a brown contour line has the tint of paving.
            # It is part of the line, which belongs to the ground it crosses.
            brown = (hue >= 4) & (hue <= 25) & (saturation >= 75) & (value >= 75) & (value < 216)
            brown &= ~_solid(brown, 9)
            tan &= _solid(tan, 5) | ~(cv2.dilate(brown.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
            result[tan] = code['paved']
            del tan, brown
        # ISSprOM 501 heavy-traffic paving (50% orange-brown): solid bright area only.
        heavy_paved = free & _solid((hue >= 4) & (hue <= 22) & (saturation >= 110) & (saturation <= 185) & (value >= 215), 5)
        result[heavy_paved] = code['paved']
        del heavy_paved
        # Yellow is more saturated than any paving tint, whichever mask took it.
        result[areal & _solid((hue >= 16) & (hue <= 34) & (saturation >= 90) & (value >= 200), 3)] = code['open']
        semi = _semi_open(hue, saturation, value, free, radius=radius)
        result[semi] = code['semi_open']
        del areal, semi
        if undergrowth is None or earth_bank is None or footpath is None:
            # Skip solid blocked regions (photo cards, large roofs/lakes) when
            # inferring symbols from an older terrain artifact; thin dashes stay intact.
            solid_blocked = cv2.morphologyEx((~free).astype(np.uint8), cv2.MORPH_OPEN, np.ones((15, 15), np.uint8)) > 0
            if solid_blocked.any():
                scan = image.copy()
                scan[solid_blocked] = 255
                scan_bgr = cv2.split(scan)
                scan_hsv = cv2.split(cv2.cvtColor(scan, cv2.COLOR_BGR2HSV))
            else:
                scan = image
                scan_bgr = (blue, green_channel, red)
                scan_hsv = (hue, saturation, value)
            del solid_blocked
            tasks = {}
            if undergrowth is None:
                tasks['undergrowth'] = lambda: detect_undergrowth(scan, bgr=scan_bgr) > 0
            if earth_bank is None:
                tasks['earth_bank'] = lambda: detect_earth_banks(scan, radius=radius, hsv=scan_hsv, bgr=scan_bgr)[0] > 0
            if footpath is None:
                tasks['footpath'] = lambda: detect_footpaths(scan, radius=radius, hsv=scan_hsv, bgr=scan_bgr)[1] > 0
            if len(tasks) > 1 and native.worker_threads(3) > 1:
                with ThreadPoolExecutor(max_workers=min(3, len(tasks))) as pool:
                    futures = {name: pool.submit(fn) for name, fn in tasks.items()}
                    results_map = {name: fut.result() for name, fut in futures.items()}
            else:
                results_map = {name: fn() for name, fn in tasks.items()}
            undergrowth = results_map.get('undergrowth', undergrowth)
            earth_bank = results_map.get('earth_bank', earth_bank)
            footpath = results_map.get('footpath', footpath)
            del scan, scan_bgr, scan_hsv
        del hue, saturation, value
    # The recogniser writes these two costs itself; no mask is kept for green.
    # Greenish fringes of blue north lines and of dark vegetation are strokes.
    solid_green_src = (costs == np.float32(1.5)) if undergrowth is None else ((costs == np.float32(1.5)) & ~undergrowth)
    vegetation = free & _solid(solid_green_src, 3)
    del solid_green_src
    result[vegetation] = code['green']
    if image is not None and vegetation.any():
        # How much green ink: 30%, 60% and 100% screens are different symbols.
        density = np.zeros(costs.shape, np.float32)
        density[vegetation] = 1-np.minimum(red[vegetation], blue[vegetation]).astype(np.float32)/np.maximum(green_channel[vegetation], 1)
        levels = [(name, vegetation & _solid(density >= boundary, 3))
                  for boundary, name in zip(green_levels(density[vegetation]), ('green2', 'green3'))]
        for name, level in levels:
            result[level] = code[name]
        # A contour through dense green has a paler edge. Left as a lighter
        # green it would be a path through the thicket once that is closed:
        # line work and thin paler strips inside a darker green belong to it.
        reach = int(np.clip(round(max(costs.shape)/700), 3, 6))
        for name, level in reversed(levels):
            lighter = free & ((result == code['other']) | (result == code['green']) | ((result == code['green2']) & (name == 'green3')))
            filled = cv2.morphologyEx(level.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((2*reach+1, 2*reach+1), np.uint8)) > 0
            result[lighter & filled] = code[name]
        del density, levels
    if image is not None:
        del blue, green_channel, red
    if undergrowth is not None:
        result[free & undergrowth & (result != code['paved'])] = code['undergrowth']
    if lower is not None:
        result[free & lower] = code['lower']
    if earth_bank is not None:
        result[free & earth_bank] = code['earth_bank']
    stairs = costs == np.float32(1.7) if stairs is None else stairs & (costs == np.float32(1.7))
    result[free & stairs] = code['stairs']
    if footpath is not None:
        result[free & footpath] = code['footpath']
    return absorb_strokes(result)


def neutral(image):
    """The sheet with its paper made white, so one scan's colour cast is not read as a legend colour.

    A scanned or photographed sheet is rarely neutral: its white paper comes
    out cream or bluish, and "white", "pale grey" and "paving tint" are told
    apart by exactly such small differences. The paper is the commonest
    bright, nearly colourless tone of a sheet; scaling each channel so that
    it becomes white leaves a clean export untouched.
    """
    small = image[::4, ::4].reshape(-1, 3).astype(np.int16)
    high, low = small.max(axis=1), small.min(axis=1)
    # Paving tints and pale yellow differ by more than this between channels.
    pale = small[(high >= .9*np.percentile(high, 99)) & (high-low <= 24)]
    if len(pale) < .05*len(small):
        return image  # no paper to judge by: a sheet printed edge to edge in colour
    # The commonest pale tone, not their average: cream paving beside white
    # paper must not pull the paper's colour toward itself.
    tone = (pale >> 3).astype(np.int32)
    tone = tone[:, 0]*1024+tone[:, 1]*32+tone[:, 2]
    values, counts = np.unique(tone, return_counts=True)
    paper = pale[tone == values[np.argmax(counts)]]
    if len(paper) < .03*len(small):
        return image
    gain = 255./np.maximum(np.median(paper, axis=0), 1.)
    if np.all(np.abs(gain-1) < .012) or gain.max() > 1.15:
        return image
    # One table per channel: a 15-megapixel sheet is not copied as floating point.
    tables = np.clip(np.arange(256)[None, :]*gain[:, None], 0, 255).astype(np.uint8)
    return cv2.merge([cv2.LUT(channel, table) for channel, table in zip(cv2.split(image), tables)])


def green_levels(density):
    """Where one sheet's passable green divides into distinct printed greens: up to two boundaries.

    The same light green is printed at 35% on one sheet and 68% on another,
    so a fixed threshold would name it differently from sheet to sheet. Two
    greens are different symbols only where one sheet shows both: separate
    peaks of ink density with a clear gap between them.
    """
    histogram = np.histogram(density, bins=40, range=(0, 1))[0].astype(float)
    if histogram.sum() < 2000:
        return []
    smooth = np.convolve(histogram/histogram.sum(), [.25, .5, .25], mode='same')
    peaks = [i for i in range(40) if smooth[i] >= .01 and smooth[i] >= smooth[max(0, i-1)] and smooth[i] > smooth[min(39, i+1)]]
    while len(peaks) > 1:
        # Two neighbours without a real gap between them are one green and its print fringe.
        gaps = [(float(smooth[a:b+1].min())/min(smooth[a], smooth[b]), index) for index, (a, b) in enumerate(zip(peaks, peaks[1:]))]
        worst, index = max(gaps)
        if worst <= .35 and len(peaks) <= 3:
            break
        a, b = peaks[index], peaks[index+1]
        peaks.remove(a if smooth[a] < smooth[b] else b)
    def valley(a, b):
        # The middle of the gap: an empty stretch between two greens is all equally low.
        lowest = np.flatnonzero(smooth[a:b+1] <= smooth[a:b+1].min()+1e-9)
        return a+int(lowest[len(lowest)//2])
    boundaries = [valley(a, b) for a, b in zip(peaks, peaks[1:])]
    edges = [0, *boundaries, 40]
    masses = [float(smooth[a:b].sum()) for a, b in zip(edges, edges[1:])]
    # A green covering under a tenth of the vegetation is not a class of its own.
    while boundaries and min(masses) < .1:
        index = int(np.argmin(masses))
        boundaries.pop(index if index < len(boundaries) and (index == 0 or masses[index+1] <= masses[index-1]) else index-1)
        edges = [0, *boundaries, 40]
        masses = [float(smooth[a:b].sum()) for a, b in zip(edges, edges[1:])]
    return [boundary/40 for boundary in boundaries]


def _solid(mask, size):
    """The part of a mask that is an area at least `size` pixels across."""
    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((size, size), np.uint8)) > 0


def absorb_strokes(classes):
    """Give unclassified line work the class of the area it lies in."""
    other = BY_ID['other']['code']
    loose = classes == other
    linear = (classes == BY_ID['footpath']['code']) | (classes == BY_ID['earth_bank']['code'])
    areal = (classes > 0) & ~loose & ~linear
    known = areal if areal.any() else (classes > 0) & ~loose
    if not loose.any() or not known.any():
        return classes
    reach = int(np.clip(round(max(classes.shape)/700), 3, 6))
    distance, labels = cv2.distanceTransformWithLabels((~known).astype(np.uint8), cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL)
    nearest = np.zeros(int(labels.max())+1, np.uint8)
    nearest[labels[known]] = classes[known]
    take = loose & (distance <= reach)
    result = classes.copy()
    result[take] = nearest[labels[take]]
    return result


def swatches(classes, image, limit=40000):
    """The colour each class is printed in on this sheet, for the settings table."""
    result = {}
    flat, pixels = classes.ravel(), image.reshape(-1, 3)
    for item in CLASSES:
        if item['id'] == 'footpath':
            continue  # corridors include background gaps; keep the dashed-black swatch
        ids = np.flatnonzero(flat == item['code'])
        if len(ids) < 50:
            continue
        ids = ids[::max(1, len(ids)//limit)]
        sample = pixels[ids]
        if item['id'] == 'undergrowth':
            ink = sample[:, 1].astype(np.int16) > np.maximum(sample[:, 0], sample[:, 2]).astype(np.int16)+12
            if ink.sum() < 20:
                continue
            sample = sample[ink]
        elif item['id'] == 'earth_bank':
            ink = ((sample[:, 2].astype(np.int16) > sample[:, 1].astype(np.int16)+12)
                   & (sample[:, 1].astype(np.int16) > sample[:, 0].astype(np.int16)+10)
                   & (sample[:, 2] <= 220))
            if ink.sum() < 20:
                continue
            sample = sample[ink]
        elif item['id'] == 'semi_open':
            ink = (sample[:, 2].astype(np.int16) > sample[:, 0].astype(np.int16)+40) & (sample[:, 1].astype(np.int16) > sample[:, 0].astype(np.int16)+35)
            if ink.sum() < 20:
                continue
            sample = sample[ink]
        blue, green, red = np.median(sample, axis=0).astype(int)
        result[item['id']] = f'#{red:02x}{green:02x}{blue:02x}'
    return result


def ground_classes(classes, original_costs, ground_costs):
    """Classes as the graph's ground sees them, after the teacher's edits."""
    result = classes.copy()
    result[ground_costs <= 0] = 0
    # An opened or re-costed area carries the teacher's own judgement.
    result[(ground_costs > 0) & (ground_costs != original_costs)] = EDITED
    return result


def normalise(rules, learned=None):
    """Canonical form of a request's rules; an empty list changes nothing.

    `learned` are coefficients recordings support for this plan. A rule
    equal to the value the plan would use anyway is dropped, so a rule that
    restores the map's own coefficient against a learned one is kept.
    """
    chosen = {}
    learned = learned or {}
    for rule in rules or []:
        identifier = rule.get('classId')
        if identifier not in BY_ID:
            raise ValueError('图例类别不存在')
        if identifier in chosen:
            raise ValueError('同一图例类别只能设置一次')
        if rule.get('forbidden'):
            chosen[identifier] = {'classId': identifier, 'forbidden': True}
            continue
        factor = rule.get('factor')
        if factor is None or not np.isfinite(factor) or not MIN_FACTOR <= factor <= MAX_FACTOR:
            raise ValueError(f'图例通行系数须在 {MIN_FACTOR:g}–{MAX_FACTOR:g} 之间')
        factor = round(float(factor), 2)
        if factor != learned.get(identifier, BY_ID[identifier]['default']):
            chosen[identifier] = {'classId': identifier, 'factor': factor}
    return [chosen[identifier] for identifier in ORDER if identifier in chosen]


def effective(rules, learned=None):
    """What differs from the recognised map once learned and chosen coefficients are combined."""
    learned = learned or {}
    chosen = {rule['classId']: rule for rule in normalise(rules, learned)}
    combined = [chosen.get(identifier) or ({'classId': identifier, 'factor': learned[identifier]} if identifier in learned else None)
                for identifier in ORDER]
    return normalise([rule for rule in combined if rule])


def revision(rules):
    return hashlib.sha256(json.dumps({'schema': SCHEMA, 'rules': normalise(rules)}, sort_keys=True).encode()).hexdigest()[:20]


def describe(rules):
    """Short text for a route card and a printed sheet."""
    parts = []
    for rule in normalise(rules):
        label = BY_ID[rule['classId']]['label']
        parts.append(f'{label}禁行' if rule.get('forbidden') else f'{label} ×{rule["factor"]:g}')
    return '、'.join(parts)


def table(classes, area_per_pixel=None, fixed=None, colours=None, learned=None):
    """What the sheet contains, for the settings panel.

    Shares are of the ground a route may use, so the white page around the
    map does not dwarf everything else.
    """
    counts = np.bincount(classes.ravel(), minlength=256)
    walkable = int(counts[1:].sum())
    rows = []
    for item in CLASSES:
        count = int(counts[item['code']])
        row = {'id': item['id'], 'label': item['label'], 'symbol': item['symbol'],
               'color': (colours or {}).get(item['id'], item['color']),
               'defaultFactor': item['default'], 'adjustable': True, 'pixels': count,
               'share': round(count/walkable, 4) if walkable else 0.}
        if area_per_pixel:
            row['areaM2'] = round(count*area_per_pixel, 1)
        if item['id'] in (learned or {}):
            row['learned'] = learned[item['id']]
        rows.append(row)
    for item in FIXED:
        value = (fixed or {}).get(item['id'])
        if value is None:
            continue
        count = int(value) if np.isscalar(value) else int(np.count_nonzero(value))
        row = {'id': item['id'], 'label': item['label'], 'color': item['color'], 'adjustable': False, 'pixels': count}
        if area_per_pixel:
            row['areaM2'] = round(count*area_per_pixel, 1)
        rows.append(row)
    return {'schema': SCHEMA, 'minFactor': MIN_FACTOR, 'maxFactor': MAX_FACTOR, 'classes': rows,
            'editedPixels': int(counts[EDITED])}


def segment_profile(a, b):
    """Pixels a segment touches, and the share of its length inside each.

    A segment between two leaf centres often runs exactly along a pixel
    boundary. Its cost there is the mean of both sides, and a closed pixel
    on either side closes it, as for the graph's own obstacle check.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    delta = b-a
    times = [0., 1.]
    for axis in (0, 1):
        if abs(delta[axis]) < 1e-12:
            continue
        low, high = sorted((a[axis], b[axis]))
        boundaries = np.arange(np.ceil(low-.5), np.floor(high-.5)+1)+.5
        times.extend(((boundaries-a[axis])/delta[axis]).tolist())
    times = np.unique(np.clip(times, 0, 1))
    if len(times) < 2:
        times = np.array([0., 1.])
    middle = a+((times[:-1]+times[1:])/2)[:, None]*delta
    share = np.diff(times)
    share = share/share.sum() if share.sum() > 0 else np.full(len(share), 1/len(share))
    cell = np.floor(middle+.5+1e-9).astype(int)
    on_boundary = np.isclose(middle+.5, np.rint(middle+.5), rtol=0, atol=1e-8)
    cells, weights = [], []
    for index in range(len(cell)):
        options = [cell[index]]
        if on_boundary[index, 0]:
            options += [option-[1, 0] for option in options]
        if on_boundary[index, 1]:
            options += [option-[0, 1] for option in options]
        cells.extend(options); weights.extend([share[index]/len(options)]*len(options))
    cells, inverse = np.unique(np.asarray(cells), axis=0, return_inverse=True)
    return segment_pixels(a, b), cells, np.bincount(inverse.ravel(), weights, minlength=len(cells))


def _edge_changes(graph, costs, closed):
    """Cost ratio and survival of every undirected ground edge that can change.

    Leaf centres lie on a half-pixel lattice, so edges fall into a few
    hundred shapes; each shape's pixel footprint is computed once. Only
    edges with an end near re-costed or closed ground are looked at: most
    rules touch a small part of a sheet.
    """
    weights = graph.weights
    count = weights.shape[0]
    rows = np.repeat(np.arange(count, dtype=np.int32), np.diff(weights.indptr))
    cols = weights.indices
    upper = rows < cols
    surfaces = getattr(graph, 'node_surfaces', None)
    if surfaces is not None:
        ground = graph.surface_order.index('ground')
        upper &= (surfaces[rows] == ground) & (surfaces[cols] == ground)
    # The longest edge spans two leaves and a little: no pixel it touches is
    # farther than this from a pixel one of its two leaves owns.
    reach = 2*graph.step+2
    near = cv2.dilate((closed | (costs != graph.costs)).astype(np.uint8), np.ones((2*reach+1, 2*reach+1), np.uint8)) > 0
    affected = np.zeros(count, bool)
    affected[graph.owner[near & (graph.owner >= 0)]] = True
    affected[getattr(graph, 'base_node_count', count):] = True  # portal vertices own no pixel
    del near
    upper &= affected[rows] | affected[cols]
    position = np.flatnonzero(upper)
    a, b = rows[position], cols[position]
    del rows, upper
    height, width = costs.shape
    start, end = graph.pixels[a], graph.pixels[b]
    doubled_start = np.rint(start*2).astype(np.int64)
    doubled = np.rint((end-start)*2).astype(np.int64)
    # Portal vertices sit wherever the teacher clicked; they take the slow path.
    lattice = (np.abs(start*2-doubled_start).max(axis=1) < 1e-6) & (np.abs((end-start)*2-doubled).max(axis=1) < 1e-6) \
        & ((doubled_start[:, 0] & 1) == (doubled_start[:, 1] & 1)) & (np.abs(doubled).max(axis=1) < 512)
    ratio, keep = np.ones(len(a)), np.ones(len(a), bool)
    base = doubled_start >> 1
    key = ((doubled[:, 0]+512)*1024+(doubled[:, 1]+512))*2+(doubled_start[:, 0] & 1)
    key[~lattice] = -1
    order = np.argsort(key, kind='stable')
    sorted_key = key[order]
    bounds = np.flatnonzero(np.r_[True, sorted_key[1:] != sorted_key[:-1], True])
    for first, last in zip(bounds[:-1], bounds[1:]):
        members = order[first:last]
        if sorted_key[first] < 0:
            for index in members:
                ratio[index], keep[index] = _profile_ratio(graph.costs, costs, closed, *segment_profile(start[index], end[index]))
            continue
        half = .5*(sorted_key[first] & 1)
        delta = doubled[members[0]]/2
        touched, cells, share = segment_profile([half, half], [half+delta[0], half+delta[1]])
        origin = base[members]
        alive = np.ones(len(members), bool)
        for dx, dy in touched:
            x, y = origin[:, 0]+dx, origin[:, 1]+dy
            inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)
            alive &= inside
            alive[inside] &= ~closed[y[inside], x[inside]]
        numerator, denominator = np.zeros(len(members)), np.zeros(len(members))
        for (dx, dy), part in zip(cells, share):
            x, y = np.clip(origin[:, 0]+dx, 0, width-1), np.clip(origin[:, 1]+dy, 0, height-1)
            numerator += part*costs[y, x]; denominator += part*graph.costs[y, x]
        ratio[members] = np.where(denominator > 0, numerator/np.maximum(denominator, 1e-12), 1.)
        keep[members] = alive
    return position, a, b, ratio, keep


def _profile_ratio(old, new, closed, touched, cells, share):
    height, width = old.shape
    inside = (touched[:, 0] >= 0) & (touched[:, 0] < width) & (touched[:, 1] >= 0) & (touched[:, 1] < height)
    if not inside.all() or closed[touched[:, 1], touched[:, 0]].any():
        return 1., False
    x, y = np.clip(cells[:, 0], 0, width-1), np.clip(cells[:, 1], 0, height-1)
    denominator = float(np.sum(share*old[y, x]))
    return (float(np.sum(share*new[y, x]))/denominator if denominator > 0 else 1.), True


def apply(base, classes, rules):
    """The map's graph with one plan's coefficients; `base` is left untouched."""
    rules = normalise(rules)
    if not rules:
        return base
    # A class with a rule costs its coefficient wherever it lies, including
    # the line work absorbed into it; everything else keeps the map's cost.
    factors = np.full(256, np.nan, np.float32)
    forbidden = np.zeros(256, bool)
    for rule in rules:
        item = BY_ID[rule['classId']]
        if rule.get('forbidden'):
            forbidden[item['code']] = True
        else:
            factors[item['code']] = rule['factor']
    if list(base.surface_info('ground')['origin']) != [0, 0] or not base.weights.has_sorted_indices:
        raise ValueError('地面通行图的范围无效')
    if classes.shape != base.costs.shape:
        raise ValueError('图例类别与通行图尺寸不一致，请先更新通行识别')
    closed = forbidden[classes] & (base.costs > 0)
    costs = factors[classes]
    unchanged = np.isnan(costs) | (base.costs <= 0)
    costs[unchanged] = base.costs[unchanged]
    del unchanged
    if not closed.any() and np.array_equal(costs, base.costs):
        return base  # the sheet has none of the ground these rules are about
    position, a, b, ratio, keep = _edge_changes(base, costs, closed)
    graph = copy.copy(base)
    graph.__dict__.pop('_component_trees', None)
    weights, lengths = base.weights, base.lengths
    count = weights.shape[0]
    data = weights.data.copy()
    # The opposite direction of each edge sits at a known place of the same
    # canonical index, so both directions get the identical new weight.
    keys = np.repeat(np.arange(count, dtype=np.int64), np.diff(weights.indptr))*count+weights.indices
    mirror = np.searchsorted(keys, b.astype(np.int64)*count+a)
    del keys
    if not np.array_equal(weights.indices[mirror], a):
        raise ValueError('通行图的连接不是成对的')
    changed = np.zeros(len(data), bool)
    changed[position[ratio != 1]] = True; changed[mirror[ratio != 1]] = True
    data[position] *= ratio; data[mirror] *= ratio
    if keep.all():
        graph.weights = csr_matrix((data, weights.indices, weights.indptr), shape=weights.shape)
        graph.legend_changed = changed
    else:
        kept = np.ones(len(data), bool)
        kept[position[~keep]] = False; kept[mirror[~keep]] = False
        rows = np.repeat(np.arange(count, dtype=np.int32), np.diff(weights.indptr))
        indptr = np.r_[0, np.cumsum(np.bincount(rows[kept], minlength=count))].astype(weights.indptr.dtype)
        del rows
        indices = weights.indices[kept]
        graph.weights = csr_matrix((data[kept], indices, indptr), shape=weights.shape)
        graph.lengths = csr_matrix((lengths.data[kept], indices.copy(), indptr.copy()), shape=lengths.shape)
        graph.legend_changed = changed[kept]
    del data, changed
    costs[closed] = 0
    owner = base.owner
    if closed.any():
        owner = base.owner.copy()
        owner[closed] = -1
        # A leaf whose centre fell on closed ground has lost every edge; what
        # is left of it must not be offered as a place to arrive.
        ground_count = getattr(base, 'base_node_count', count)
        dead = np.flatnonzero((np.diff(graph.weights.indptr)[:ground_count] == 0) & (np.diff(weights.indptr)[:ground_count] > 0))
        if len(dead):
            lost = np.zeros(count+1, bool)
            lost[dead] = True
            owner[lost[owner]] = -1  # owner -1 reads the spare last entry, which is False
    graph.costs, graph.owner = costs, owner
    if getattr(base, 'surface_data', None) is not None:
        graph.surface_data = {**base.surface_data, 'ground': {**base.surface_data['ground'], 'costs': costs, 'owner': owner}}
    graph.terrain_costs = base.costs
    if not keep.all():
        graph.component_count, graph.components = connected_components(graph.weights, directed=False)
    graph.legend_rules = rules
    graph.base_content_hash = getattr(base, 'base_content_hash', base.content_hash)
    graph.content_hash = hashlib.sha256((base.content_hash+SCHEMA+revision(rules)).encode()).hexdigest()
    return graph
