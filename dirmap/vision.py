"""Colour/shape extraction with separate course ink and forbidden masks.

The output is a candidate interpretation. Grey buildings, blue water, dark
green and detected purple hatching are hard obstacles; ambiguous markings
remain visible for review. Source pixels are never overwritten.
"""

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import zipfile

import cv2
import numpy as np

from .reference import polygon_properties
from .symbols import classify_course_symbols, course_ink_mask, course_symbol
from .overprint import annotation_mask, restore, continue_roof_boundaries
from .stairs import detect_stairs
from .hatching import lower_level_hatching
from .protocol import TERRAIN_SCHEMA
from .images import read_map_image
from .sheet import photo_regions, numbered_panels, cartographic_image, photograph_mask, label_photos, label_last_photo, link_photos, fill_panel_gaps
from .network_registration import map_footprint, map_body
from .contours import extract as extract_contours
from .point_symbols import recover_point_ink
from .canopies import open_boundaries as canopy_boundaries
from .earth_banks import detect_earth_banks
from .footpaths import detect_footpaths, solid_area, solid_roofs
from .legend import neutral as neutralise_sheet
from .undergrowth import detect_undergrowth
from . import native
from . import photo_sheet


def read_image(path, target_size=None):
    return read_map_image(path, target_size)[0]


def colour_masks(image, printed_course=False):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    fast = native.colour_masks(image, hsv, printed_course=printed_course)
    if fast is not None:
        return fast
    b, g, r = (channel.astype(np.int16) for channel in cv2.split(image))
    h, s, v = cv2.split(hsv)
    purple = ((r-g > 22) & (b-g > 18) & (r > 85) & (b > 75)).astype(np.uint8)*255
    if printed_course:
        purple = cv2.bitwise_or(purple, photo_sheet.printed_course_mask(image))
    water = (((b-r > 24) & (g-r > 15) & (g > 95) & (h > 78) & (h < 111)) & (purple == 0)).astype(np.uint8)*255
    # The supplied roof fill straddles V=179 after JPEG compression (and
    # after removing purple overprint). A cutoff at that value breaks a
    # solid roof into traversable speckles. Keep the medium grey palette;
    # light grey canopies/passages (about V=215) remain separate.
    building = ((s < 48) & (v > 58) & (v < 196)).astype(np.uint8)*255
    saturated_green = (h >= 31) & (h <= 90) & (s > 200) & (g-r > 4)
    green = (((g-r > 9) & (g-b > 8) & (h >= 32) & (h <= 90)) | saturated_green).astype(np.uint8)*255
    dark_green = ((green > 0) & (v < 159) & (s > 80)).astype(np.uint8)*255
    black = ((v < 108) & (s < 115)).astype(np.uint8)*255
    # Olive green is the ISSprOM settlement/out-of-bounds fill, unlike yellow
    # open land or light green vegetation. Bright red custom course ink is
    # unknown, never treated as a new road.
    # The park's olive out-of-bounds ink is *more* saturated than the campus
    # print (RGB about 164, 180, 25). Saturation must not exempt it from this
    # rule. Bright vegetation is greener (H about 55) or brighter (V >= 216).
    olive = ((h >= 22) & (h <= 39) & (s > 62) & (v < 216) & (v > 90)).astype(np.uint8)*255
    if printed_course:
        course_ink = purple
        course_shades = photo_sheet.printed_course_shades(image)
        course_text = purple
    else:
        ink_threshold = max(45., float(np.percentile(s[purple > 0], 90))*.55) if np.any(purple) else 100.
        course_ink = purple & ((s >= ink_threshold).astype(np.uint8)*255)
        # How strongly each pixel is course ink, for reading small numbers: on a
        # recompressed copy the cut masks above leave ragged digits.
        course_shades = np.clip((np.minimum(r-g, b-g)-12)*(255/70), 0, 255).astype(np.uint8)
        course_text = cv2.bitwise_and(purple, (s >= 100).astype(np.uint8)*255)
    return dict(purple=purple, water=water, building=building, green=green,
                dark_green=dark_green, black=black, olive=olive,
                course_ink=course_ink, course_shades=course_shades,
                course_text=course_text)


def north_guides(mask, native, thin=None):
    """Find a repeated parallel guide family even on a photo montage.

    A map may occupy only part of the upload. Requiring each guide to span
    most of the whole image missed clean HD strokes and split the campus
    into strips. Short strokes need regularly spaced parallel neighbours;
    a lone stream or an arbitrary water edge is not enough evidence.
    """
    height, width = mask.shape
    guides = np.zeros_like(mask)
    source = mask if thin is None else thin
    lines = cv2.HoughLinesP(source, 1, np.pi/720, threshold=max(60, int(height*.12)),
                            minLineLength=max(150, int(height*.25)), maxLineGap=max(8, int(height*.06)))
    candidates = []
    for line in lines[:, 0] if lines is not None else []:
        x1, y1, x2, y2 = map(int, line)
        if abs(x2-x1) >= abs(y2-y1)*.12:
            continue
        slope = (x2-x1)/(y2-y1)
        middle_x = x1+(height/2-y1)*slope
        candidate = (middle_x, slope, min(y1, y2), max(y1, y2), (x1, y1, x2, y2))
        # Hough often emits both edges of the same anti-aliased stroke.
        same = next((i for i, c in enumerate(candidates) if abs(c[0]-middle_x) < native*2), None)
        if same is None:
            candidates.append(candidate)
        elif abs(y2-y1) > candidates[same][3]-candidates[same][2]:
            candidates[same] = candidate
    candidates.sort()
    accepted = {i for i, c in enumerate(candidates) if c[3]-c[2] >= height*.85}
    family = set()
    for i in range(len(candidates)-2):
        a, b, c = candidates[i:i+3]
        first, second = b[0]-a[0], c[0]-b[0]
        overlap = min(v[3] for v in (a, b, c))-max(v[2] for v in (a, b, c))
        ratio = second/first if first else 0
        # One guide can disappear inside buildings, a lake or overprint.
        # A tightly matched double spacing still gives three observations;
        # do not accept arbitrary pairs of parallel streams as a family.
        regular = .88 <= ratio <= 1.12 or abs(ratio-2) <= .06 or abs(ratio-.5) <= .015
        if (min(first, second) >= max(native*8, width*.02) and regular
                and max(v[1] for v in (a, b, c))-min(v[1] for v in (a, b, c)) < .01
                and overlap > height*.12):
            accepted.update((i, i+1, i+2))
            family.update((i, i+1, i+2))
    for i in accepted:
        x1, y1, x2, y2 = candidates[i][4]
        cv2.line(guides, (x1, y1), (x2, y2), 255, native)
    if family:
        # Hough reports only strokes longer than a quarter of the page, and
        # only the part it followed. A guide cut short by buildings or by the
        # edge of a map inset stayed a wall of "water" and fenced off whole
        # strips of the map. A proven family is a lattice: follow every line
        # of it across the page on the thin blue actually printed there.
        lines = [locate_guide(mask, *candidates[i][:2], native) or candidates[i][:2] for i in sorted(family)]
        middles, slope = np.array([line[0] for line in lines]), float(np.median([line[1] for line in lines]))
        step, lean = np.diff(middles).min(), abs(slope)*height/2
        # The base step is held to the minimum a regular triple needs: the
        # neighbouring ends of two triples can lie closer than either spacing
        # and would otherwise define a lattice fine enough to meet any stream.
        if step >= max(native*8, width*.02):
            index = np.rint((middles-middles[0])/step)
            spacing, origin = np.polyfit(index, middles, 1)
            # Lines that do not share one lattice are not one family; whole base
            # steps only, so a waterway halfway between two guides is untouched.
            if np.abs(origin+index*spacing-middles).max() < native:
                for middle in np.arange(origin-spacing*np.floor((origin+lean)/spacing), width+lean, spacing):
                    # Where Hough saw no line the lattice only predicts one.
                    known = int(np.abs(middles-middle).argmin())
                    erase_guide(guides, mask, lines[known] if abs(middles[known]-middle) < native
                                else locate_guide(mask, middle, slope, native, True), native)
    return guides


def guide_band(mask, middle, slope, reach):
    """Blue pixels within `reach` columns of a near-vertical line, row by row."""
    height, width = mask.shape
    rows = np.arange(height)[:, None]
    columns = np.rint(middle+(rows-height/2)*slope).astype(int)+np.arange(-reach, reach+1)
    return columns, (mask[rows, columns.clip(0, width-1)] > 0) & (columns >= 0) & (columns < width)


def locate_guide(mask, middle, slope, native, predicted=False):
    """Refit a guide on the thin stroke printed along it.

    Hough angles come in quarter-degree steps, so a line it reported can be
    several pixels off at the page ends and is refitted freely. A lattice
    position Hough did not report is only a prediction: there a stroke counts
    within half a stroke width of the predicted line and merely shifts it
    sideways, so a waterway or a blue symbol beside the line can never draw
    the search onto itself. Blue that reaches the edge of the search band has
    an unknown width and is no evidence. Without a collinear thin stroke
    there is no guide to remove.
    """
    columns, band = guide_band(mask, middle, slope, native)
    first, last = band.argmax(1), 2*native-band[:, ::-1].argmax(1)
    thin = band.any(1) & (last-first < native-1) & ~band[:, 0] & ~band[:, -1]
    y, x = np.flatnonzero(thin)-mask.shape[0]/2, columns[thin, 0]+(first[thin]+last[thin])/2
    if predicted:
        offset, reach = x-middle-slope*y, max(2, native//2)
        near = np.abs(offset) <= reach
        # Blue that drifts from one side of the line to the other is a stream
        # meeting it at a shallow angle, not a stroke lying on it.
        if near.sum() < native*3 or abs(np.polyfit(y[near], offset[near], 1)[0])*np.ptp(y[near]) > reach:
            return None
        return float(middle+np.median(offset[near])), slope
    if not thin.any():
        return None
    line = slope, middle+np.bincount(first[thin]+last[thin]).argmax()/2-native
    for reach in (native/2, 2, 1.5):
        near = np.abs(x-np.polyval(line, y)) <= reach
        if near.sum() < native*3:
            return None
        line = np.polyfit(y[near], x[near], 1)
    return (float(line[1]), float(line[0])) if abs(line[0]-slope) < .01 else None


def erase_guide(guides, mask, line, native):
    """Mark the stretches where a located guide runs alone along its line.

    Only a stroke narrower than `native` whose rows add up to a meaningful
    length is a guide; a few short blue marks on the line are not. Blue
    that comes in across the band beside the line is something else: the
    rows from where it traverses one flank to where it traverses the other
    are left alone, so a stream crossing a guide at 15 degrees or more stays
    unbroken (measured for strokes of 1-3 px) and a lake keeps its shore.
    """
    if line is None:
        return
    columns, band = guide_band(mask, *line, native)
    half, reach, column = native//2, native//4, np.ones((native, 1), np.uint8)
    # Course overprint smears the printed stroke a few pixels sideways:
    # take the whole run of blue through the line on each row.
    run = np.cumsum(band & ~np.pad(band, ((0, 0), (1, 0)))[:, :-1], 1)*band
    centre = run[:, native-reach:native+reach+1].max(1, keepdims=True)
    stroke = (run == centre) & (centre > 0)
    crossed = np.zeros((len(band), 1), np.uint8)
    for flank in band[:, :native-half], band[:, native+half+1:]:
        # A steep stream needs many rows to pass a flank. What tells it from
        # smear is that its blue hangs together from one edge to the other.
        _, labels, stats, _ = cv2.connectedComponentsWithStats(flank.astype(np.uint8), connectivity=8)
        spans = stats[:, cv2.CC_STAT_WIDTH] == flank.shape[1]
        spans[0] = False
        crossed |= spans[labels].any(1, keepdims=True).astype(np.uint8)
    crossed = cv2.morphologyEx(crossed, cv2.MORPH_CLOSE, np.ones((native*5, 1), np.uint8))
    along = (stroke.any(1, keepdims=True) & (stroke.sum(1, keepdims=True) < native)
             & ~stroke[:, :1] & ~stroke[:, -1:] & (crossed == 0)).astype(np.uint8)
    # A small interruption does not end a guide, but only rows that really
    # carry the stroke count towards its length.
    _, labels, stats, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(along, cv2.MORPH_CLOSE, column))
    long = np.bincount(labels.ravel(), along.ravel(), len(stats)) >= native*3
    long[0] = False
    stroke &= (along > 0) & long[labels]
    guides[np.nonzero(stroke)[0], columns[stroke]] = 255


def native_stroke(shape):
    """Width in pixels from which blue is a water body rather than a line."""
    return max(5, int(round(np.sqrt(shape[0]*shape[1])/420)) | 1)


def water_obstacles(mask):
    """Keep water bodies and narrow streams, removing evidenced north guides."""
    native = native_stroke(mask.shape)
    bodies = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((native, native), np.uint8))
    interior = cv2.erode(bodies, np.ones((3, 3), np.uint8))
    thin = cv2.bitwise_and(mask, cv2.bitwise_not(interior))
    guides = north_guides(mask, native, thin=thin)
    # Wide blue bodies survive even where a magnetic-north line crosses them.
    return cv2.bitwise_or(bodies, cv2.bitwise_and(mask, cv2.bitwise_not(guides)))


def close_guide_slits(water, kept, fills):
    """Give a removed north guide back to the filled obstacle it was printed across.

    The stroke is blue, not grey or olive, so once it is no longer water it
    is free ground: a slit a few pixels wide straight through a roof or a
    forbidden area, which a route may follow. Guides run within 7 degrees of
    vertical, so a stroke pixel belongs to a fill that lies on both sides of
    it along its row, less than the native stroke width apart. Between two
    different fills it joins the one listed later. A stroke with open ground
    on either side stays open, and nothing outside the stroke changes.
    """
    stroke = cv2.bitwise_and(water, cv2.bitwise_not(kept))
    if not stroke.any():
        return
    stroke = cv2.dilate(stroke, np.ones((3, 3), np.uint8))  # anti-aliased fringe
    for taken in (kept, *fills):
        stroke &= ~taken  # only open pixels can join a fill
    span, solid = np.ones((1, native_stroke(water.shape)), np.uint8), np.zeros_like(water)
    for fill in fills:
        solid |= fill
        fill |= cv2.morphologyEx(solid, cv2.MORPH_CLOSE, span) & stroke
        solid |= fill
        stroke &= ~fill


def paved_boundaries(image, masks, controls):
    """Thin ink separating light paving from open green is an area boundary.

    On clean scans, black blended with green becomes a continuous dark-green
    fringe. Treating every fringe pixel as dense vegetation made the same
    path accessible only after JPEG damage broke the line. Require both
    visible surface colours, the print-scale thin stroke and an extended
    boundary. A thick wall, roof, water or forbidden fill is never removed.
    """
    hue, saturation, value = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2HSV))
    paving = (hue <= 25) & (saturation >= 18) & (saturation <= 100) & (value >= 205)
    open_green = (masks['green'] > 0) & (masks['olive'] == 0) & (saturation >= 100) & (
        (value >= 195) | ((value >= 159) & (saturation > 200)))
    if not paving.any() or not open_green.any():
        return np.zeros(value.shape, np.uint8)
    radius = float(np.median([c['radiusPx'] for c in controls])) if controls else 15.
    width_limit = max(1.4, radius/30*1.6+.25)
    to_paving = cv2.distanceTransform((~paving).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    to_green = cv2.distanceTransform((~open_green).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    edge = ((masks['black'] > 0) | (masks['dark_green'] > 0) | (masks['olive'] > 0)) & (to_paving+to_green <= width_limit+2)
    edge &= masks['water'] == 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(edge.astype(np.uint8), 8)
    keep = np.zeros(count, bool)
    for i in range(1, count):
        # A tree, pillar or isolated dark fleck is not a long surface border.
        keep[i] = max(stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]) >= max(12., radius*.65)
    return keep[labels].astype(np.uint8)*255


def region_features(mask, kind, image_area, close=3):
    cleaned = mask
    if kind == 'water':
        # Remove long north guides explicitly. Opening before closing would
        # also erase the thin blue strips BETWEEN purple forbidden hatching
        # and lose the actual lake as a geographic landmark.
        cleaned = water_obstacles(mask)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, np.ones((close, close), np.uint8))
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    features = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if not max(90, image_area*0.00004) < area < image_area*0.10:
            continue
        perimeter = cv2.arcLength(contour, True)
        polygon = cv2.approxPolyDP(contour, 0.006*perimeter, True).reshape(-1, 2)
        properties = polygon_properties(polygon)
        if properties and properties['aspect'] < 9:
            features.append({'kind': kind, **properties})
    return sorted(features, key=lambda f: -f['area'])


def black_roofs(black, roofs, controls, image_area):
    """Solid black roofs, as forest and park maps print them, for matching.

    A sprint map fills roofs grey; a forest-style map fills them black like
    its paths, fences and lettering. Opening by about 0.6 mm at print scale,
    a fifth of a control circle's radius, keeps only areas too wide for a
    line or a letter. Black outlining a grey roof adds no new landmark.
    """
    radii = [c['radiusPx'] for c in controls if c.get('role', 'control') == 'control']
    size = round(float(np.median(radii))*.2) if radii else round(np.sqrt(image_area)/420)
    size = max(3, size) | 1
    solid = cv2.morphologyEx(black, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
    grey = cv2.morphologyEx(roofs, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    result = []
    for feature in region_features(solid, 'building', image_area):
        outline = np.round(feature['points']).astype(np.int32)
        x, y, w, h = cv2.boundingRect(outline)
        inside = np.zeros((h, w), np.uint8)
        cv2.fillPoly(inside, [outline-[x, y]], 1)
        if np.mean(grey[y:y+h, x:x+w][inside > 0] > 0) < .2:
            result.append({**feature, 'ink': 'black'})
    return result


def water_under_overprint(water, purple):
    """Join visible water through thin purple ink for geographic matching.

    Measure the actual nearby stroke width, so enlarging a map or cropping
    its margins does not turn a hatched lake into dozens of small ponds.
    Only hidden purple pixels can be filled; visible land and the source
    traversability masks are left untouched.
    """
    if not np.any(water) or not np.any(purple):
        return water
    nearby = (cv2.dilate(water, np.ones((31, 31), np.uint8)) > 0) & (purple > 0)
    if not nearby.any():
        return water
    distance = cv2.distanceTransform(purple, cv2.DIST_L2, 3)
    size = min(31, max(3, int(np.ceil(2*np.percentile(distance[nearby], 95)+2)) | 1))
    joined = cv2.morphologyEx(water, cv2.MORPH_CLOSE, np.ones((size, size), np.uint8))
    return water | (joined & purple)


def registration_features(image, controls, masks=None):
    """Geometric landmarks, shared by recognition and exposure recovery."""
    masks = colour_masks(image) if masks is None else masks
    height, width = image.shape[:2]
    # Antialiased black paths have grey rims. Closing those rims first
    # invents solid grey roofs around roads and even whole forest clearings.
    # Require actual filled-grey support before joining small print gaps.
    grey = cv2.morphologyEx(masks['building'], cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    features = region_features(grey, 'building', height*width, close=5)
    features += region_features(water_under_overprint(masks['water'], masks['purple']), 'water', height*width, close=7)
    h, s, v = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2HSV))
    pitch_ink = ((h >= 12) & (h <= 34) & (s >= 65) & (s <= 180) & (v > 200)).astype(np.uint8)*255
    for feature in region_features(pitch_ink, 'pitch', height*width, close=5):
        rect = cv2.minAreaRect(np.asarray(feature['points'], np.float32))
        rectangularity = feature['area']/max(1, rect[1][0]*rect[1][1])
        if rectangularity > .72 and feature['area'] > height*width*.0004 and feature['aspect'] < 3.5:
            feature['rectangularity'] = float(rectangularity)
            features.append(feature)
    del h, s, v, pitch_ink
    features += black_roofs(masks['black'], grey, controls, height*width)
    return features


def refine_circle(ink, pixel, radius):
    """Fit the stroke centreline at working resolution, after coarse Hough.

    Maximizing ring coverage on the 1800 px search image has a flat optimum
    across the ink's thickness. Its subpixel bias becomes several working
    pixels and can put a control on the wrong side of a facade. Radial stroke
    midpoints give both JPEG variants the same geometric centre, independently
    of terrain or of whether a proposed route happens to be reachable.
    """
    seed = np.asarray(pixel, float)
    centre, original_radius = seed.copy(), radius
    angles = np.linspace(0, 2*np.pi, 360, endpoint=False)
    directions = np.column_stack((np.cos(angles), np.sin(angles)))
    for _ in range(4):
        reach = max(5., radius*.18)
        distances = radius+np.arange(-reach, reach+.25, .5)
        points = centre+directions[:, None, :]*distances[None, :, None]
        samples = cv2.remap(ink, points[:, :, 0].astype(np.float32), points[:, :, 1].astype(np.float32),
                            cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
        padded = np.zeros((360, len(distances)+2), dtype=np.int8)
        padded[:, 1:-1] = samples > 0
        diff = np.diff(padded, axis=1)
        sr, sc = np.nonzero(diff == 1)
        _, ec = np.nonzero(diff == -1)
        max_thick = max(4., radius*.18)
        keep = (sc > 0) & (ec < len(distances)) & ((ec-sc)*.5 <= max_thick)
        sr, sc, ec = sr[keep], sc[keep], ec[keep]
        if not len(sr):
            return pixel, original_radius
        mids = .5*(distances[sc]+distances[ec-1])
        errs = np.abs(mids-radius)
        # Group runs by ray index (sr is non-decreasing) and pick the run nearest `radius`.
        breaks = np.flatnonzero(np.r_[True, sr[1:] != sr[:-1]])
        chosen_rays = sr[breaks]
        best_mids = np.empty(len(breaks), dtype=float)
        ends = np.r_[breaks[1:], len(sr)]
        for k, (start_i, end_i) in enumerate(zip(breaks.tolist(), ends.tolist())):
            if end_i-start_i == 1:
                best_mids[k] = mids[start_i]
            else:
                best_mids[k] = mids[start_i+int(np.argmin(errs[start_i:end_i]))]
        sectors = chosen_rays//90
        if len(chosen_rays) < 240 or min(np.bincount(sectors, minlength=4)) < 45:
            return pixel, original_radius
        local = directions[chosen_rays]*best_mids[:, None]
        for _ in range(3):
            fit = np.linalg.lstsq(np.column_stack((2*local, np.ones(len(local)))),
                                  np.sum(local*local, axis=1), rcond=None)[0]
            offset = fit[:2]
            fitted_radius = np.sqrt(max(0., fit[2]+sum(offset**2)))
            residual = np.linalg.norm(local-offset, axis=1)-fitted_radius
            deviation = np.abs(residual-np.median(residual))
            local = local[deviation <= max(.8, 3*np.median(deviation))]
            if len(local) < 200:
                return pixel, original_radius
        centre += offset
        radius = float(fitted_radius)
        if np.linalg.norm(centre-seed) > max(3., original_radius*.18) or abs(radius-original_radius) > max(3., original_radius*.2):
            return pixel, original_radius
    return centre.tolist(), radius


def overprinted_course_ink(image):
    """Course purple printed with the overprint effect, over any ground.

    Overprinted ink multiplies the colour beneath: magenta over yellow open
    land prints red, over green dark violet. Dividing by the local ground,
    the median of a window much wider than the ink lines, recovers the ink
    colour. Only a strongly purple result counts; pale greys over green and
    black lines over anything do not.
    """
    ground = cv2.medianBlur(image, 15)
    ink = cv2.divide(image, ground, scale=255).astype(np.int16)
    b, g, r = ink[..., 0], ink[..., 1], ink[..., 2]
    darker = np.abs(image.astype(np.int16)-ground).sum(axis=2) > 60
    return ((r-g > 60) & (b-g > 40) & (r > 85) & (b > 75) & darker).astype(np.uint8)*255


def _hough_and_distance(mask):
    smoothed = cv2.GaussianBlur(mask, (3, 3), 0.8)
    distance = cv2.distanceTransform(255-mask, cv2.DIST_L2, 3)
    min_radius = 8
    max_radius = max(min_radius+2, min(120, round(min(mask.shape)*.24)))
    circles = cv2.HoughCircles(smoothed, cv2.HOUGH_GRADIENT, dp=1,
                               minDist=8, param1=80, param2=13,
                               minRadius=min_radius, maxRadius=max_radius)
    return distance, circles, min_radius


def detect_controls(purple, image=None):
    """Course circles in the course ink mask.

    Given the map `image`, a second pass also reads ink printed with the
    overprint effect, and judges a ring only where dark lines do not hide it:
    overprinted magenta over a black path prints nearly black. That pass only
    adds circles; ones the plain ink shows stay exactly as found.
    """
    height, width = purple.shape
    scale = min(2., 1800/max(height, width))
    interpolation = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
    mask = cv2.resize(purple, None, fx=scale, fy=scale, interpolation=interpolation)
    mask = (mask > 75).astype(np.uint8)*255
    if image is not None:
        small = cv2.resize(image, mask.shape[::-1], interpolation=interpolation)
        if _stage_workers() > 1:
            def _prepare_pass2():
                m2 = mask | overprinted_course_ink(small)
                occ = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)[..., 2] < 110
                return m2, occ, _hough_and_distance(m2)
            with ThreadPoolExecutor(max_workers=2) as pool:
                p2_future = pool.submit(_prepare_pass2)
                candidates = ring_candidates(mask, scale)
                mask2, occluded, precomp2 = p2_future.result()
        else:
            candidates = ring_candidates(mask, scale)
            mask2 = mask | overprinted_course_ink(small)
            occluded = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)[..., 2] < 110
            precomp2 = None
        # Cartographers cut circles to leave important ground detail visible.
        # Only look for these incomplete rings at a size established by at
        # least three independent, complete circles on this sheet.
        radius = repeated_ring_radius(distinct_rings(candidates))
        candidates += ring_candidates(mask2, scale, occluded, known=candidates, gap_radius=radius, precomputed=precomp2)
    else:
        candidates = ring_candidates(mask, scale)
    return accept_rings(candidates, purple)


def ring_candidates(mask, scale, occluded=None, known=(), gap_radius=None, precomputed=None):
    if precomputed is not None:
        distance, circles, min_radius = precomputed
    else:
        distance, circles, min_radius = _hough_and_distance(mask)
    if circles is None:
        return []
    support = mask > 0 if occluded is None else (mask > 0) | occluded
    seen = np.array([c['pixel'] for c in known], dtype=float).reshape(-1, 2)*scale
    native_out = native.refine_rings(mask, distance, support, occluded, circles[0], seen, scale, min_radius, gap_radius)
    if native_out is not None:
        valid_flags, ring_data = native_out
        candidates = []
        for idx in np.flatnonzero(valid_flags):
            px, py, rad_px, cov, rdens = ring_data[idx]
            candidates.append({'pixel': [float(px), float(py)],
                               'radiusPx': float(rad_px), 'confidence': round(float(cov), 3),
                               'ringDensity': round(float(rdens), 3),
                               'state': 'candidate', 'labelSource': 'unread', 'label': ''})
        return candidates
    candidates = []
    theta = np.linspace(0, 2*np.pi, 120, endpoint=False)
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    h_mask, w_mask = mask.shape
    rough_offsets = np.array([-3., 0., 3.])[:, None]
    for x, y, radius in circles[0]:
        if x-radius < 0 or y-radius < 0 or x+radius >= w_mask or y+radius >= h_mask:
            continue
        if len(seen) and np.min(np.hypot(*(seen-[x, y]).T)) < radius*.8:
            continue
        # Most Hough votes in text and hatching are not rings. Reject poor
        # seeds cheaply before the more precise centre/radius refinement.
        rr = radius+rough_offsets
        xx = np.clip(np.rint(x+rr*cos_t).astype(int), 0, w_mask-1)
        yy = np.clip(np.rint(y+rr*sin_t).astype(int), 0, h_mask-1)
        if np.mean(np.min(distance[yy, xx], axis=0) < 3) < .65:
            continue
        # Refine the Hough radius and centre on the original ink. A one-pixel
        # error can suppress a genuine thin circle at this working scale.
        shifts = np.linspace(-min(4., radius*.15), min(4., radius*.15), 5)
        radius_shifts = np.linspace(-min(3., radius*.15), min(3., radius*.15), 7)
        # Every shifted ring at once, in (x, y, radius) order: the first best wins.
        delta_x, delta_y, delta_r = (grid.ravel() for grid in np.meshgrid(shifts, shifts, radius_shifts, indexing='ij'))
        ring_x = np.rint((x+delta_x)[:, None]+(radius+delta_r)[:, None]*cos_t).astype(int)
        ring_y = np.rint((y+delta_y)[:, None]+(radius+delta_r)[:, None]*sin_t).astype(int)
        inside = (ring_x.min(axis=1) >= 0) & (ring_y.min(axis=1) >= 0) & (ring_x.max(axis=1) < w_mask) & (ring_y.max(axis=1) < h_mask)
        if not inside.any():
            continue
        values = np.where(inside, support[np.clip(ring_y, 0, h_mask-1), np.clip(ring_x, 0, w_mask-1)].mean(axis=1), -1.)
        best = int(np.argmax(values))
        x, y, radius = float(x+delta_x[best]), float(y+delta_y[best]), float(radius+delta_r[best])
        if radius < min_radius or x-radius < 2 or y-radius < 2 or x+radius >= w_mask-2 or y+radius >= h_mask-2:
            continue
        offsets = np.linspace(-min(2., radius*.08), min(2., radius*.08), 5)[:, None]
        xx = np.clip(np.rint(x+(radius+offsets)*cos_t).astype(int), 0, w_mask-1)
        yy = np.clip(np.rint(y+(radius+offsets)*sin_t).astype(int), 0, h_mask-1)
        covered = np.min(distance[yy, xx], axis=0) < max(.8, min(1.2, radius*.045))
        hidden = np.zeros_like(covered)
        if occluded is not None:
            # A dark path printed across the ring hides it; judge the rest.
            ring_x = np.clip(np.rint(x+radius*cos_t).astype(int), 0, w_mask-1)
            ring_y = np.clip(np.rint(y+radius*sin_t).astype(int), 0, h_mask-1)
            hidden = occluded[ring_y, ring_x] & ~covered
            if hidden.mean() > .15:
                continue
        coverage = float(covered.sum()/max(1, (~hidden).sum()))
        quadrants = [c.sum()/max(1, (~h).sum()) for c, h in zip(np.array_split(covered, 4), np.array_split(hidden, 4))]
        inner_r = max(2, round(radius*.55))
        inner = mask[max(0, round(y)-inner_r):round(y)+inner_r,
                     max(0, round(x)-inner_r):round(x)+inner_r]
        density = np.mean(inner > 0) if inner.size else 1
        d3 = np.array([-1., 0., 1.])[:, None]
        xx = np.rint(x+(radius+d3)*cos_t).astype(int)
        yy = np.rint(y+(radius+d3)*sin_t).astype(int)
        ring_density = float(np.mean(mask[yy, xx] > 0))
        complete = coverage >= .94 and min(quadrants) >= .80
        partial = False
        if not complete and gap_radius is not None and .88*gap_radius <= radius/scale <= 1.12*gap_radius:
            # Need ink on at least 3/4 of the circumference, every quadrant,
            # and no single gap over 60 degrees. A C, semicircle, hatching or
            # a filled patch cannot supply the same distributed evidence.
            missing = ~(covered | hidden)
            runs = np.diff(np.flatnonzero(np.r_[True, ~np.tile(missing, 2), True])) - 1
            partial = (covered.mean() >= .75 and coverage >= .82 and min(quadrants) >= .3
                       and runs.max(initial=0) <= len(theta)/6 and ring_density-density >= .35)
        if not (complete or partial) or density > .32 or ring_density-density < .25:
            continue
        candidates.append({'pixel': [float(x/scale), float(y/scale)],
                           'radiusPx': float(radius/scale), 'confidence': round(coverage, 3),
                           'ringDensity': round(ring_density, 3),
                           'state': 'candidate', 'labelSource': 'unread', 'label': ''})
    return candidates


def distinct_rings(candidates):
    # Nested rings at the finish are ONE checkpoint. Keep the stronger fit.
    accepted = []
    for item in sorted(candidates, key=lambda c: -c['confidence']):
        if any(np.linalg.norm(np.array(item['pixel'])-other['pixel']) < max(item['radiusPx'], other['radiusPx'])*.8
               for other in accepted):
            continue
        accepted.append(item)
    return accepted


def repeated_ring_radius(candidates):
    if len(candidates) >= 3:
        # A sheet's printed control circles share a scale; the holes in
        # nearby numerals are usually much smaller. Infer that scale from
        # repeated rings instead of tying it to image or paper dimensions.
        radii = np.asarray([item['radiusPx'] for item in candidates])
        support = np.abs(np.log(radii[:, None]/radii[None, :])) <= np.log(1.18)
        counts = support.sum(axis=1)
        best = max(range(len(radii)), key=lambda i: (counts[i], radii[i]))
        if counts[best] >= 3:
            return float(np.median(radii[support[best]]))
    return None


def accept_rings(candidates, purple):
    accepted = distinct_rings(candidates)
    typical = repeated_ring_radius(accepted)
    if typical is not None:
        accepted = [item for item in accepted if .68*typical <= item['radiusPx'] <= 1.45*typical]
    for item in accepted:
        item['pixel'], item['radiusPx'] = refine_circle(purple, item['pixel'], item['radiusPx'])
    accepted.sort(key=lambda c: (c['pixel'][1], c['pixel'][0]))
    for index, control in enumerate(accepted):
        control['id'] = f'c{index+1}'
        control['label'] = f'待核{index+1}'
        control['required'] = True
        control['serviceBaseSec'] = 5
        control['servicePerPersonSec'] = 1
    return accepted


def rings_on_map(image, controls):
    """Split course rings into those on the printed map and those beside it.

    A collage also carries a title, captions and a legend, and a squarish
    character such as 园 or 由 passes for a ring of the right size. The open
    land's hull alone is not the map, though: it leaves out a quarter printed
    as grey roofs and took every target of an old town for such a stray. A
    ring belongs to the map when either the hull or the connected body of
    printed ink holds its centre. Without either there is nothing to judge by.
    """
    height, width = image.shape[:2]
    factor = min(1., 1400/max(height, width))
    small = cv2.resize(image, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
    hull, body = map_footprint(small), map_body(small)
    if hull is None and body is None:
        return controls, []
    outline = None if hull is None else (hull/factor).astype(np.float32)
    away = None if body is None else cv2.distanceTransform(255-body, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)/factor
    inside, outside = [], []
    for control in controls:
        x, y = control['pixel']
        on_map = outline is not None and cv2.pointPolygonTest(outline, (x, y), True) >= -1.5*control['radiusPx']
        if not on_map and away is not None:
            row, column = min(away.shape[0]-1, int(y*factor)), min(away.shape[1]-1, int(x*factor))
            on_map = away[row, column] <= control['radiusPx']
        (inside if on_map else outside).append(control)
    return inside, outside


def numbered_rings(outside, controls, photos, masks, labeler):
    """Readmit rings beside the map that the sheet's own numbering vouches for.

    Where a map ends is a judgement about ink, and a map printed in two parts
    or on tinted paper can defeat it. The numbering cannot be mistaken that
    way: a ring of the sheet's own size whose printed number is that of a
    reference card still without a target, or the neighbour of a number
    already found, is a target. A stray in a title has no such number, and
    where every card has its target and no number is skipped nothing is read.
    """
    normal = [c for c in controls if c.get('role', 'control') == 'control']
    known = {c['label'] for c in normal if c.get('labelSource') != 'unread'}
    if len(known) < 3 or not all(isinstance(label, str) and label.isdigit() for label in known):
        return []
    cards = {photo.get('label') for photo in photos}
    numbers = {int(label) for label in known}
    # Reading beside a stray takes seconds and finds nothing. Look only when
    # the count does not come out: a card without a target, a number skipped.
    if cards <= known and len(photos) <= len(known) and len(numbers) == max(numbers)-min(numbers)+1:
        return []
    radius = float(np.median([c['radiusPx'] for c in normal]))
    taken = [c['labelPixelBox'] for c in normal if c.get('labelPixelBox')]
    height, width = masks['purple'].shape
    read = {}
    for ring in outside:
        symbol = course_symbol(masks['course_ink'], ring)
        if symbol['role'] != 'control' or not .85*radius <= ring['radiusPx'] <= 1.18*radius:
            continue
        # Read the number beside this ring only: the sheet as a whole has
        # been read once already, and that takes most of the time.
        x0, y0 = np.maximum(0, np.floor(np.array(ring['pixel'])-ring['radiusPx']*5.5).astype(int))
        x1, y1 = np.minimum([width, height], np.ceil(np.array(ring['pixel'])+ring['radiusPx']*5.5).astype(int))
        local = {**ring, 'role': 'control', 'pixel': [ring['pixel'][0]-x0, ring['pixel'][1]-y0]}
        labeler(masks['purple'][y0:y1, x0:x1], [local], masks['course_text'][y0:y1, x0:x1],
                *([masks['course_shades'][y0:y1, x0:x1]] if 'course_shades' in masks else []))
        label = local.get('label')
        if local.get('labelSource') != 'tesseract' or not label.isdigit() or label in known:
            continue
        box = (np.array(local['labelPixelBox'])+[x0, y0, x0, y0]).tolist()
        # The number of a target on the map is not also a stray ring's.
        if any(min(box[2], other[2]) > max(box[0], other[0]) and min(box[3], other[3]) > max(box[1], other[1])
               for other in taken):
            continue
        ring.update(role='control', symbolGeometry=symbol, label=label, labelSource='tesseract',
                    labelConfidence=local.get('labelConfidence'), labelPixelBox=box)
        read.setdefault(label, []).append(ring)
    read = {label: found[0] for label, found in read.items() if len(found) == 1}
    accepted, pending = [], True
    while pending:
        pending = False
        for label in sorted(read, key=int):
            if label in cards or int(label)-1 in numbers or int(label)+1 in numbers:
                numbers.add(int(label)); accepted.append(read.pop(label)); pending = True
    return accepted


def purple_restrictions(purple, controls, annotations=None):
    """Hatching has sustained local density; a circle or course line does not.

    Course-circle interiors are deliberately not erased: forbidden hatching
    inside a control circle must still prohibit passage.
    """
    ink = cv2.bitwise_and(purple, cv2.bitwise_not(annotations if annotations is not None else course_ink_mask(purple, controls)))
    h, w = ink.shape
    radius = max(7, round(max(h, w)*.006))
    density = cv2.boxFilter((ink > 0).astype(np.float32), -1, (2*radius+1, 2*radius+1))
    regions = ((density > .32) & (ink > 0)).astype(np.uint8)*255
    closed = cv2.morphologyEx(regions, cv2.MORPH_CLOSE, np.ones((radius, radius), np.uint8))
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    result = np.zeros_like(ink)
    for contour in contours:
        area = cv2.contourArea(contour)
        if area > radius*radius*3:
            cv2.drawContours(result, [contour], -1, 255, cv2.FILLED)
    return result


def cells_on_the_map(image, photos, controls):
    """Album cells inferred from the layout that turn out to hold a course ring.

    The album is laid out before any ring is looked for, and a cell that only
    the rows and columns of other cards predict can fall on the map: on a
    recompressed copy one did, and the two targets under it were blanked out
    with it. No card has a course ring printed on it. A ring of the sheet's
    own size inside such a cell says the cell is map.
    """
    radii = [c['radiusPx'] for c in controls]
    if len(radii) < 3:
        return []
    radius = float(np.median(radii))
    recovered = [photo for photo in photos if photo.get('layoutRecovered')]
    if not recovered:
        return []

    def _has_ring(photo):
        x0, y0, x1, y1 = photo['pixelBox']
        crop = image[max(0, y0):y1, max(0, x0):x1]
        return any(.88*radius <= ring['radiusPx'] <= 1.12*radius
                   for ring in detect_controls(colour_masks(crop)['course_ink'], crop))

    workers = _stage_workers()
    if workers > 1 and len(recovered) > 1:
        with ThreadPoolExecutor(max_workers=min(workers, len(recovered))) as pool:
            flags = list(pool.map(_has_ring, recovered))
        return [photo for photo, flag in zip(recovered, flags) if flag]
    return [photo for photo in recovered if _has_ring(photo)]


def _stage_workers():
    """Allow parallel vision stages on multi-core workers, never on 2-core low-RAM VMs."""
    cpus = os.cpu_count() or 2
    if cpus <= 2:
        return 1
    raw = os.environ.get('DIRMAP_THREADS')
    try:
        workers = int(raw) if raw else min(12, cpus)
    except ValueError:
        workers = min(12, cpus)
    return max(1, min(12, workers))


def analyze(image, labeler=None, *, photo_mode=None):
    raw_photo = photo_sheet.is_photographed_sheet(image) if photo_mode is None else False
    if raw_photo:
        image = photo_sheet.normalize_photographed_sheet(image)
    original = image
    printed_mode = bool(photo_mode or raw_photo)
    photos = [] if printed_mode else photo_regions(image)
    image = cartographic_image(image, photos)
    masks = colour_masks(image, printed_course=printed_mode)
    height, width = image.shape[:2]
    table_mask = None
    map_body_mask = None
    if printed_mode:
        table_mask = photo_sheet.detect_control_table_mask(image, masks['purple'])
        map_body_mask = photo_sheet.photographed_map_body(image, masks['purple'], table_mask)
        if table_mask.any():
            keep_area = cv2.bitwise_not(table_mask)
            for key in ('purple', 'course_ink', 'course_text', 'course_shades'):
                masks[key] = cv2.bitwise_and(masks[key], keep_area)
        controls = detect_controls(masks['course_ink'], image)
    else:
        controls = detect_controls(masks['course_ink'], image)
        # Already flat-fielded scans or photos of printed maroon course maps
        # have very little bright RGB magenta. Only switch when the printed
        # course detector finds a coherent repeated-radius set of rings.
        if photo_mode is not False and len(controls) < 3 and not photos:
            candidate_masks = colour_masks(image, printed_course=True)
            cand_table = photo_sheet.detect_control_table_mask(image, candidate_masks['purple'])
            cand_ink = cv2.bitwise_and(candidate_masks['course_ink'], cv2.bitwise_not(cand_table)) if cand_table.any() else candidate_masks['course_ink']
            cand_controls = detect_controls(cand_ink, image)
            if len(cand_controls) >= 3 and repeated_ring_radius(cand_controls) is not None:
                printed_mode = True
                masks = candidate_masks
                table_mask = cand_table
                if table_mask.any():
                    keep_area = cv2.bitwise_not(table_mask)
                    for key in ('purple', 'course_ink', 'course_text', 'course_shades'):
                        masks[key] = cv2.bitwise_and(masks[key], keep_area)
                map_body_mask = photo_sheet.photographed_map_body(image, masks['purple'], table_mask)
                controls = cand_controls
    mistaken = cells_on_the_map(original, photos, controls)
    if mistaken:
        photos = [photo for photo in photos if not any(photo is other for other in mistaken)]
        for index, photo in enumerate(photos):
            photo['id'] = f'photo-{index+1}'
        del masks
        image = cartographic_image(original, photos)
        masks = colour_masks(image, printed_course=printed_mode)
        controls = detect_controls(masks['course_ink'], image)
    initial_count = len(photos)
    if not printed_mode:
        photos = numbered_panels(original, photos, controls)
        photos = fill_panel_gaps(original, photos, controls)
    if len(photos) != initial_count:
        del masks
        image = cartographic_image(original, photos)
        masks = colour_masks(image, printed_course=printed_mode)
    outside = []
    if printed_mode and map_body_mask is not None:
        away = cv2.distanceTransform(255-map_body_mask, cv2.DIST_L2, 3)
        kept, dropped = [], []
        for control in controls:
            cx, cy = control['pixel']
            row = min(height-1, max(0, int(cy)))
            col = min(width-1, max(0, int(cx)))
            (kept if away[row, col] <= control['radiusPx']*1.5 else dropped).append(control)
        controls, outside = kept, dropped
    elif len(photos) >= 3:
        controls, outside = rings_on_map(image, controls)
    classify_course_symbols(masks['course_ink'], controls)
    stage_workers = _stage_workers()
    if printed_mode and map_body_mask is not None:
        # Keep crumpled margins, North arrows and control-description tables
        # from generating spurious buildings or contaminating registration.
        outside_body = cv2.dilate(map_body_mask, np.ones((31, 31), np.uint8)) == 0
        if table_mask is not None and table_mask.any():
            outside_body |= table_mask > 0
        map_image = image.copy()
        map_image[outside_body] = 255
        map_masks = {key: np.where(outside_body, np.uint8(0), val) for key, val in masks.items()}
    else:
        outside_body = None
        map_image = None
        map_masks = None

    # Overlap registration features, contours, and paved boundaries with Tesseract OCR
    # (which runs in external processes with zero GIL). If late cardless panel recovery
    # adds a photo card, those futures are re-run against the updated image/masks.
    ocr_snapshot_controls = [{'pixel': list(c['pixel']), 'radiusPx': c['radiusPx'], 'role': c.get('role', 'control')}
                             for c in controls]
    prev_cv_threads = cv2.getNumThreads()
    if stage_workers > 1 and prev_cv_threads > 2:
        cv2.setNumThreads(2)
    pool = ThreadPoolExecutor(max_workers=stage_workers) if stage_workers > 1 else None
    try:
        def _submit_early(cur_image, cur_masks, cur_map_image, cur_map_masks, cur_controls):
            if pool is None:
                return None, None, None
            feat_f = pool.submit(registration_features,
                                 cur_map_image if cur_map_image is not None else cur_image,
                                 cur_controls,
                                 cur_map_masks if cur_map_masks is not None else cur_masks)
            cnt_f = pool.submit(extract_contours, cur_map_image if cur_map_image is not None else cur_image, cur_controls)
            pav_f = pool.submit(paved_boundaries, cur_image, cur_masks, cur_controls)
            return feat_f, cnt_f, pav_f

        features_future, contours_future, paved_future = _submit_early(
            image, masks, map_image, map_masks, ocr_snapshot_controls)

        ocr = labeler(masks['purple'], controls, masks['course_text'], masks['course_shades']) if labeler else None
        early_invalidated = False
        # Overlap photo-card Tesseract OCR with overprint restoration on multi-core workers.
        # If late ring readmission or cardless panel recovery changes controls/photos,
        # overprint restoration is re-run cleanly against the updated state.
        photo_label_future = None
        speculative_overprint = False
        if labeler and not printed_mode and photos and pool is not None:
            controls_snapshot = [dict(c) for c in controls]
            photo_label_future = pool.submit(label_photos, original, photos, controls_snapshot)
            annotations = annotation_mask(masks['purple'], controls, masks['course_text'])
            restrictions = purple_restrictions(masks['purple'], controls, annotations)
            recovered, hidden, continued_barriers = restore(image, masks['purple'], annotations, restrictions, masks['black'], controls)
            speculative_overprint = True
        if labeler and not printed_mode:
            if photo_label_future is not None:
                photo_label_future.result()
            else:
                label_photos(original, photos, controls)
            readmitted = numbered_rings(outside, controls, photos, masks, labeler) if outside else []
            if readmitted:
                # Symbols found on their own, such as a lone start triangle, stay last.
                lone = [c for c in controls if c['id'].startswith('start')]
                rings = [c for c in controls if not c['id'].startswith('start')]+readmitted
                controls = sorted(rings, key=lambda c: (c['pixel'][1], c['pixel'][0]))+lone
                if isinstance(ocr, dict) and 'recognized' in ocr:
                    ocr['recognized'] += len(readmitted)
                early_invalidated = True
            # The numbers on the map and on the cards are one list read twice:
            # a target whose card is missing names the card still to be found.
            numbers = {c['label'] for c in controls if c.get('role') == 'control' and c.get('labelSource') != 'unread'}
            cardless = numbers-{photo.get('label') for photo in photos}
            if cardless and all(label.isdigit() for label in numbers):
                found = len(photos)
                photos = numbered_panels(original, photos, controls, cardless)
                if len(photos) != found:
                    label_photos(original, [photo for photo in photos[found:] if not photo.get('label')], controls)
                    del masks
                    image = cartographic_image(original, photos)
                    masks = colour_masks(image)
                    early_invalidated = True
            label_last_photo(photos, controls)
        link_photos(photos, controls)

        if early_invalidated and pool is not None:
            features_future, contours_future, paved_future = _submit_early(
                image, masks, map_image, map_masks, controls)

        def _run_features():
            if map_image is not None:
                return registration_features(map_image, controls, map_masks)
            return registration_features(image, controls, masks)

        def _run_contours():
            return extract_contours(map_image if map_image is not None else image, controls)

        if not speculative_overprint or early_invalidated:
            annotations = annotation_mask(masks['purple'], controls, masks['course_text'])
            restrictions = purple_restrictions(masks['purple'], controls, annotations)
            recovered, hidden, continued_barriers = restore(image, masks['purple'], annotations, restrictions, masks['black'], controls)
        terrain_masks = colour_masks(recovered, printed_course=printed_mode)
        for kind in ('purple', 'course_ink', 'course_text', 'course_shades'):
            del terrain_masks[kind]  # course ink was separated above
        if outside_body is not None:
            for kind in ('water', 'building', 'dark_green', 'olive', 'black', 'green'):
                terrain_masks[kind][outside_body] = 0
                masks[kind][outside_body] = 0
            restrictions[outside_body] = 0
            hidden[outside_body] = 0
            continued_barriers[outside_body] = 0

        # Wave 2: independent full-image detectors run concurrently on multi-core workers.
        terrain_masks['water'] |= cv2.bitwise_and(masks['water'], cv2.bitwise_not(hidden))
        if pool is not None:
            water_future = pool.submit(water_obstacles, terrain_masks['water'])
            lower_future = pool.submit(lower_level_hatching, recovered, controls)
            neutral_rec = neutralise_sheet(recovered)
            ug_future = pool.submit(detect_undergrowth, neutral_rec)
            eb_future = pool.submit(detect_earth_banks, neutral_rec, controls)
            lower_stripes, lower_area, lower_features = lower_future.result()
            boundaries = paved_future.result()
        else:
            water_future = None
            lower_stripes, lower_area, lower_features = lower_level_hatching(recovered, controls)
            boundaries = paved_boundaries(image, masks, controls)
            neutral_rec = None
            ug_future = eb_future = None

        # Collect features before `masks['building']` is modified for lower-level traversal.
        features = features_future.result() if features_future is not None else _run_features()
        del map_masks

        # Only traversal changes. Registration keeps the full building outline,
        # which is what a reference footprint over a passable lower level shows.
        if lower_stripes.any():
            masks['building'][lower_stripes > 0] = 0
            terrain_masks['building'][lower_stripes > 0] = 0
        # Launch roof boundary continuation only after lower-level stripes have been
        # cleared from `masks['building']` so there is no read/write data race.
        roofs_future = pool.submit(continue_roof_boundaries, image, hidden, masks['building'], controls) if pool is not None else None
        # Preserve observed obstacle pixels, while restoring the hidden portions
        # of water/roofs/walls rather than turning purple ink into free ground.
        for kind in ('building', 'dark_green', 'olive', 'black'):
            terrain_masks[kind] |= cv2.bitwise_and(masks[kind], cv2.bitwise_not(hidden))
        terrain_masks['black'] |= continued_barriers
        boundaries[continued_barriers > 0] = 0
        continued_barrier_pixels = int(np.count_nonzero(continued_barriers))
        del continued_barriers
        for kind in ('dark_green', 'black', 'olive'):
            terrain_masks[kind][boundaries > 0] = 0
        # Brown elevation strokes do not cut traversable paths through a private
        # green fill. Restore the olive underneath narrow brown interruptions;
        # white/yellow roads and their light edges remain observed free ground.
        # Compute HSV of recovered once and reuse across olive, roof-edge, dark-ink, footpath, and paving stages.
        rec_h, rec_s, rec_v = cv2.split(cv2.cvtColor(recovered, cv2.COLOR_BGR2HSV))
        brown_stroke = (rec_h >= 4) & (rec_h <= 25) & (rec_s >= 75) & (rec_v >= 75) & (rec_v < 216)
        radius = float(np.median([c['radiusPx'] for c in controls])) if controls else 15.
        stroke_width = max(5, min(9, int(round(radius*.15)) | 1))
        filled_olive = cv2.morphologyEx(terrain_masks['olive'], cv2.MORPH_CLOSE, np.ones((stroke_width, stroke_width), np.uint8))
        olive_support = cv2.blur((terrain_masks['olive'] > 0).astype(np.float32), (2*stroke_width+1,)*2)
        terrain_masks['olive'][brown_stroke & (filled_olive > 0) & (olive_support >= .6)] = 255
        # Conversely, a brown contour or earth bank over passable green blends into
        # a 1-2 px olive anti-aliasing fringe that is not an out-of-bounds fill.
        # Strip only fringes away from any solid olive interior and sandwiched
        # between a thin brown stroke and passable green.
        olive_core = cv2.erode(terrain_masks['olive'], np.ones((3, 3), np.uint8)) > 0
        near_real_olive = cv2.dilate(olive_core.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        thin_brown = brown_stroke & (recovered[:, :, 2].astype(np.int16) > recovered[:, :, 1].astype(np.int16)+8)
        thin_brown &= ~(cv2.morphologyEx(thin_brown.astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8)) > 0)
        near_brown = cv2.dilate(thin_brown.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        passable_green = (terrain_masks['green'] > 0) & (terrain_masks['dark_green'] == 0) & (terrain_masks['olive'] == 0)
        near_green = cv2.dilate(passable_green.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        terrain_masks['olive'][(terrain_masks['olive'] > 0) & ~near_real_olive & near_brown & near_green] = 0
        del (brown_stroke, filled_olive, olive_support,
             olive_core, near_real_olive, thin_brown, near_brown, passable_green, near_green)
        # Do not fill an entire external contour: it may contain a courtyard,
        # portico, garden, or an opening through a U-shaped building. Roof fill
        # and its black outline remain hard; real white openings remain visible.
        buildings = terrain_masks['building'].copy()
        # Anti-aliasing beside thin grey roofs leaves pale grey road pixels that
        # the loose grey threshold also accepts. A real roof is a filled region,
        # so drop building pixels whose 3x3 neighbourhood is not all grey; white
        # roads and courtyards then stay walkable instead of becoming false walls.
        support = cv2.erode(buildings, np.ones((3, 3), np.uint8))
        buildings = cv2.dilate(support, np.ones((3, 3), np.uint8))
        del support
        continued_roofs = roofs_future.result() if roofs_future is not None else continue_roof_boundaries(image, hidden, masks['building'], controls)
        buildings |= continued_roofs
        continued_roof_pixels = int(np.count_nonzero(continued_roofs))
        del continued_roofs
        buildings[lower_stripes > 0] = 0
        # A black roof outline blended with yellow paving is dark brown in the
        # scan, not neutral black. Retain that one-pixel boundary where a solid
        # roof supports it, without filling bright gates or light-grey porticos.
        roof_edge = ((rec_v < 165) & (rec_s < 150)
                     & (cv2.dilate(buildings, np.ones((3, 3), np.uint8)) > 0) & (lower_stripes == 0))
        buildings[roof_edge] = 255
        lower_hatching_pixels = int(np.count_nonzero(lower_stripes))
        del roof_edge, lower_stripes
        # JPEG chroma is unstable near black. Requiring low saturation punches
        # traversable holes in black symbols and walls printed over green.
        # This only adds terrain obstacles; geographic feature matching above
        # keeps its separate roof/landmark interpretation.
        dark_ink = (rec_v < 70) & (boundaries == 0)
        recovered_dark_ink = int(np.count_nonzero(dark_ink & (terrain_masks['black'] == 0)))
        terrain_masks['black'][dark_ink] = 255
        paved_boundary_pixels = int(np.count_nonzero(boundaries))
        del dark_ink, boundaries
        water_regions = water_future.result() if water_future is not None else water_obstacles(terrain_masks['water'])
        # Before anything reads these masks: a guide removed from the water must
        # not leave a passage through the roof or forbidden fill it crossed. The
        # forbidden fill comes last, so it takes a stroke between two different ones.
        close_guide_slits(terrain_masks['water'], water_regions,
                          (buildings, terrain_masks['dark_green'], terrain_masks['olive']))
        point_symbols, point_count = recover_point_ink(recovered,
            {**terrain_masks, 'building': buildings, 'water': water_regions}, controls)
        point_protection = (terrain_masks['olive'] | terrain_masks['dark_green']) & point_symbols
        terrain_masks['black'] |= point_symbols
        for kind in ('olive', 'dark_green'):
            terrain_masks[kind][point_symbols > 0] = 0
        point_symbol_pixels = int(np.count_nonzero(point_symbols))
        del point_symbols
        hard = cv2.bitwise_or(buildings, water_regions)
        for kind in ('dark_green', 'olive', 'black'):
            hard = cv2.bitwise_or(hard, terrain_masks[kind])
        hard = cv2.bitwise_or(hard, restrictions)
        unknown_ink = cv2.bitwise_and(masks['purple'], cv2.bitwise_not(cv2.bitwise_or(annotations, hidden)))
        if outside_body is not None:
            unknown_ink[outside_body] = 0
        del annotations
        hard = cv2.bitwise_or(hard, unknown_ink)
        protected = buildings | water_regions | terrain_masks['dark_green'] | terrain_masks['olive'] | restrictions | unknown_ink | point_protection
        del point_protection
        stairs, treads, stair_features = detect_stairs(recovered, controls, protected)
        del protected
        hard[treads > 0] = 0
        stair_tread_pixels = int(np.count_nonzero(treads))
        del treads
        # Tiny isolated compression flecks are not walls. A 2x2 black pillar on
        # the supplied low-resolution map is already a real obstacle, though.
        count, labels, stats, _ = cv2.connectedComponentsWithStats(hard, 8)
        keep = np.array([False]+[int(stats[i, cv2.CC_STAT_AREA]) >= 4 for i in range(1, count)])
        hard = keep[labels].astype(np.uint8)*255
        del labels, stats, keep, _
        canopy_edges, canopy_count = canopy_boundaries(recovered, hard, buildings,
            water_regions | terrain_masks['dark_green'] | terrain_masks['olive'] | restrictions | unknown_ink, controls)
        hard[canopy_edges > 0] = 0
        buildings[canopy_edges > 0] = 0
        terrain_masks['black'][canopy_edges > 0] = 0
        photo_mask = photograph_mask(image.shape, photos) > 0
        hard[photo_mask] = 255
        footpath_protected = (solid_roofs(buildings, rec_v) | (water_regions > 0)
                              | solid_area(terrain_masks['dark_green'], 3) | solid_area(terrain_masks['olive'], 3)
                              | (restrictions > 0) | (unknown_ink > 0) | photo_mask | (stairs > 0)).astype(np.uint8)*255
        footpath_dashes, footpath_corridor, footpath_count = detect_footpaths(
            recovered, footpath_protected, controls, hsv=(rec_h, rec_s, rec_v))
        footpath_open = (cv2.dilate(footpath_dashes, np.ones((3, 3), np.uint8)) > 0) & (footpath_protected == 0)
        hard[footpath_open] = 0
        buildings[footpath_open] = 0
        terrain_masks['black'][footpath_open] = 0
        terrain_masks['dark_green'][footpath_open] = 0
        terrain_masks['olive'][footpath_open] = 0
        footpath_corridor[hard > 0] = 0
        footpath_pixels = int(np.count_nonzero(footpath_corridor))
        del footpath_protected, footpath_dashes, footpath_open
        if ug_future is not None:
            undergrowth = ug_future.result()
            earth_banks, earth_bank_count = eb_future.result()
            del neutral_rec
        else:
            neutral_rec = neutralise_sheet(recovered)
            undergrowth = detect_undergrowth(neutral_rec)
            earth_banks, earth_bank_count = detect_earth_banks(neutral_rec, controls)
            del neutral_rec
        undergrowth[photo_mask | (hard > 0)] = 0
        undergrowth_pixels = int(np.count_nonzero(undergrowth))
        earth_banks[photo_mask | (hard > 0)] = 0
        earth_bank_pixels = int(np.count_nonzero(earth_banks))
        costs = np.ones((height, width), np.float32)
        costs[terrain_masks['green'] > 0] = 1.5
        del terrain_masks['green']
        costs[undergrowth > 0] = 1.5
        costs[earth_banks > 0] = 2.0
        costs[stairs > 0] = 1.7
        costs[footpath_corridor > 0] = 1.0
        costs[hard > 0] = 0
        paving = (rec_h <= 30) & (rec_s >= 12) & (rec_s <= 110) & (rec_v >= 205) & (costs > 0)
        open_ground = (rec_v >= 205) & ((rec_h < 32) | (rec_s < 55)) & (costs > 0)
        del rec_h, rec_s, rec_v, recovered
        contours = contours_future.result() if contours_future is not None else _run_contours()
        del map_image
    finally:
        if pool is not None:
            pool.shutdown(wait=True)
        if prev_cv_threads != cv2.getNumThreads():
            cv2.setNumThreads(prev_cv_threads)
    del image
    result = {'width': width, 'height': height, 'controls': controls, 'features': features, 'sheetPhotos': photos,
            'contours': contours,
            'terrainFeatures': [{'kind': 'stairs', **feature} for feature in stair_features]+lower_features,
            'masks': masks, 'blocked': hard, 'costs': costs,
            'semantics': {'building': buildings > 0, 'water': water_regions > 0,
                          'point_ink': terrain_masks['black'] > 0, 'vegetation': terrain_masks['dark_green'] > 0,
                          'restricted': (restrictions > 0) | (terrain_masks['olive'] > 0) | photo_mask,
                          'olive': terrain_masks['olive'] > 0, 'paved': paving, 'open_ground': open_ground,
                          'prohibited': (restrictions > 0) | (unknown_ink > 0) | photo_mask,
                          'stairs': stairs > 0,
                          'lower_level': lower_area > 0,
                          'footpath': footpath_corridor > 0,
                          'undergrowth': undergrowth > 0,
                          'earth_bank': earth_banks > 0,
                          'canopy_openings': canopy_edges > 0,
                          'course_ink': hidden > 0, 'uncertain_ink': unknown_ink > 0},
            'statistics': {'buildingCandidates': sum(f['kind']=='building' for f in features),
                           'waterCandidates': sum(f['kind']=='water' for f in features),
                           'controlCandidates': sum(c.get('role') == 'control' for c in controls),
                           'courseSymbolCandidates': len(controls),
                           'sheetPhotoCandidates': len(photos),
                           'contourCandidates': len(contours),
                           'pointSymbolCandidates': point_count,
                           'pointSymbolPixels': point_symbol_pixels,
                           'recoveredDarkInkPixels': recovered_dark_ink,
                           'canopyCandidates': canopy_count,
                           'canopyBoundaryPixels': int(np.count_nonzero(canopy_edges)),
                           'footpathCandidates': footpath_count,
                           'footpathPixels': footpath_pixels,
                           'undergrowthPixels': undergrowth_pixels,
                           'earthBankCandidates': earth_bank_count,
                           'earthBankPixels': earth_bank_pixels,
                           'forbiddenPixelFraction': round(float(np.mean(hard > 0)), 4),
                           'restoredCourseInkPixels': int(np.count_nonzero(hidden)),
                           'continuedBarrierPixels': continued_barrier_pixels,
                           'continuedRoofPixels': continued_roof_pixels,
                           'staircaseCandidates': len(stair_features),
                           'stairTreadPixels': stair_tread_pixels,
                           'pavedBoundaryPixels': paved_boundary_pixels,
                           'lowerLevelHatchingPixels': lower_hatching_pixels,
                           **({'printedCourse': True} if printed_mode else {}),
                           **({'ocr': ocr} if ocr else {})}, 'terrainSchema': TERRAIN_SCHEMA,
            'warnings': ['自动提取结果待核验：细墙、门洞、桥隧层级及紫色禁区可能存在歧义。',
                         '控制点编号需核对；圈心和到访位置分别保存。']}
    if outside_body is not None:
        result['cartographicMask'] = ~outside_body
    return result


def save_analysis(result, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    png_opts = [cv2.IMWRITE_PNG_COMPRESSION, 3]

    def _write_blocked():
        cv2.imwrite(str(directory/'blocked.png'), result['blocked'], png_opts)

    def _write_terrain_png():
        overlay = np.zeros((result['height'], result['width'], 4), np.uint8)
        overlay[result['blocked'] > 0] = [67, 66, 221, 125]
        cv2.imwrite(str(directory/'terrain.png'), overlay, png_opts)

    def _write_terrain_npz():
        arrays = {'costs': result['costs'], **result.get('semantics', {})}
        with zipfile.ZipFile(directory/'terrain.npz', 'w', compression=zipfile.ZIP_DEFLATED,
                             compresslevel=6, allowZip64=True) as archive:
            for name, array in arrays.items():
                with archive.open(name+'.npy', 'w', force_zip64=True) as entry:
                    np.lib.format.write_array(entry, np.asanyarray(array), allow_pickle=False)

    if _stage_workers() > 1:
        with ThreadPoolExecutor(max_workers=3) as pool:
            futs = [pool.submit(_write_blocked), pool.submit(_write_terrain_png), pool.submit(_write_terrain_npz)]
            for fut in futs:
                fut.result()
    else:
        _write_blocked()
        _write_terrain_png()
        _write_terrain_npz()


def preview(path, output, max_side=1200):
    image = read_image(path)
    scale = min(1, max_side/max(image.shape[:2]))
    cv2.imwrite(str(output), cv2.resize(image, None, fx=scale, fy=scale), [cv2.IMWRITE_JPEG_QUALITY, 82])
