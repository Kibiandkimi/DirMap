"""Separate course annotations from ground symbols and repair their occlusion.

The recovered colours are an interpretation, never a modification of the
source scan. A course connection supplies no edge to the navigation graph.
"""
from concurrent.futures import ThreadPoolExecutor
import itertools
import os

import cv2
import numpy as np


def _angle_workers():
    cpus = os.cpu_count() or 2
    if cpus <= 2:
        return 1
    raw = os.environ.get('DIRMAP_THREADS')
    try:
        return max(1, min(12, int(raw) if raw else min(12, cpus)))
    except ValueError:
        return min(12, cpus)


def annotation_mask(purple, controls, text_ink=None):
    """Confirmed circles/triangles, OCR text, and supported circle connections."""
    strokes = np.zeros_like(purple)
    for control in controls:
        radius = float(control['radiusPx'])
        center = tuple(np.rint(control['pixel']).astype(int))
        geometry = control.get('symbolGeometry', {})
        for ring in [radius, *geometry.get('ringRadii', [])]:
            cv2.circle(strokes, center, round(ring), 255, max(5, round(radius*.4)))
        if geometry.get('triangle'):
            cv2.polylines(strokes, [np.rint(geometry['triangle']).astype(np.int32)], True, 255, max(5, round(radius*.35)))
        box = control.get('labelPixelBox')
        if box:
            x0, y0 = np.maximum(0, np.floor(np.array(box[:2])-2).astype(int))
            x1, y1 = np.minimum([purple.shape[1], purple.shape[0]], np.ceil(np.array(box[2:])+2).astype(int))
            if x1 > x0 and y1 > y0:
                # Bold text and its anti-aliasing may cover pale restriction
                # hatching. Do not erase all purple pixels inside its box.
                ink = (text_ink if text_ink is not None else purple)[y0:y1, x0:x1]
                strokes[y0:y1, x0:x1] |= cv2.dilate(ink, np.ones((3, 3), np.uint8))
    distance = cv2.distanceTransform(255-purple, cv2.DIST_L2, 3)
    for left, right in itertools.combinations(controls, 2):
        a, b = np.array(left['pixel']), np.array(right['pixel'])
        length = float(np.linalg.norm(b-a))
        radius = min(left['radiusPx'], right['radiusPx'])
        if length < radius*5:
            continue
        start, stop = left['radiusPx']*1.2/length, 1-right['radiusPx']*1.2/length
        if start >= stop:
            continue
        samples = np.rint(a+np.linspace(start, stop, max(20, round(length)))[:, None]*(b-a)).astype(int)
        if (samples < 0).any() or (samples[:, 0] >= purple.shape[1]).any() or (samples[:, 1] >= purple.shape[0]).any():
            continue
        hit = distance[samples[:, 1], samples[:, 0]] <= max(1.5, radius*.1)
        if np.mean(hit) >= .9 and min(np.mean(part) for part in np.array_split(hit, 4)) >= .8:
            cv2.line(strokes, tuple(np.rint(a).astype(int)), tuple(np.rint(b).astype(int)), 255, max(5, round(radius*.45)))
    return cv2.bitwise_and(strokes, purple)


def _line_kernel(size, angle):
    result = np.zeros((size, size), np.uint8)
    center = np.array([size//2, size//2])
    vector = np.array([np.cos(angle), np.sin(angle)])*(size//2)
    cv2.line(result, tuple(np.rint(center-vector).astype(int)), tuple(np.rint(center+vector).astype(int)), 1, 1)
    return result


def continue_barriers(black, unknown, maximum_gap):
    """Continue supported linear fragments only inside hidden pixels.

    Each ray stops at its first observed pixel. Visible paving between the
    overprint and a wall disproves that continuation: looking through it to
    a remote stroke created a false cross-road wall on clean scans.
    """
    visible = cv2.bitwise_and(black, cv2.bitwise_not(unknown))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(visible, 8)
    linear = np.array([False]+[max(stats[i, 2:4]) >= 20 or max(stats[i, 2:4]) >= 3*max(1, min(stats[i, 2:4]))
                               for i in range(1, count)])
    strokes = linear[labels].astype(np.uint8)*255
    grown = cv2.dilate(strokes, np.ones((3, 3), np.uint8))
    repaired = np.zeros_like(black)
    yy, xx = np.nonzero(unknown)
    if not len(xx):
        return repaired
    height, width = black.shape
    # Restrict 12-angle morphology and ray-marching to the tight ROI around unknown.
    pad = int(maximum_gap)+8
    ry0, ry1 = max(0, int(yy.min())-pad), min(height, int(yy.max())+pad+1)
    rx0, rx1 = max(0, int(xx.min())-pad), min(width, int(xx.max())+pad+1)
    grown_roi = grown[ry0:ry1, rx0:rx1]
    visible_roi = visible[ry0:ry1, rx0:rx1]
    unknown_roi = unknown[ry0:ry1, rx0:rx1]
    lxx, lyy = xx-rx0, yy-ry0
    rh, rw = unknown_roi.shape
    angles = list(np.arange(0, np.pi, np.pi/12))

    def check_angle(angle):
        direction = _line_kernel(7, angle)
        supported = cv2.morphologyEx(grown_roi, cv2.MORPH_OPEN, direction)
        supported &= visible_roi
        vector = np.array([np.cos(angle), np.sin(angle)])
        offsets = np.rint(np.arange(1, maximum_gap+1)[:, None]*vector).astype(int)
        offsets = list(dict.fromkeys(tuple(offset) for offset in offsets if np.any(offset)))
        sides, distances = [], []
        for sign in (1, -1):
            active = np.arange(len(lxx), dtype=np.int32)
            found = np.zeros(len(lxx), bool)
            travelled = np.full(len(lxx), np.inf)
            for dx, dy in offsets:
                if not len(active):
                    break
                x = lxx[active]+sign*dx
                y = lyy[active]+sign*dy
                in_bounds = (x >= 0) & (x < rw) & (y >= 0) & (y < rh)
                if not in_bounds.any():
                    break
                indices = active[in_bounds]
                px, py = x[in_bounds], y[in_bounds]
                observed = unknown_roi[py, px] == 0
                if observed.any():
                    obs_idx = indices[observed]
                    hits = obs_idx[supported[py[observed], px[observed]] > 0]
                    if len(hits):
                        found[hits] = True
                        travelled[hits] = np.hypot(dx, dy)
                active = indices[~observed]
            sides.append(found)
            distances.append(travelled)
        return sides[0] & sides[1] & (distances[0]+distances[1] <= maximum_gap+2)

    recovered = np.zeros(len(xx), bool)
    workers = _angle_workers()
    if workers > 1 and len(xx) > 2000:
        with ThreadPoolExecutor(max_workers=min(workers, len(angles))) as pool:
            for hit in pool.map(check_angle, angles):
                recovered |= hit
    else:
        for angle in angles:
            recovered |= check_angle(angle)
    repaired[yy[recovered], xx[recovered]] = 255
    return repaired


def continue_roof_boundaries(image, unknown, roof, controls):
    """Keep uncertain hidden roof edges out of the navigable surface.

    Diffusion rounds off a roof corner covered by a control ring. Compare
    distances to observed roof and light ground, allowing one native pixel
    for antialiasing. A narrow passage is retained only when light ground
    is visible on opposite sides through the occlusion. Each evidence ray
    stops at its first observed pixel, so it cannot look through a roof.
    """
    result = np.zeros(image.shape[:2], np.uint8)
    if not np.any(unknown) or not np.any(roof):
        return result
    radii = [c['radiusPx'] for c in controls]
    reach = max(6, min(20, int(np.ceil((np.median(radii) if radii else 15)*.5))))
    uy, ux = np.nonzero(unknown)
    height, width = result.shape
    pad = reach+4
    ry0, ry1 = max(0, int(uy.min())-pad), min(height, int(uy.max())+pad+1)
    rx0, rx1 = max(0, int(ux.min())-pad), min(width, int(ux.max())+pad+1)
    unk_roi = unknown[ry0:ry1, rx0:rx1]
    roof_roi = roof[ry0:ry1, rx0:rx1]
    _, saturation, value = cv2.split(cv2.cvtColor(image[ry0:ry1, rx0:rx1], cv2.COLOR_BGR2HSV))
    known = unk_roi == 0
    dark = (roof_roi > 0) & known
    light = (value > 205) & (saturation < 60) & known
    roof_distance = cv2.distanceTransform((~dark).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    light_distance = cv2.distanceTransform((~light).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    candidates = (unk_roi > 0) & (roof_distance <= reach) & (roof_distance <= light_distance+1)
    yy, xx = np.nonzero(candidates)
    if not len(xx):
        return result
    rh, rw = unk_roi.shape
    opposed = np.zeros(len(xx), bool)
    for angle in np.linspace(0, np.pi, 24, endpoint=False):
        direction = np.array([np.cos(angle), np.sin(angle)])
        offsets = np.rint(np.arange(.5, reach+.1, .5)[:, None]*direction).astype(int)
        offsets = list(dict.fromkeys(tuple(offset) for offset in offsets if np.any(offset)))
        sides = []
        todo_all = np.flatnonzero(~opposed)
        if not len(todo_all):
            break
        for sign in (1, -1):
            active = todo_all
            found = np.zeros(len(xx), bool)
            for dx, dy in offsets:
                if not len(active):
                    break
                x = xx[active]+sign*dx
                y = yy[active]+sign*dy
                in_bounds = (x >= 0) & (x < rw) & (y >= 0) & (y < rh)
                if not in_bounds.any():
                    break
                indices = active[in_bounds]
                px, py = x[in_bounds], y[in_bounds]
                found[indices] |= light[py, px]
                active = indices[unk_roi[py, px] > 0]
            sides.append(found)
        opposed |= sides[0] & sides[1]
        if opposed.all():
            break
    result[ry0+yy[~opposed], rx0+xx[~opposed]] = 255
    return result


def restore(image, purple, annotations, restrictions, black, controls):
    # Include purple-coloured antialiasing beside confirmed ink. Its hue can
    # lie between a water pixel and purple, outside the initial purple test.
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    nearby = cv2.dilate(annotations, np.ones((5, 5), np.uint8)) > 0
    fringe = nearby & (hsv[:, :, 0] >= 111) & (hsv[:, :, 0] <= 170) & (hsv[:, :, 1] >= 30)
    # Magenta and bright green are complementary: their printed/JPEG edge
    # can be neutral grey, outside every purple hue test. Require open green
    # on opposite sides of that narrow edge, so a real roof beside grass is
    # not painted away. Dark walls cannot enter this light-grey fringe.
    cand_neutral = nearby & (hsv[:, :, 1] < 65) & (hsv[:, :, 2] > 108)
    cy, cx = np.nonzero(cand_neutral)
    if len(cx):
        green = (hsv[:, :, 0] >= 40) & (hsv[:, :, 0] <= 90) & (hsv[:, :, 1] >= 70) & (hsv[:, :, 2] >= 195)
        height, width = green.shape
        hit = np.zeros(len(cx), bool)
        for distance in (4, 5, 6):
            for dx, dy in ((distance, 0), (0, distance), (distance, distance), (distance, -distance)):
                x0, x1, y0, y1 = abs(dx), width-abs(dx), abs(dy), height-abs(dy)
                ok = (cx >= x0) & (cx < x1) & (cy >= y0) & (cy < y1) & ~hit
                if not ok.any():
                    continue
                idx = np.flatnonzero(ok)
                ix, iy = cx[idx], cy[idx]
                hit[idx] = green[iy+dy, ix+dx] & green[iy-dy, ix-dx]
        fringe[cy[hit], cx[hit]] = True
    unknown = ((annotations > 0) | fringe) & (restrictions == 0)
    unknown = unknown.astype(np.uint8)*255
    if not unknown.any():
        return image.copy(), unknown, np.zeros_like(unknown)
    # Continue colour edges at native resolution. A wide averaging stencil
    # mixes the roofs on both sides of a covered passage into its hidden
    # centre. Navier-Stokes inpainting follows the visible isophotes instead;
    # observed pixels and independently continued black barriers still win.
    radii = [c['radiusPx'] for c in controls]
    gap = max(9, min(49, round((np.median(radii) if radii else 12)*1.2)))
    if _angle_workers() > 1:
        with ThreadPoolExecutor(max_workers=2) as pool:
            inp_fut = pool.submit(cv2.inpaint, image, unknown, 1, cv2.INPAINT_NS)
            barriers = continue_barriers(black, unknown, gap)
            recovered = inp_fut.result()
    else:
        recovered = cv2.inpaint(image, unknown, 1, cv2.INPAINT_NS)
        barriers = continue_barriers(black, unknown, gap)
    return recovered, unknown, barriers
