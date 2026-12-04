"""Recognize ISSprOM earth banks (symbol 104: brown line with perpendicular ticks).

An earth bank shares its orange-brown ink with contour lines, but carries a
regular comb of short perpendicular hachure ticks along one side of its spine.
Smooth contours (which have at most one isolated slope tag), dashed form lines,
solid brown fills and muddy dark-brown anti-aliasing beside black lines are
left untouched.
"""
import math

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .contours import trace_lines
from .network_registration import thin

_NEIGHBOURS = ((-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1))
_DEGREE_KERNEL = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], np.int16)


def _sheet_radius(shape, controls, radius):
    if radius is not None:
        return float(radius)
    radii = [c['radiusPx'] for c in controls if c.get('role', 'control') == 'control']
    return float(np.median(radii)) if radii else max(12., math.sqrt(shape[0]*shape[1])/85.)


def _thin_components(mask, min_area=20):
    """Thin each connected component in its own tight bounding box (identical to full-sheet thin)."""
    height, width = mask.shape
    skel = np.zeros((height, width), np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    for index in range(1, count):
        x, y, cw, ch, area = stats[index]
        if area < min_area or max(cw, ch) < 8:
            continue
        patch = (labels[y:y+ch, x:x+cw] == index).astype(np.uint8)
        thinned = thin(np.pad(patch, 1))[1:-1, 1:-1]
        skel[y:y+ch, x:x+cw] |= thinned
    return skel


def detect_earth_banks(image, controls=(), radius=None, hsv=None, bgr=None):
    """Return `(mask, count)` for brown ticked earth banks on a neutralised BGR image."""
    height, width = image.shape[:2]
    empty = np.zeros((height, width), np.uint8)
    if height < 16 or width < 16:
        return empty, 0
    scale = _sheet_radius((height, width), controls, radius)
    blue, green, red = (channel.astype(np.int16) for channel in (cv2.split(image) if bgr is None else bgr))
    hue, saturation, value = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2HSV)) if hsv is None else hsv
    # Anti-aliasing of a black wall or fence over tan paving is muddy dark brown;
    # exclude pixels beside dark neutral strokes unless they carry strong brown ink
    # (so a black footpath crossing a genuine earth bank does not sever its spine).
    near_black = cv2.dilate(((value < 75) & (saturation < 85)).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    strong_brown = ((hue >= 5) & (hue <= 22) & (saturation >= 115) & (value >= 115) & (value <= 218)
                    & (red >= 135) & (red-blue >= 70))
    brown = ((hue >= 4) & (hue <= 24) & (saturation >= 85) & (value >= 85) & (value <= 218)
             & (red >= 118) & (red > green+12) & (green > blue+10) & (red-blue >= 55)
             & (~near_black | strong_brown)).astype(np.uint8)
    del blue, green, red, near_black, strong_brown
    if hsv is None:
        del hue, saturation, value
    solid_limit = max(7, int(round(scale*.22)) | 1)
    solid = cv2.morphologyEx(brown, cv2.MORPH_OPEN, np.ones((solid_limit, solid_limit), np.uint8))
    if solid.any():
        brown &= ~cv2.dilate(solid, np.ones((5, 5), np.uint8))
    del solid
    # Close 1 px print gaps without merging tight hachure ticks.
    closed = cv2.morphologyEx(brown, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8))
    del brown
    skel = _thin_components(closed, min_area=20)
    del closed
    ys, xs = np.nonzero(skel)
    if len(xs) < 15:
        return empty, 0
    index = np.full((height, width), -1, np.int32)
    index[ys, xs] = np.arange(len(xs), dtype=np.int32)
    degree = cv2.filter2D(skel, cv2.CV_16S, _DEGREE_KERNEL)[ys, xs]
    min_tick = max(2.0, scale*.055)
    max_tick = max(14.0, scale*.48)
    ticks, tick_nodes = [], set()
    for endpoint in np.flatnonzero(degree == 1).tolist():
        path, previous, current, length, junction = [endpoint], -1, endpoint, 0.0, -1
        while True:
            cx, cy = int(xs[current]), int(ys[current])
            following, found_junction = -1, -1
            for dx, dy in _NEIGHBOURS:
                nx, ny = cx+dx, cy+dy
                if 0 <= nx < width and 0 <= ny < height:
                    neighbour = int(index[ny, nx])
                    if neighbour >= 0 and neighbour != previous:
                        if degree[neighbour] >= 3:
                            found_junction = neighbour
                            break
                        following = neighbour
            if found_junction >= 0:
                length += math.hypot(int(xs[found_junction])-cx, int(ys[found_junction])-cy)
                junction = found_junction
                break
            if following < 0:
                break
            length += math.hypot(int(xs[following])-cx, int(ys[following])-cy)
            if length > max_tick:
                break
            path.append(following)
            previous, current = current, following
            if degree[current] != 2:
                break
        if junction >= 0 and min_tick <= length <= max_tick:
            tip_xy = (float(xs[endpoint]), float(ys[endpoint]))
            junc_xy = (float(xs[junction]), float(ys[junction]))
            if math.hypot(tip_xy[0]-junc_xy[0], tip_xy[1]-junc_xy[1]) >= max(2.0, length*.70):
                ticks.append((tip_xy, junc_xy, path))
                tick_nodes.update(path)
    del index, degree
    if len(ticks) < 3:
        return empty, 0
    spine = skel.copy()
    del skel
    removed = np.fromiter(tick_nodes, dtype=np.int32)
    spine[ys[removed], xs[removed]] = 0
    del tick_nodes, removed
    spine = _thin_components(spine, min_area=8)
    min_spacing = max(2.8, scale*.075)
    max_spacing = max(24.0, scale*.75)
    min_curve = max(10.0, scale*.35)
    curves = trace_lines(spine, minimum_length=min_curve)
    del spine
    if not curves:
        return empty, 0
    tree = cKDTree(np.array([tick[1] for tick in ticks], float))
    result = empty
    stroke_r = max(2, int(round(scale*.06)))
    count = 0
    for curve in curves:
        if len(curve) < 6:
            continue
        diffs = np.diff(curve, axis=0)
        arc = np.r_[0.0, np.cumsum(np.hypot(diffs[:, 0], diffs[:, 1]))]
        if arc[-1] < min_curve:
            continue
        candidates = set()
        for hits in tree.query_ball_point(curve[::2], 3.5):
            candidates.update(hits)
        if len(candidates) < 3:
            continue
        attached = []
        for tick_id in candidates:
            tip, junc, _ = ticks[tick_id]
            d2 = np.sum((curve-junc)**2, axis=1)
            nearest = int(np.argmin(d2))
            if d2[nearest] > 3.5**2:
                continue
            k0, k1 = max(0, nearest-4), min(len(curve)-1, nearest+4)
            tangent = curve[k1]-curve[k0]
            tnorm = math.hypot(tangent[0], tangent[1])
            if tnorm < 1e-3:
                continue
            vx, vy = tip[0]-junc[0], tip[1]-junc[1]
            vnorm = math.hypot(vx, vy)
            if vnorm < 1e-3:
                continue
            cross = (tangent[0]/tnorm)*(vy/vnorm)-(tangent[1]/tnorm)*(vx/vnorm)
            if abs(cross) < .48:
                continue
            attached.append((float(arc[nearest]), 1 if cross > 0 else -1, tick_id))
        if len(attached) < 3:
            continue
        attached.sort()
        dedup = []
        for item in attached:
            if dedup and abs(item[0]-dedup[-1][0]) < 2.2 and item[1] == dedup[-1][1]:
                continue
            dedup.append(item)
        for target_side in (-1, 1):
            side_ticks = [item for item in dedup if item[1] == target_side]
            if len(side_ticks) < 3:
                continue
            run, runs = [side_ticks[0]], []
            for item in side_ticks[1:]:
                if min_spacing <= item[0]-run[-1][0] <= max_spacing:
                    run.append(item)
                else:
                    if len(run) >= 3:
                        runs.append(run)
                    run = [item]
            if len(run) >= 3:
                runs.append(run)
            for group in runs:
                count += 1
                gaps = [b[0]-a[0] for a, b in zip(group, group[1:])]
                pad = min(max_spacing*.5, float(np.median(gaps))*.6)
                selected = (arc >= group[0][0]-pad) & (arc <= group[-1][0]+pad)
                points = np.rint(curve[selected]).astype(np.int32).reshape(-1, 1, 2)
                if len(points) >= 2:
                    cv2.polylines(result, [points], False, 255, thickness=stroke_r*2+1)
                for _, _, tick_id in group:
                    tpath = ticks[tick_id][2]
                    tpoints = np.column_stack((xs[tpath], ys[tpath])).astype(np.int32).reshape(-1, 1, 2)
                    cv2.polylines(result, [tpoints], False, 255, thickness=max(2, stroke_r))
    return result, count
