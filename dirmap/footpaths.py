"""Recognize ISSprOM dashed black footpaths (symbols 505, 506, 507 and 504 edges).

A footpath is printed as a smooth chain of thin, elongated black dashes separated
by genuine unprinted gaps of background colour. Treating every dark pixel as a
hard wall turns every woodland path into a line of obstacles.

Two geometric guards keep solid lines and other symbols closed:
1. A solid black road edge, fence or wall fractured by anti-aliasing still forms
   one long connected component in the softer luminance-value mask (V < 185);
   genuine footpath dashes are isolated in that mask and separated by bright
   gaps whose brightness matches the flanking ground.
2. Solid roofs, water, dark vegetation, olive forbidden fills, purple markings,
   square canopy/boundary dots, triangular cliff teeth and parallel stair treads
   are never admitted.
"""
import math

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .network_registration import thin

_DEGREE_KERNEL = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], np.int16)


def solid_roofs(building_mask, value_channel):
    """True grey building roofs, excluding 3-4 px dark charcoal strokes (V < 100)."""
    interior = (building_mask > 0) & (value_channel >= 100)
    k3, k7 = np.ones((3, 3), np.uint8), np.ones((7, 7), np.uint8)
    return ((cv2.dilate(cv2.erode(interior.astype(np.uint8), k3), k3) > 0)
            | (cv2.morphologyEx(building_mask, cv2.MORPH_OPEN, k7) > 0))


def solid_area(mask, size=3):
    """True filled obstacle area, without 1 px anti-aliased fringes on black lines."""
    kernel = np.ones((size, size), np.uint8)
    return cv2.dilate(cv2.erode((mask > 0).astype(np.uint8), kernel), kernel) > 0


def _default_protected(bgr, hue, saturation, value):
    """Conservative obstacle mask when called from image alone (e.g. legend fallback)."""
    blue, green, red = (channel.astype(np.int16) for channel in bgr)
    purple = (red-green > 22) & (blue-green > 18) & (red > 85) & (blue > 75)
    water = (blue-red > 24) & (green-red > 15) & (green > 95) & (hue > 78) & (hue < 111) & ~purple
    building = ((saturation < 48) & (value > 58) & (value < 196)).astype(np.uint8)*255
    green_px = (((green-red > 9) & (green-blue > 8) & (hue >= 32) & (hue <= 90))
                | ((hue >= 31) & (hue <= 90) & (saturation > 200) & (green-red > 4)))
    dark_green = green_px & (value < 159) & (saturation > 80)
    olive = (hue >= 22) & (hue <= 39) & (saturation > 62) & (value < 216) & (value > 90)
    return (solid_roofs(building, value) | solid_area(water, 3)
            | solid_area(dark_green, 3) | solid_area(olive, 3)).astype(np.uint8)*255


def _sheet_radius(shape, controls, radius):
    if radius is not None:
        return float(radius)
    radii = [c['radiusPx'] for c in controls if c.get('role', 'control') == 'control']
    return float(np.median(radii)) if radii else max(12., math.sqrt(shape[0]*shape[1])/85.)


def _p90(values):
    """Exact linear-interpolated 90th percentile without np.percentile wrapper overhead."""
    n = len(values)
    if n == 1:
        return float(values[0])
    s = np.sort(values)
    pos = 0.9*(n-1)
    lo = int(pos)
    hi = min(n-1, lo+1)
    frac = pos-lo
    return float(s[lo]*(1.0-frac)+s[hi]*frac)


def detect_footpaths(image, protected=None, controls=(), radius=None, hsv=None, bgr=None):
    """Return `(dash_mask, corridor_mask, chain_count)` for dashed black footpaths.

    `dash_mask` holds only the confirmed black dash pixels to unblock from hard
    obstacles. `corridor_mask` joins consecutive dashes of each confirmed path
    into a narrow walkable strip for cost assignment and legend classification.
    """
    height, width = image.shape[:2]
    empty = np.zeros((height, width), np.uint8)
    if height < 16 or width < 16:
        return empty, empty.copy(), 0
    scale = _sheet_radius((height, width), controls, radius)
    raw_bgr = cv2.split(image) if bgr is None else bgr
    hue, saturation, value = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2HSV)) if hsv is None else hsv
    if protected is None:
        protected = _default_protected(raw_bgr, hue, saturation, value)
    blue, green, red = (channel.astype(np.int16) for channel in raw_bgr)
    # Exclude bright orange-brown contours so a contour crossing a dash gap does
    # not merge two dashes into one soft_dark component; muddy black-on-tan road
    # edges have lower saturation / red excess and stay merged in soft_dark.
    brown_contour = (hue >= 4) & (hue <= 22) & (saturation >= 120) & (value >= 115) & (red-green >= 20) & (red-blue >= 65)
    del blue, green, red
    black = (((value < 125) & (saturation < 125)) | (value < 88)) & ~brown_contour & (protected == 0)
    # No saturation cutoff here: a 1 px solid black road border over green or tan
    # stays one continuous component in value < 185 and is rejected as a solid line.
    soft_dark = (value < 185) & ~brown_contour & (protected == 0)
    del brown_contour
    if hsv is None:
        del hue, saturation
    _, soft_labels, soft_stats, _ = cv2.connectedComponentsWithStats(soft_dark.astype(np.uint8), connectivity=8)
    del soft_dark
    max_half_w = max(3.2, scale*.095)
    min_len = max(4.0, scale*.12)
    max_len = max(34.0, scale*1.15)
    max_area = int(max_len*(max_half_w*2.5)*1.5)
    # Every black component is a subset of one soft_dark component; dropping
    # oversized soft_dark components up front eliminates 80%+ of non-dash ink
    # before connected-component labelling and per-component geometry checks.
    soft_spans = np.maximum(soft_stats[:, cv2.CC_STAT_WIDTH], soft_stats[:, cv2.CC_STAT_HEIGHT])
    soft_bad = (soft_spans > max_len*2.2) | (soft_stats[:, cv2.CC_STAT_AREA] > max_area*4.5)
    soft_bad[0] = False
    black &= ~soft_bad[soft_labels]
    black_u8 = black.astype(np.uint8)
    del black, soft_bad
    # One full-sheet distance transform with a 1-px zero border matches per-component
    # padded distance transforms exactly (distinct 8-connected components are separated
    # by zero pixels) without 5,000+ per-component pad + distanceTransform calls.
    global_dist = cv2.distanceTransform(
        cv2.copyMakeBorder(black_u8, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0),
        cv2.DIST_L2, cv2.DIST_MASK_PRECISE,
    )[1:-1, 1:-1]
    count, labels, stats, _ = cv2.connectedComponentsWithStats(black_u8, 8)
    del black_u8
    dashes, junctions = [], []
    if count > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        spans = np.maximum(stats[1:, cv2.CC_STAT_WIDTH], stats[1:, cv2.CC_STAT_HEIGHT])
        candidates = (np.flatnonzero((areas >= 5) & (areas <= max_area*3.5)
                                     & (spans >= min_len*.75) & (spans <= max_len*2.2))+1).tolist()
    else:
        candidates = []
    for index in candidates:
        x, y, cw, ch, area = stats[index]
        sub = labels[y:y+ch, x:x+cw] == index
        if _p90(global_dist[y:y+ch, x:x+cw][sub]) > max_half_w:
            continue
        soft_ids = soft_labels[y:y+ch, x:x+cw][sub]
        soft_id = int(soft_ids[0]) if len(soft_ids) else 0
        ys, xs = np.nonzero(sub)
        px = (xs+x).astype(np.float32)
        py = (ys+y).astype(np.float32)
        points = np.column_stack((px, py))
        rect = cv2.minAreaRect(points)
        rw, rh = rect[1]
        major, minor = (rw+1.0, rh+1.0) if rw >= rh else (rh+1.0, rw+1.0)
        stroke_w = area/max(1.0, major)
        mean_v = float(value[y:y+ch, x:x+cw][sub].mean())
        is_simple = False
        if (min_len <= major <= max_len and area <= max_area
                and stroke_w <= max_half_w*2.1 and major/max(1.0, minor) >= 1.75):
            too_long_soft = soft_id > 0 and int(soft_spans[soft_id]) > max_len*1.45
            if not too_long_soft:
                mx = float(px.mean()); my = float(py.mean())
                cx = px-mx; cy = py-my
                cxx = float(np.dot(cx, cx))
                cyy = float(np.dot(cy, cy))
                cxy = float(np.dot(cx, cy))
                angle = 0.5*math.atan2(2.0*cxy, cxx-cyy)
                ax, ay = math.cos(angle), math.sin(angle)
                proj = cx*ax+cy*ay
                lateral = -cx*ay+cy*ax
                if float(lateral.max()-lateral.min()) <= max(stroke_w*2.5, major*.45):
                    pmin, pmax = float(proj.min()), float(proj.max())
                    span = pmax-pmin+1.0
                    if span >= min_len:
                        band = max(2.5, span*.28)
                        low_idx = int(np.argmin(proj))
                        high_idx = int(np.argmax(proj))
                        p0 = points[low_idx]
                        p1 = points[high_idx]
                        m0 = (proj > pmin+band*.5) & (proj <= pmin+band*1.8)
                        m1 = (proj < pmax-band*.5) & (proj >= pmax-band*1.8)
                        mid0_x, mid0_y = (float(px[m0].mean()), float(py[m0].mean())) if m0.any() else (mx, my)
                        mid1_x, mid1_y = (float(px[m1].mean()), float(py[m1].mean())) if m1.any() else (mx, my)
                        u0x, u0y = float(p0[0])-mid0_x, float(p0[1])-mid0_y
                        u1x, u1y = float(p1[0])-mid1_x, float(p1[1])-mid1_y
                        n0, n1 = math.hypot(u0x, u0y), math.hypot(u1x, u1y)
                        middle = np.abs(proj-(pmin+pmax)*.5) <= max(1.5, span*.15)
                        if (n0 > 1e-3 and n1 > 1e-3 and middle.any()):
                            lat_m = lateral[middle]
                            if float(lat_m.max()-lat_m.min()) <= max(stroke_w*1.8+1.5, max_half_w*2.4):
                                dashes.append({'label': index, 'box': (x, y, cw, ch), 'p': (p0, p1),
                                               'u': (np.array([u0x/n0, u0y/n0], np.float32), np.array([u1x/n1, u1y/n1], np.float32)),
                                               'length': span, 'width': stroke_w,
                                               'v': mean_v, 'soft_id': soft_id, 'is_junc': False})
                                is_simple = True
        if not is_simple and area >= 15 and max(cw, ch) <= max_len*2.0 and area <= cw*ch*.65:
            # Small thin T/Y/L junction where two or three dashes meet at a fork.
            skel = thin(np.pad(sub.astype(np.uint8), 1))
            sy, sx = np.nonzero(skel)
            if len(sx) >= 6:
                deg = cv2.filter2D(skel, cv2.CV_16S, _DEGREE_KERNEL)[sy, sx]
                endpoints = np.flatnonzero(deg == 1)
                if 2 <= len(endpoints) <= 4:
                    arms_p, arms_u = [], []
                    for ep in endpoints:
                        ex, ey = float(sx[ep]-1+x), float(sy[ep]-1+y)
                        ds = np.hypot(sx-sx[ep], sy-sy[ep])
                        inner = (ds >= 2.5) & (ds <= 7.0)
                        if inner.any():
                            ix, iy = float(sx[inner].mean()-1+x), float(sy[inner].mean()-1+y)
                            vx, vy = ex-ix, ey-iy
                            norm = math.hypot(vx, vy)
                            if norm > 1e-3:
                                arms_p.append(np.array([ex, ey], np.float32))
                                arms_u.append(np.array([vx/norm, vy/norm], np.float32))
                    if len(arms_p) >= 2:
                        est_w = area/max(1.0, float(len(sx)))
                        if est_w <= max_half_w*2.2:
                            junctions.append({'label': index, 'box': (x, y, cw, ch),
                                              'p': tuple(arms_p), 'u': tuple(arms_u),
                                              'length': min(max_len, float(len(sx))/max(1, len(arms_p)-1)),
                                              'width': est_w, 'v': mean_v, 'soft_id': soft_id, 'is_junc': True})
    del soft_labels, soft_stats, stats
    nodes = dashes+junctions
    if len(dashes) < 2:
        return empty, empty.copy(), 0
    end_pts, end_owner = [], []
    for node_idx, node in enumerate(nodes):
        for end_idx, point in enumerate(node['p']):
            end_pts.append(point)
            end_owner.append((node_idx, end_idx))
    tree = cKDTree(np.array(end_pts, float))
    min_gap = max(2.2, scale*.065)
    max_gap = max(14.0, scale*.55)
    adjacent = [set() for _ in range(len(nodes))]
    edges = []
    for i, ei in end_owner:
        da = nodes[i]
        pa, ua = da['p'][ei], da['u'][ei]
        limit = min(max_gap, max(10.0, da['length']*2.1))
        best = None
        for idx_b in tree.query_ball_point(pa, limit):
            j, ej = end_owner[idx_b]
            if j == i:
                continue
            db = nodes[j]
            if da['soft_id'] > 0 and da['soft_id'] == db['soft_id']:
                continue
            pb, ub = db['p'][ej], db['u'][ej]
            vx, vy = float(pb[0]-pa[0]), float(pb[1]-pa[1])
            distance = math.hypot(vx, vy)
            if distance < min_gap or distance > min(max_gap, max(10.0, max(da['length'], db['length'])*2.1)):
                continue
            dx, dy = vx/distance, vy/distance
            c1 = float(ua[0])*dx+float(ua[1])*dy
            c2 = -(float(ub[0])*dx+float(ub[1])*dy)
            c3 = -(float(ua[0])*float(ub[0])+float(ua[1])*float(ub[1]))
            if c1 < .65 or c2 < .65 or c3 < .50:
                continue
            if max(da['width'], db['width'])/max(.5, min(da['width'], db['width'])) > 2.2:
                continue
            if not da['is_junc'] and not db['is_junc']:
                if max(da['length'], db['length'])/max(1.0, min(da['length'], db['length'])) > 2.8:
                    continue
            n_ts = max(3, int(math.ceil(distance)))
            ts = np.linspace(.3, .7, n_ts)
            gx = np.clip(np.rint(float(pa[0])+vx*ts).astype(int), 0, width-1)
            gy = np.clip(np.rint(float(pa[1])+vy*ts).astype(int), 0, height-1)
            if np.any(protected[gy, gx] > 0):
                continue
            # A genuine dash gap is bright unprinted ground matching the flanks.
            mx, my = (float(pa[0])+float(pb[0]))*.5, (float(pa[1])+float(pb[1]))*.5
            nx, ny = -dy, dx
            flank = max(3.0, (da['width']+db['width'])*.6+1.5)
            lx = min(width-1, max(0, round(mx+nx*flank)))
            ly = min(height-1, max(0, round(my+ny*flank)))
            rx = min(width-1, max(0, round(mx-nx*flank)))
            ry = min(height-1, max(0, round(my-ny*flank)))
            gap_v = float(np.median(value[gy, gx]))
            flank_min = min(float(value[ly, lx]), float(value[ry, rx]))
            if gap_v < 180 or gap_v-max(da['v'], db['v']) < 60 or flank_min-gap_v > 18:
                continue
            score = distance/(c1*c2)
            if best is None or score < best[0]:
                best = (score, j, ej, distance)
        if best is not None:
            _, j, ej, distance = best
            adjacent[i].add(j)
            adjacent[j].add(i)
            edges.append((i, ei, j, ej, distance))
    del tree, end_pts, end_owner
    if hsv is None:
        del value
    visited = [False]*len(nodes)
    kept, chain_count = set(), 0
    for i in range(len(nodes)):
        if visited[i] or not adjacent[i]:
            continue
        component, stack = [], [i]
        visited[i] = True
        while stack:
            node = stack.pop()
            component.append(node)
            for neighbour in adjacent[node]:
                if not visited[neighbour]:
                    visited[neighbour] = True
                    stack.append(neighbour)
        simple_count = sum(1 for node in component if not nodes[node]['is_junc'])
        if simple_count >= 3 or (simple_count >= 2 and len(component) > simple_count):
            kept.update(component)
            chain_count += 1
    dash_mask = empty
    corridor = np.zeros((height, width), np.uint8)
    for i in kept:
        x, y, cw, ch = nodes[i]['box']
        sub = labels[y:y+ch, x:x+cw] == nodes[i]['label']
        dash_mask[y:y+ch, x:x+cw][sub] = 255
        corridor[y:y+ch, x:x+cw][sub] = 255
    for i, ei, j, ej, _ in edges:
        if i in kept and j in kept:
            p0 = tuple(np.rint(nodes[i]['p'][ei]).astype(int))
            p1 = tuple(np.rint(nodes[j]['p'][ej]).astype(int))
            thickness = max(2, int(round((nodes[i]['width']+nodes[j]['width'])*.5)))
            cv2.line(corridor, p0, p1, 255, thickness=thickness)
    if corridor.any():
        corridor = cv2.dilate(corridor, np.ones((3, 3), np.uint8))
        corridor[protected > 0] = 0
    return dash_mask, corridor, chain_count
