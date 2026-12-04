"""Recognize ISSprOM vertical-stripe undergrowth (symbols 407 and 409).

Undergrowth with good visibility is printed as parallel vertical green stripes
over white, yellow or pale green ground (0.84 mm spacing for slow running,
0.42 mm for difficult to run). Treating pixels independently shreds the area
into alternating slivers of green and white, so closing vegetation still leaves
vertical white corridors through the thicket, and JPEG chroma subsampling blurs
tight stripes into flat green.

Measure the continuous green-excess signal averaged vertically, locate
horizontally prominent vertical ridges with hysteresis, confirm at least three
regularly spaced stripes across x, and close each region across its own stripe
period.
"""
import cv2
import numpy as np


def detect_undergrowth(image, max_period=15, bgr=None):
    """Return a uint8 (0/255) mask of vertical-stripe undergrowth on a neutralised BGR image."""
    height, width = image.shape[:2]
    empty = np.zeros((height, width), np.uint8)
    if height < 12 or width < 12:
        return empty
    blue, green, red = cv2.split(image) if bgr is None else bgr
    # Compute green excess and vertical smoothing in uint8 so OpenCV uses SIMD.
    g_excess = cv2.subtract(green, cv2.max(red, blue))
    vertical = cv2.boxFilter(g_excess, -1, (1, 9))
    del g_excess
    left_min = np.full_like(vertical, 255)
    right_min = np.full_like(vertical, 255)
    for offset in range(1, 5):
        np.minimum(left_min[:, offset:], vertical[:, :-offset], out=left_min[:, offset:])
        np.minimum(right_min[:, :-offset], vertical[:, offset:], out=right_min[:, :-offset])
    prominence = cv2.min(cv2.subtract(vertical, left_min), cv2.subtract(vertical, right_min))
    del left_min, right_min
    local_max = cv2.dilate(vertical, np.ones((1, 3), np.uint8))
    on_ridge = vertical >= cv2.subtract(local_max, 4)
    del local_max
    # Strong ridges anchor genuine green ink (excluding neutral print grain);
    # weaker ridges within a short reach recover tight stripes softened by JPEG.
    strong = (prominence >= 14) & (vertical >= 30) & on_ridge
    weak = (prominence >= 8) & (vertical >= 20) & on_ridge
    del prominence, on_ridge
    stem = np.ones((5, 1), np.uint8)
    vert_strong = cv2.morphologyEx(strong.astype(np.uint8), cv2.MORPH_OPEN, stem) > 0
    del strong
    if int(np.count_nonzero(vert_strong)) < 25:
        return empty
    # Crop all periodicity and closing work to the tight box around candidate stripes.
    ys, xs = np.nonzero(vert_strong)
    pad = max_period*2+14
    y0, y1 = max(0, int(ys.min())-pad), min(height, int(ys.max())+pad+1)
    x0, x1 = max(0, int(xs.min())-pad), min(width, int(xs.max())+pad+1)
    del ys, xs
    sub_vs = vert_strong[y0:y1, x0:x1]
    sub_vw = cv2.morphologyEx(weak[y0:y1, x0:x1].astype(np.uint8), cv2.MORPH_OPEN, stem) > 0
    del vert_strong, weak
    near_strong = cv2.dilate(sub_vs.astype(np.uint8), np.ones((21, 21), np.uint8)) > 0
    vert = sub_vs | (sub_vw & near_strong)
    del sub_vs, sub_vw, near_strong
    sub_v = vertical[y0:y1, x0:x1]
    del vertical
    sh, sw = vert.shape
    vert_dil = cv2.dilate(vert.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    vert_v = cv2.dilate(vert.astype(np.uint8), np.ones((3, 1), np.uint8)) > 0
    confirmed = np.zeros((sh, sw), bool)
    best_period = np.zeros((sh, sw), np.uint8)
    limit = min(max_period, max(3, sw//4))
    for period in range(3, limit+1):
        nbr = vert_dil if period >= 5 else vert_v
        mid = max(2, period//2)
        triple = np.zeros((sh, sw), bool)
        if period >= 5:
            dip_r = cv2.subtract(sub_v[:, :-mid], sub_v[:, mid:]) > 6
            dip_l = cv2.subtract(sub_v[:, mid:], sub_v[:, :-mid]) > 6
            # Center of three stripes: (x-p, x, x+p) with valleys on both sides.
            if 2*period < sw:
                triple[:, period:-period] |= (
                    vert[:, period:-period] & nbr[:, :-2*period] & nbr[:, 2*period:]
                    & dip_l[:, period-mid:sw-period-mid] & dip_r[:, period:sw-period])
                triple[:, :-2*period] |= (
                    vert[:, :-2*period] & nbr[:, period:-period] & nbr[:, 2*period:]
                    & dip_r[:, :sw-2*period])
                triple[:, 2*period:] |= (
                    vert[:, 2*period:] & nbr[:, period:-period] & nbr[:, :-2*period]
                    & dip_l[:, 2*period-mid:])
        else:
            if 2*period < sw:
                triple[:, period:-period] |= vert[:, period:-period] & nbr[:, :-2*period] & nbr[:, 2*period:]
                triple[:, :-2*period] |= vert[:, :-2*period] & nbr[:, period:-period] & nbr[:, 2*period:]
                triple[:, 2*period:] |= vert[:, 2*period:] & nbr[:, period:-period] & nbr[:, :-2*period]
        take = triple & (best_period == 0)
        best_period[take] = period
        confirmed |= triple
    del sub_v, vert, vert_dil, vert_v
    if not confirmed.any():
        return empty
    filled = np.zeros((sh, sw), bool)
    for low, high, span in ((3, 6, 7), (7, 10, 11), (11, limit, limit+2)):
        band = confirmed & (best_period >= low) & (best_period <= high)
        if not band.any():
            continue
        closed = cv2.morphologyEx(band.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((1, span), np.uint8))
        # Bridge narrow crossing strokes (contours, footpaths) vertically.
        closed = cv2.morphologyEx(closed, cv2.MORPH_CLOSE, np.ones((13, 1), np.uint8))
        filled |= cv2.morphologyEx(closed, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0
    del confirmed, best_period
    if not filled.any():
        return empty
    count, labels, stats, _ = cv2.connectedComponentsWithStats(filled.astype(np.uint8), 8)
    keep = stats[:, cv2.CC_STAT_AREA] >= 120
    keep[0] = False
    empty[y0:y1, x0:x1] = keep[labels].astype(np.uint8)*255
    return empty
