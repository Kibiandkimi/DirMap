"""Dense final refinement of an accepted registration.

Every accepted fit rests on a few dozen landmarks: roof corners, samples
of some ways or a handful of layer blocks. Landmarks that share one bias
(all blocks of one path layer, ways checked only across their direction)
let a fit pass its held-out checks with a scale or rotation error that
grows towards the sheet edges. The whole sheet's linework carries far
more evidence than those landmarks. Starting from the accepted pose, the
sheet's thin dark ink, paving centre lines, roof outlines and water edges
are aligned with the place's way centre lines, building outlines and water
edges: each sheet line sample is paired with the nearest reference line
running the same way, and the other way round, and their distance across
the line is minimised robustly by a similarity. (A further affine stage
was tried; its extra freedom fitted unmapped ink and worsened P95 errors.)

The correction is applied on top of the accepted registration, so measured
local mesh corrections remain. It is adopted only when it improves the
whole sheet's agreement clearly and is confirmed by what partial fits left
out: a fit to one half of the sheet must place the sheet as the full fit
does, and a fit without one kind of linework must not make that kind agree
worse, while some held-out kind agrees better. A correction that moves
the sheet far and improves agreement, but fails these checks, means the
accepted pose itself is unreliable.
"""
from concurrent.futures import ThreadPoolExecutor
import math

import cv2
import numpy as np
from scipy.spatial import cKDTree

from . import native
from .geometry import Registration, affine_points

# Sheet linework -> the reference outlines it can show.
PAIRS = (('ink', ('road', 'building')), ('paving', ('road',)), ('roof', ('building',)), ('water', ('water',)))
TOLERANCES_M = (30., 20., 13., 8., 5.)
SCORE_CAP_M = 4.
# Line samples pair only with lines running within this angle.
PAIR_DEGREES = 30.
MAXIMUM_POINTS = 60000
# The working raster for the sheet's ink: about this many metres a pixel.
INK_CELL_M = .8
UNPRINTED_WAYS = ('motorway', 'motorway_link', 'proposed', 'construction', 'platform', 'elevator')
# Adoption: the whole-sheet gain (per cent of the capped across-line
# distance); the largest loss (m) allowed for a held-out kind of linework
# and the least gain that confirms the correction; the largest P95
# distance over the sheet between a half-sheet fit and the full one. A
# rejected correction that moves the sheet this far (P95, m) makes the
# accepted pose unreliable.
ADOPT_GAIN_PERCENT = 3.
LAYER_LOSS_M = .05
LAYER_CONFIRMATION_M = .02
HALF_AGREEMENT_M = 10.
UNRELIABLE_MOVE_M = 15.
IDENTITY = np.array([[1., 0., 0.], [0., 1., 0.]])


def metres_per_pixel(matrix):
    return math.sqrt(abs(np.linalg.det(np.asarray(matrix, float)[:, :2])))


def _polyline(points, step, closed=False):
    """Samples every `step` along a polyline, with their unit directions."""
    points = np.asarray(points, float).reshape(-1, 2)
    if len(points) < 2:
        return np.empty((0, 2)), np.empty((0, 2))
    if closed and len(points) > 2:
        points = np.vstack((points, points[:1]))
    a = points[:-1]
    diffs = points[1:]-a
    lengths = np.hypot(diffs[:, 0], diffs[:, 1])
    keep = lengths >= 1e-6
    if not keep.any():
        return np.empty((0, 2)), np.empty((0, 2))
    a = a[keep]
    diffs = diffs[keep]
    lengths = lengths[keep]
    counts = np.maximum(1, (lengths/step).astype(np.int64))
    total = int(counts.sum())
    seg_idx = np.repeat(np.arange(len(counts)), counts)
    starts = np.empty(len(counts), dtype=np.int64)
    starts[0] = 0
    if len(counts) > 1:
        np.cumsum(counts[:-1], out=starts[1:])
    local_i = np.arange(total, dtype=np.float64)-np.repeat(starts, counts)
    frac = local_i/np.repeat(counts, counts)
    samples = a[seg_idx]+diffs[seg_idx]*frac[:, None]
    unit = diffs/lengths[:, None]
    directions = unit[seg_idx]
    return samples, directions


def _thinned(points, cell, *extra):
    """One point per `cell`-sized square (deterministic), with matching rows of `extra`."""
    points = np.asarray(points, float).reshape(-1, 2)
    if len(points):
        _, index = np.unique(np.floor(points/cell).astype(np.int64), axis=0, return_index=True)
        index = np.sort(index)
        if len(index) > MAXIMUM_POINTS:
            index = np.sort(np.random.default_rng(0).choice(index, MAXIMUM_POINTS, replace=False))
    else:
        index = np.zeros(0, int)
    return (points[index], *(np.asarray(e)[index] for e in extra)) if extra else points[index]


def _skeleton_points(mask, ratio):
    from .network_registration import thin
    yy, xx = np.nonzero(thin(mask))
    return (np.column_stack((xx, yy))+.5)/ratio


def sheet_linework(image, footprint, layers, matrix):
    """Thin linework of the sheet in working pixels, by kind.

    `image` is the cartographic working image (BGR), `layers` the sheet's
    recognised layers (roof and water polygons, paving centre-line pixels)
    and `matrix` the accepted pose, used only for the ground size of a pixel.
    Ink is read at about INK_CELL_M a pixel, so a large sheet costs no more
    than a sheet of its ground size needs.
    """
    mpp = metres_per_pixel(matrix)
    ratio = min(1., mpp/INK_CELL_M)
    small = cv2.resize(image, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA) if ratio < 1 else image
    inside = np.zeros(small.shape[:2], np.uint8)
    cv2.fillPoly(inside, [np.rint(np.asarray(footprint, float)*ratio).astype(np.int32)], 1)
    hi, lo = small.max(axis=2), small.min(axis=2)
    dark = ((hi < 70) & (hi.astype(np.int16)-lo < 35)).astype(np.uint8)
    del hi, lo
    # Black roof fills and lettering blocks are wider than a printed line
    # (well under 5 m on the ground); keep only strokes an opening removes.
    size = int(np.clip(round(5/(mpp/ratio)), 3, 61))
    solid = cv2.morphologyEx(dark, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
    dark[cv2.dilate(solid, np.ones((3, 3), np.uint8)) > 0] = 0
    del solid
    # The water colour rule of recognition; its edges are water outlines.
    b, g, r = (channel.astype(np.int16) for channel in cv2.split(small))
    hue = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)[..., 0]
    blue = ((b-r > 24) & (g-r > 15) & (g > 95) & (hue > 78) & (hue < 111)).astype(np.uint8)
    del b, g, r, hue, small
    blue &= ~cv2.erode(blue, np.ones((3, 3), np.uint8))
    result = {'ink': _skeleton_points(dark & inside, ratio), 'water': _skeleton_points(blue & inside, ratio)}
    del dark, blue
    step = max(1., INK_CELL_M/mpp)
    result['water'] = np.vstack([result['water']]+[_polyline(p, step, closed=True)[0] for p in layers.get('water', [])])
    roofs = [_polyline(p, step, closed=True)[0] for p in layers.get('building', [])]
    result['roof'] = np.vstack(roofs) if roofs else np.empty((0, 2))
    result['paving'] = np.asarray(layers.get('path', []), float).reshape(-1, 2)
    for kind, points in result.items():
        cells = np.floor(points*ratio).astype(int)
        ok = (cells[:, 0] >= 0) & (cells[:, 1] >= 0) & (cells[:, 0] < inside.shape[1]) & (cells[:, 1] < inside.shape[0])
        ok[ok] = inside[cells[ok, 1], cells[ok, 0]] > 0
        result[kind] = _thinned(points[ok], step)
    return result


def reference_linework(reference, step=1.):
    """Way centre lines, building outlines and water edges: (points, directions) in local metres."""
    parts = {'road': [], 'building': [], 'water': []}
    for feature in reference:
        kind, points = feature['kind'], feature['points']
        if kind == 'road' and feature.get('tags', {}).get('highway') not in UNPRINTED_WAYS:
            parts['road'].append(_polyline(points, step))
        elif kind in ('building', 'water'):
            parts[kind].append(_polyline(points, step, closed=True))
        elif kind == 'waterway':
            parts['water'].append(_polyline(points, step))
    return {kind: (np.vstack([p for p, _ in values]), np.vstack([d for _, d in values])) if values
            else (np.empty((0, 2)), np.empty((0, 2))) for kind, values in parts.items()}


def _line_directions(points, neighbours=8, straightness=.3):
    """Direction of the local line at each point, and whether it is line-like."""
    if len(points) < neighbours:
        return np.zeros((len(points), 2)), np.zeros(len(points), bool)
    _, near = cKDTree(points).query(points, k=neighbours)
    offsets = points[near]-points[near].mean(axis=1, keepdims=True)
    xx, xy, yy = (np.sum(offsets[..., 0]**2, axis=1), np.sum(offsets[..., 0]*offsets[..., 1], axis=1),
                  np.sum(offsets[..., 1]**2, axis=1))
    angle = .5*np.arctan2(2*xy, xx-yy)
    spread = np.sqrt((xx-yy)**2+4*xy**2)
    small, large = (xx+yy-spread)/2, (xx+yy+spread)/2
    return np.column_stack((np.cos(angle), np.sin(angle))), small <= straightness*np.maximum(large, 1e-9)


def _inverse(matrix):
    linear = np.linalg.inv(matrix[:, :2])
    return np.column_stack((linear, -linear @ matrix[:, 2]))


def _compose(correction, affine):
    return np.column_stack((correction[:, :2] @ affine[:, :2], correction[:, :2] @ affine[:, 2]+correction[:, 2]))


def corrected(reg, correction):
    """`reg` followed by a local similarity `correction` (mesh included)."""
    correction = np.asarray(correction, float)
    return Registration(_compose(correction, reg.affine), reg.source,
                        affine_points(correction, reg.target) if len(reg.target) else reg.target, regularization=0)


def unrefined(reg, report):
    """The accepted registration a refinement `report` started from."""
    return corrected(reg, _inverse(np.asarray(report['correction'], float)))


def _solve(source, target, normal, weight, centre):
    """Similarity minimising weighted across-line distances, with a weak point-to-point term."""
    q, o = source-centre, target-centre
    qx, qy = q[:, 0], q[:, 1]
    ox, oy = o[:, 0], o[:, 1]
    nx, ny = normal[:, 0], normal[:, 1]
    # Exact 4x4 normal equations of [line*sqrt(w); px*0.2*sqrt(w); py*0.2*sqrt(w)]
    # without allocating or running SVD on a (3*N, 4) matrix.
    l0 = nx*qx+ny*qy
    l1 = ny*qx-nx*qy
    l0w = l0*weight
    l1w = l1*weight
    nxw = nx*weight
    nyw = ny*weight
    r = nx*ox+ny*oy
    ww = weight*0.04
    q2w = float(np.dot(ww, qx*qx+qy*qy))
    qxw = float(np.dot(ww, qx))
    qyw = float(np.dot(ww, qy))
    sw = float(ww.sum())
    ata = np.array([
        [float(np.dot(l0w, l0))+q2w, float(np.dot(l0w, l1)),     float(np.dot(l0w, nx))+qxw, float(np.dot(l0w, ny))+qyw],
        [0.,                         float(np.dot(l1w, l1))+q2w, float(np.dot(l1w, nx))-qyw, float(np.dot(l1w, ny))+qxw],
        [0.,                         0.,                         float(np.dot(nxw, nx))+sw,  float(np.dot(nxw, ny))],
        [0.,                         0.,                         0.,                         float(np.dot(nyw, ny))+sw],
    ], dtype=np.float64)
    ata[1, 0] = ata[0, 1]
    ata[2, 0] = ata[0, 2]; ata[2, 1] = ata[1, 2]
    ata[3, 0] = ata[0, 3]; ata[3, 1] = ata[1, 3]; ata[3, 2] = ata[2, 3]
    atb = np.array([
        float(np.dot(l0w, r))+float(np.dot(ww, qx*ox+qy*oy)),
        float(np.dot(l1w, r))+float(np.dot(ww, qx*oy-qy*ox)),
        float(np.dot(nxw, r))+float(np.dot(ww, ox)),
        float(np.dot(nyw, r))+float(np.dot(ww, oy)),
    ], dtype=np.float64)
    a, b, x, y = np.linalg.lstsq(ata, atb, rcond=None)[0]
    linear = np.array([[a, -b], [b, a]])
    return np.column_stack((linear, np.array([x, y])+centre-linear @ centre))


class _Problem:
    """Sheet line samples (in the accepted local frame) and reference lines, per kind."""

    def __init__(self, reg, footprint, sheet, osm):
        footprint = np.asarray(footprint, float)
        low, high = footprint.min(axis=0), footprint.max(axis=0)
        # Sheet margins hold legends and titles; keep to the inner sheet.
        margin = .06*(high-low)
        local_outline = reg.forward(footprint, strict=False)[0]
        self.corners = local_outline
        self.centre = local_outline.mean(axis=0)
        self.mask_origin = local_outline.min(axis=0)-2
        span = np.ceil(local_outline.max(axis=0)-self.mask_origin+2).astype(int)+1
        mask = np.zeros((span[1], span[0]), np.uint8)
        cv2.fillPoly(mask, [np.rint(local_outline-self.mask_origin).astype(np.int32)], 1)
        erosion = max(3, int(round(float(np.linalg.norm(margin))*metres_per_pixel(reg.affine)*.5)))
        self.mask = cv2.erode(mask, np.ones((erosion, erosion), np.uint8))
        self.cos = math.cos(math.radians(PAIR_DEGREES))
        self.pairs = []
        for kind, targets in PAIRS:
            pixels = np.asarray(sheet.get(kind, np.empty((0, 2))), float).reshape(-1, 2)
            pixels = pixels[np.all((pixels > low+margin) & (pixels < high-margin), axis=1)]
            chosen = [osm[t] for t in targets if t in osm and len(osm[t][0])]
            if len(pixels) < 200 or not chosen:
                continue
            reference = np.vstack([p for p, _ in chosen])
            heading = np.vstack([d for _, d in chosen])
            visible = self.inside(reference)
            reference, heading = _thinned(reference[visible], 1., heading[visible])
            local = reg.forward(pixels, strict=False)[0]
            local_heading, straight = _line_directions(local)
            pixels, local, local_heading = pixels[straight], local[straight], local_heading[straight]
            if len(pixels) < 200 or len(reference) < 200:
                continue
            self.pairs.append(self._pair(kind, pixels, local, local_heading, reference, heading,
                                         affine_points(_inverse(reg.affine), reference)))

    @staticmethod
    def _pair(kind, pixels, local, heading, reference, reference_heading, reference_pixels):
        return {'kind': kind, 'pixels': pixels, 'local': local, 'heading': heading, 'tree': cKDTree(local),
                'reference': reference, 'referenceHeading': reference_heading, 'referencePixels': reference_pixels,
                'referenceNormal': np.column_stack((-reference_heading[:, 1], reference_heading[:, 0])),
                'referenceTree': cKDTree(reference)}

    def restricted(self, keep_pixel=None, kinds=None):
        """The same problem with only some kinds, or only a part of the sheet (pixel predicate)."""
        other = object.__new__(_Problem)
        other.__dict__.update({k: v for k, v in self.__dict__.items() if k != 'pairs'})
        other.pairs = []
        for pair in self.pairs:
            if kinds is not None and pair['kind'] not in kinds:
                continue
            sheet = keep_pixel(pair['pixels']) if keep_pixel else np.ones(len(pair['pixels']), bool)
            reference = keep_pixel(pair['referencePixels']) if keep_pixel else np.ones(len(pair['reference']), bool)
            if sheet.sum() < 100 or reference.sum() < 100:
                continue
            other.pairs.append(self._pair(pair['kind'], pair['pixels'][sheet], pair['local'][sheet], pair['heading'][sheet],
                                          pair['reference'][reference], pair['referenceHeading'][reference],
                                          pair['referencePixels'][reference]))
        return other

    def inside(self, local):
        cells = np.floor(np.asarray(local)-self.mask_origin).astype(int)
        ok = (cells[:, 0] >= 0) & (cells[:, 1] >= 0) & (cells[:, 0] < self.mask.shape[1]) & (cells[:, 1] < self.mask.shape[0])
        result = np.zeros(len(cells), bool)
        result[ok] = self.mask[cells[ok, 1], cells[ok, 0]] > 0
        return result

    def _nearest(self, tree, size, queries, query_heading, headings, limit):
        """Index of the nearest point running the same way within `limit`, or -1."""
        distance, index = tree.query(queries, k=6, distance_upper_bound=limit)
        valid = index < size
        safe = np.where(valid, index, 0)
        h = headings[safe]
        aligned = np.abs(h[:, :, 0]*query_heading[:, 0:1]+h[:, :, 1]*query_heading[:, 1:2]) >= self.cos
        distance = np.where(valid & aligned, distance, np.inf)
        best = np.argmin(distance, axis=1)
        rows = np.arange(len(queries))
        return np.where(np.isfinite(distance[rows, best]), safe[rows, best], -1)

    def correspondences(self, correction, tolerance, pool=None):
        """Sheet->reference and reference->sheet pairs under `correction`.

        Each group is (sheet local points, reference points, reference
        normals, sheet pixels, number of samples that looked for a pair).
        """
        inverse = _inverse(correction)
        mpp = metres_per_pixel(correction)
        linear = correction[:, :2]/mpp
        inv_linear_t = np.linalg.inv(linear).T
        linear_t = linear.T
        back_tol = tolerance/mpp

        def _forward(pair):
            moved = affine_points(correction, pair['local'])
            j = self._nearest(pair['referenceTree'], len(pair['reference']), moved, pair['heading'] @ linear_t,
                              pair['referenceHeading'], tolerance)
            hit = j >= 0
            return (pair['local'][hit], pair['reference'][j[hit]], pair['referenceNormal'][j[hit]], pair['pixels'][hit], len(moved))

        def _backward(pair):
            visible = self.inside(affine_points(inverse, pair['reference']))
            reference = pair['reference'][visible]
            j = self._nearest(pair['tree'], len(pair['local']), affine_points(inverse, reference),
                              pair['referenceHeading'][visible] @ inv_linear_t, pair['heading'], back_tol)
            hit = j >= 0
            return (pair['local'][j[hit]], reference[hit], pair['referenceNormal'][visible][hit], pair['pixels'][j[hit]], len(reference))

        if pool is not None and len(self.pairs) > 0:
            futs = []
            for pair in self.pairs:
                futs.append(pool.submit(_forward, pair))
                futs.append(pool.submit(_backward, pair))
            results = [f.result() for f in futs]
        else:
            results = []
            for pair in self.pairs:
                results.append(_forward(pair))
                results.append(_backward(pair))
        return [item for item in results if len(item[0])]

    def matches(self, correction, tolerance, pool=None):
        """Weighted pairs: (source, target, normal, weight, pixels)."""
        rows = []
        for source, target, normal, pixels, _ in self.correspondences(correction, tolerance, pool=pool):
            across = np.abs(np.sum((affine_points(correction, source)-target)*normal, axis=1))
            # Each kind and direction counts by the square root of its
            # matches: dense ink must not silence a few water edges, and a
            # few must not outvote it either.
            weight = 1/(1+(across/(tolerance/4))**2)/math.sqrt(len(source))
            rows.append((source, target, normal, weight, pixels))
        if not rows:
            return None
        return tuple(np.concatenate(column) for column in zip(*rows))

    def score(self, correction, cap=SCORE_CAP_M, pool=None):
        """Mean capped across-line distance (m) over all samples, two-way; None without pairs."""
        values, weights = [], []
        for source, target, normal, _, total in self.correspondences(correction, cap, pool=pool):
            across = np.minimum(np.abs(np.sum((affine_points(correction, source)-target)*normal, axis=1)), cap)
            values.append((across.sum()+cap*(total-len(across)))/total)
            weights.append(math.sqrt(total))
        return float(np.average(values, weights=weights)) if values else None


def _correct(problem, tolerances, pool=None):
    """Similarity correction from the accepted pose, narrowing the pairing tolerance."""
    correction, found = IDENTITY, None
    for tolerance in tolerances:
        for _ in range(12):
            found = problem.matches(correction, tolerance, pool=pool)
            if found is None or len(found[0]) < 50:
                return None, None
            updated = _solve(*found[:4], problem.centre)
            shift = np.abs(affine_points(updated, problem.corners)-affine_points(correction, problem.corners)).max()
            correction = updated
            if shift < .05:
                break
    return correction, found


def _sheet_grid(footprint, count=12):
    footprint = np.asarray(footprint, float)
    low, high = footprint.min(axis=0), footprint.max(axis=0)
    xs, ys = np.meshgrid(np.linspace(low[0], high[0], count), np.linspace(low[1], high[1], count))
    grid = np.column_stack((xs.ravel(), ys.ravel()))
    outline = footprint.astype(np.float32).reshape(-1, 1, 2)
    keep = [cv2.pointPolygonTest(outline, (float(x), float(y)), False) >= 0 for x, y in grid]
    return np.vstack((footprint, grid[keep]))


def _held_out(problem, correction, footprint, points, tolerances, pool=None):
    """Corrections fitted without one half of the sheet, or without one kind of linework.

    `halfAgreementM` is the P95 distance over the sheet between each
    half-sheet fit and the full correction; `layerGainsM` each held-out
    kind's agreement gain (m, positive is better than the accepted pose)
    under the fit to the other kinds.
    """
    footprint = np.asarray(footprint, float)
    low, high = footprint.min(axis=0), footprint.max(axis=0)
    axis = int(np.argmax(high-low))
    middle = (low[axis]+high[axis])/2
    base = affine_points(correction, points)
    sides = (lambda p: p[:, axis] < middle, lambda p: p[:, axis] >= middle)
    kinds = [pair['kind'] for pair in problem.pairs]
    kind_list = kinds if len(kinds) >= 2 else ()

    def _run_half(side):
        train = problem.restricted(keep_pixel=side)
        partial = _correct(train, tolerances)[0] if train.pairs else None
        return None if partial is None else round(float(np.percentile(
            np.linalg.norm(affine_points(partial, points)-base, axis=1), 95)), 2)

    def _run_kind(kind):
        train = problem.restricted(kinds=[k for k in kinds if k != kind])
        test = problem.restricted(kinds=[kind])
        partial = _correct(train, tolerances)[0] if train.pairs else None
        if partial is None or not test.pairs:
            return kind, None
        before = test.score(IDENTITY)
        after = test.score(partial)
        if before is not None and after is not None:
            return kind, round(before-after, 3)
        return kind, None

    total_jobs = len(sides)+len(kind_list)
    if pool is not None and total_jobs > 1:
        half_futs = [pool.submit(_run_half, side) for side in sides]
        kind_futs = [pool.submit(_run_kind, kind) for kind in kind_list]
        half_vals = [f.result() for f in half_futs]
        kind_vals = [f.result() for f in kind_futs]
    elif native.worker_threads(12) > 1 and total_jobs > 1:
        with ThreadPoolExecutor(max_workers=min(native.worker_threads(12), total_jobs)) as local_pool:
            half_futs = [local_pool.submit(_run_half, side) for side in sides]
            kind_futs = [local_pool.submit(_run_kind, kind) for kind in kind_list]
            half_vals = [f.result() for f in half_futs]
            kind_vals = [f.result() for f in kind_futs]
    else:
        half_vals = [_run_half(side) for side in sides]
        kind_vals = [_run_kind(kind) for kind in kind_list]
    report = {'halfAgreementM': half_vals, 'layerGainsM': {k: v for k, v in kind_vals if v is not None}}
    return report


# How much the whole-sheet agreement worsens when the final pose is
# perturbed by these amounts about the sheet centre (logged, not gated): a
# flat score means the linework hardly determines that degree of freedom.
SENSITIVITY_STEPS = {'scale': .02, 'rotationDeg': 1., 'stretchX': .02, 'stretchY': .02}


def _perturbation(name, amount, centre):
    if name == 'scale':
        linear = np.eye(2)*(1+amount)
    elif name == 'rotationDeg':
        angle = math.radians(amount)
        linear = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    else:
        linear = np.diag([1+amount, 1.] if name == 'stretchX' else [1., 1+amount])
    return np.column_stack((linear, centre-linear @ centre))


def sensitivity(problem, correction, score=None, pool=None):
    """Score increase (m) at `correction` under each perturbation, [minus, plus].

    Perturbations are applied in the accepted local frame about the sheet
    centre; x is east, y north. None where a perturbed pose has no pairs.
    """
    score = problem.score(correction, pool=pool) if score is None else score
    items = [(name, amount) for name, step in SENSITIVITY_STEPS.items() for amount in (-step, step)]

    def _eval(item):
        name, amount = item
        moved = problem.score(_compose(_perturbation(name, amount, problem.centre), correction))
        return None if moved is None or score is None else round(moved-score, 4)

    if pool is not None:
        flat = [f.result() for f in [pool.submit(_eval, item) for item in items]]
    elif native.worker_threads(12) > 1:
        with ThreadPoolExecutor(max_workers=min(native.worker_threads(12), len(items))) as local_pool:
            flat = list(local_pool.map(_eval, items))
    else:
        flat = [_eval(item) for item in items]
    result = {}
    for idx, name in enumerate(SENSITIVITY_STEPS):
        result[name] = [flat[2*idx], flat[2*idx+1]]
    return result


def refine(reg, footprint, sheet, osm, *, tolerances=TOLERANCES_M):
    """Dense correction of an accepted registration, with its adoption decision.

    `sheet` comes from `sheet_linework`, `osm` from `reference_linework`.
    Returns (corrected registration or None, report); report['decision'] is
    'adopt', 'keep' (the accepted pose stands) or 'unreliable'.
    """
    problem = _Problem(reg, footprint, sheet, osm)
    report = {'decision': 'keep', 'pairs': {p['kind']: [len(p['pixels']), len(p['reference'])] for p in problem.pairs}}
    if not problem.pairs:
        report['reason'] = 'no_linework'
        return None, report
    workers = native.worker_threads(14)
    pool = ThreadPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        correction, found = _correct(problem, tolerances, pool=pool)
        if correction is None:
            report['reason'] = 'too_few_matches'
            return None, report
        if pool is not None:
            b_fut = pool.submit(problem.score, IDENTITY)
            a_fut = pool.submit(problem.score, correction)
            before, after = b_fut.result(), a_fut.result()
        else:
            before, after = problem.score(IDENTITY), problem.score(correction)
        points = reg.forward(_sheet_grid(footprint), strict=False)[0]
        movement = np.linalg.norm(affine_points(correction, points)-points, axis=1)
        gain_pct = round(100*(before-after)/before, 2) if before else 0.
        report.update({
            'scoreBeforeM': round(before, 3), 'scoreAfterM': round(after, 3),
            'gainPercent': gain_pct,
            'moveP95M': round(float(np.percentile(movement, 95)), 2), 'moveMaxM': round(float(movement.max()), 2),
            'scalePercent': round(100*(metres_per_pixel(correction)-1), 3),
            'rotationDeg': round(math.degrees(math.atan2(correction[1, 0], correction[0, 0])), 3),
            'matches': int(len(found[0])), 'correction': np.round(correction, 8).tolist()})
        refined = corrected(reg, correction)
        if gain_pct < ADOPT_GAIN_PERCENT:
            report['sensitivityM'] = sensitivity(problem, correction, after, pool=pool)
            report['reason'] = 'small_gain'
            return refined, report
        # Run all sensitivity perturbations and held-out refits concurrently on one shared pool.
        if pool is not None:
            sens_items = [(name, amount) for name, step in SENSITIVITY_STEPS.items() for amount in (-step, step)]
            sens_futs = [pool.submit(lambda n=n, a=a: None if (m := problem.score(_compose(_perturbation(n, a, problem.centre), correction))) is None or after is None else round(m-after, 4))
                         for n, a in sens_items]
            held = _held_out(problem, correction, footprint, points, tolerances, pool=pool)
            sens_flat = [f.result() for f in sens_futs]
            report['sensitivityM'] = {name: [sens_flat[2*i], sens_flat[2*i+1]] for i, name in enumerate(SENSITIVITY_STEPS)}
            report.update(held)
        else:
            report['sensitivityM'] = sensitivity(problem, correction, after)
            report.update(_held_out(problem, correction, footprint, points, tolerances))
    finally:
        if pool is not None:
            pool.shutdown(wait=True)
    layers, halves = report['layerGainsM'], report['halfAgreementM']
    failed = []
    if len(layers) < 2 or min(layers.values()) < -LAYER_LOSS_M or max(layers.values()) < LAYER_CONFIRMATION_M:
        failed.append('held_out_layer')
    if None in halves or max(halves) > HALF_AGREEMENT_M:
        failed.append('held_out_half')
    if not failed:
        report['decision'] = 'adopt'
    else:
        report['reason'] = '+'.join(failed)
        if report['moveP95M'] >= UNRELIABLE_MOVE_M:
            report['decision'] = 'unreliable'
    return refined, report
