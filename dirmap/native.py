"""Small optional C++17 native kernels, compiled only into /tmp (or DIRMAP_CACHE_DIR).

Pure Python/SciPy/OpenCV remain the portable fallback. Every kernel preserves
exact algorithm semantics and changes neither terrain resolution nor checkpoint
or routing behaviour.
"""
from functools import lru_cache
import ctypes
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np


def worker_threads(cap=16):
    raw = os.environ.get('DIRMAP_THREADS')
    cpus = os.cpu_count() or 2
    try:
        workers = int(raw) if raw else min(cap, cpus)
    except ValueError:
        workers = min(cap, cpus)
    return max(1, min(cap, workers))


@lru_cache(maxsize=1)
def library():
    source = Path(__file__).with_name('shortest_paths.cpp')
    compiler = shutil.which('c++')
    if not compiler or os.environ.get('DIRMAP_DISABLE_NATIVE') == '1':
        return None
    directory = Path(os.environ.get('DIRMAP_CACHE_DIR', str(Path(tempfile.gettempdir())/'dirmap-cache')))/'native'
    directory.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()[:20]
    destination = directory/(digest+'.so')
    if not destination.exists():
        with tempfile.TemporaryDirectory(prefix='compile-', dir=directory) as temporary:
            output = Path(temporary)/'paths.so'
            try:
                subprocess.run([compiler, '-O3', '-std=c++17', '-shared', '-fPIC', '-pthread', str(source), '-o', str(output)],
                               check=True, capture_output=True, timeout=45)
                output.replace(destination)
            except (OSError, subprocess.SubprocessError):
                return None
    try:
        kernel = ctypes.CDLL(str(destination))
    except OSError:
        return None
    vec = np.ctypeslib.ndpointer
    c_void_p = ctypes.c_void_p

    kernel.dirmap_dijkstra.argtypes = [
        ctypes.c_int, vec(np.int64, flags='C_CONTIGUOUS'),
        vec(np.int32, flags='C_CONTIGUOUS'), vec(np.float64, flags='C_CONTIGUOUS'),
        ctypes.c_int, vec(np.int32, flags='C_CONTIGUOUS'), ctypes.c_int, vec(np.int32, flags='C_CONTIGUOUS'),
        vec(np.float64, flags='C_CONTIGUOUS'), vec(np.int32, flags='C_CONTIGUOUS'), ctypes.c_int,
    ]
    kernel.dirmap_dijkstra.restype = ctypes.c_int

    kernel.dirmap_locate_triangles.argtypes = [
        ctypes.c_int64, vec(np.float64, flags='C_CONTIGUOUS'),
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_int, ctypes.c_int,
        vec(np.int32, flags='C_CONTIGUOUS'), vec(np.int32, flags='C_CONTIGUOUS'),
        vec(np.float64, flags='C_CONTIGUOUS'), vec(np.float64, flags='C_CONTIGUOUS'),
        vec(np.float64, flags='C_CONTIGUOUS'),
        vec(np.float64, flags='C_CONTIGUOUS'), vec(np.int32, flags='C_CONTIGUOUS'),
        ctypes.c_int,
    ]
    kernel.dirmap_locate_triangles.restype = ctypes.c_int

    kernel.dirmap_thin_zhang_suen.argtypes = [
        ctypes.c_int, ctypes.c_int,
        vec(np.uint8, flags='C_CONTIGUOUS'), vec(np.uint8, flags='C_CONTIGUOUS'),
        vec(np.uint8, flags='C_CONTIGUOUS'), vec(np.uint8, flags='C_CONTIGUOUS'),
    ]
    kernel.dirmap_thin_zhang_suen.restype = ctypes.c_int

    kernel.dirmap_refine_rings.argtypes = [
        ctypes.c_int, ctypes.c_int,
        vec(np.uint8, flags='C_CONTIGUOUS'), vec(np.float32, flags='C_CONTIGUOUS'),
        vec(np.uint8, flags='C_CONTIGUOUS'), c_void_p,
        ctypes.c_int, vec(np.float32, flags='C_CONTIGUOUS'),
        ctypes.c_int, c_void_p,
        ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_double,
        vec(np.uint8, flags='C_CONTIGUOUS'), vec(np.float64, flags='C_CONTIGUOUS'),
        ctypes.c_int,
    ]
    kernel.dirmap_refine_rings.restype = ctypes.c_int

    kernel.dirmap_quadtree_csr_count.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        vec(np.int32, flags='C_CONTIGUOUS'), vec(np.float32, flags='C_CONTIGUOUS'),
        vec(np.float64, flags='C_CONTIGUOUS'), vec(np.float32, flags='C_CONTIGUOUS'),
        vec(np.float32, flags='C_CONTIGUOUS'), c_void_p,
        ctypes.c_int, vec(np.int32, flags='C_CONTIGUOUS'),
        vec(np.int32, flags='C_CONTIGUOUS'), vec(np.int32, flags='C_CONTIGUOUS'),
        vec(np.int64, flags='C_CONTIGUOUS'), ctypes.c_int,
    ]
    kernel.dirmap_quadtree_csr_count.restype = ctypes.c_int

    kernel.dirmap_quadtree_csr_fill.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        vec(np.int32, flags='C_CONTIGUOUS'), vec(np.float32, flags='C_CONTIGUOUS'),
        vec(np.float64, flags='C_CONTIGUOUS'), vec(np.float64, flags='C_CONTIGUOUS'),
        vec(np.float32, flags='C_CONTIGUOUS'), vec(np.float32, flags='C_CONTIGUOUS'),
        c_void_p,
        ctypes.c_int, vec(np.int32, flags='C_CONTIGUOUS'),
        vec(np.int32, flags='C_CONTIGUOUS'), vec(np.int32, flags='C_CONTIGUOUS'),
        vec(np.int64, flags='C_CONTIGUOUS'),
        vec(np.int32, flags='C_CONTIGUOUS'), vec(np.float64, flags='C_CONTIGUOUS'),
        vec(np.float64, flags='C_CONTIGUOUS'), ctypes.c_int,
    ]
    kernel.dirmap_quadtree_csr_fill.restype = ctypes.c_int

    kernel.dirmap_colour_masks.argtypes = [
        ctypes.c_int64, vec(np.uint8, flags='C_CONTIGUOUS'), vec(np.uint8, flags='C_CONTIGUOUS'),
        ctypes.c_int,
        vec(np.uint8, flags='C_CONTIGUOUS'), vec(np.uint8, flags='C_CONTIGUOUS'),
        vec(np.uint8, flags='C_CONTIGUOUS'), vec(np.uint8, flags='C_CONTIGUOUS'),
        vec(np.uint8, flags='C_CONTIGUOUS'), vec(np.uint8, flags='C_CONTIGUOUS'),
        vec(np.uint8, flags='C_CONTIGUOUS'), vec(np.uint8, flags='C_CONTIGUOUS'),
        vec(np.uint8, flags='C_CONTIGUOUS'), vec(np.int64, flags='C_CONTIGUOUS'),
        ctypes.c_int,
    ]
    kernel.dirmap_colour_masks.restype = ctypes.c_int

    return kernel


def shortest_paths(matrix, sources, targets=None):
    kernel = library()
    if kernel is None:
        return None
    n = matrix.shape[0]
    sources = np.ascontiguousarray(sources, dtype=np.int32)
    targets = np.ascontiguousarray([] if targets is None else targets, dtype=np.int32)
    if matrix.shape != (n, n) or sources.ndim != 1 or targets.ndim != 1:
        raise ValueError('最短路输入形状无效')
    if (sources < 0).any() or (sources >= n).any() or (targets < 0).any() or (targets >= n).any():
        raise ValueError('最短路节点越界')
    weights = np.ascontiguousarray(matrix.data, dtype=np.float64)
    offsets = np.ascontiguousarray(matrix.indptr, dtype=np.int64)
    neighbours = np.ascontiguousarray(matrix.indices, dtype=np.int32)
    if not np.isfinite(weights).all() or (weights < 0).any() or (neighbours < 0).any() or (neighbours >= n).any():
        raise ValueError('最短路边无效')
    distance = np.empty((len(sources), n), dtype=np.float64)
    parent = np.empty((len(sources), n), dtype=np.int32)
    workers = worker_threads(16)
    status = kernel.dirmap_dijkstra(n, offsets, neighbours, weights, len(sources), sources,
                                    len(targets), targets, distance, parent, workers)
    if status:
        raise MemoryError('最短路计算资源不足')
    return distance, parent


def locate_triangles(points, lower, span, shape, bucket_offsets, bucket_tris, transforms, anchors, source_tris):
    kernel = library()
    if kernel is None:
        return None
    pts = np.ascontiguousarray(points, dtype=np.float64).reshape(-1, 2)
    n = len(pts)
    result = np.empty((n, 2), dtype=np.float64)
    piece = np.empty(n, dtype=np.int32)
    if n == 0:
        return result, piece
    status = kernel.dirmap_locate_triangles(
        n, pts,
        float(lower[0]), float(lower[1]), float(span[0]), float(span[1]),
        int(shape[0]), int(shape[1]),
        bucket_offsets, bucket_tris, transforms, anchors, source_tris,
        result, piece, worker_threads(16),
    )
    if status:
        return None
    return result, piece


def thin_zhang_suen(mask, table0, table1):
    kernel = library()
    if kernel is None:
        return None
    src = np.ascontiguousarray(mask, dtype=np.uint8)
    if src.ndim != 2:
        return None
    h, w = src.shape
    out = np.empty((h, w), dtype=np.uint8)
    if h == 0 or w == 0:
        return out
    t0 = np.ascontiguousarray(table0, dtype=np.uint8)
    t1 = np.ascontiguousarray(table1, dtype=np.uint8)
    status = kernel.dirmap_thin_zhang_suen(h, w, src, out, t0, t1)
    if status:
        return None
    return out


def refine_rings(mask, distance, support, occluded, circles, seen, scale, min_radius, gap_radius):
    kernel = library()
    if kernel is None:
        return None
    m = np.ascontiguousarray(mask, dtype=np.uint8)
    d = np.ascontiguousarray(distance, dtype=np.float32)
    s = np.ascontiguousarray(support, dtype=np.uint8)
    occ = None if occluded is None else np.ascontiguousarray(occluded, dtype=np.uint8)
    circ = np.ascontiguousarray(circles, dtype=np.float32).reshape(-1, 3)
    sn = np.ascontiguousarray(seen, dtype=np.float64).reshape(-1, 2)
    n = len(circ)
    out_valid = np.empty(n, dtype=np.uint8)
    out_data = np.empty((n, 5), dtype=np.float64)
    if n == 0:
        return out_valid, out_data
    status = kernel.dirmap_refine_rings(
        m.shape[0], m.shape[1], m, d, s,
        0 if occ is None else occ.ctypes.data,
        n, circ, len(sn), 0 if len(sn) == 0 else sn.ctypes.data,
        float(scale), int(min_radius),
        0 if gap_radius is None else 1,
        0.0 if gap_radius is None else float(gap_radius),
        out_valid, out_data, worker_threads(16),
    )
    if status:
        return None
    return out_valid, out_data


def quadtree_csr(owners, costs, pixels, positions, cell_sizes, terrain, pieces, size_vals, sc_offsets_ptr, sc_offsets_xy):
    kernel = library()
    if kernel is None:
        return None
    h, w = owners.shape
    n = len(pixels)
    owners_c = np.ascontiguousarray(owners, dtype=np.int32)
    costs_c = np.ascontiguousarray(costs, dtype=np.float32)
    pixels_c = np.ascontiguousarray(pixels, dtype=np.float64).reshape(-1, 2)
    pos_c = np.ascontiguousarray(positions, dtype=np.float64).reshape(-1, 2)
    sizes_c = np.ascontiguousarray(cell_sizes, dtype=np.float32)
    terrain_c = np.ascontiguousarray(terrain, dtype=np.float32)
    pieces_c = None if pieces is None else np.ascontiguousarray(pieces, dtype=np.int32)
    svals_c = np.ascontiguousarray(size_vals, dtype=np.int32)
    sptr_c = np.ascontiguousarray(sc_offsets_ptr, dtype=np.int32)
    sxy_c = np.ascontiguousarray(sc_offsets_xy, dtype=np.int32).reshape(-1, 2)
    workers = worker_threads(16)

    degrees = np.empty(n, dtype=np.int64)
    status = kernel.dirmap_quadtree_csr_count(
        h, w, n, owners_c, costs_c, pixels_c, sizes_c, terrain_c,
        0 if pieces_c is None else pieces_c.ctypes.data,
        len(svals_c), svals_c, sptr_c, sxy_c, degrees, workers,
    )
    if status:
        return None
    indptr64 = np.empty(n + 1, dtype=np.int64)
    indptr64[0] = 0
    np.cumsum(degrees, out=indptr64[1:])
    nnz = int(indptr64[-1])
    indices = np.empty(nnz, dtype=np.int32)
    weights = np.empty(nnz, dtype=np.float64)
    lengths = np.empty(nnz, dtype=np.float64)
    status = kernel.dirmap_quadtree_csr_fill(
        h, w, n, owners_c, costs_c, pixels_c, pos_c, sizes_c, terrain_c,
        0 if pieces_c is None else pieces_c.ctypes.data,
        len(svals_c), svals_c, sptr_c, sxy_c,
        indptr64, indices, weights, lengths, workers,
    )
    if status:
        return None
    dtype = np.int32 if max(n, nnz) < np.iinfo(np.int32).max else np.int64
    indptr = indptr64.astype(dtype, copy=False)
    col = indices.astype(dtype, copy=False)
    return indptr, col, weights, lengths


def colour_masks(image, hsv, printed_course=False):
    kernel = library()
    if kernel is None:
        return None
    bgr = np.ascontiguousarray(image, dtype=np.uint8)
    hsv_c = np.ascontiguousarray(hsv, dtype=np.uint8)
    if bgr.ndim != 3 or bgr.shape[2] != 3 or hsv_c.shape != bgr.shape:
        return None
    h, w = bgr.shape[:2]
    n = h*w
    shape = (h, w)
    purple = np.empty(shape, dtype=np.uint8)
    water = np.empty(shape, dtype=np.uint8)
    building = np.empty(shape, dtype=np.uint8)
    green = np.empty(shape, dtype=np.uint8)
    dark_green = np.empty(shape, dtype=np.uint8)
    black = np.empty(shape, dtype=np.uint8)
    olive = np.empty(shape, dtype=np.uint8)
    shades = np.empty(shape, dtype=np.uint8)
    text = np.empty(shape, dtype=np.uint8)
    hist = np.empty(256, dtype=np.int64)
    status = kernel.dirmap_colour_masks(
        n, bgr, hsv_c, 1 if printed_course else 0,
        purple, water, building, green, dark_green, black, olive, shades, text, hist,
        worker_threads(16),
    )
    if status:
        return None
    if printed_course:
        course_ink = purple
        course_text = purple
    else:
        total = int(hist.sum())
        if total > 0:
            pos = 0.9*(total-1)
            lo_idx = int(pos)
            hi_idx = min(total-1, lo_idx+1)
            frac = pos-lo_idx
            cdf = np.cumsum(hist)
            v_lo = int(np.searchsorted(cdf, lo_idx+1))
            v_hi = int(np.searchsorted(cdf, hi_idx+1))
            p90 = v_lo*(1.0-frac)+v_hi*frac
            ink_threshold = max(45., p90*.55)
        else:
            ink_threshold = 100.
        course_ink = np.where((purple > 0) & (hsv_c[:, :, 1] >= ink_threshold), np.uint8(255), np.uint8(0))
        course_text = text
    return dict(purple=purple, water=water, building=building, green=green,
                dark_green=dark_green, black=black, olive=olive,
                course_ink=course_ink, course_shades=shades, course_text=course_text)
