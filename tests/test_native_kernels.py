"""Equivalence tests ensuring native C++17 kernels match Python fallbacks."""
import os

import cv2
import numpy as np
import pytest

from dirmap import geometry, graph, native, network_registration, vision


def _without_native(monkeypatch):
    monkeypatch.setenv('DIRMAP_DISABLE_NATIVE', '1')
    native.library.cache_clear()


def _with_native(monkeypatch):
    monkeypatch.delenv('DIRMAP_DISABLE_NATIVE', raising=False)
    native.library.cache_clear()


def test_native_thin_matches_python(monkeypatch):
    if native.library() is None:
        pytest.skip('native compiler unavailable')
    mask = np.zeros((160, 180), dtype=np.uint8)
    cv2.line(mask, (10, 20), (160, 140), 1, 7)
    cv2.circle(mask, (90, 80), 35, 1, 6)
    cv2.rectangle(mask, (20, 100), (70, 140), 1, 4)

    _with_native(monkeypatch)
    nat = network_registration.thin(mask)
    _without_native(monkeypatch)
    py = network_registration.thin(mask)
    _with_native(monkeypatch)
    assert np.array_equal(nat, py)


def test_native_locate_triangles_matches_python(monkeypatch):
    if native.library() is None:
        pytest.skip('native compiler unavailable')
    rng = np.random.default_rng(123)
    src = np.array([[0., 0.], [100., 0.], [200., 0.],
                    [0., 100.], [95., 105.], [200., 100.],
                    [0., 200.], [100., 200.], [200., 200.]])
    affine = np.array([[0.5, 0.02, 10.0], [-0.01, -0.5, 200.0]])
    tgt = geometry.affine_points(affine, src) + rng.normal(0, 0.8, size=src.shape)
    reg = geometry.Registration(affine, src, tgt, regularization=0).for_display(200, 200)
    lo, hi = reg.target.min(axis=0), reg.target.max(axis=0)
    pts = rng.uniform(lo - 10, hi + 10, size=(5000, 2))
    pts[10] = [np.nan, np.nan]

    _with_native(monkeypatch)
    res_nat, pc_nat = reg._locate(pts)
    _without_native(monkeypatch)
    res_py, pc_py = reg._locate(pts)
    _with_native(monkeypatch)

    assert np.array_equal(pc_nat, pc_py)
    valid = pc_nat >= 0
    assert np.array_equal(np.isnan(res_nat), np.isnan(res_py))
    assert np.allclose(res_nat[valid], res_py[valid], atol=1e-9, rtol=0)


def test_native_colour_masks_matches_python(monkeypatch):
    if native.library() is None:
        pytest.skip('native compiler unavailable')
    rng = np.random.default_rng(7)
    img = rng.integers(0, 256, size=(240, 320, 3), dtype=np.uint8)
    # Inject synthetic course purple, water, building, olive, green patches
    cv2.circle(img, (80, 80), 25, (210, 40, 220), 3)
    cv2.circle(img, (180, 120), 20, (110, 40, 145), 3)
    img[10:40, 10:60] = (230, 190, 80)   # water
    img[60:90, 120:160] = (140, 140, 140)  # building
    img[150:200, 20:90] = (90, 180, 90)  # green

    for printed in (False, True):
        _with_native(monkeypatch)
        nat = vision.colour_masks(img, printed_course=printed)
        _without_native(monkeypatch)
        py = vision.colour_masks(img, printed_course=printed)
        _with_native(monkeypatch)
        assert set(nat) == set(py)
        for key in py:
            assert np.array_equal(nat[key], py[key]), f'mismatch in {key} (printed={printed})'


def test_native_refine_rings_matches_python(monkeypatch):
    if native.library() is None:
        pytest.skip('native compiler unavailable')
    img = np.full((600, 800, 3), 255, dtype=np.uint8)
    for cx, cy in ((150, 150), (350, 220), (580, 400), (240, 440)):
        cv2.circle(img, (cx, cy), 26, (210, 30, 215), 3)
    cv2.line(img, (120, 150), (400, 220), (20, 20, 20), 2)
    masks = vision.colour_masks(img)

    _with_native(monkeypatch)
    nat = vision.detect_controls(masks['course_ink'], img)
    _without_native(monkeypatch)
    py = vision.detect_controls(masks['course_ink'], img)
    _with_native(monkeypatch)

    assert len(nat) == len(py) == 4
    for a, b in zip(nat, py):
        assert np.allclose(a['pixel'], b['pixel'], atol=1e-2)
        assert abs(a['radiusPx'] - b['radiusPx']) < 1e-2
        assert a['confidence'] == b['confidence']


def test_native_quadtree_csr_matches_python(monkeypatch):
    if native.library() is None:
        pytest.skip('native compiler unavailable')
    costs = np.ones((128, 128), dtype=np.float32)
    costs[40:80, 60:64] = 0.0   # thin wall
    costs[10:35, 10:50] = 1.5   # green patch
    costs[90:110, 20:90] = 2.0  # slower ground
    src = np.array([[0., 0.], [127., 0.], [127., 127.], [0., 127.], [64., 64.]])
    affine = np.array([[0.5, 0.0, 0.0], [0.0, -0.5, 64.0]])
    tgt = geometry.affine_points(affine, src)
    tgt[4] += [0.4, -0.3]  # non-affine mesh so registration.pieces is exercised
    reg = geometry.Registration(affine, src, tgt, regularization=0).for_sheet(128, 128)

    _with_native(monkeypatch)
    g_nat = graph.build_graph(costs, reg, 'src-hash', [], step=4, adaptive=True)
    _without_native(monkeypatch)
    g_py = graph.build_graph(costs, reg, 'src-hash', [], step=4, adaptive=True)
    _with_native(monkeypatch)

    assert np.array_equal(g_nat.weights.indptr, g_py.weights.indptr)
    assert np.array_equal(g_nat.weights.indices, g_py.weights.indices)
    assert np.allclose(g_nat.weights.data, g_py.weights.data, atol=1e-11, rtol=0)
    assert np.allclose(g_nat.lengths.data, g_py.lengths.data, atol=1e-11, rtol=0)
