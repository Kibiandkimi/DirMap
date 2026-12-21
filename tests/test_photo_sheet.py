"""Tests for photographed paper-map preprocessing, printed course ink, and HEIC/WebP support."""
import io
import struct
from pathlib import Path

import cv2
import numpy as np
import pytest

from dirmap import image_metadata, images, photo_sheet, vision


def _synthetic_digital_map(width=480, height=360):
    img = np.full((height, width, 3), 255, dtype=np.uint8)
    # Yellow open field, green hill, grey roof, brown contour
    img[60:280, 60:200] = (140, 230, 250)   # yellow (BGR)
    img[60:280, 210:340] = (120, 210, 110)  # green (BGR)
    img[100:180, 230:310] = (150, 150, 150) # grey roof
    cv2.line(img, (70, 200), (330, 210), (45, 110, 175), 2)  # brown contour (R>G>>B)
    return img


def test_clean_digital_sheet_not_flagged_as_photo():
    img = _synthetic_digital_map()
    assert not photo_sheet.is_photographed_sheet(img)
    prepared, meta = photo_sheet.prepare_photo_sheet(img)
    assert meta == {'photoEnhanced': False, 'autoRotationDeg': 0, 'orientationConfirmed': False}
    assert prepared is img


def test_skinny_images_do_not_crash_photo_detection():
    skinny = np.full((2, 2048, 3), 255, dtype=np.uint8)
    assert not photo_sheet.is_photographed_sheet(skinny)
    assert photo_sheet.detect_control_table_mask(skinny, np.zeros((2, 2048), np.uint8)).shape == (2, 2048)
    assert photo_sheet.photographed_map_body(skinny, np.zeros((2, 2048), np.uint8)) is None
    assert photo_sheet.detect_sheet_rotation(skinny) == 0


def test_register_to_map_empty_overlap_raises_value_error(monkeypatch):
    from dirmap import geometry, registration
    # Simulate 20 valid SIFT matches whose target pixels all fall OUTSIDE base_registration's hull
    rng = np.random.default_rng(7)
    src_pts = rng.uniform(100, 400, (24, 2))
    tgt_pts = rng.uniform(500, 800, (24, 2))
    kps0 = [cv2.KeyPoint(float(x), float(y), 10) for x, y in src_pts]
    kps1 = [cv2.KeyPoint(float(x), float(y), 10) for x, y in tgt_pts]
    desc0 = np.eye(24, 128, dtype=np.float32)
    desc1 = np.eye(24, 128, dtype=np.float32)

    class FakeSift:
        calls = 0
        def detectAndCompute(self, img, mask):
            self.calls += 1
            return (kps0, desc0) if self.calls == 1 else (kps1, desc1)

    monkeypatch.setattr(cv2, 'SIFT_create', lambda **kw: FakeSift())
    blank = np.full((900, 900, 3), 255, dtype=np.uint8)
    # Base registration hull lies inside [0..50, 0..50], far from tgt_pts [500..800]
    base_reg = geometry.Registration([[1, 0, 0], [0, -1, 0]],
                                     [[0, 0], [50, 0], [0, 50]],
                                     [[0, 0], [50, 0], [0, -50]])
    with pytest.raises(ValueError, match='匹配点不足'):
        registration.register_to_map(blank, blank, base_reg, 'base-1', {'p95ErrorM': 1.0})


def test_shaded_blue_cast_photo_detected_and_normalized():
    clean = _synthetic_digital_map(640, 480)
    # Simulate camera cool-blue ambient lighting + diagonal shading + slight sensor noise
    h, w = clean.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    illum = (0.72 + 0.16 * (xx / w) - 0.12 * (yy / h))[:, :, None]
    cast = np.array([0.92, 0.80, 0.77], dtype=np.float32)[None, None, :]
    rng = np.random.default_rng(42)
    noise = rng.normal(0, 2.5, clean.shape).astype(np.float32)
    photo = np.clip(clean.astype(np.float32) * illum * cast + noise, 0, 255).astype(np.uint8)

    assert photo_sheet.is_photographed_sheet(photo)
    norm = photo_sheet.normalize_photographed_sheet(photo)
    # White paper margin should now be close to neutral white (~245-255) across both light & shaded corners
    top_right = norm[10:40, -40:-10].reshape(-1, 3).mean(axis=0)
    bottom_left = norm[-40:-10, 10:40].reshape(-1, 3).mean(axis=0)
    assert top_right.min() > 235
    assert bottom_left.min() > 230
    assert abs(float(top_right[0] - top_right[2])) < 10
    # Yellow open field and green hill must NOT be bleached white!
    yellow_patch = norm[80:160, 80:160].reshape(-1, 3).mean(axis=0)
    assert yellow_patch[2] - yellow_patch[0] > 60
    green_patch = norm[200:260, 230:310].reshape(-1, 3).mean(axis=0)
    assert green_patch[1] - green_patch[0] > 40


def test_printed_maroon_ink_separates_from_brown_contours_even_in_shadow():
    img = np.full((300, 300, 3), 250, dtype=np.uint8)
    # Maroon control circle in bright light (BGR ~ 65, 45, 105)
    cv2.circle(img, (90, 150), 32, (65, 45, 105), 3)
    # Maroon control circle in deep fold shadow (BGR ~ 35, 25, 58)
    cv2.circle(img, (210, 150), 32, (35, 25, 58), 3)
    # Brown contour lines (BGR ~ 40, 110, 175 -> G >> B)
    cv2.line(img, (20, 40), (280, 40), (40, 110, 175), 3)
    cv2.line(img, (20, 260), (280, 260), (50, 105, 165), 3)

    mask = photo_sheet.printed_course_mask(img)
    assert mask[150, 90 + 32] > 0
    assert mask[150, 210 + 32] > 0
    # Brown contours must NOT be classified as maroon course ink
    assert mask[40, 150] == 0
    assert mask[260, 150] == 0


def test_control_table_mask_isolates_iof_grid_without_touching_map():
    img = np.full((800, 1000, 3), 252, dtype=np.uint8)
    # Left side: colored map area
    img[100:700, 80:520] = (130, 215, 130)
    cv2.circle(img, (300, 400), 36, (65, 45, 105), 3)
    # Right side: rectilinear IOF control description table (6 cols x 10 rows)
    x0, y0, cw, ch = 640, 120, 46, 46
    for r in range(11):
        cv2.line(img, (x0, y0 + r * ch), (x0 + 6 * cw, y0 + r * ch), (65, 45, 105), 2)
    for c in range(7):
        cv2.line(img, (x0 + c * cw, y0), (x0 + c * cw, y0 + 10 * ch), (65, 45, 105), 2)

    course = photo_sheet.printed_course_mask(img)
    table = photo_sheet.detect_control_table_mask(img, course)
    assert table[y0 + 200, x0 + 120] > 0
    assert table[400, 300] == 0


def test_webp_and_heif_header_and_rotation_roundtrip(tmp_path):
    # WebP decode + extra_rotation workingToSource check
    img = np.zeros((200, 300, 3), dtype=np.uint8)
    img[20:40, 50:70] = (0, 200, 255)
    webp_path = tmp_path / 'sample.webp'
    assert cv2.imwrite(str(webp_path), img)
    header = image_metadata.image_header(webp_path)
    assert header['format'] == 'WEBP'
    assert (header['width_px'], header['height_px']) == (300, 200)

    for rot in (0, 90, 180, 270):
        out, info = images.read_map_image(webp_path, extra_rotation=rot)
        expected_w, expected_h = (200, 300) if rot in (90, 270) else (300, 200)
        assert out.shape[1::-1] == (expected_w, expected_h)
        # Verify workingToSource maps the colored block's pixel back into [50..70, 20..40]
        ys, xs = np.nonzero(out[:, :, 2] > 180)
        assert len(xs) > 100
        m = np.asarray(info['workingToSource'], float)
        src_x = m[0, 0] * xs.mean() + m[0, 1] * ys.mean() + m[0, 2]
        src_y = m[1, 0] * xs.mean() + m[1, 1] * ys.mean() + m[1, 2]
        assert abs(src_x - 59.5) < 1.5
        assert abs(src_y - 29.5) < 1.5

    # Synthetic HEIF ftyp + ispe header parse check
    ftyp = struct.pack('>I4s4sI4s', 20, b'ftyp', b'heic', 0, b'mif1')
    ispe = struct.pack('>I4sIII', 20, b'ispe', 0, 4032, 3024)
    heic_path = tmp_path / 'fake.heic'
    heic_path.write_bytes(ftyp + ispe)
    h = image_metadata.image_header(heic_path)
    assert h['format'] == 'HEIF'
    assert (h['width_px'], h['height_px']) == (4032, 3024)

    # JPEG bytes with .heic extension (like Huawei nova 16 photos) decode seamlessly
    jpg_heic = tmp_path / 'huawei_photo.heic'
    ok, buf = cv2.imencode('.jpg', img)
    assert ok
    jpg_heic.write_bytes(buf.tobytes())
    dec, dinfo = images.read_map_image(jpg_heic)
    assert dec.shape == (200, 300, 3)
    assert dinfo['workingSize'] == [300, 200]
