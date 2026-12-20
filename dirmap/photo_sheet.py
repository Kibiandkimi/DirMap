"""Photographed paper-map detection, flat-fielding, orientation and printed course ink.

Digital exports sit on clean white paper with bright RGB magenta course ink.
Smartphone photographs of printed sheets have ambient colour casts, spatially
varying shading across creases, sideways orientation when photographed flat,
rectilinear IOF control-description tables, and darker reddish-maroon printed
course ink. Every helper here is general to printed paper maps and leaves clean
digital sheets untouched.
"""

from concurrent.futures import ThreadPoolExecutor
import csv
import io
import os
import re
import shutil
import subprocess

import cv2
import numpy as np


def _scaled_size(width, height, max_side):
    scale = min(1., float(max_side)/max(1, width, height))
    return max(1, round(width*scale)), max(1, round(height*scale))


def _paper_analysis(image):
    """Estimate paper chromaticity, paper mask and shading statistics at small scale."""
    height, width = image.shape[:2]
    if min(height, width) < 32:
        return None
    sw, sh = _scaled_size(width, height, 512.)
    small = cv2.resize(image, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32)
    pure_white = float(((small[:, :, 0] >= 248) & (small[:, :, 1] >= 248) & (small[:, :, 2] >= 248)).mean())
    luma = small.mean(axis=2)
    chrom = small/np.maximum(luma, 1.)[:, :, None]
    bright = luma > max(85., float(np.percentile(luma, 50)))
    points = chrom[bright]
    if len(points) < 64:
        return None
    quant = np.clip(np.rint((points-.5)*25).astype(np.int32), 0, 30)
    keys = quant[:, 0]*961+quant[:, 1]*31+quant[:, 2]
    values, counts = np.unique(keys, return_counts=True)
    paper_chrom = np.median(points[keys == values[int(np.argmax(counts))]], axis=0)
    cdist = np.linalg.norm(chrom-paper_chrom[None, None, :], axis=2)

    k_loc = max(15, (min(sh, sw)//10) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_loc, k_loc))
    local_hi = cv2.GaussianBlur(cv2.morphologyEx(luma, cv2.MORPH_CLOSE, kernel), (0, 0), k_loc/3.)
    strict_paper = (cdist < .075) & (luma > local_hi*.88) & (luma > 85.)
    broad_paper = (cdist < .085) & (luma > local_hi*.72) & (luma > 70.)

    gray = cv2.cvtColor(small.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    lap_mad = float(np.median(np.abs(lap[strict_paper]))) if strict_paper.sum() > 200 else 0.
    paper_vals = small[strict_paper]
    paper_med = np.median(paper_vals, axis=0) if len(paper_vals) > 200 else np.array([255., 255., 255.])
    return {
        'small': small,
        'luma': luma,
        'pure_white': pure_white,
        'strict_paper': strict_paper,
        'broad_paper': broad_paper,
        'paper_med': paper_med,
        'lap_mad': lap_mad,
        'color_cast': float(paper_med.max()-paper_med.min()),
        'darkness': float(255.-paper_med.min()),
    }


def is_photographed_sheet(image):
    """True when `image` shows real camera-lit paper rather than a digital export.

    Clean digital exports (including JPEG-recompressed or white-margined copies)
    keep pure-white or near-white paper (min channel >= 240, channel spread <= 12)
    and return False so their recognition path stays bit-for-bit unchanged.
    """
    info = _paper_analysis(image)
    if info is None:
        return False
    if info['pure_white'] >= .04:
        return False
    if info['strict_paper'].mean() < .08:
        return False
    # Photographed paper is noticeably darker than digital white and/or tinted
    # by ambient light, and carries subtle paper/sensor texture.
    if info['darkness'] > 22. or info['color_cast'] > 14.:
        return info['lap_mad'] >= .5 or info['darkness'] > 32. or info['color_cast'] > 18.
    return False


def normalize_photographed_sheet(image):
    """Remove ambient colour cast, vignetting and crease shading from a paper photo.

    Models observed colour as reflectance * illumination and estimates the
    illumination field exclusively from paper-chromaticity pixels via 3-scale
    normalized Gaussian convolution: coarse interpolates smoothly across large
    coloured areas (pitches, hills, roofs) without bleaching them, medium tracks
    broad illumination gradients, and fine flattens sharp fold creases on blank
    paper.
    """
    info = _paper_analysis(image)
    if info is None:
        return image
    small = info['small']
    luma = info['luma']
    sh, sw = small.shape[:2]
    height, width = image.shape[:2]
    grad = cv2.Sobel(luma, cv2.CV_32F, 1, 0, ksize=3)**2+cv2.Sobel(luma, cv2.CV_32F, 0, 1, ksize=3)**2
    smooth_paper = info['broad_paper'] & (grad < 900.)
    weight = cv2.erode(smooth_paper.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32)
    if weight.sum() < 50:
        weight = info['broad_paper'].astype(np.float32)
    if weight.sum() < 25:
        return image

    short = float(min(sh, sw))
    sig_c, sig_m, sig_f = max(25., short*.12), max(8., short*.03), max(3., short*.011)
    wc = cv2.GaussianBlur(weight, (0, 0), sig_c)
    wm = cv2.GaussianBlur(weight, (0, 0), sig_m)
    wf = cv2.GaussianBlur(weight, (0, 0), sig_f)
    coarse = np.stack([cv2.GaussianBlur(small[:, :, c]*weight, (0, 0), sig_c)/np.maximum(wc, 1e-4) for c in range(3)], axis=2)
    medium = np.stack([cv2.GaussianBlur(small[:, :, c]*weight, (0, 0), sig_m)/np.maximum(wm, 1e-4) for c in range(3)], axis=2)
    fine = np.stack([cv2.GaussianBlur(small[:, :, c]*weight, (0, 0), sig_f)/np.maximum(wf, 1e-4) for c in range(3)], axis=2)

    alpha_m = np.clip(wm/.25, 0., 1.)[:, :, None]
    blended = alpha_m*medium+(1.-alpha_m)*coarse
    alpha_f = np.clip((wf-.55)/.35, 0., 1.)[:, :, None]
    illum_small = np.maximum(alpha_f*fine+(1.-alpha_f)*blended, 40.)
    illum = cv2.resize(illum_small, (width, height), interpolation=cv2.INTER_LINEAR)
    return np.clip(image.astype(np.float32)*(252./illum), 0, 255).astype(np.uint8)


def printed_course_mask(image):
    """Illumination-invariant mask for printed maroon/burgundy/magenta course ink.

    CMYK printers and smartphone ISPs render IOF purple as darker reddish-maroon
    where R strongly exceeds G while B remains close to or above G (unlike brown
    contours/earth banks where G >> B). Using relative chroma (R-G)/R >= 0.20
    keeps circles intact even inside deep paper-fold shadows.
    """
    b, g, r = (channel.astype(np.int16) for channel in cv2.split(image))
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h, s, _ = cv2.split(hsv)
    classic = (r-g > 22) & (b-g > 18) & (r > 85) & (b > 75)
    maroon = (((h >= 145) | (h <= 7)) & (r > 40) & (r-g > 14)
              & ((r-g)*5 >= r) & (b >= g-16) & (s > 40))
    return (classic | maroon).astype(np.uint8)*255


def printed_course_shades(image):
    """Continuous ink strength for OCR of printed maroon/magenta control numbers."""
    b, g, r = (channel.astype(np.int16) for channel in cv2.split(image))
    classic = np.minimum(r-g, b-g)-12
    maroon = np.where(b >= g-18, r-g-12, 0)
    strength = np.maximum(classic*(255./70.), maroon*(255./58.))
    return np.clip(strength, 0, 255).astype(np.uint8)


def detect_control_table_mask(image, course_mask):
    """Mask rectilinear IOF control-description tables printed beside the map.

    An IOF description grid has many horizontal/vertical line intersections over
    mostly white paper with almost no green/yellow cartographic fill. Excluding
    it prevents square cells from proposing false control rings and keeps the
    registration footprint tight around the actual map.
    """
    height, width = image.shape[:2]
    if min(height, width) < 64:
        return np.zeros((height, width), np.uint8)
    sw, sh = _scaled_size(width, height, 1200.)
    small_c = cv2.resize(course_mask, (sw, sh), interpolation=cv2.INTER_AREA)
    small_img = cv2.resize(image, (sw, sh), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small_img, cv2.COLOR_BGR2GRAY)
    lines_src = ((small_c > 60) | (gray < 120)).astype(np.uint8)*255
    lines_src = cv2.morphologyEx(lines_src, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    span = max(28, int(min(sh, sw)*.045))
    h_lines = cv2.morphologyEx(lines_src, cv2.MORPH_OPEN, np.ones((1, span), np.uint8))
    v_lines = cv2.morphologyEx(lines_src, cv2.MORPH_OPEN, np.ones((span, 1), np.uint8))
    grid = cv2.dilate(h_lines | v_lines, np.ones((7, 7), np.uint8))
    intersections = cv2.dilate(h_lines, np.ones((5, 5), np.uint8)) & cv2.dilate(v_lines, np.ones((5, 5), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(grid, 8)
    mask_small = np.zeros((sh, sw), np.uint8)
    shsv = cv2.cvtColor(small_img, cv2.COLOR_BGR2HSV)
    for index in range(1, count):
        x, y, bw, bh, _ = stats[index]
        if bw < span*1.5 or bh < span*1.5:
            continue
        comp_inter = (intersections[y:y+bh, x:x+bw] > 0) & (labels[y:y+bh, x:x+bw] == index)
        n_inter, _ = cv2.connectedComponents(comp_inter.astype(np.uint8))
        if n_inter-1 < 10:
            continue
        box_hsv = shsv[y:y+bh, x:x+bw]
        white_frac = float(((box_hsv[:, :, 1] < 42) & (box_hsv[:, :, 2] > 170)).mean())
        colored_map_frac = float(((box_hsv[:, :, 0] >= 12) & (box_hsv[:, :, 0] <= 90) & (box_hsv[:, :, 1] >= 48)).mean())
        if white_frac >= .45 and colored_map_frac < .08:
            pad = 10
            cv2.rectangle(mask_small, (max(0, x-pad), max(0, y-pad)),
                          (min(sw-1, x+bw+pad), min(sh-1, y+bh+pad)), 255, -1)
    if not mask_small.any():
        return np.zeros((height, width), np.uint8)
    return cv2.resize(mask_small, (width, height), interpolation=cv2.INTER_NEAREST)


def photographed_map_body(image, course_mask, table_mask=None):
    """Isolate the printed map body while rejecting smooth paper creases and desk edges."""
    height, width = image.shape[:2]
    if min(height, width) < 64:
        return None
    sw, sh = _scaled_size(width, height, 1400.)
    small = cv2.resize(image, (sw, sh), interpolation=cv2.INTER_AREA)
    cs = cv2.resize(course_mask, (sw, sh), interpolation=cv2.INTER_AREA) > 60
    ts = (cv2.resize(table_mask, (sw, sh), interpolation=cv2.INTER_NEAREST) > 0
          if table_mask is not None and table_mask.any() else np.zeros((sh, sw), bool))
    shsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    local_bg = cv2.GaussianBlur(gray, (0, 0), 9.)
    sharp_ink = (local_bg-gray) > 30.
    map_signal = (((shsv[:, :, 1] >= 36) & (shsv[:, :, 2] > 60)) | (shsv[:, :, 2] < 120) | sharp_ink) & ~cs & ~ts
    ink = cv2.morphologyEx(map_signal.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    if count < 2:
        return None
    map_color = (shsv[:, :, 0] >= 12) & (shsv[:, :, 0] <= 90) & (shsv[:, :, 1] >= 42) & (shsv[:, :, 2] > 80)
    min_area = sh*sw*.03
    best_i, best_score = None, -1.
    for index in range(1, count):
        area = stats[index, cv2.CC_STAT_AREA]
        if area < min_area:
            continue
        x, y, bw, bh = stats[index, :4]
        colored = int((map_color[y:y+bh, x:x+bw] & (labels[y:y+bh, x:x+bw] == index)).sum())
        score = colored*4.+area*.02
        if score > best_score:
            best_score = score
            best_i = index
    if best_i is None:
        return None
    outline, _ = cv2.findContours((labels == best_i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    body = np.zeros((sh, sw), np.uint8)
    cv2.drawContours(body, outline, -1, 255, cv2.FILLED)
    return cv2.resize(body, (width, height), interpolation=cv2.INTER_NEAREST)


def _detect_rotation_detail(image):
    """Return (rotation_deg_cw, confirmed) for a photographed sheet."""
    executable = os.environ.get('DIRMAP_TESSERACT') or shutil.which('tesseract')
    height, width = image.shape[:2]
    if not executable or min(height, width) < 64:
        return 0, False
    sw, sh = _scaled_size(width, height, 1800.)
    small = cv2.resize(image, (sw, sh), interpolation=cv2.INTER_AREA)

    # Cue 1: thin blue magnetic north lines
    b, _, r = (channel.astype(np.int16) for channel in cv2.split(small))
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    blue = ((b-r > 18) & (b > 95) & (hsv[:, :, 0] > 80) & (hsv[:, :, 0] < 120)).astype(np.uint8)*255
    thin_blue = cv2.bitwise_and(blue, cv2.bitwise_not(cv2.morphologyEx(blue, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))))
    v_lines = int(cv2.morphologyEx(thin_blue, cv2.MORPH_OPEN, np.ones((45, 1), np.uint8)).sum()//255)
    h_lines = int(cv2.morphologyEx(thin_blue, cv2.MORPH_OPEN, np.ones((1, 45), np.uint8)).sum()//255)

    if h_lines > max(40, v_lines*3):
        candidates = [(90, cv2.ROTATE_90_CLOCKWISE), (270, cv2.ROTATE_90_COUNTERCLOCKWISE)]
    elif v_lines > max(40, h_lines*3):
        candidates = [(0, None), (180, cv2.ROTATE_180)]
    else:
        candidates = [(0, None), (90, cv2.ROTATE_90_CLOCKWISE),
                      (180, cv2.ROTATE_180), (270, cv2.ROTATE_90_COUNTERCLOCKWISE)]

    course = printed_course_mask(small)
    h_grid = cv2.morphologyEx(course, cv2.MORPH_OPEN, np.ones((1, 55), np.uint8))
    v_grid = cv2.morphologyEx(course, cv2.MORPH_OPEN, np.ones((55, 1), np.uint8))
    grid = cv2.dilate(h_grid | v_grid, np.ones((3, 3), np.uint8))
    course_nogrid = 255-cv2.bitwise_and(course, cv2.bitwise_not(grid))
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    env = {**os.environ, 'OMP_THREAD_LIMIT': '1'}

    def tsv_score(img_plane, whitelist=None):
        ok, buf = cv2.imencode('.png', img_plane)
        if not ok:
            return 0.
        cmd = [executable, 'stdin', 'stdout', '--psm', '11']
        if whitelist:
            cmd += ['-c', f'tessedit_char_whitelist={whitelist}']
        cmd.append('tsv')
        try:
            proc = subprocess.run(cmd, input=buf.tobytes(), capture_output=True, timeout=6, env=env)
        except (OSError, subprocess.TimeoutExpired):
            return 0.
        score = 0.
        for row in csv.DictReader(io.StringIO(proc.stdout.decode('utf-8', errors='replace')), delimiter='\t'):
            text = row.get('text', '').strip()
            try:
                conf = float(row.get('conf', -1))
                glyph_h = int(row.get('height', 0))
            except ValueError:
                continue
            if conf >= 65 and glyph_h >= 10 and re.search(r'[0-9A-Za-z]', text):
                if len(text) == 1 and text in '018IlOo-':
                    continue
                weight = (len(text)**1.4)*(conf/100.)
                if len(text) == 1 and conf < 85:
                    weight *= .25
                score += weight
        return score

    def eval_rotation(item):
        deg, code = item
        plane_c = course_nogrid if code is None else cv2.rotate(course_nogrid, code)
        plane_g = gray if code is None else cv2.rotate(gray, code)
        return deg, tsv_score(plane_c, '0123456789:km.')+tsv_score(plane_g)

    with ThreadPoolExecutor(max_workers=min(4, len(candidates))) as pool:
        scored = list(pool.map(eval_rotation, candidates))
    scored.sort(key=lambda item: -item[1])
    best_deg, best_score = scored[0]
    second_score = scored[1][1] if len(scored) > 1 else 0.
    if best_score < max(12., second_score*1.45):
        return 0, False
    return best_deg, True


def detect_sheet_rotation(image):
    """Return clockwise rotation (0, 90, 180 or 270) to turn a photographed sheet upright."""
    return _detect_rotation_detail(image)[0]


def rotate_clockwise(image, degrees):
    """Rotate `image` clockwise by 0, 90, 180 or 270 degrees."""
    degrees = int(degrees) % 360
    if degrees == 90:
        return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    if degrees == 180:
        return cv2.rotate(image, cv2.ROTATE_180)
    if degrees == 270:
        return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return image


def prepare_photo_sheet(image):
    """Detect, flat-field and orient a photographed map sheet.

    Returns (prepared_image, metadata) where metadata has:
      - photoEnhanced: bool
      - autoRotationDeg: 0 | 90 | 180 | 270 (clockwise applied to image)
      - orientationConfirmed: bool (True when magnetic-north/OCR confirmed upright)
    Digital sheets return (image, {'photoEnhanced': False, 'autoRotationDeg': 0, 'orientationConfirmed': False}).
    """
    if not is_photographed_sheet(image):
        return image, {'photoEnhanced': False, 'autoRotationDeg': 0, 'orientationConfirmed': False}
    normalized = normalize_photographed_sheet(image)
    rotation, confirmed = _detect_rotation_detail(normalized)
    if rotation:
        normalized = rotate_clockwise(normalized, rotation)
    return normalized, {'photoEnhanced': True, 'autoRotationDeg': rotation, 'orientationConfirmed': confirmed}
