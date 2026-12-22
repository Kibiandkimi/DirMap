"""Bounded image decoding with an explicit working-pixel coordinate frame."""
import hashlib
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import threading
import uuid

import cv2
import numpy as np

MAX_SOURCE_PIXELS = 200_000_000
MAX_WORKING_SIDE = 4096
WEBP_MIN_BYTES = 16 * 1024
WEBP_CACHE_LIMIT = 64
_WEBP_LOCK = threading.Lock()
_HEIF_REGISTERED = False


def _decode_heif(path):
    """Decode real HEIF/HEIC images via pillow-heif or available system decoders."""
    try:
        import pillow_heif  # type: ignore
        from PIL import Image, ImageOps
        pillow_heif.register_heif_opener()
        with Image.open(path) as img:
            img = ImageOps.exif_transpose(img).convert('RGB')
            return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
    except Exception:
        pass
    with tempfile.TemporaryDirectory(prefix='dirmap-heif-') as temporary:
        out = Path(temporary)/'decoded.png'
        commands = []
        if shutil.which('heif-convert'):
            commands.append(['heif-convert', '-q', '95', str(path), str(out)])
        if shutil.which('magick'):
            commands.append(['magick', str(path), '-auto-orient', str(out)])
        elif shutil.which('convert'):
            commands.append(['convert', str(path), '-auto-orient', str(out)])
        if shutil.which('sips'):
            commands.append(['sips', '-s', 'format', 'png', str(path), '--out', str(out)])
        if shutil.which('ffmpeg'):
            commands.append(['ffmpeg', '-v', 'error', '-y', '-i', str(path), '-frames:v', '1', str(out)])
        for cmd in commands:
            try:
                proc = subprocess.run(cmd, capture_output=True, timeout=30)
            except (OSError, subprocess.TimeoutExpired):
                continue
            if proc.returncode == 0 and out.is_file():
                image = cv2.imdecode(np.fromfile(out, dtype=np.uint8), cv2.IMREAD_COLOR)
                if image is not None:
                    return image
            # heif-convert may write decoded-1.png for multi-image containers
            candidates = sorted(Path(temporary).glob('decoded*.png'))
            for candidate in candidates:
                image = cv2.imdecode(np.fromfile(candidate, dtype=np.uint8), cv2.IMREAD_COLOR)
                if image is not None:
                    return image
    raise ValueError('无法解码 HEIC/HEIF 地图，请确认环境已安装 HEIF 解码器或转为 JPEG/PNG')


def _apply_rotation(image, degrees):
    degrees = int(degrees) % 360
    if degrees == 90:
        return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    if degrees == 180:
        return cv2.rotate(image, cv2.ROTATE_180)
    if degrees == 270:
        return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return image


def _working_to_source(oriented_width, oriented_height, target_width, target_height, extra_rotation=0):
    """Affine mapping from working pixels (after optional extra_rotation CW) to EXIF-oriented source pixels."""
    extra_rotation = int(extra_rotation) % 360
    if extra_rotation == 0:
        sx, sy = oriented_width/target_width, oriented_height/target_height
        return [[sx, 0, .5*sx-.5], [0, sy, .5*sy-.5]]
    rot_w, rot_h = (oriented_height, oriented_width) if extra_rotation in (90, 270) else (oriented_width, oriented_height)
    sx, sy = rot_w/target_width, rot_h/target_height
    # First map working -> rotated full-res (rx, ry), then inverse-rotate to EXIF-oriented (ox, oy).
    if extra_rotation == 90:
        # rx = (oriented_height - 1) - oy, ry = ox  =>  ox = ry, oy = (oriented_height - 1) - rx
        return [[0, sy, .5*sy-.5], [-sx, 0, (oriented_height-1)-(.5*sx-.5)]]
    if extra_rotation == 180:
        return [[-sx, 0, (oriented_width-1)-(.5*sx-.5)], [0, -sy, (oriented_height-1)-(.5*sy-.5)]]
    # extra_rotation == 270: rx = oy, ry = (oriented_width - 1) - ox => ox = (oriented_width - 1) - ry, oy = rx
    return [[0, -sy, (oriented_width-1)-(.5*sy-.5)], [sx, 0, .5*sx-.5]]


def read_map_image(path, target_size=None, extra_rotation=0):
    from .image_metadata import image_header
    path = Path(path)
    extra_rotation = int(extra_rotation) % 360
    if extra_rotation not in (0, 90, 180, 270):
        raise ValueError('不支持的地图旋转角度')
    try:
        header = image_header(path)
    except (ValueError, OSError, KeyError, struct.error) as exc:
        raise ValueError('无法读取地图，支持 JPEG/PNG/WebP/HEIC') from exc
    fmt = header['format']
    if fmt == 'HEIF':
        width, height = header.get('width_px'), header.get('height_px')
        if width is not None and height is not None and (width <= 0 or height <= 0 or width*height > MAX_SOURCE_PIXELS):
            raise ValueError('地图尺寸无效或超过两亿像素')
        image = _decode_heif(path)
        oriented_height, oriented_width = image.shape[:2]
        if oriented_width <= 0 or oriented_height <= 0 or oriented_width*oriented_height > MAX_SOURCE_PIXELS:
            raise ValueError('地图尺寸无效或超过两亿像素')
        width = width or oriented_width
        height = height or oriented_height
        orientation = 1
        reduction = 1
    else:
        width, height = header['width_px'], header['height_px']
        if width <= 0 or height <= 0 or width*height > MAX_SOURCE_PIXELS:
            raise ValueError('地图尺寸无效或超过两亿像素')
        orientation = header.get('exif_orientation') or 1
        if orientation not in range(1, 9):
            orientation = 1
        oriented_width, oriented_height = (height, width) if orientation in (5, 6, 7, 8) else (width, height)
        rotated_width, rotated_height = (oriented_height, oriented_width) if extra_rotation in (90, 270) else (oriented_width, oriented_height)
        if target_size is None:
            scale = min(1., MAX_WORKING_SIDE/max(rotated_width, rotated_height))
            target_size = (max(1, round(rotated_width*scale)), max(1, round(rotated_height*scale)))
        target_width, target_height = map(int, target_size)
        if (target_width < 1 or target_height < 1 or target_width*target_height > 30_000_000
                or target_width > rotated_width or target_height > rotated_height):
            raise ValueError('地图工作像素范围无效，请重新导入原图')
        reduction = 1
        if fmt == 'JPEG':
            need_w, need_h = (target_height, target_width) if extra_rotation in (90, 270) else (target_width, target_height)
            for factor in (8, 4, 2):
                if ((oriented_width+factor-1)//factor >= need_w
                        and (oriented_height+factor-1)//factor >= need_h):
                    reduction = factor
                    break
        flags = {1: cv2.IMREAD_COLOR, 2: cv2.IMREAD_REDUCED_COLOR_2,
                 4: cv2.IMREAD_REDUCED_COLOR_4, 8: cv2.IMREAD_REDUCED_COLOR_8}[reduction]
        try:
            image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), flags | cv2.IMREAD_IGNORE_ORIENTATION)
        except cv2.error as exc:
            raise ValueError('无法解码地图，请检查图片文件是否完整') from exc
        if image is None:
            raise ValueError('无法解码地图，请检查图片文件是否完整')
        if orientation == 2:
            image = cv2.flip(image, 1)
        elif orientation == 3:
            image = cv2.rotate(image, cv2.ROTATE_180)
        elif orientation == 4:
            image = cv2.flip(image, 0)
        elif orientation == 5:
            image = cv2.transpose(image)
        elif orientation == 6:
            image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
        elif orientation == 7:
            image = cv2.flip(cv2.transpose(image), -1)
        elif orientation == 8:
            image = cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if extra_rotation:
        image = _apply_rotation(image, extra_rotation)
    rotated_width, rotated_height = (oriented_height, oriented_width) if extra_rotation in (90, 270) else (oriented_width, oriented_height)
    if target_size is None:
        scale = min(1., MAX_WORKING_SIDE/max(rotated_width, rotated_height))
        target_size = (max(1, round(rotated_width*scale)), max(1, round(rotated_height*scale)))
    target_width, target_height = map(int, target_size)
    if (target_width < 1 or target_height < 1 or target_width*target_height > 30_000_000
            or target_width > rotated_width or target_height > rotated_height):
        raise ValueError('地图工作像素范围无效，请重新导入原图')
    if image.shape[1::-1] != (target_width, target_height):
        image = cv2.resize(image, (target_width, target_height), interpolation=cv2.INTER_AREA)
    info = {'encodedSize': [width, height], 'orientedSourceSize': [oriented_width, oriented_height],
            'workingSize': [target_width, target_height], 'exifOrientation': orientation,
            'decoderReduction': reduction, 'resized': [target_width, target_height] != [oriented_width, oriented_height],
            'pixelFrame': 'working_image_after_exif_orientation',
            'workingToSource': _working_to_source(oriented_width, oriented_height, target_width, target_height, extra_rotation)}
    if fmt not in ('JPEG', 'PNG'):
        info['sourceFormat'] = fmt
    if extra_rotation:
        info['autoRotationDeg'] = extra_rotation
    return image, info


def _is_webp_file(path):
    try:
        with Path(path).open('rb') as stream:
            head = stream.read(12)
        return len(head) == 12 and head[:4] == b'RIFF' and head[8:12] == b'WEBP'
    except OSError:
        return False


def webp_variant(path, quality=82, cache_dir=None):
    """Return a cached WebP derivative when it materially shrinks a display image.

    Returns None when the source is already small/WebP, cannot be encoded, or
    does not compress meaningfully smaller than the original file.
    """
    global _HEIF_REGISTERED
    source = Path(path)
    try:
        stat = source.stat()
    except OSError:
        return None
    if stat.st_size < WEBP_MIN_BYTES or _is_webp_file(source):
        return None
    if cache_dir is None:
        from . import graph_cache
        cache_dir = graph_cache.directory().parent/'webp-cache'
    cache_dir = Path(cache_dir)
    digest = hashlib.sha256(f'{source.resolve()}:{stat.st_size}:{stat.st_mtime_ns}:q{quality}:m2'.encode()).hexdigest()
    cached = cache_dir/f'{digest}.webp'
    if cached.is_file():
        return cached if cached.stat().st_size > 0 else None
    with _WEBP_LOCK:
        if cached.is_file():
            return cached if cached.stat().st_size > 0 else None
        cache_dir.mkdir(parents=True, exist_ok=True)
        temporary = cache_dir/f'{digest}.{uuid.uuid4().hex}.tmp'
        try:
            from PIL import Image, ImageOps
            if not _HEIF_REGISTERED:
                _HEIF_REGISTERED = True
                try:
                    import pillow_heif  # type: ignore
                    pillow_heif.register_heif_opener()
                except Exception:
                    pass
            with Image.open(source) as raw:
                if raw.width * raw.height > MAX_SOURCE_PIXELS:
                    return None
                oriented = ImageOps.exif_transpose(raw)
                if oriented.mode not in ('RGB', 'RGBA'):
                    has_alpha = 'A' in oriented.getbands() or 'transparency' in oriented.info
                    oriented = oriented.convert('RGBA' if has_alpha else 'RGB')
                oriented.save(temporary, format='WEBP', quality=quality, method=2)
            if temporary.stat().st_size < stat.st_size * 0.92:
                temporary.replace(cached)
                result = cached
            else:
                sentinel = cache_dir/f'{digest}.{uuid.uuid4().hex}.skip'
                sentinel.write_bytes(b'')
                sentinel.replace(cached)
                result = None
            for old in sorted(cache_dir.glob('*.webp'), key=lambda p: p.stat().st_mtime, reverse=True)[WEBP_CACHE_LIMIT:]:
                old.unlink(missing_ok=True)
            return result
        except Exception:
            return None
        finally:
            temporary.unlink(missing_ok=True)

