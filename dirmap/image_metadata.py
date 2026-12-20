"""JPEG/PNG/WebP/HEIC headers for runtime decoding; standard-library-only metadata."""
import struct


_HEIF_BRANDS = {b"heic", b"heix", b"hevc", b"hevx", b"heim", b"heis", b"hevm", b"hevs", b"mif1", b"msf1", b"avif"}


def exif_summary(segment):
    result = {"exif_orientation": None, "exif_gps_ifd_present": False}
    if not segment.startswith(b"Exif\x00\x00"):
        return result
    tiff = segment[6:]
    if len(tiff) < 8 or tiff[:2] not in (b"II", b"MM"):
        return result
    endian = "<" if tiff[:2] == b"II" else ">"
    if struct.unpack_from(endian + "H", tiff, 2)[0] != 42:
        return result
    offset = struct.unpack_from(endian + "I", tiff, 4)[0]
    if offset + 2 > len(tiff):
        return result
    count = struct.unpack_from(endian + "H", tiff, offset)[0]
    for index in range(min(count, 4096)):
        position = offset + 2 + index * 12
        if position + 12 > len(tiff):
            break
        tag, kind, size = struct.unpack_from(endian + "HHI", tiff, position)
        if tag == 274 and kind == 3 and size == 1:
            result["exif_orientation"] = struct.unpack_from(endian + "H", tiff, position + 8)[0]
        if tag == 34853:
            result["exif_gps_ifd_present"] = True
    return result


def _webp_header(stream):
    stream.seek(12)
    chunk = stream.read(4)
    size_bytes = stream.read(4)
    if len(chunk) != 4 or len(size_bytes) != 4:
        raise ValueError("Truncated WebP header")
    if chunk == b"VP8X":
        payload = stream.read(10)
        if len(payload) < 10:
            raise ValueError("Truncated WebP VP8X")
        width = 1 + int.from_bytes(payload[4:7], "little")
        height = 1 + int.from_bytes(payload[7:10], "little")
        return {"format": "WEBP", "width_px": width, "height_px": height, "exif_orientation": None,
                "metadata_scope": "WebP VP8X header"}
    if chunk == b"VP8 ":
        payload = stream.read(10)
        if len(payload) < 10 or payload[3:6] != b"\x9d\x01\x2a":
            raise ValueError("Invalid WebP VP8 header")
        width = struct.unpack_from("<H", payload, 6)[0] & 0x3FFF
        height = struct.unpack_from("<H", payload, 8)[0] & 0x3FFF
        return {"format": "WEBP", "width_px": width, "height_px": height, "exif_orientation": None,
                "metadata_scope": "WebP VP8 header"}
    if chunk == b"VP8L":
        payload = stream.read(5)
        if len(payload) < 5 or payload[0] != 0x2F:
            raise ValueError("Invalid WebP VP8L header")
        bits = struct.unpack_from("<I", payload, 1)[0]
        width = 1 + (bits & 0x3FFF)
        height = 1 + ((bits >> 14) & 0x3FFF)
        return {"format": "WEBP", "width_px": width, "height_px": height, "exif_orientation": None,
                "metadata_scope": "WebP VP8L header"}
    raise ValueError("Unsupported WebP chunk")


def _heif_header(stream):
    """Parse ISO BMFF `ispe` / `irot` boxes for HEIF/HEIC dimensions without decoding pixels."""
    stream.seek(0)
    data = stream.read(256 * 1024)
    if len(data) < 16 or data[4:8] != b"ftyp":
        raise ValueError("Invalid HEIF header")
    major = data[8:12]
    ftyp_size = struct.unpack_from(">I", data, 0)[0]
    compat = {major}
    pos = 16
    while pos + 4 <= min(len(data), ftyp_size):
        compat.add(data[pos:pos + 4])
        pos += 4
    if not (compat & _HEIF_BRANDS):
        raise ValueError("Unsupported ISO BMFF brand")
    # Locate the largest `ispe` (ImageSpatialExtentsProperty) in the header metadata.
    best = None
    idx = 0
    while True:
        found = data.find(b"ispe", idx)
        if found < 4 or found + 16 > len(data):
            break
        box_size = struct.unpack_from(">I", data, found - 4)[0]
        if box_size == 20:
            width, height = struct.unpack_from(">II", data, found + 8)
            if 0 < width <= 65536 and 0 < height <= 65536:
                if best is None or width * height > best[0] * best[1]:
                    best = (width, height)
        idx = found + 4
    rotation = 0
    irot = data.find(b"irot")
    if irot >= 4 and irot + 5 <= len(data):
        box_size = struct.unpack_from(">I", data, irot - 4)[0]
        if box_size == 9:
            # ISO 23008-12 irot angle is counter-clockwise in 90-degree units.
            ccw = data[irot + 4] & 0x03
            rotation = (360 - ccw * 90) % 360
    if best is None:
        return {"format": "HEIF", "width_px": None, "height_px": None,
                "exif_orientation": None, "heif_rotation_cw": rotation,
                "metadata_scope": "HEIF ftyp without header ispe"}
    return {"format": "HEIF", "width_px": best[0], "height_px": best[1],
            "exif_orientation": None, "heif_rotation_cw": rotation,
            "metadata_scope": "HEIF ftyp/ispe header"}


def image_header(path):
    with path.open("rb") as stream:
        signature = stream.read(12)
        if signature[:8] == b"\x89PNG\r\n\x1a\n":
            stream.seek(8)
            length, kind = struct.unpack(">I4s", stream.read(8))
            if length != 13 or kind != b"IHDR":
                raise ValueError("Invalid PNG IHDR")
            width, height, depth, color, _, _, _ = struct.unpack(">IIBBBBB", stream.read(13))
            channels = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}[color]
            return {"format": "PNG", "width_px": width, "height_px": height,
                    "bit_depth": depth, "channels": channels,
                    "metadata_scope": "IHDR only; PNG EXIF not inspected"}
        if signature[:4] == b"RIFF" and signature[8:12] == b"WEBP":
            return _webp_header(stream)
        if len(signature) >= 12 and signature[4:8] == b"ftyp":
            return _heif_header(stream)
        stream.seek(0)
        if stream.read(2) != b"\xff\xd8":
            raise ValueError("Unsupported image signature")
        result = {"format": "JPEG", "exif_orientation": None,
                  "exif_gps_ifd_present": False,
                  "metadata_scope": "SOF and APP1 headers before SOS"}
        sof_markers = {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7,
                       0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}
        while True:
            byte = stream.read(1)
            if byte != b"\xff":
                raise ValueError("Invalid JPEG marker")
            code = stream.read(1)
            while code == b"\xff":
                code = stream.read(1)
            if not code:
                raise ValueError("Truncated JPEG")
            marker = code[0]
            if marker in (0xDA, 0xD9):  # Stop BEFORE compressed pixel data.
                break
            if marker == 0x01 or 0xD0 <= marker <= 0xD8:
                continue
            raw_length = stream.read(2)
            if len(raw_length) != 2:
                raise ValueError("Truncated segment length")
            length = struct.unpack(">H", raw_length)[0]
            if length < 2:
                raise ValueError("Invalid JPEG segment length")
            segment = stream.read(length - 2)
            if len(segment) != length - 2:
                raise ValueError("Truncated JPEG segment")
            if marker == 0xE1 and segment.startswith(b"Exif\x00\x00"):
                result.update(exif_summary(segment))
            if marker in sof_markers:
                depth, height, width, channels = struct.unpack_from(">BHHB", segment)
                result.update(width_px=width, height_px=height,
                              bit_depth=depth, channels=channels)
        if "width_px" not in result:
            raise ValueError("JPEG has no supported SOF header")
        return result
