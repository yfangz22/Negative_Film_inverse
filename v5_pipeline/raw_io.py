"""Linear, unrotated Bayer and X-Trans decoding in sensor DN."""
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
import struct

import numpy as np
from PIL import Image
import rawpy


def _layout(raw):
    shape = raw.raw_image_visible.shape
    pattern = raw.raw_pattern
    if pattern is None or pattern.shape not in ((2, 2), (6, 6)) or len(shape) != 2:
        raise ValueError("Expected a 2x2 RGB Bayer or 6x6 X-Trans mosaic")
    period = pattern.shape[0]
    if min(shape) < period:
        raise ValueError("No complete CFA period")
    h, w = (n//period*period for n in shape)
    return period, 2 if period == 2 else 3, h, w


def read_cells(path, *, with_exif=False):
    """Return black-subtracted RGB cells, RGB headroom and per-phase diagnostics.

    All photosites are tested independently before averaging. floor_mask
    and sat_mask combine phases per cell (1 DN and 98.5% of channel headroom).
    clipped_mask and min_dn retain separate RGB planes for survey weights.
    """
    with rawpy.imread(str(path)) as raw:
        period, scale, h, w = _layout(raw)
        # Masked rows/columns can shift the visible origin from raw_pattern.
        phase = raw.raw_colors_visible[:period, :period].copy()
        data = raw.raw_image_visible[:h, :w]
        desc = raw.color_desc.decode()
        black = raw.black_level_per_channel
        white = raw.white_level
        limits = raw.camera_white_level_per_channel
        rgb = np.zeros((h//scale, w//scale, 3), np.float32)
        minimum = np.full_like(rgb, np.inf)
        clipped = np.zeros_like(rgb, bool)
        floor = np.zeros(rgb.shape[:2], bool)
        sat = np.zeros_like(floor)
        stride = period//scale
        counts = np.zeros((stride, stride, 3), int)
        headroom = np.zeros(3)
        for i, j in np.ndindex(period, period):
            # The four X-Trans quadrants occupy interleaved cell lattices.
            y, x = i//scale, j//scale
            cells = np.s_[y::stride, x::stride]
            k = phase[i, j]
            c = "RGB".index(desc[k])
            channel = cells + (c,)
            source = data[i::period, j::period]
            dn = source.astype(np.float32) - black[k]
            # Keep the native clipping rail, but censor calibration
            # at the first of the per-phase and global sensor limits.
            high = min(white, (limits[k] or white) if limits is not None else white) - black[k]
            if high <= 1 or white <= black[k]:
                raise ValueError("Invalid RAW white/black levels")
            rgb[channel] += dn
            counts[y, x, c] += 1
            headroom[c] += white - black[k]
            np.minimum(minimum[channel], dn, out=minimum[channel])
            clipped[channel] |= source >= white
            floor[cells] |= dn <= 1
            sat[cells] |= dn >= .985*high
        expected = [1, 2, 1] if scale == 2 else [2, 5, 2]
        if not (counts == expected).all():
            raise ValueError(f"Unexpected RGB counts per {scale}x{scale} cell {counts}")
        rgb /= expected
        info = dict(floor_mask=floor, sat_mask=sat, clipped_mask=clipped, min_dn=minimum,
                    scale=scale, cfa_period=period, cfa_counts=expected,
                    phase=phase.tolist(), color_desc=desc,
                    black_dn=list(black), white_dn=int(white), white_per_channel=limits)
        if with_exif:
            info['exif'] = read_exif(path, raw)
        return rgb, headroom/counts.sum((0, 1)), info


def demosaic_linear(path):
    """Return linear uint16 camera RGB on the same complete periods as read_cells."""
    with rawpy.imread(str(path)) as raw:
        period, _, h, w = _layout(raw)
        options = dict(demosaic_algorithm=rawpy.DemosaicAlgorithm.AHD) if period == 2 else {}
        rgb = raw.postprocess(output_color=rawpy.ColorSpace.raw, output_bps=16,
                              no_auto_bright=True, adjust_maximum_thr=0, user_flip=0,
                              user_wb=[1, 1, 1, 1], use_camera_wb=False,
                              use_auto_wb=False, gamma=(1, 1), **options)[:h, :w]
        if rgb.shape != (h, w, 3):
            raise ValueError("Demosaic does not cover visible CFA cells")
        return rgb


def read_exif(path, raw=None):
    """Read TIFF/Exif fields without decoding a preview. Times are camera local."""
    path = Path(path)
    tags = {}
    with path.open("rb") as stream:
        try:
            exif = Image.Exif()
            exif.load_from_fp(stream)
            tags.update(exif)
            tags.update(exif.get_ifd(0x8769))
        except (OSError, ValueError, TypeError, KeyError, SyntaxError, IndexError, struct.error):
            # A non-TIFF RAW can still be readable by LibRaw.
            pass

    def number(key):
        try:
            value = float(tags[key])
            return value if np.isfinite(value) else None
        except (KeyError, TypeError, ValueError, ZeroDivisionError):
            return None

    def string(key):
        value = tags.get(key, "")
        if isinstance(value, bytes):
            value = value.decode(errors="replace")
        return str(value).strip(" \x00")

    orientation = int(number(274) or 0)
    stamp = None
    for key in (36867, 36868, 306):
        try:
            stamp = datetime.strptime(string(key)[:19], "%Y:%m:%d %H:%M:%S")
            source = "exif"
            break
        except ValueError:
            continue
    if not orientation or stamp is None:
        # rawpy exposes LibRaw's flip bits and a camera-local datetime.
        # Accessing other triggers unpacking, so reuse the open RAW on survey.
        try:
            with (nullcontext(raw) if raw is not None else rawpy.imread(str(path))) as src:
                if not orientation:
                    flip = src.sizes.flip
                    orientation = (1, 2, 4, 3, 5, 8, 6, 7)[flip] if 0 <= flip < 8 else 1
                if stamp is None:
                    capture = src.other.timestamp
                    if capture.timestamp() > 0:
                        stamp, source = capture, "libraw"
        except (rawpy.LibRawError, OSError, OverflowError, ValueError):
            pass
    if stamp is None:
        stamp = datetime.fromtimestamp(path.stat().st_mtime)
        source = "mtime"
    return dict(date=stamp.date().isoformat(), timestamp=stamp.isoformat(), date_source=source,
                make=string(271), camera=string(272), lens=string(42036), iso=number(34855),
                exposure=number(33434), aperture=number(33437), focal_length=number(37386),
                orientation=orientation or 1)
