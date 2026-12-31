"""Linear, unrotated Bayer, X-Trans and 16-bit RGB decoding in sensor DN."""
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
import plistlib
import re
import struct
from xml.parsers.expat import ExpatError

import numpy as np
from PIL import Image
import rawpy
import tifffile


SCAN_EXTENSIONS = {'.fff', '.tif', '.tiff'}


def _scan_page(tif):
    pages = (p for p in tif.pages if p.photometric == tifffile.PHOTOMETRIC.RGB
             and p.samplesperpixel == 3 and p.dtype == np.uint16 and len(p.shape) == 3
             and p.bitspersample == 16 and p.tags.valueof(258) in (16, (16, 16, 16)))
    page = max(pages, key=lambda p: (not (p.subfiletype & 1), p.imagelength*p.imagewidth), default=None)
    if page is None:
        raise ValueError('Expected a 3-channel uint16 RGB TIFF page')
    return page


def _is_3f(path, page):
    return path.suffix.lower() == '.fff' or (46277 in page.tags and 46279 in page.tags)


def _trc(data, x):
    """ICC curveType and parametricCurveType, evaluated in encoded RGB space."""
    if data[:4] == b'curv':
        n, = struct.unpack_from('>I', data, 8)
        if n == 0:
            return x
        values = np.frombuffer(data, '>u2', n, 12)
        if n > 1:
            return np.interp(x, np.linspace(0., 1., n), values/65535.)
        gamma = values[0]/256.
        if gamma <= 0:
            raise ValueError('Invalid ICC gamma')
        return x**gamma
    if data[:4] != b'para':
        raise ValueError('Unsupported ICC tone curve')
    kind, = struct.unpack_from('>H', data, 8)
    if kind > 4:
        raise ValueError(f'Unsupported ICC parametric curve {kind}')
    n = (1, 3, 4, 5, 7)[kind]
    params = np.frombuffer(data, '>i4', n, 12)/65536.
    g, a, b, c, d, e, f = np.pad(params, (0, 7-n))
    if g <= 0 or (kind and a <= 0):
        raise ValueError('Invalid ICC parametric curve')
    if kind == 0:
        return x**g
    power = np.maximum(a*x+b, 0.)**g
    if kind <= 2:
        return power+c
    return np.where(x >= d, power+e, c*x+f)


def _input_gamma(value, *, scanner=True):
    if isinstance(value, str) and value == 'auto':
        return 'auto'
    if not scanner:
        raise ValueError('input_gamma overrides are only supported for RGB scans')
    if isinstance(value, str) and value.lower() == 'srgb':
        return 'srgb'
    if isinstance(value, (str, int, float, np.integer, np.floating)) and not isinstance(value, bool):
        try:
            gamma = float(value)
            if np.isfinite(gamma) and gamma > 0:
                return gamma
        except (ValueError, OverflowError):
            pass
    raise ValueError("input_gamma must be 'auto', 'srgb' or a positive finite number")


def _scan_luts(page, is_3f, input_gamma):
    if input_gamma != 'auto':
        x = np.arange(65536)/65535.
        if input_gamma == 'srgb':
            linear = np.where(x <= .04045, x/12.92, ((x+.055)/1.055)**2.4)
            name = 'srgb'
        else:
            linear = x**input_gamma
            name = f'{input_gamma:g}'
        return 'override:'+name, [np.float32(65535.*linear)]*3
    if 34675 not in page.tags:
        if not is_3f:
            return 'linear', None
        x = np.arange(65536)/65535.
        return '3f_gamma2', [np.float32(65535.*x**2)]*3
    profile = page.tags[34675].value
    try:
        count, = struct.unpack_from('>I', profile, 128)
        table = {}
        for i in range(count):
            name, start, size = struct.unpack_from('>4sII', profile, 132+12*i)
            if name in (b'rTRC', b'gTRC', b'bTRC'):
                if start+size > len(profile):
                    raise ValueError('Truncated ICC tone curve')
                table[name] = profile[start:start+size]
        x = np.arange(65536)/65535.
        curves = [_trc(table[k], x) for k in (b'rTRC', b'gTRC', b'bTRC')]
    except (KeyError, TypeError, struct.error, ValueError) as exc:
        raise ValueError(f'Invalid ICC RGB tone curves: {exc}') from exc
    return 'icc', np.float32(65535.*np.clip(curves, 0., 1.))


def _slice_shape(bounds):
    if (not isinstance(bounds, (tuple, list)) or len(bounds) != 4
            or any(not isinstance(i, (int, np.integer)) or isinstance(i, bool) for i in bounds)):
        raise ValueError('Expected integer source_slice (y0, y1, x0, x1)')
    y0, y1, x0, x1 = bounds
    if not (0 <= y0 < y1 and 0 <= x0 < x1):
        raise ValueError('Invalid source_slice bounds')
    return [y1-y0, x1-x0]


def _read_scan(path, with_exif, source_slice, input_gamma):
    with tifffile.TiffFile(path) as tif:
        page = _scan_page(tif)
        h, w = page.imagelength, page.imagewidth
        if source_slice is None:
            source_slice = (0, h, 0, w)
        _slice_shape(source_slice)
        y0, y1, x0, x1 = source_slice
        if y1 > h or x1 > w:
            raise ValueError('source_slice outside RGB scan')
        is_3f = _is_3f(path, page)
        transfer, luts = _scan_luts(page, is_3f, input_gamma)
        separate = page.planarconfig == tifffile.PLANARCONFIG.SEPARATE
        if page.is_final and not separate and not page.is_tiled and len(page.dataoffsets) == 1:
            # Map the strip in file byte order. Only the selected rows are faulted in.
            raw = np.memmap(path, dtype=tif.byteorder+'u2', mode='r',
                            offset=page.dataoffsets[0], shape=page.shape)
        else:
            raw = page.asarray(maxworkers=1)
            if separate:
                raw = np.moveaxis(raw, 0, -1)
        raw = np.asarray(raw)[y0:y1, x0:x1]
        if luts is None:
            rgb = raw.astype(np.float32)
        else:
            rgb = np.empty(raw.shape, np.float32)
            for c, lut in enumerate(luts):
                rgb[..., c] = lut[raw[..., c]]
        rail = 65532 if is_3f else 65535
        clipped = raw >= rail
        info = dict(floor_mask=(rgb <= 1).any(2), sat_mask=(rgb >= .985*65535.).any(2) | clipped.any(2),
                    clipped_mask=clipped, min_dn=rgb, scale=1, cfa_period=1,
                    cfa_counts=[1, 1, 1], phase=[[0]], color_desc='RGB', black_dn=[0, 0, 0],
                    white_dn=rail, white_per_channel=None, transfer=transfer, input_gamma=input_gamma)
        if with_exif:
            info['exif'] = _scan_exif(path, page)
        return rgb, np.full(3, 65535.), info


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


def read_cells(path, *, with_exif=False, source_slice=None, input_gamma='auto'):
    """Return black-subtracted RGB cells, RGB headroom and per-phase diagnostics.

    All photosites are tested independently before averaging. floor_mask
    and sat_mask combine phases per cell (1 DN and 98.5% of channel headroom).
    clipped_mask and min_dn retain separate RGB planes for survey weights.
    """
    scanner = Path(path).suffix.lower() in SCAN_EXTENSIONS
    gamma = _input_gamma(input_gamma, scanner=scanner)
    if scanner:
        return _read_scan(Path(path), with_exif, source_slice, gamma)
    if source_slice is not None:
        raise ValueError('source_slice is only supported for RGB scans')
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
    if Path(path).suffix.lower() in SCAN_EXTENSIONS:
        raise ValueError('RGB scanner files have no CFA to demosaic')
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


def _as_dict(value):
    return value if isinstance(value, dict) else {}


def _text(value):
    return value if isinstance(value, str) else ''


def _flex_settings(tags):
    if 50457 not in tags:
        return {}
    data = tags[50457].astuple()[3]
    # Some FlexColor versions prefix the XML with a binary record length.
    if b'<plist' in data and b'</plist>' in data:
        data = data[data.index(b'<plist'):data.index(b'</plist>')+8]
    try:
        return _as_dict(plistlib.loads(data)['ImageSettings'][0])
    except (plistlib.InvalidFileException, ExpatError, KeyError, IndexError, TypeError):
        return {}


def _flex_time(tags, settings):
    iptc = tags.valueof(33723, b'')
    if not isinstance(iptc, bytes):
        iptc = b''
    date = re.search(rb'\x1c\x02\x37\x00\x08(\d{8})', iptc)
    # FlexColor also writes the local time immediately after DateCreated as 2:56.
    time = re.search(rb'\x1c\x02[\x3c\x38]\x00[\x06\x0b](\d{6})', iptc)
    if date:
        local = date[1]+(time[1] if time else b'000000')
        try:
            return datetime.strptime(local.decode(), '%Y%m%d%H%M%S'), 'iptc'
        except ValueError:
            pass
    created = settings.get('Created')
    if isinstance(created, datetime):
        return created, 'flexcolor'
    if isinstance(created, dict):
        try:
            return datetime(created['Year'], created['Month'], created['Day'], created.get('Hour', 0),
                            created.get('Minute', 0), created.get('Second', 0)), 'flexcolor'
        except (KeyError, TypeError, ValueError, OverflowError):
            pass
    return None, None


def _scan_exif(path, page):
    tags = page.tags
    exif = _as_dict(tags.valueof(34665))
    make, camera = _text(tags.valueof(271)), _text(tags.valueof(272))
    orientation = tags.valueof(274)
    if not isinstance(orientation, (int, np.integer)) or not 1 <= orientation <= 8:
        orientation = 1
    stamp = None
    for key, name in ((36867, 'DateTimeOriginal'), (36868, 'DateTimeDigitized'), (306, 'DateTime')):
        try:
            stamp = datetime.strptime(_text(exif.get(name, tags.valueof(key)))[:19], '%Y:%m:%d %H:%M:%S')
            source = 'exif'
            break
        except ValueError:
            continue
    if _is_3f(path, page):
        settings = _flex_settings(tags)
        if stamp is None:
            stamp, source = _flex_time(tags, settings)
        if not camera:
            profile = _as_dict(settings.get('ImageCorrection', settings)).get('InputProfile')
            name = profile.get('Name', '') if isinstance(profile, dict) else profile
            model = re.search(rb'Flextight X\d+', tags[46279].astuple()[3]) if 46279 in tags else None
            camera = model[0].decode() if model else _text(name) or 'Flextight'
    if stamp is None:
        stamp, source = datetime.fromtimestamp(path.stat().st_mtime), 'mtime'
    return dict(date=stamp.date().isoformat(), timestamp=stamp.isoformat(), date_source=source,
                make=make, camera=camera, lens='', iso=None, exposure=None, aperture=None,
                focal_length=None, orientation=int(orientation))


def read_exif(path, raw=None):
    """Read TIFF/Exif fields without decoding a preview. Times are camera local."""
    path = Path(path)
    if path.suffix.lower() in SCAN_EXTENSIONS:
        with tifffile.TiffFile(path) as tif:
            return _scan_exif(path, _scan_page(tif))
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
