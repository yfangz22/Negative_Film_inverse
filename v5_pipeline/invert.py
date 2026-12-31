"""Roll inference and full-resolution, colour-managed prints from Stage 1."""
from concurrent.futures import ThreadPoolExecutor
import io
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageCms

from .display import LOOKS, render_density
from .geometry import survey_grid
from .inference import infer_roll
from .optics import GENERIC, resolve_scanner
from .preprocess import (BG, _inputs, _json, _label, _machine, _orient, _paste,
                         load_density, prepare_batch)

ICC = ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()


def _group(m, path, scanner, stock, bw):
    """Resolve the light source independently, before pooling any observations."""
    source = resolve_scanner(m['scanner'] or scanner, m['base_center_dn'])
    if m['roll'] not in (None, ''):
        key = ('roll', str(m['roll']))
    elif m['session'] is not None:
        key = ('session', m['session'])
    else:
        key = ('date', str(path.parent.resolve()), m['date'])
    return (bw or m['bw'], key, source, m['stock'] or stock)


def _calibrate(paths, frames, failures, workers, scanner, stock, mode, wb, bw):
    groups, grids, fits = {}, {}, {}

    def survey(s):
        return survey_grid(load_density(paths[s], frames[s], scale=1), pitch=8)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        tasks = {s: pool.submit(survey, s) for s in frames}
        for s, task in tasks.items():
            try:
                grids[s] = task.result()
                group = _group(frames[s], paths[s], scanner, stock, bw)
                groups.setdefault(group, []).append(s)
            except Exception as exc:
                failures[s] = dict(stage='grid', error=f'{type(exc).__name__}: {exc}')
    for (silver, key, light, film), stems in groups.items():
        try:
            cals = infer_roll([grids[s] for s in stems], scanner=light, stock=film,
                              mode=mode, wb=wb, rebate=[frames[s]['base_center_dn'] for s in stems],
                              bw=silver, block=1)
            for s, cal in zip(stems, cals):
                fits[s] = key, cal
        except Exception as exc:
            for s in stems:
                failures[s] = dict(stage='inference', error=f'{type(exc).__name__}: {exc}')
    return fits


def _preview(rgb):
    out = np.empty(rgb.shape, np.uint8)
    for i in range(0, len(rgb), 128):
        out[i:i+128] = (rgb[i:i+128].astype(np.uint32)+128)//257
    return Image.fromarray(out)


def _render(path, m, fit, wb, out, tiff, look):
    key, cal = fit
    d = load_density(path, m, scale=None)
    rgb, meter = render_density(d, cal, wb=wb, look=look)
    del d
    rgb = _orient(rgb, m)
    entry = dict(source=str(path), group=key, calibration=cal, metering=meter,
                 dimensions=rgb.shape[1::-1], rotation=m['rotation'], flip=m['flip_horizontal'],
                 demosaic_gain_rgb=m.get('demosaic_gain_rgb', [1., 1., 1.]), nonfinite=m['nonfinite'])
    if cal['bw']:
        entry['channel_spread'] = int(np.ptp(rgb, axis=2).max())
    if tiff:
        import tifffile
        with (out/(m['stem']+'.tif')).open('xb') as f:
            tifffile.imwrite(f, rgb, photometric='rgb', iccprofile=ICC, metadata=None,
                             compression='deflate', maxworkers=1)
    return _preview(rgb), entry


def _jpeg(image, stream, quality):
    image.save(stream, 'JPEG', quality=quality, subsampling=0, optimize=True, icc_profile=ICC)


def _sheet(tiles, path):
    cols = min(4, len(tiles))
    w, h = 432, 456
    canvas = Image.new('RGB', (cols*w, ((len(tiles)+cols-1)//cols)*h), BG)
    for i, (stem, tile) in enumerate(tiles.items()):
        x, y = i % cols*w, i//cols*h
        _paste(canvas, tile, x+8, y+8, w-16, h-40)
        _label(canvas, (x+10, y+h-26), stem, size=16)
    with path.open('xb') as f:
        _jpeg(canvas, f, 91)
    return path.stat().st_size


def _budget_prints(spool, out, stems, budget, workers):
    """Measure actual encoded bytes. Each trial starts from lossless RGB8."""
    def encode(stem):
        with Image.open(spool/(stem+'.ppm')) as image:
            if write:
                with (out/(stem+'.jpg')).open('xb') as f:
                    _jpeg(image, f, quality)
                    return f.tell()
            with io.BytesIO() as f:
                _jpeg(image, f, quality)
                return f.tell()

    with ThreadPoolExecutor(max_workers=workers) as pool:
        lo, hi = 0, 101
        write = False
        while hi-lo > 1:
            quality = (lo+hi)//2
            if sum(pool.map(encode, stems)) <= budget:
                lo = quality
            else:
                hi = quality
        if not lo:
            raise ValueError('JPEG budget too small even at quality 1')
        write, quality = True, lo
        sizes = list(pool.map(encode, stems))
    return quality, sum(sizes)


def invert_batch(raw_inputs, out_dir, *, rolls_path=None, format_hint='auto',
                 scanner='auto', stock=GENERIC, mode='roll', wb='auto', bw=False, look='film',
                 rotate=None, flip=False, workers=4, tiff=False, jpeg_quality=92,
                 target_mb=None, make_sheets=True, input_gamma='auto'):
    """Prepare, infer and render a batch. Use a fresh output directory."""
    if look not in LOOKS:
        raise ValueError('Invalid display look')
    paths = _inputs(raw_inputs)
    out = Path(out_dir)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError('Use a new or empty output directory')
    if workers < 1 or not 1 <= jpeg_quality <= 100:
        raise ValueError('Expected positive workers and JPEG quality in [1, 100]')
    if target_mb is not None and (not np.isfinite(target_mb) or target_mb <= 0):
        raise ValueError('Expected a positive finite JPEG budget in MB')
    overrides = {}
    if rotate is not None:
        overrides['rotation'] = rotate
    if flip:
        overrides['flip_horizontal'] = True
    prep = prepare_batch(paths.values(), out/'prep', rolls_path, format_hint, workers,
                         make_sheets, {s: overrides for s in paths}, input_gamma=input_gamma)
    frames, failures = prep['frames'], prep['failures'].copy()
    paths = {s: paths[m.get('source_stem', s)] for s, m in frames.items()}
    fits = _calibrate(paths, frames, failures, workers, scanner, stock, mode, wb, bw)
    prints, tiles = {}, {}
    sheet, sheet_bytes, print_bytes = None, 0, 0
    with TemporaryDirectory(dir=out) as tmp:
        spool = Path(tmp)
        for s, m in frames.items():
            if s not in fits:
                continue
            try:
                im, entry = _render(paths[s], m, fits[s], wb, out, tiff, look)
            except Exception as exc:
                failures[s] = dict(stage='render', error=f'{type(exc).__name__}: {exc}')
                continue
            if target_mb is None:
                with (out/(s+'.jpg')).open('xb') as f:
                    _jpeg(im, f, jpeg_quality)
                    print_bytes += f.tell()
            else:
                im.save(spool/(s+'.ppm'), 'PPM')
            if make_sheets:
                im.thumbnail((416, 416), Image.Resampling.LANCZOS)
                tiles[s] = im
            prints[s] = entry
            print(s, entry['dimensions'], entry['calibration']['scanner'],
                  'BW' if entry['calibration']['bw'] else 'colour', m['status'], flush=True)
        if tiles:
            sheet = 'sheet.jpg'
            while sheet[:-4] in prints:
                sheet = '_'+sheet
            sheet_bytes = _sheet(tiles, out/sheet)
        if target_mb is not None and prints:
            budget = int(target_mb*1_000_000)-sheet_bytes
            jpeg_quality, print_bytes = _budget_prints(spool, out, prints, budget, workers)
    report = dict(machine=_machine(), look=look, frames=prints, count=len(prints),
                  input_count=prep['input_count'], file_count=prep['file_count'],
                  failures=failures, flagged=prep['flagged'], ok=not failures and not prep['flagged'],
                  jpeg_quality=jpeg_quality, target_mb=target_mb, jpeg_bytes=print_bytes+sheet_bytes,
                  sheet=sheet, sheet_bytes=sheet_bytes, tiff=tiff)
    _json(out/'calibration.json', report)
    return report
