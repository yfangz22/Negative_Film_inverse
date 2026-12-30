"""Two-pass batch preprocessing, contact sheets and optional density exports."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import io
import json
import os
from pathlib import Path
import re
import socket
import tempfile
import zipfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

if __package__:
    from . import geometry as geom
    from .raw_io import read_cells, demosaic_linear
else:  # Direct use with the package directory on sys.path
    import geometry as geom
    from raw_io import read_cells, demosaic_linear


RAW_EXTENSIONS = {'.arw', '.dng', '.cr2', '.cr3', '.nef', '.nrw', '.orf', '.rw2',
                  '.raf', '.pef', '.srw', '.raw', '.rwl', '.mrw', '.sr2', '.3fr', '.iiq'}
BG = (30, 33, 37)


def _machine():
    cpu = Path('/proc/cpuinfo')
    return dict(host=socket.gethostname(), job=os.getenv('SLURM_JOB_ID'),
                cluster=os.getenv('SLURM_CLUSTER_NAME'), cpus=os.getenv('SLURM_CPUS_PER_TASK'),
                cpu=next((s.partition(':')[2].strip() for s in cpu.read_text().splitlines()
                          if s.startswith('model name')), '') if cpu.exists() else None)


def _inputs(inputs):
    paths = {}
    if isinstance(inputs, (str, os.PathLike)):
        inputs = [inputs]
    for item in inputs:
        path = Path(item)
        files = (sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in RAW_EXTENSIONS)
                 if path.is_dir() else [path])
        for p in files:
            if p.stem in paths:
                raise ValueError(f'Duplicate frame stem {p.stem!r}')
            paths[p.stem] = p
    if not paths:
        raise ValueError('No RAW inputs')
    return paths


@contextmanager
def _atomic(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with tmp:
            yield tmp
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def _json(path, data):
    with _atomic(path) as f:
        f.write((json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False,
                            default=lambda obj: obj.tolist())+'\n').encode())


def _rolls(path, inputs):
    result = {}
    if path:
        for roll in json.loads(Path(path).read_text())['rolls']:
            stems = roll.get('stems')
            if stems is None:
                stems = (s for s in inputs if (number := re.search(r'(\d+)$', s))
                         and roll['start'] <= int(number[1]) <= roll['end'])
            for stem in stems:
                if stem in result:
                    raise ValueError(f'Duplicate roll assignment for {stem}')
                result[stem] = roll
    return result


def _orientation(stem, roll, exif, overrides):
    # Clockwise, followed by a horizontal flip in displayed coordinates.
    angle, flip = {2: (0, True), 3: (180, False), 4: (180, True), 5: (90, True),
                   6: (90, False), 7: (270, True), 8: (270, False)}.get(exif, (0, False))
    angle = roll.get('rotate_overrides', {}).get(stem, roll.get('rotate', angle))
    if 'flip_stems' in roll:
        flip = stem in roll['flip_stems']
    override = overrides.get(stem, {})
    if isinstance(override, dict):
        angle = override.get('rotation', angle)
        flip = override.get('flip_horizontal', flip)
    else:
        angle = override
    if angle % 90:
        raise ValueError('Rotation must be a multiple of 90 degrees')
    return int(angle % 360), bool(flip)


def _orient(array, model):
    out = np.rot90(array, -(model.get('rotation', 0)//90))
    return out[:, ::-1] if model.get('flip_horizontal') else out


def _first(path, roll, hint, orientations):
    cells, white, info = read_cells(path, with_exif=True)
    exif = info['exif']
    sensor = {k: info[k] for k in ('phase', 'color_desc', 'black_dn', 'white_dn',
                                   'cfa_counts', 'cfa_period', 'scale')}
    censored = info['sat_mask'] | info['floor_mask']
    del info
    expected = roll.get('expected_crop')
    model, blocks = geom.survey_frame(cells, white, expected, roll.get('format', hint), censored,
                                      cell_scale=sensor['scale'])
    angle, flip = _orientation(path.stem, roll, exif['orientation'], orientations)
    model.update(**sensor, stem=path.stem, file=path.name, exif=exif, rotation=angle,
                 flip_horizontal=flip, roll=roll.get('name'), session=geom._session(roll),
                 date=roll.get('date') or exif['date'], scanner=roll.get('scanner'),
                 stock=roll.get('stock'),
                 bw=roll.get('bw', model['bw']))
    return model, blocks


def _overlay(cells, m, sites):
    pitch = max(1, cells.shape[1]//1100)
    small = geom.survey_grid(cells, pitch)
    image = Image.fromarray(np.uint8(255*np.clip(small/(1.25*m['plateau_dn'][1]), 0, 1)**.45))
    draw = ImageDraw.Draw(image)
    for y, x in sites/pitch:
        draw.ellipse((x-2, y-2, x+2, y+2), fill='#ff8a15')
    corners = list(map(tuple, np.asarray(m['quad_xy'])/pitch))
    draw.line(corners+corners[:1], fill='#28ff57', width=max(2, image.width//250), joint='curve')
    image.thumbnail((640, 640), Image.Resampling.LANCZOS)
    return image


def _proof(d, model):
    """Contrast stretch solely for visual QA, independent of density export."""
    lo, hi = np.percentile(d[::6, ::6], [.35, 99.65], axis=(0, 1)).astype(np.float32)
    out = np.empty(d.shape, np.uint8)
    for i in range(0, len(d), 128):
        val = (d[i:i+128]-lo)/np.maximum(hi-lo, .06)
        out[i:i+128] = np.rint(255*np.clip(val, 0, 1)**.86)
    return Image.fromarray(_orient(out, model))


def _second(path, model, sites, make_sheets):
    cells, _, info = read_cells(path)
    opaque = geom.align_mask(info['floor_mask'], model, order=0)
    del info
    d = geom.extract_deskewed_density(cells, model, scale=1)
    if not np.isfinite(d).all():
        raise ValueError('Non-finite cell density')
    d = geom.refine_crop(d, model, opaque)
    q = np.percentile(geom.survey_grid(d), [0, 1, 50, 99, 100], axis=(0, 1))
    cell_scale = int(model.get('scale', 2))
    model.update(density_q0_01_50_99_100=q, crop_px=[cell_scale*model['w'], cell_scale*model['h']],
                 ar=model['w']/model['h'], nonfinite=0,
                 status='flagged' if model['qa']['flags'] else 'ok')
    if make_sheets:
        pos = _proof(d, model)
        corner = Image.new('RGB', (294, 294), BG)
        size = min(144, *pos.size)
        for i, x in enumerate((0, pos.width-size)):
            for j, y in enumerate((0, pos.height-size)):
                corner.paste(pos.crop((x, y, x+size, y+size)), (150*i, 150*j))
        pos.thumbnail((640, 640), Image.Resampling.LANCZOS)
        return _overlay(cells, model, sites), pos, corner


def _save_jpeg(sheet, path):
    for quality in (94, 91, 88, 85, 80, 74, 64, 54, 42, 30):
        data = io.BytesIO()
        sheet.save(data, format='JPEG', quality=quality, subsampling=0, optimize=True)
        if data.tell() < 3_000_000:
            with _atomic(path) as f:
                f.write(data.getbuffer())
            return
    raise ValueError(f'Cannot fit {path.name} below 3 MB')


def _label(canvas, xy, text, size=15):
    try:
        font = ImageFont.truetype('DejaVuSans.ttf', size)
    except OSError:
        font = ImageFont.load_default()
    ImageDraw.Draw(canvas).text(xy, text, fill='#f1f2f3', font=font)


def _paste(canvas, tile, x, y, w, h):
    im = ImageOps.contain(tile, (w, h), Image.Resampling.LANCZOS)
    canvas.paste(im, (x+(w-im.width)//2, y+(h-im.height)//2))


def _contact(tiles, frames, index, out, name):
    w, h = ((310, 330) if index == 2 else (480, 392))
    cols = min(6 if len(tiles) > 12 else 4, len(tiles))
    sheet = Image.new('RGB', (w*cols, h*((len(tiles)+cols-1)//cols)), BG)
    for i, (s, images) in enumerate(tiles.items()):
        m = frames[s]
        x, y = i % cols*w, i//cols*h
        _paste(sheet, images[index], x+6, y+4, w-12, h-36)
        status = ','.join(m['qa']['flags']) or ('partial' if 'partial' in m else 'pass')
        label = f"{s}  {m['format']}  {m['tilt_deg']:+.2f} deg  {status}"
        if index == 0:
            label += f"  {m['w']}x{m['h']}  {m['crop_ff_ptp_D']:.3f} D"
        _label(sheet, (x+8, y+h-26), label)
    _save_jpeg(sheet, out/'sheets'/name)
    return 'sheets/'+name


def _review(manifest):
    rows = ['# Stage 1', '', f"{manifest['count']} prepared, {len(manifest['failures'])} failed, "
            f"{len(manifest['flagged'])} flagged.", '',
            '| Frame | Format | Crop (px) | Tilt (deg) | Fit | Max RMS (D) | PTP (D) | QA |',
            '|---|---|---|---|---|---|---|---|']
    for s, m in manifest['frames'].items():
        status = ', '.join(m['qa']['flags']) or 'pass'
        if 'partial' in m:
            status += ' (trimmed leader)'
        w, h = m['crop_px']
        rows.append(f"| {s} | {m['format']} | {w}x{h} | {m['tilt_deg']:+.4f} | "
                    f"{m['fit_kind']} | {max(m['rms_rgb']):.5f} | {m['crop_ff_ptp_D']:.5f} | {status} |")
    rows.extend(f"\n- {s} ({err['stage']}) {err['error']}" for s, err in manifest['failures'].items())
    rows.extend(f"\n[{file}]({file})" for file in manifest['sheets'])
    return '\n'.join(rows)+'\n'


def prepare_batch(raw_inputs, out_dir, rolls_path=None, format_hint="auto", workers=8,
                  make_sheets=True, orientations=None):
    """Prepare a directory, one RAW, or paths. The returned manifest includes failures."""
    paths = _inputs(raw_inputs)
    rolls = _rolls(rolls_path, paths)
    out = Path(out_dir)
    scans, frames, sites, failures = {}, {}, {}, {}
    sheets, corners = [], {}

    def run(stage, s, function, *args):
        try:
            return function(*args)
        except Exception as exc:
            failures[s] = dict(stage=stage, error=f'{type(exc).__name__}: {exc}')
            return None

    with ThreadPoolExecutor(max_workers=workers) as pool:
        tasks = {s: pool.submit(run, 'survey', s, _first, p, rolls.get(s, {}),
                                format_hint, orientations or {}) for s, p in paths.items()}
        for s, task in tasks.items():
            pair = task.result()
            if pair is not None:
                scans[s] = pair
        priors, trials = geom.spatial_priors(scans)
        for s, (m, data) in scans.items():
            points = run('calibrate', s, geom.calibrate_frame, m, data, priors, trials[s])
            if points is not None:
                sites[s] = points
        # Bound the lifetime of review rasters to a single page.
        stems = list(sites)
        for start in range(0, len(stems), 24):
            tasks = {s: pool.submit(run, 'density', s, _second, paths[s], scans[s][0],
                                    sites[s], make_sheets) for s in stems[start:start+24]}
            tiles = {}
            for s, task in tasks.items():
                result = task.result()
                if s in failures:
                    del sites[s]
                    continue
                frames[s] = scans[s][0]
                if make_sheets:
                    tiles[s] = result
                    corners[s] = (None, None, result[2])
            if tiles:
                for idx, kind in enumerate(('raw_overlay', 'cropped_upright')):
                    sheets.append(_contact(tiles, frames, idx, out, f'{kind}_{start//24+1}.jpg'))

    def priority(stem):
        m = frames[stem]
        return (bool(m['qa']['flags']), 'partial' in m, 'refinement' in m,
                'perforations' in m, max(m['rms_rgb'])/.016 + m['crop_ff_ptp_D']/geom.MAX_FLAT_D)

    picks = sorted(corners, key=priority, reverse=True)[:24]
    if picks:
        sheets.append(_contact({s: corners[s] for s in picks}, frames, 2, out, 'edge_audit_24.jpg'))
    flagged = [s for s, m in frames.items() if m['qa']['flags']]
    manifest = dict(machine=_machine(), count=len(frames), input_count=len(paths), frames=frames,
                    priors=priors, failures=failures, flagged=flagged, ok=not failures and not flagged,
                    make_sheets=make_sheets, sheets=sheets, edge_audit=picks)
    with _atomic(out/'sites.npz') as stream, zipfile.ZipFile(stream, 'w', zipfile.ZIP_DEFLATED) as archive:
        for s, points in sites.items():
            with archive.open(s+'.npy', 'w') as f:
                np.save(f, points, allow_pickle=False)
    with _atomic(out/'review.md') as f:
        f.write(_review(manifest).encode())
    _json(out/'manifest.json', manifest)
    return load_manifest(out)


def load_manifest(out_dir):
    """Read a portable manifest and resolve its adjacent archive for lazy site loading."""
    out = Path(out_dir)
    result = json.loads((out/'manifest.json').read_text())
    for m in result['frames'].values():
        m['sites_path'] = str((out/'sites.npz').resolve())
    return result


def load_density(raw_path, model, sites=None, scale=None, orient=False):
    """Replay one calibrated crop. Return float32 H x W x 3 optical density."""
    cell_scale = int(model.get('scale', 2))
    if scale is None:
        scale = cell_scale
    if scale not in (1, cell_scale):
        raise ValueError(f'Scale must be 1 or {cell_scale}')
    if scale == cell_scale and sites is None and 'sites_path' in model:
        with np.load(model['sites_path'], allow_pickle=False) as archive:
            sites = archive[f"{model['stem']}.npy"]
    rgb = read_cells(raw_path)[0] if scale == 1 else demosaic_linear(raw_path)
    d = geom.extract_deskewed_density(rgb, model, sites, scale)
    if not np.isfinite(d).all():
        raise ValueError('Non-finite density')
    return _orient(d, model) if orient else d


def export_density(raw_inputs_or_dir, out_dir, dest_dir, stems=None, fmt="npy", scale=None,
                   orient=False, workers=4):
    """Materialize selected successful frames, with a JSON sidecar for each."""
    if fmt not in ('npy', 'tiff32'):
        raise ValueError('Expected npy or tiff32')
    frames = load_manifest(out_dir)['frames']
    paths = _inputs(raw_inputs_or_dir)
    if isinstance(stems, str):
        stems = [s.strip() for s in stems.split(',')]
    selected = list(frames) if stems is None else list(dict.fromkeys(stems))
    if not selected or not set(selected) <= (paths.keys() & frames.keys()):
        raise ValueError('Selection is empty or missing RAWs or prepared frames')

    def save(stem):
        m = frames[stem]
        d = load_density(paths[stem], m, scale=scale, orient=orient)
        path = Path(dest_dir)/(stem+('.npy' if fmt == 'npy' else '.tif'))
        with _atomic(path) as f:
            if fmt == 'npy':
                np.save(f, d, allow_pickle=False)
            else:
                import tifffile
                tifffile.imwrite(f, d, photometric='rgb', compression='deflate', maxworkers=1)
        actual_scale = int(m.get('scale', 2)) if scale is None else scale
        entry = dict(stem=stem, raw=paths[stem].name, file=path.name, dtype=str(d.dtype),
                     shape=list(d.shape), scale=actual_scale, oriented=orient, rotation=m['rotation'],
                     flip_horizontal=m['flip_horizontal'], units='-log10(T)', channels='RGB',
                     tilt_deg=m['applied_deg'], quad_xy=m['quad_xy'], machine=_machine())
        _json(path.parent/f'{stem}.json', entry)
        return entry

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(save, selected))


def check_output(out_dir):
    """Validate persisted geometry, QA, density statistics, site support and review images."""
    out = Path(out_dir)
    manifest = load_manifest(out)
    frames, failures = manifest['frames'], manifest['failures']
    flagged = [s for s, m in frames.items() if m['qa']['flags']]
    if (len(frames) != manifest['count'] or len(frames)+len(failures) != manifest['input_count']
            or frames.keys() & failures.keys() or flagged != manifest['flagged']
            or manifest['ok'] != (not failures and not flagged) or not (out/'review.md').stat().st_size):
        raise ValueError('Inconsistent manifest or review')
    json.dumps(manifest, allow_nan=False)
    with np.load(out/'sites.npz', allow_pickle=False) as archive:
        if set(archive.zip.namelist()) != {f'{s}.npy' for s in frames}:
            raise ValueError('Site keys differ from manifest')
        for s, m in frames.items():
            sites = archive[f'{s}.npy']
            cell_scale = int(m.get('scale', 2))
            q = np.asarray(m['density_q0_01_50_99_100'], float)
            if (sites.shape != (sum(m['blocks'].values()), 2) or len(sites) < 10
                    or not np.isfinite(sites).all() or (sites < 0).any() or (sites >= m['shape']).any()
                    or q.shape != (5, 3) or not np.isfinite(q).all() or (np.diff(q, axis=0) < 0).any()
                    or np.shape(m['coefficients']) != (6, 3) or m['nonfinite'] or min(m['w'], m['h']) < 1
                    or cell_scale not in (2, 3) or m['crop_px'] != [cell_scale*m['w'], cell_scale*m['h']]
                    or max(m['rms_rgb']) > .016
                    or m['crop_ff_ptp_D'] > geom.MAX_FLAT_D):
                raise ValueError(f'Invalid frame {s}')
    sheets = manifest['sheets']
    if frames and manifest['make_sheets']:
        for kind in ('raw_overlay_', 'cropped_upright_', 'edge_audit_24'):
            if not any(Path(file).name.startswith(kind) for file in sheets):
                raise ValueError(f'Missing sheet {kind}')
    for file in sheets:
        if (out/file).stat().st_size >= 3_000_000:
            raise ValueError(f'Oversize sheet {file}')
        with Image.open(out/file) as image:
            image.load()
    return {key: manifest[key] for key in ('ok', 'count', 'failures', 'flagged', 'sheets')}
