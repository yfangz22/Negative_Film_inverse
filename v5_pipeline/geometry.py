"""Gate geometry, film-base calibration and density in unrotated sensor space.

Coordinates start at the top left corner. The first CFA cell centre is
(.5, .5). Positive tilt is clockwise. Rotation for viewing is applied later.
"""
import numpy as np
from scipy import ndimage as ndi

SIDES = ("top", "bottom", "left", "right")
IMAGE, BASE, PAD, HOLDER = range(4)


def _plain(a):
    return np.asarray(a).view(np.ndarray)


def basis(y, x, shape):
    u, v = 2*x/shape[1]-1, 2*y/shape[0]-1
    return np.stack((np.ones_like(u), u, v, u*u, u*v, v*v), -1)


_RATIOS = {'135': 1.505, '645': 1.35, '6x6': 1., '6x7': 1.25, '6x17': 3., '4x5': 1.25}
FORMATS = ('auto', *_RATIOS, '617')
MAX_FLAT_D = .30
_SIGNS = (1, -1, -1, 1)


def _format(ratio, sheet=False):
    aspect = max(ratio, 1/ratio)
    name = min(_RATIOS, key=lambda k: abs(np.log(aspect/_RATIOS[k])))
    if abs(np.log(aspect/_RATIOS[name])) > .07:
        return 'generic'
    return '4x5' if name == '6x7' and sheet else name


def _base_hint(rgb, white, censored):
    """Estimate the bright film plateau without assuming a mask or lamp colour."""
    h, w = rgb.shape[:2]
    pitch = max(2, min(h, w)//380)
    n = max(1, pitch//2)
    patches = rgb[:h//pitch*pitch, :w//pitch*pitch].reshape(h//pitch, pitch, w//pitch, pitch, 3)
    q = patches[:, :n, :, :n].mean((1, 3))
    good = ((q > .003*white) & (q < .985*white)).all(2)
    if censored is not None:
        bad = censored[:h//pitch*pitch, :w//pitch*pitch].reshape(*patches.shape[:4])
        good &= ~bad[:, :n, :, :n].any((1, 3))
    # Look for brightness repeated on opposing rims. A diagonal cut can
    # expose the lamp right across the centre. Either axis may be masked
    # by a holder, and clipped peaks are bounds only, never colour samples.
    levels = []
    for lines in (q, q.swapaxes(0, 1)):
        rim = max(1, len(lines)//5)
        paired = np.minimum(lines[:rim].max(0), lines[-rim:].max(0))
        paired = paired[(paired > .003*white).all(1)]
        # Require support across the strip too. A leader and perforations
        # together can occupy most lines, but only at one end of the strip.
        if len(paired) >= 2:
            ends = [np.median(end, axis=0) for end in np.array_split(paired, 2)]
            levels.append(np.minimum(*ends))
    if levels:
        ceiling = np.max(levels, axis=0)
        rel = q/ceiling
        high = (rel > 1.16).any(2)
        # A hidden rebate can leave only scene peaks. Remove a bright
        # component only if it reaches the exterior or loses the blue mask.
        bare = high & (rel[..., 2] > 1.16*rel[..., 1])
        good &= ~ndi.binary_propagation(bare, mask=high, border_value=1)
    z = np.log10(q[good])
    chroma = z[:, [0, 2]]-z[:, 1:2]
    clear = bool(len(z) and np.ptp(np.percentile(chroma, [15, 85], axis=0), axis=0).max() < .055)
    # On silver film a hole has the base colour. Require a periodic row
    # before discarding isolated bright patches on brightness alone.
    if clear and levels and perforations(rgb, ceiling):
        z = z[~high[good]]
    if len(z) < 32:
        raise ValueError('Insufficient unsaturated film')
    # Scene dye can only reduce the geometric mean transmission.
    light = z.mean(1)
    seed = np.median(z[light >= np.percentile(light, 99.5)], 0)
    return z, dict(base_lrg=float(seed[0]-seed[1]), base_lbg=float(seed[2]-seed[1]),
                   clear_base=clear)


def _plateau(z, hints):
    color = np.array([hints['base_lrg'], hints['base_lbg']])
    match = z[(abs(z[:, [0, 2]]-z[:, 1:2]-color) < .065).all(1)]
    if len(match) < 12:
        raise ValueError('Unresolved film-base chromaticity')
    bright = match[match[:, 1] >= np.percentile(match[:, 1], 99.5)]
    peak = np.median(bright, axis=0)
    # A small exposed corner or edge marking can bias the extreme tail.
    # Shading can lower the plateau but should preserve its chromaticity.
    band = np.median(match[match[:, 1] >= np.percentile(match[:, 1], 90)], axis=0)
    if np.ptp(peak-band) > np.log10(1.095):
        peak = band
    return 10**peak.astype(float)


def classify(rgb, base):
    """Broad log-exposure window for shading. Local uniformity is tested in harvest."""
    q = ndi.uniform_filter(_plain(rgb), (3, 3, 1), output=np.float32)
    q /= np.float32(base)
    r, g, b = np.moveaxis(q, -1, 0)
    mask = np.zeros(g.shape, np.uint8)
    match = (abs(r-g) < .16*g) & (abs(b-g) < .16*g)
    mask[match & (g > .45) & (g < 1.16)] = BASE
    mask[(g >= 1.16) | ((g > .70) & ((r < .72*g) | (b > 1.35*g)))] = PAD
    opaque = g < .025
    seed = np.zeros_like(opaque)
    seed[[0, -1]] = opaque[[0, -1]]
    seed[:, [0, -1]] = opaque[:, [0, -1]]
    mask[ndi.binary_propagation(seed, mask=opaque)] = HOLDER
    return mask


def split_strip(rgb, white, censored=None):
    """Cut across unexposed film between exposures, in original sensor coordinates."""
    h, w = rgb.shape[:2]
    whole = [(0, h, 0, w)]
    pitch = max(1, min(h, w)//512)
    view = survey_grid(rgb, pitch).astype(np.float32)
    bad = None if censored is None else survey_grid(censored, pitch) > 0
    base = _plateau(*_base_hint(view, white, bad))
    labels = classify(view, base)
    film = labels < PAD
    # Half-height crossings of the projections exclude the holder and bare lamp.
    bounds = []
    for axis in (1, 0):
        extent = film.sum(axis)
        inside = np.flatnonzero(extent > extent.max()/2)
        if not len(inside):
            return whole
        bounds.append(slice(inside[0], inside[-1]+1))
    region = tuple(bounds)
    d = np.log10(base/np.maximum(view[region], 1.))
    clear = (labels[region] == BASE) & (np.ptp(d, axis=2) < .04)
    if bad is not None:
        clear &= ~bad[region]
    image = film[region] & ~clear
    # Test both directions. A strip can be shorter than the film is wide.
    for axis in np.argsort(clear.shape)[::-1]:
        cuts = _strip_cuts(*(np.moveaxis(a, axis, 0) for a in (clear, image, d[..., 1])))
        if cuts:
            stops = [0, *(int((bounds[axis].start+c)*pitch) for c in cuts), (h, w)[axis]]
            return [(a, b, 0, w) if axis == 0 else (0, h, a, b)
                    for a, b in zip(stops, stops[1:])]
    return whole


def _strip_cuts(clear, image, density):
    """Find nearly full-width, low-spread chords over the same tilt range as gate_lines."""
    n, width = clear.shape
    shortest = width/max(_RATIOS.values())
    if n < 2*shortest:
        return []
    x = np.linspace(.02*width, .98*width, 128).astype(int)
    y = np.arange(n)[:, None]
    bar = np.zeros(n, bool)
    for slope in np.tan(np.deg2rad(np.linspace(-5, 5, 51))):
        rows = (y+np.rint(slope*(x-width/2)).astype(int)).clip(0, n-1)
        hit = np.flatnonzero(clear[rows, x].mean(1) >= .95)
        if len(hit):
            lo, hi = np.percentile(density[rows[hit], x], [5, 95], axis=1)
            bar[hit[hi-lo < .035]] = True
    # A separator needs a resolved interior and substantial exposed film
    # on both sides. Disconnected traces in the same rebate cannot add frames.
    runs = np.flatnonzero(np.diff(np.r_[False, bar, False])).reshape(-1, 2)
    exposed = image[:, x].mean(1) > .5
    cuts = []
    start = 0
    for a, b in runs:
        if (2 <= b-a < shortest/2 and min(a-start, n-b) >= shortest
                and min(exposed[start:a].sum(), exposed[b:].sum()) >= shortest/2):
            cuts.append((a+b)//2)
            start = b
    return cuts


def views(z):
    z = _plain(z)
    t = z.swapaxes(0, 1)
    return z, z[::-1], t, t[::-1]


def _line(x, y, weight, a, slope, tol):
    """Refine a Hough peak by progressively narrowing orthogonal support."""
    X = np.column_stack([np.ones(len(x)), x])
    for radius in (2.5, 1.5, 1.):
        use = abs(y-a-slope*x) < tol*radius
        if use.sum() < 4 or not np.ptp(x[use]):
            return None
        sw = np.sqrt(weight[use])
        a, slope = np.linalg.lstsq(X[use]*sw[:, None], y[use]*sw, rcond=None)[0]
    error = abs(y-a-slope*x)
    use = error < tol
    if not use.any() or abs(slope) > np.tan(np.deg2rad(5.1)):
        return None
    return dict(depth=float(a), tilt_deg=float(np.degrees(np.arctan(slope))),
                support=int(len(np.unique(x[use]))), votes=float(weight[use].sum()),
                residual=float(np.percentile(error[use], 95)))


def _holder(side, base, index):
    """Fit the first sustained release from an opaque margin, independently of film tilt."""
    n, length = side.shape[:2]
    x = np.linspace(.25*length, .75*length, 129).astype(int)
    band = side[:int(.45*n), x, 1]
    run = max(3, round(.009*n))
    light = ndi.uniform_filter1d(band, max(1, run//6), axis=0) > .016*base[1]
    full = ndi.minimum_filter1d(light, run, axis=0, origin=-(run//2), mode='constant')
    d = full.argmax(0)
    ok = (d > .001*n) & (d < .42*n)
    if ok.sum() < len(x)//3:
        return None
    u = _SIGNS[index]*(x[ok]+.5-length/2)
    # The median of separated chords tolerates a notch or blocked corner.
    k = len(u)//2
    slope = np.median((d[ok][-k:]-d[ok][:k])/(u[-k:]-u[:k]))
    a = np.median(d[ok]-slope*u)
    line = _line(u, d[ok], np.ones(len(u)), a, slope, max(2, .003*n))
    return line if line and 0 < line['depth'] < .42*n and line['support'] >= 32 else None


def opening(rgb, base):
    """Top, bottom, left and right holder depths through the sensor centre."""
    return [e['depth'] if e else 0. for e in _holders(rgb, base)]


def _holders(rgb, base):
    return [_holder(side, base, i) for i, side in enumerate(views(rgb))]


def gate_lines(side, base, index, margins, size):
    """Vote for coherent inward steps from locally bright, film-coloured strips."""
    n, length = side.shape[:2]
    span = length-sum(margins)
    extent = int(.45*n)
    unit = min(n, length)
    half = max(1, round(.0019*unit))
    step = max(1, round(.00095*unit))
    x = (margins[0]+np.linspace(.09, .91, 128)*span).astype(int)
    q = np.stack([side[:extent, a-half:a+half].mean(1) for a in x])
    rel = ndi.gaussian_filter1d(q/np.float32(base), max(.65, .4*step), axis=1)
    g = rel[..., 1]
    near = (g > .44) & (g < 1.18) & (np.ptp(rel, axis=2) < .15*g)
    drop = g[:, :-2*step]-g[:, 2*step:]
    peak = drop == ndi.maximum_filter1d(drop, 4*step+1, axis=1)
    i, j = np.where(peak & (drop > .014) & near[:, :-2*step])
    outer, inner = np.maximum(j-2*step, 0), np.minimum(j+4*step, extent-1)
    # The outer flank may already be falling on a soft gate. Reject rises
    # from holder shadow, but keep a monotone fall into the image.
    valid = (near[i, outer] & (g[i, inner] > .006) & (g[i, outer]-g[i, inner] > .012)
             & (g[i, j]-g[i, outer] < .07) & ((g[i, outer] > .72) | (drop[i, j] > .07)))
    # Suppress scene lines before voting if they would push a measured
    # frame span off the opposite end of the sensor.
    if size:
        valid &= j+step < n-size
    i, j = i[valid], j[valid]
    u = (x[i]-length/2)*_SIGNS[index]
    depth = j+step+.5
    weight = np.minimum(1., drop[i, j]/.09)
    tol = max(1.75, .0013*unit)
    lines = []
    for _ in range(3):
        if len(u) < 10:
            break
        best = (0., 0., 0.)
        for slope in np.tan(np.deg2rad(np.linspace(-5, 5, 51))):
            bins = np.rint((depth-slope*u)/tol).astype(int)
            hist = np.bincount(bins.clip(0), weight, minlength=4)
            score = np.convolve(hist, [.5, 1., .5], 'same')
            k = score[1:].argmax()+1
            best = max(best, (score[k], k*tol, slope))
        score, a, slope = best
        if score < 5:
            break
        line = _line(u, depth, weight, a, slope, tol)
        if line:
            a, slope = line['depth'], np.tan(np.deg2rad(line['tilt_deg']))
            use = abs(depth-a-slope*u) < tol
            if line['support'] >= 10 and np.ptp(u[use]) > .14*span:
                # Project the supporting pixels onto the perpendicular axis.
                # Ignore isolated votes beyond either end of the gate.
                along = _SIGNS[index]*(u[use]+slope*(depth[use]-n/2))
                ends = np.sort(along)
                line['ends'] = (length/2+ends[2], length/2-ends[-3])
                lines.append(line)
        keep = abs(depth-a-slope*u) > 3*tol
        if score > 85:
            # Even a full-width scene line can have a weaker gate outside it.
            # Ignore secondary steps inside the two-guard crop margin.
            keep &= depth < a+slope*u-.01*unit
        u, depth, weight = u[keep], depth[keep], weight[keep]
    return lines


def perforations(rgb, base):
    """A row of separated bright lips supplies an independent strip direction."""
    for index, side in enumerate(views(rgb)):
        n, length = side.shape[:2]
        edge = side[:int(.14*n)]
        hot = (edge[..., 1] > 1.65*base[1]) & (edge[..., 2] > 1.65*base[2])
        end = np.where(hot.any(0), len(hot)-hot[::-1].argmax(0), 0)
        runs = np.flatnonzero(np.diff(np.r_[False, end > 0, False])).reshape(-1, 2)
        lips = [((a+b-length)/2, np.median(end[a+(b-a)//5:b-(b-a)//5]))
                for a, b in runs if .016*length < b-a < .075*length]
        if len(lips) >= 4:
            x, y = np.asarray(lips).T
            slope, a = np.polyfit(x, y, 1)
            if (np.ptp(x) > .35*length and max(abs(y-a-slope*x)) < .003*n
                    and max(y) < len(hot) and abs(slope) < .09):
                pitch = float(np.median(np.diff(x))*np.hypot(1, slope))
                if pitch*24/4.75 >= .98*n or pitch*36/4.75 >= 1.05*length:
                    continue
                return dict(side=index, depth=float(a), count=len(x), pitch=pitch,
                            tilt_deg=float(np.degrees(np.arctan(slope))*_SIGNS[index]))
    return None


def rotation(deg):
    a = np.deg2rad(deg)
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def quad(cx, cy, w, h, angle):
    corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * [w/2, h/2]
    return corners @ rotation(angle).T + [cx, cy]


def _orient_nominal(nominal, expected, portrait):
    if nominal[0] != nominal[1] and (nominal[0] > nominal[1]) != portrait:
        nominal[:] = nominal[::-1]
        expected['med_h'], expected['med_w'] = expected['med_w'], expected['med_h']
        expected['ratio'] = 1/expected['ratio']


def _gate_limits(lines, rows, lengths, aperture, fmt, guard, limits):
    """Bound disputed corners by the extent of the perpendicular gates."""
    depth = np.array([e['depth'] if e else lip for e, lip in zip(lines, aperture)])
    spans = lengths[::2]-depth.reshape(2, 2).sum(1)
    aspect = max(spans)/min(spans)
    ratio = _RATIOS.get(fmt)
    if all(lines) and ratio and abs(np.log(aspect/ratio)) <= .07:
        return  # Adjacent exposures can share a long edge.
    for axis, j in ((0, 2), (2, 0)):
        cross = lines[j:j+2]
        # A perpendicular line without measured endpoints cannot bound a corner.
        if not all(e and e['support'] >= 26 and 'ends' in e for e in cross):
            continue
        # Dispute only the deeper margin. A lone unmasked separator is
        # the only evidence for which exposure to keep on a continuous strip.
        i = max((axis, axis+1), key=lambda k: depth[k]-aperture[k])
        edge, other = lines[i], lines[i ^ 1]
        if not edge or not (other or aperture[i]) or limits[i ^ 1] < lengths[i]:
            continue
        bound = max(e['ends'][i % 2] for e in cross)+guard
        # Neighbouring exposures can align on both sides of a strip.
        # Keep a strong separator unless there is an exterior alternative.
        if other and edge['votes'] > 85 and not any(e['depth'] <= bound for e in rows[i]):
            continue
        # At Dmin even the perpendicular edges can disappear. The long
        # gate still sets the minimum short span between two holder lips.
        if depth[i] <= bound and other and aperture[i] and aperture[i ^ 1] and spans[i//2] < spans[j//2]:
            opening = lengths[::2]-aperture.reshape(2, 2).sum(1)
            scale = ratio or _RATIOS.get(_format(opening[1]/opening[0]))
            if scale and aspect > scale*np.exp(.07):
                bound = min(bound, lengths[i]-depth[i ^ 1]-spans[j//2]/scale)
        if edge['depth'] > bound:
            limits[i] = min(limits[i], bound)


def consensus(candidates, shape, expected, holders, holes, nominal):
    """One vote per side. A holder can bound an axis without dictating the film tilt."""
    lengths = np.repeat(shape, 2)
    aperture = np.array([e['depth'] if e else 0. for e in holders])
    guard = .005*min(shape)
    min_votes = 12
    rows = []
    for i, row in enumerate(candidates):
        rows.append([e for e in row if e['support'] >= 14 and e['depth'] > max(guard/2, aperture[i])
                     and (e['support'] >= 26 or e['votes'] >= min_votes)])

    def weight(e, a):
        return min(e['votes'], e['support'])/(1+((e['tilt_deg']-a)/.4)**2)

    angles = [e['tilt_deg'] for row in rows for e in row]
    if holes:
        angles.append(holes['tilt_deg'])
    if not angles:
        angles = [e['tilt_deg'] for e in holders if e]
    if not angles:
        raise ValueError('No coherent rebate or holder edges')
    a = max(angles, key=lambda v: sum(max((weight(e, v) for e in row), default=0) for row in rows))
    limits = lengths.astype(float)
    for _ in range(4):
        lines = [max((e for e in row if e['depth'] <= limit and abs(e['tilt_deg']-a) < .95),
                     key=lambda e: weight(e, a), default=None) for row, limit in zip(rows, limits)]
        if all(lines) and not nominal.any():
            # A scene step can get many local votes when the holder hides
            # the rebate. Check support at the common tilt. If three edges
            # agree, compare the fourth and the lip over the measured span.
            votes = [weight(e, a) for e in lines]
            i = int(np.argmin(votes))
            if holders[i] and votes[i] < min_votes <= sorted(votes)[1]:
                j = 2 if i < 2 else 0
                radius = (lengths[j]-lines[j]['depth']-lines[j+1]['depth'])/2
                drift = [radius*abs(np.tan(np.deg2rad(e['tilt_deg']-a)))
                         for e in (holders[i], lines[i])]
                if drift[0] <= guard < drift[1]:
                    lines[i] = None
        if not nominal.any():
            _gate_limits(lines, rows, lengths, aperture, expected.get('format'), guard, limits)
        if all(e and e['support'] >= 26 for e in lines):
            # Matching long to long minimizes the squared error of both spans.
            if nominal.all() and not holes:
                h, w = np.array(shape)-np.array([e['depth'] for e in lines]).reshape(2, 2).sum(1)
                _orient_nominal(nominal, expected, h > w)
        else:
            for i in (0, 2):
                p, q = lines[i:i+2]
                if p and q and nominal[i//2]:
                    span = (lengths[i]-p['depth']-q['depth'])*np.cos(np.deg2rad(a))
                    if abs(span-nominal[i//2]) > .04*nominal[i//2]:
                        lines[i+int(weight(q, a) < weight(p, a))] = None
        used = [e for e in lines if e]
        if used:
            a = np.average([e['tilt_deg'] for e in used], weights=[weight(e, a) for e in used])
        if holes and sum(e['votes'] for e in used) < 60:
            a = holes['tilt_deg']
    tilt = round(float(np.clip(a, -5, 5)), 4)
    cosine = np.cos(np.deg2rad(tilt))
    d = np.array([(e['depth']-n/2)*cosine if e else np.nan for n, e in zip(lengths, lines)])
    available = (np.array(shape)-aperture.reshape(2, 2).sum(1))*cosine
    spans = -d.reshape(2, 2).sum(1)
    estimate = np.where(np.isfinite(spans), spans, available)
    for j, i in enumerate((0, 2)):
        if not np.isfinite(spans[j]) and any(lines[i:i+2]):
            missing = i+int(bool(lines[i]))
            if holders[missing] or (holders[missing ^ 1] and limits[missing] < lengths[i]):
                # The opposite measured gate excludes any adjacent exposure
                # that shares the opening. Use this same span for format and crop.
                estimate[j] = (lengths[i]-aperture[missing]-lines[missing ^ 1]['depth'])*cosine
            elif not any(holders[i:i+2]):
                opposite = lines[missing ^ 1]['depth']
                # If centring would cut a measured edge, estimate halfway
                # between its last support and the sensor boundary.
                margin = opposite if opposite <= limits[missing] else limits[missing]/2
                estimate[j] = (lengths[i]-opposite-margin)*cosine
    measured = estimate[1]/estimate[0]
    name = expected.get('format', 'auto')
    if name == 'auto':
        # With a missing span the gate and opening give two scale estimates.
        # Average in log-aspect only for an enclosed aperture or an isolated
        # end (e.g. a torn strip). Never turn this estimate into perforations.
        weak = any(not e or e['support'] < 26 for e in lines)
        aspect = measured
        if (weak and all(holders)) or len(used) == 1:
            aspect = np.sqrt(measured*available[1]/available[0])
        expected['classification_ratio'] = aspect
        name = '135' if holes else _format(aspect, all(holders))
    ratio = _RATIOS.get(name, max(measured, 1/measured))
    if measured < 1:
        ratio = 1/ratio
    ratio = expected.get('ratio', ratio)
    # Preserve measured spans. Only fill missing sides from independent evidence.
    for j, i in enumerate((0, 2)):
        if np.isfinite(spans[j]):
            continue
        size = nominal[j] or estimate[1-j]*(ratio if j else 1/ratio)
        spans[j] = min(size, available[j])
        disputed = any(limits[i:i+2] < lengths[i:i+2])
        if not any(lines[i:i+2]):
            if all(holders[i:i+2]) and disputed:
                spans[j] = available[j]
            mid = (aperture[i]-aperture[i+1])*cosine/2
            d[i:i+2] = [mid-spans[j]/2, -mid-spans[j]/2]
            if holes and holes['side']//2 == j:
                lip = holes['side']
                d[lip] = max(d[lip], (holes['clearance']-lengths[i]/2)*cosine)
                d[lip ^ 1] = -spans[j]-d[lip]
        else:
            missing = i+int(bool(lines[i]))
            if not nominal[j] and holders[missing] and not disputed:
                spans[j] = estimate[j]
            d[missing] = -spans[j]-d[missing ^ 1]
    expected.update(format=name, ratio=ratio, measured_ratio=measured)
    expected.setdefault('med_h', round(spans[0]-3*guard))
    expected.setdefault('med_w', round(spans[1]-3*guard))
    return tilt, lines, d


def locate(rgb, white, expected, censored=None, cell_scale=2):
    if cell_scale not in (1, 2, 3):
        raise ValueError('Unsupported CFA cell scale')
    shape = h, w = rgb.shape[:2]
    z, hints = _base_hint(rgb, white, censored)
    expected = {**hints, **expected}
    if 'med_crop' in expected:
        t, b, l, r = expected['med_crop']
        expected.update(med_h=b-t, med_w=r-l)
    if 'med_w' in expected:
        expected.setdefault('ratio', expected['med_w']/expected['med_h'])
    if expected.get('format') == '617':
        expected['format'] = '6x17'
    if expected.get('format', 'auto') not in FORMATS+('generic',):
        raise ValueError(f"Unknown format {expected['format']}")
    base = _plateau(z, expected)
    holders = _holders(rgb, base)
    aperture = [e['depth'] if e else 0. for e in holders]
    holes = perforations(rgb, base) if expected.get('format', 'auto') in ('auto', '135') else None
    nominal = np.array([expected.get('med_h', 0), expected.get('med_w', 0)], float)
    if nominal.all():
        nominal += .015*min(shape)
        if holes:
            _orient_nominal(nominal, expected, holes['side'] >= 2)
    elif holes:
        nominal[holes['side']//2] = holes['pitch']*24/4.75
        nominal[1-holes['side']//2] = holes['pitch']*36/4.75
    required = np.repeat(nominal, 2) if holes else np.full(4, min(nominal))
    if holes:
        # In a thin exposure a scene line may fit the sensor but project
        # the opposite edge across the measured perforations.
        holes['clearance'] = holes['depth']+.08*holes['pitch']
        required[holes['side'] ^ 1] += holes['clearance']
    candidates = [gate_lines(v, base, i, aperture[2:] if i < 2 else aperture[:2], required[i])
                  for i, v in enumerate(views(rgb))]
    tilt, lines, gate = consensus(candidates, shape, expected, holders, holes, nominal)
    rot = rotation(tilt)
    depths = gate.copy()
    guard = max(2., .005*min(h, w))
    # Intersect the rotated gate with each measured lip and the sensor. A line's
    # extreme over a rectangular crop always occurs at one of the two endpoints.
    for i, n in enumerate((h, h, w, w)):
        j = 2 if i < 2 else 0
        ends = _SIGNS[i]*np.array([gate[j], -gate[j+1]])
        for edge, margin in ((lines[i], guard), (holders[i], 1.5*guard), (dict(depth=0., tilt_deg=0.), 2)):
            if not edge:
                continue
            a = edge['tilt_deg']
            da = np.deg2rad(a-tilt)
            offset = (edge['depth']-n/2)*np.cos(np.deg2rad(a))
            depths[i] = max(depths[i], offset/np.cos(da)+(ends*np.tan(da)).max()+margin)
        if not lines[i]:
            depths[i] = max(depths[i], gate[i]+2*guard)
    t, b, l, r = depths
    width, height = int(np.floor(-l-r)), int(np.floor(-t-b))
    if min(width, height) < max(16, .04*min(shape)):
        raise ValueError('Insufficient usable gate area')
    cx, cy = rot @ np.array([(l-r)/2, (t-b)/2]) + [w/2, h/2]
    if not tilt:
        cx = round(cx-width/2)+width/2
        cy = round(cy-height/2)+height/2
    counts = [1, 1, 1] if cell_scale == 1 else ([1, 2, 1] if cell_scale == 2 else [2, 5, 2])
    model = dict(shape=list(shape), scale=cell_scale, cx=cx, cy=cy, w=width, h=height,
                 tilt_deg=tilt, applied_deg=tilt, quad_xy=quad(cx, cy, width, height, tilt),
                 gate_depths=gate, lines=dict(zip(SIDES, lines)), insets=depths-gate,
                 aperture_tb=aperture[:2], aperture=dict(zip(SIDES, aperture)),
                 holder_lines=dict(zip(SIDES, holders)), plateau_dn=base,
                 expected_crop=expected, format=expected['format'], bw=expected['clear_base'],
                 wide_search=True, cfa_counts=counts, counts=counts,
                 survey=8, survey_pitch_px=8*cell_scale)
    if holes:
        model['perforations'] = holes
    return model


def infer_expected(rgb, white, format_hint="auto"):
    """Infer orientation and dimensions from the same four-side fit used by survey."""
    hint = format_hint if isinstance(format_hint, dict) else dict(format=format_hint)
    return locate(_plain(rgb), white, hint)['expected_crop']


def harvest(rgb, white, labels, model, censored=None):
    """Follow contiguous, uniform rebate patches outward. Never cross a gap."""
    unit = min(model['shape'])
    radius = max(2, round(.0016*unit))
    guard = max(4, radius+round(.0006*unit))
    blocks = _patches(rgb, white, labels, model, censored, radius, guard)
    if len(blocks) < 12:
        # A thin strip may only fit a small patch. Require a complete
        # uncensored BASE window, including the surrounding guard.
        blocks = _patches(rgb, white, labels, model, censored, 2, 3, narrow=True)
    if len(blocks) < 12:
        raise ValueError(f'Insufficient visible uncensored rebate ({len(blocks)} clean blocks)')
    return np.asarray(blocks)


def _patches(rgb, white, labels, model, censored, radius, guard, narrow=False):
    h, w = model['shape']
    unit = min(h, w)
    model['patch_radius'] = radius
    ref = np.asarray(model['plateau_dn'])
    theta = model['tilt_deg']
    gate = model['gate_depths']
    t, b, l, r = gate
    blocks = []
    for i, name in enumerate(SIDES):
        line = model['lines'][name]
        if not line:
            continue
        a, z = (l, -r) if i < 2 else (t, -b)
        pos = np.arange(a+.02*unit, z-.02*unit, 4*radius)
        dy = np.tan(np.deg2rad(line['tilt_deg']-theta))*_SIGNS[i]
        previous = np.full((len(pos), 3), np.nan)
        for offset in range(guard+radius, max(guard+radius+1, round(.02*unit)), 2*radius):
            if not len(pos):
                break
            depth = (gate[i]+dy*pos-offset)*(-1)**i
            xy = np.stack([pos, depth] if i < 2 else [depth, pos], 1)
            x, y = np.rint(xy @ rotation(theta).T + [w/2, h/2]).astype(int).T
            ok = (x >= guard) & (x <= w-guard) & (y >= guard) & (y <= h-guard)
            u = x.clip(guard, w-guard)[:, None, None]+np.arange(-guard, guard)
            v = y.clip(guard, h-guard)[:, None, None]+np.arange(-guard, guard)[:, None]
            region = labels[v, u]
            ok &= ~(region >= PAD).any((1, 2))
            if censored is not None:
                ok &= ~censored[v, u].any((1, 2))
            window = rgb[v, u]
            ok &= ((window > 1) & (window < .985*white)).all((1, 2, 3))
            retry = False
            if not narrow and offset == guard+radius:
                # Only a clear outward path rising into the base can straddle a soft gate.
                edge = views(np.moveaxis(region, 0, -1))[i]
                green = views(np.moveaxis(window[..., 1], 0, -1))[i]
                retry = ok & (edge[0] == BASE).all(0) & (green[0].mean(0) > green[-1].mean(0))
            ok &= (region == BASE).all((1, 2))
            s = slice(guard-radius, guard+radius)
            patch = window[:, s, s].reshape(len(x), -1, 3)
            med = np.median(patch, axis=1)
            rel = med/ref
            ok &= (np.ptp(rel, axis=1) < .095*rel[:, 1]) & (rel[:, 1] > .46) & (rel[:, 1] < 1.13)
            # A narrow gap can end inside the guard but outside the median patch.
            q10, q90 = np.percentile(window[..., 1], [10, 90], axis=(1, 2))
            ok &= q90-q10 < .22*med[:, 1]
            ok &= np.isnan(previous[:, 0]) | (abs(med-previous) < .09*previous).all(1)
            blocks.extend(np.column_stack([y[ok], x[ok], np.full(ok.sum(), i), med[ok]]))
            previous[ok] = med[ok]
            keep = ok | retry
            pos, previous = pos[keep], previous[keep]
    return blocks


def survey_frame(rgb, white, expected_crop=None, format_hint="auto", censored=None, cell_scale=2):
    """Return a provisional crop model and ordered film-base samples."""
    rgb = _plain(rgb)
    hints = dict(expected_crop or {})
    if format_hint != 'auto':
        hints['format'] = format_hint
    model = locate(rgb, white, hints, censored, cell_scale)
    labels = classify(rgb, model['plateau_dn'])
    model['class_counts'] = dict(zip(('image', 'base_candidate', 'pad', 'holder'),
                                    np.bincount(labels.ravel(), minlength=4).tolist()))
    return model, harvest(rgb, white, labels, model, censored)


def surface_range(model, beta):
    """Exact channelwise extrema of the quadratic on the continuous quad."""
    x, y = np.asarray(model['quad_xy']).T
    uv = basis(y, x, model['shape'])[:, 1:3]
    axes = np.stack([uv[1]-uv[0], uv[3]-uv[0]], axis=1)
    result = []
    for c in beta.T:
        H = np.array([[2*c[3], c[4]], [c[4], 2*c[5]]])
        pts = list(uv)
        for p, q in zip(uv, np.roll(uv, -1, axis=0)):
            vec = q-p
            curvature = vec @ H @ vec
            if abs(curvature) > 1e-15:
                t = -(vec @ (H@p+c[1:3]))/curvature
                if 0 < t < 1:
                    pts.append(p+t*vec)
        if abs(np.linalg.det(H)) > 1e-15:
            root = np.linalg.solve(H, -c[1:3])
            st = np.linalg.solve(axes, root-uv[0])
            if ((0 < st) & (st < 1)).all():
                pts.append(root)
        p = np.array(pts)
        result.append(np.ptp(p@c[1:3]+.5*np.sum((p@H)*p, 1)))
    return np.array(result)


def coverage(blocks, X):
    sides = np.bincount(blocks[:, 2].astype(int), minlength=4)
    return dict(blocks=dict(zip(SIDES, sides.tolist())),
                u_span=np.ptp(X[:, 1]), v_span=np.ptp(X[:, 2]),
                condition=_condition(X) if np.linalg.matrix_rank(X) == 6 else None)


def _condition(X):
    # Test independence, not the absolute size of v² on a narrow panorama.
    return float(np.linalg.cond(X/np.maximum(np.linalg.norm(X, axis=0), 1e-12)))


def balanced(cov, count):
    return (sum(n >= count for n in cov['blocks'].values()) >= 3
            and cov['condition'] is not None and cov['condition'] <= 60)


def trial_fit(model, data):
    """Only attempt a six-term solution with distributed spatial support."""
    X = basis(*data[:, :2].T, model['shape'])
    if not balanced(coverage(data, X), 10):
        return None
    z = np.log10(data[:, 3:])
    weights = np.ones(len(data))
    for _ in range(9):
        sw = np.sqrt(weights[:, None])
        if _condition(X*sw) > 60:
            return None
        beta = np.linalg.lstsq(X*sw, z*sw, rcond=None)[0]
        res = z-X@beta
        mad = np.median(abs(res[weights > 0]), axis=0)*1.4826
        sigma = np.clip(mad, .0015, .006)
        weights = np.maximum(0., 1-(np.max(abs(res)/sigma, axis=1)/4.685)**2)**2
        if (weights > 0).sum() < 30:
            return None
    keep = weights > 0
    cov = coverage(data[keep], X[keep])
    rms = np.sqrt(np.mean(res[keep]**2, axis=0))
    if not balanced(cov, 10) or max(rms) > .013 or keep.mean() < .5:
        return None
    if max(surface_range(model, beta)) > MAX_FLAT_D:
        return None
    return beta, keep, cov


def _session(model):
    session = model.get('session')
    return str(session) if session is not None and session != '' else None


def _pooled(scans, keys, centre):
    """Fit only spatial differences. A separate intercept absorbs each exposure."""
    rows = {}
    for k in keys:
        model, data = scans[k]
        X = basis(*data[:, :2].T, model['shape'])[:, 1:]
        z = np.log10(data[:, 3:])-X@centre
        residual = abs(z-np.median(z, 0))
        keep = (residual < np.maximum(.025, 5*np.median(residual, 0))).all(1)
        if keep.sum() >= 50:
            v = np.column_stack([X, z])[keep]
            rows[k] = v-v.mean(0)
    if not rows:
        return centre, []
    data = np.vstack(list(rows.values()))
    X, z = data[:, :5], data[:, 5:]
    # An opposing pair cannot resolve two independent curvatures. In the
    # absence of a full prior tie them by physical distance on the sensor.
    h, w = scans[next(iter(rows))][0]['shape']
    if not centre.any() and all(tuple(scans[k][0]['shape']) == (h, w) for k in rows):
        radial = np.eye(5, 3)
        radial[4, 2] = (h/w)**2
        A = X@radial
        # Drop unsupported directions without shrinking the measurable
        # curvature on a short edge toward zero.
        scale = np.linalg.norm(A, axis=0)
        active = scale/np.sqrt(len(A)) > 1e-3
        fit = np.linalg.lstsq(A[:, active]/scale[active], z, rcond=.02)[0]
        shift = radial[:, active] @ (fit/scale[active, None])
    else:
        shift = np.linalg.solve(X.T@X+50*np.eye(5), X.T@z)
    return centre+shift, list(rows)


def _supported(model, cov):
    extent = np.ptp(model['quad_xy'], axis=0)/np.array(model['shape'][::-1])
    return balanced(cov, 12) and (np.array([cov['u_span'], cov['v_span']]) >= 1.3*extent).all()


def _accept(model, trial, prior):
    coef, keep, cov = trial
    delta = max(surface_range(model, np.vstack([np.zeros(3), coef[1:]-prior])))
    strong = cov['condition'] < 15 and keep.mean() > .75
    return _supported(model, cov) and (delta <= .045 or strong), delta


def spatial_priors(scans):
    """Assign each frame a prior in its acquisition and optional explicit session."""
    trials = {k: trial_fit(*v) for k, v in scans.items()}
    groups, report = {}, {}
    for k, (m, _) in scans.items():
        exif = m.get('exif', {})
        m['session'] = _session(m)
        signature = (tuple(m['shape']), exif.get('camera', m.get('camera')),
                     exif.get('lens', m.get('lens')), m.get('scanner'), m['session'], m.get('strip_index'))
        groups.setdefault(signature, []).append(k)
    for i, ((shape, camera, lens, scanner, session, _), members) in enumerate(groups.items()):
        acquisition = dict(shape=shape, camera=camera, lens=lens, scanner=scanner)
        root = f'session:{i}:{session}' if session is not None else f'global:{i}'
        pools = {root: members}
        if session is None:
            for k in members:
                date = scans[k][0].get('date') or 'undated'
                pools.setdefault(f'date:{i}:{date}', []).append(k)
        donors = {k for k in members if trials[k] is not None and _supported(scans[k][0], trials[k][2])}
        while True:
            priors = {}
            for key, group in pools.items():
                dated = key != root
                if dated and len(group) < 5:
                    continue
                # Limit extrapolated coefficients only when sharing the full quadratic.
                keys = [k for k in group if k in donors and np.max(abs(trials[k][0][1:])) <= MAX_FLAT_D]
                if len(keys) >= (5 if dated or session is not None else 1):
                    centre = np.median([trials[k][0][1:] for k in keys], axis=0)
                    source = 'six_term_median'
                else:
                    base = priors[root]['median'] if dated else np.zeros((5, 3))
                    partial = [k for k in group if (trials[k] is None or k in donors)
                               and (not dated or len(scans[k][1]) >= 100)]
                    centre, keys = _pooled(scans, partial, base)
                    if dated and len(keys) < 5:
                        continue
                    source = ('pooled_date_ridge' if dated else 'pooled') if keys else 'flat'
                priors[key] = dict(acquisition=acquisition, n=len(keys), stems=keys, median=centre, source=source)
                for k in group:
                    scans[k][0]['prior_key'] = key
            # A marginal trial can fail the deviation test against its group.
            # Remove it from both the median and pooled fit before falling back.
            rejected = {k for k in donors if not _accept(scans[k][0], trials[k],
                        priors[scans[k][0]['prior_key']]['median'])[0]}
            if not rejected:
                break
            donors -= rejected
        report.update(priors)
    return report, trials


def calibrate_frame(model, blocks, priors, trial=None):
    """Choose an admissible six-term fit or fix *all* five shape terms."""
    X = basis(*blocks[:, :2].T, model['shape'])
    z = np.log10(blocks[:, 3:])
    prior = np.asarray(priors[model['prior_key']]['median'])
    kind = 'prior'
    deviation = None
    if trial is not None:
        coef, keep, cov = trial
        accepted, deviation = _accept(model, trial, prior)
        kind = 'six_term' if accepted else 'prior'
    if kind == 'prior':
        levels = z-X[:, 1:]@prior
        centre = np.median(levels, 0)
        for _ in range(5):
            res = levels-centre
            mad = 1.4826*np.median(abs(res), 0)
            keep = (abs(res) < np.clip(3.5*mad, .009, .020)).all(1)
            if keep.sum() < 10:
                raise ValueError(f'Insufficient common base ({keep.sum()} inliers)')
            centre = np.median(levels[keep], 0)
        coef = np.vstack([centre, prior])
        cov = coverage(blocks[keep], X[keep])
    spread = surface_range(model, coef)
    rms = np.sqrt(np.mean((z[keep]-X[keep]@coef)**2, axis=0))
    model.update(**cov, fit_kind=kind, candidates=len(blocks),
                 coefficients=coef, base_center_dn=10**coef[0], rms_rgb=rms,
                 trial_shape_delta_D=deviation, crop_ff_ptp_rgb_D=spread, crop_ff_ptp_D=max(spread))
    if not np.isfinite(coef).all() or max(rms) > .016 or max(spread) > MAX_FLAT_D:
        raise ValueError(f'Unsafe spatial fit: rms={rms}, range={spread}')
    model['lrg'], model['lbg'] = coef[0, [0, 2]]-coef[0, 1]
    return blocks[keep, :2].copy()


def extract_deskewed_density(rgb, model, sites=None, scale=None):
    """Flat-field in sensor coordinates, resample T once, then take -log10."""
    rgb = _plain(rgb)
    h, w = model['shape']
    cell_scale = int(model.get('scale', 2))
    if scale is None:
        scale = rgb.shape[0]//h
    if cell_scale not in (1, 2, 3) or scale not in (1, cell_scale) or rgb.shape != (scale*h, scale*w, 3):
        raise ValueError('Incompatible cell or demosaic geometry')
    s = int(scale)
    beta = np.array(model['coefficients'], np.float32)
    floor = np.ones(3, np.float32)
    if cell_scale == 1:
        model['demosaic_gain_rgb'] = [1., 1., 1.]
    elif s == cell_scale and cell_scale > 1:
        if sites is None or not len(sites):
            raise ValueError('Full-resolution calibration requires clean cell sites')
        sites = np.asarray(sites, float)
        y, x = np.clip((s*sites).astype(int), s, [s*h-s, s*w-s]).T
        patches = np.stack([rgb[y+i, x+j] for i in range(-s, s) for j in range(-s, s)])
        valid = ((patches > 0) & (patches < .985*65535)).all((0, 2))
        if not valid.any():
            raise ValueError('No uncensored demosaic gain patches')
        vals = np.median(patches[:, valid], 0).astype(float)
        gain = np.median(np.log10(vals)-basis(*sites[valid].T, (h, w))@beta, 0)
        beta[0] += gain
        model['demosaic_gain_rgb'] = 10**gain
        floor = np.float32(model['demosaic_gain_rgb'])
    size = s*model['h'], s*model['w']
    output = np.empty((*size, 3), np.float32)
    angle = model['applied_deg']
    centre = np.array([model['cy'], model['cx']])*s
    if angle:
        corners = quad(model['cx'], model['cy'], model['w'], model['h'], angle)*s
        l, t = np.maximum(np.floor(corners.min(0)).astype(int)-4, 0)
        r, b = np.minimum(np.ceil(corners.max(0)).astype(int)+4, [s*w, s*h])
        matrix = rotation(angle)[::-1, ::-1]
        offset = centre-.5-[t, l]-matrix@((np.array(size)-1)/2)
    else:
        t, l = np.rint(centre-np.array(size)/2).astype(int)
        b, r = t+size[0], l+size[1]
    if t < 0 or l < 0 or b > s*h or r > s*w:
        raise ValueError('Crop outside sensor')
    u = (np.arange(l, r, dtype=np.float32)+.5)*(2/(s*w))-1
    v = ((np.arange(t, b, dtype=np.float32)+.5)*(2/(s*h))-1)[:, None]
    buffer = np.empty((b-t, r-l), np.float32) if angle else None
    for c in range(3):
        k = beta[:, c]
        row = k[0]+u*(k[1]+u*k[3])
        cross = k[2]+u*k[4]
        trans = buffer if angle else output[..., c]
        for i in range(0, b-t, 128):
            j = min(i+128, b-t)
            y = v[i:j]
            field = row+y*(cross+y*k[5])
            np.power(np.float32(10), field, out=field)
            np.maximum(rgb[t+i:t+j, l:r, c], floor[c], out=trans[i:j])
            np.divide(trans[i:j], field, out=trans[i:j])
        np.clip(trans, 1e-5, 2., out=trans)
        if angle:
            ndi.affine_transform(trans, matrix, offset=offset, output=output[..., c],
                                 order=1, mode='constant', cval=np.nan, prefilter=False)
    np.clip(output, 1e-5, 2., out=output)
    np.log10(output, out=output)
    np.negative(output, out=output)
    return output


def survey_grid(d_cell, pitch=8):
    """Average complete blocks in float64, discarding trailing cells only."""
    if not isinstance(pitch, (int, np.integer)) or pitch < 1:
        raise ValueError('Expected a positive integer cell pitch')
    h, w = np.array(d_cell.shape[:2])//pitch
    blocks = d_cell[:pitch*h, :pitch*w].reshape(h, pitch, w, pitch, *d_cell.shape[2:])
    return blocks.mean((1, 3), dtype=np.float64)


def align_mask(mask, model, scale=1, order=1, cval=1.0):
    """Align a sensor plane. Any positive bilinear weight counts as censored."""
    src = np.asarray(mask)
    h, w = model['shape']
    cell_scale = int(model.get('scale', 2))
    if cell_scale not in (1, 2, 3) or scale not in (1, cell_scale) or src.shape != (scale*h, scale*w):
        raise ValueError('Mask has incompatible sensor geometry')
    size = scale*model['h'], scale*model['w']
    centre = np.array([model['cy'], model['cx']])*scale
    matrix = rotation(model['applied_deg'])[::-1, ::-1]
    origin = centre-.5-matrix@((np.array(size)-1)/2)
    if not model['applied_deg']:
        origin = np.rint(origin)
    return ndi.affine_transform(src.astype(np.float32, copy=False), matrix, offset=origin,
                                output_shape=size, order=order, prefilter=order > 1,
                                mode='constant', cval=cval) > 0


def border_qa(d_cell, clear_base=False):
    """Check all four border strips for contiguous non-image material.

    A night scene can itself be at Dmin. Require both near-zero density and
    a coherent inward step before calling a rebate. Test the board on a
    smoothed patch to distinguish single-grain blue excursions.
    """
    qa = dict(bare_pad_frac={}, rebate_bar_frac={}, holder_dark_frac={},
              fractions_rgb={}, flags=[], edge_step={})
    for name, view in zip(SIDES, views(d_cell)):
        strip = view[:max(3, round(.004*min(view.shape[:2])))]
        patch = ndi.uniform_filter(strip, (3, 5, 1))
        bare = _board(strip, patch, clear_base)
        bar = abs(patch) < .035
        dark = patch > 1.65
        qa['bare_pad_frac'][name] = pad = float(bare.mean())
        qa['rebate_bar_frac'][name] = rebate = float(bar[..., 1].mean())
        qa['holder_dark_frac'][name] = shadow = float(dark[..., 1].mean())
        qa['fractions_rgb'][name] = dict(bare=(strip < -.08).mean((0, 1)),
                                         rebate=bar.mean((0, 1)), dark=dark.mean((0, 1)))
        qa['edge_step'][name] = step = _inner_transition(view)
        for test, fail in [('pad', pad >= .0001), ('rebate', rebate > .6 and step),
                           ('holder', shadow > .4 or (step and np.median(patch[..., 1]) > .65))]:
            if fail:
                qa['flags'].append(name+' '+test)
    return qa


def _partial_rectangle(d, model, opaque=None):
    """Largest rectangle clear of edge-connected light board or opaque notches.

    Pool small tiles conservatively. A histogram stack finds the maximum area
    in linear time, with no preferred direction or assumption about the tear.
    """
    h, w = d.shape[:2]
    k = max(1, round(min(h, w)/360))
    g = d[..., 1]
    bad = (g < -.17) | ((g < -.09) & (d[..., 2] < -.13))
    if opaque is not None:
        bad |= opaque
    elif 'base_center_dn' in model:
        bad |= (d >= np.log10(np.asarray(model['base_center_dn'])/2.5)).all(2)
    if model.get('bw', model.get('clear_base', False)):
        pad = ndi.minimum_filter((d < -.095).all(2), 3)
        bad |= ndi.binary_propagation(np.zeros_like(pad), mask=pad, border_value=1)
    if not any(edge[:k].any() for edge in views(bad)):
        if bad[::k, ::k].mean() > .025 and (g[::k, ::k] < -.17).mean() > .025:
            raise ValueError('Unexpected interior lightboard')
        return np.zeros(4, int)
    tiles = np.add.reduceat(np.add.reduceat(bad, np.arange(0, h, k), axis=0),
                            np.arange(0, w, k), axis=1) >= max(1, .12*k*k)
    seed = np.zeros_like(tiles)
    for src, dst in zip(views(tiles), views(seed)):
        dst[:2] = src[:2]
    if not seed.any():
        return np.zeros(4, int)
    blocked = ndi.maximum_filter(ndi.binary_propagation(seed, mask=tiles), 7)
    heights = np.zeros(tiles.shape[1]+1, int)
    area, best = 0, None
    for j, row in enumerate(blocked):
        heights[:-1] = np.where(row, 0, heights[:-1]+1)
        stack = []
        for end, height in enumerate(heights):
            start = end
            while stack and height < stack[-1][1]:
                start, span = stack.pop()
                if span*(end-start) > area:
                    area = span*(end-start)
                    best = [(j+1-span)*k, max(0, h-(j+1)*k), start*k, max(0, w-end*k)]
            if not stack or height > stack[-1][1]:
                stack.append((start, height))
    if area < .04*tiles.size:
        raise ValueError('Too little film for a positive')
    return np.array(best, int)


def _board(strip, patch, clear_base=False):
    # Work relative to the measured film base, never its absolute RGB ratio.
    # A clear rebate has near-zero, nearly neutral D, even on a white LED.
    bright = (patch[..., 1] < -.08) & ((patch[..., 2] < -.08) | (patch[..., 0] < -.18))
    unmasked = np.ptp(patch, axis=2) > .055
    pad = (bright & unmasked) | ((strip[..., 1] < -.18) & (patch[..., 1] < -.12))
    if clear_base:
        pad |= np.logical_and.accumulate((patch < -.095).all(2), axis=0)
    return pad


def _inner_transition(side):
    unit = min(side.shape[:2])
    step = max(2, round(.0023*unit))
    margin = max(1, round(.01*unit))
    g = side[:17*step, margin:side.shape[1]-margin:step, 1]
    if len(g) < 2*step or not g.shape[1]:
        return 0
    if np.median(g[:step]) > 1.25:
        sign, limit, level = -1, 14*step, .22
    elif (abs(g[:step]) < .035).mean() > .75:
        sign, limit, level = 1, 7*step, .045
    else:
        return 0
    smooth = ndi.gaussian_filter1d(g, max(.6, step/6), axis=0)
    limit = min(limit, len(g)-step)
    delta = sign*(smooth[step:limit+step]-smooth[:limit])
    local = (delta == ndi.maximum_filter1d(delta, 2*step-1, axis=0)) & (delta > level)
    # Require a common release depth to distinguish borders from scene detail.
    tol = (step+1)//2
    support = ndi.maximum_filter1d(local, 2*tol+1, axis=0).mean(1)
    runs = np.flatnonzero((support > .60) & (np.median(delta, axis=1) > level*.65))
    if not len(runs):
        return 0
    j, _ = np.where(local)
    hit = j[abs(j-runs[-1]) <= tol]
    return int(np.ceil(np.percentile(hit, 99)))+3*step


def _inset(model, cuts):
    t, b, l, r = cuts
    xy = rotation(model['applied_deg']) @ np.array([(l-r)/2, (t-b)/2])
    model['cx'] += xy[0]
    model['cy'] += xy[1]
    model['w'] -= int(l+r)
    model['h'] -= int(t+b)
    model['insets'] = np.array(model['insets'])+cuts
    model['quad_xy'] = quad(model['cx'], model['cy'], model['w'], model['h'], model['applied_deg'])
    spread = surface_range(model, np.asarray(model['coefficients']))
    model.update(crop_ff_ptp_rgb_D=spread, crop_ff_ptp_D=max(spread))


def refine_crop(d, model, opaque=None):
    """Translate the measured crop by integer gate cells. Never invent pixels."""
    clear = model.get('bw', model.get('clear_base', False))
    initial = border_qa(d, clear)
    partial = _partial_rectangle(d, model, opaque)
    if np.any(partial > .05*np.repeat(d.shape[:2], 2)):
        model['partial'] = dict(reason='edge-connected pad or opaque obstruction', original_wh=[model['w'], model['h']],
                                cuts=partial.copy(), original_quad=model['quad_xy'])
    cuts = partial.copy()
    structural = np.zeros(4, int)
    for _ in range(10):
        t, b, l, r = cuts
        clean = d[t:len(d)-b, l:d.shape[1]-r]
        if min(clean.shape[:2]) < 24:
            raise ValueError('Insufficient area after trimming borders')
        qa = border_qa(clean, clear)
        if not qa['flags']:
            break
        fractions = np.array(list(qa['bare_pad_frac'].values()))
        if fractions.max() >= .0001:
            i = int(fractions.argmax())
            run = max(3, round(.008*min(clean.shape[:2])))
            strip = views(clean)[i][:12*run]
            patch = ndi.uniform_filter(strip, (3, 5, 1))
            bad = _board(strip, patch, clear).mean(1)
            moving = np.convolve(bad, np.ones(run)/run, 'valid')
            stable = np.flatnonzero(moving < .00004)
            if not len(stable):
                break
            cuts[i] += int(stable[0])+max(1, run//4)
        else:
            # Dense edges without floor evidence are review flags only.
            delta = np.array([qa['edge_step'][s] if s+' rebate' in qa['flags'] else 0 for s in SIDES])
            if not delta.any():
                break
            structural += delta
            cuts += delta
    if cuts.any():
        _inset(model, cuts)
        model['refinement'] = dict(initial_qa=initial, structural=structural, bright=cuts-structural)
    model['qa'] = qa
    if clean.shape[:2] != (model['h'], model['w']):
        raise ValueError('Unstable crop')
    return np.ascontiguousarray(clean)
