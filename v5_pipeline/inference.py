"""Blind density-line evidence and partial pooling over a roll."""
import numpy as np
from .optics import GAMMA, GENERIC, TOE, resolve_scanner, unmix
from scipy.ndimage import gaussian_filter

I = np.eye(2)
PRIOR = I * .18**2
TEMP = np.array([.35, -1.])
TEMP /= np.linalg.norm(TEMP)


def ellipse(along, across):
    return I*across**2 + np.outer(TEMP, TEMP)*(along**2-across**2)


# Dispersion about the observed roll center in the fitted gauge.
ANCHOR = ellipse(.080, .045)
LIGHTS = (ellipse(.016, .009), ellipse(.16, .04))
MIX = np.array([.8, .2])


def shading(grid, size=8):
    """Non-overlapping errors-in-variables slope samples on near rank-one patches."""
    h, w = [n//size for n in grid.shape[:2]]
    tiles = grid[:h*size, :w*size].reshape(h, size, w, size, 3)
    tiles = tiles.transpose(0, 2, 1, 3, 4).reshape(-1, size**2, 3)
    centered = tiles-tiles.mean(axis=1, keepdims=True)
    cov = centered.transpose(0, 2, 1) @ centered / size**2
    lam, vec = np.linalg.eigh(cov)
    v = vec[:, :, -1]
    good = ((cov[:, 1, 1] > .03**2) & (lam[:, 1] < .03*lam[:, 2])
            & (np.abs(v[:, 1]) > .2))
    ab = v[good][:, [0, 2]]/v[good, 1:2]
    ab = ab[((ab > .25) & (ab < 2.)).all(1)]
    if len(ab) < 4:
        return np.ones(2), I*1.e6, len(ab)
    m = np.median(ab, 0)
    mad = 1.4826*np.median(abs(ab-m), 0)
    # Asymptotic variance of a median plus common illumination/albedo error.
    return m, np.diag(np.pi/2*mad**2/len(ab)+.075**2), len(ab)


def conditional_modes(grid, a, bandwidth=.018):
    """Equal tone intervals, unrestricted chromaticity. No origin-dependent seed."""
    p = grid.reshape(-1, 3)
    if not len(p):
        return np.empty((0, 4))
    p = p[p[:, 1].argsort()]
    bins = np.floor((p[:, 1]-np.percentile(p[:, 1], .01))/.05)
    modes = []
    for pts in np.split(p, np.flatnonzero(np.diff(bins))+1):
        if len(pts) < max(30, len(p)*.00025):
            continue
        z = pts[:, [0, 2]]-pts[:, 1:2]*a
        # Translation-equivariant bin origin. Limit memory on isolated bad samples.
        start = np.min(z, axis=0)
        cell = np.maximum(bandwidth/3, np.ptp(z, axis=0)/512)
        ij = np.rint((z-start)/cell).astype(int)
        hist = np.zeros(ij.max(0)+1)
        np.add.at(hist, tuple(ij.T), 1.)
        f = gaussian_filter(hist, bandwidth/cell, mode="constant")
        center = start+cell*np.unravel_index(f.argmax(), f.shape)
        for _ in range(6):
            w = np.exp(-.5*np.sum(((z-center)/bandwidth)**2, 1))
            center = np.average(z, 0, w)
        modes.append([*np.average(pts, 0, w), w.mean()])
    return np.asarray(modes).reshape(-1, 4)


def design(g):
    return np.hstack((g*I, I))


def logdet(matrix):
    return np.linalg.slogdet(matrix)[1]


def ridge(modes, slope, cov, scatter=.015, fraction=.5, radius=.17, power=1.):
    """Local evidence for an achromatic ridge versus unrelated material colours."""
    X = np.array([design(g) for g in modes[:, 1]])
    y = modes[:, [0, 2]]
    prior = np.zeros((4, 4))
    prior[:2, :2] = np.linalg.inv(cov)
    prior[2:, 2:] = np.linalg.inv(ANCHOR+LIGHTS[1])
    mean = np.r_[slope, 0., 0.]
    # Proposals through separated tone pairs and through each mode at the
    # shading slope. Maximize the same mixture posterior for all proposals.
    g = modes[:, 1]
    i, j = np.where(g[None, :] - g[:, None] > .15)
    a = (y[j]-y[i])/(g[j]-g[i])[:, None]
    seeds = np.vstack((np.c_[a, y[i]-a*g[i, None]],
                       np.c_[np.tile(slope, (len(y), 1)), y-g[:, None]*slope], mean))
    norm = fraction/(1-fraction)*radius**2/(2*scatter**2)
    reps = modes[:, 3]**power
    # Adjacent tones repeatedly sample the same material. Temper the composite
    # likelihood to one effective observation per stop on the straight line.
    reps *= .05/(np.log10(2.)*GAMMA)/reps.mean()

    def evaluate(beta):
        e = np.sum(((beta @ X.reshape(-1, 4).T).reshape(len(beta), -1, 2)-y)**2, axis=2)
        odds = norm*np.exp(-.5*e/scatter**2)
        likelihood = np.log((1-fraction)*(1+odds))@reps
        return likelihood-.5*np.sum(((beta-mean)@prior)*(beta-mean), 1), odds/(1+odds)

    values, _ = evaluate(seeds)
    beta = seeds[values.argmax()]
    for _ in range(24):
        score, q = evaluate(beta[None])
        w = np.repeat(q[0]*reps, 2)/scatter**2
        XtW = X.reshape(-1, 4).T*w
        info, rhs = XtW @ X.reshape(-1, 4), XtW @ y.ravel()
        update = np.linalg.solve(prior+info, prior@mean+rhs)
        if np.max(abs(update-beta)) < 1e-7:
            break
        beta = update
    # Gaussian volume penalty with conditional (complete-data) information.
    log_bf = score[0] + .5*(logdet(prior)-logdet(prior+info))
    # Probability that inliers extend beyond a single short material band.
    # Condition on the first occupied bin, then require a separated second one.
    no = 1-q[0]
    first = q[0]*np.r_[1., np.cumprod(no[:-1])]
    span = sum(w*(1.-np.prod(no[g > t+.5])) for w, t in zip(first, g))
    return info, rhs, dict(fit=beta, responsibilities=q[0], log_evidence_ratio=log_bf,
                           span_probability=span,
                           fit_covariance=np.linalg.inv(prior+info))


def observe(grid, local_stats=None, reference=None, *, raw=None):
    local, variance, count = local_stats or shading(grid)
    if reference is None:
        reference = np.ones(2)
    precision = np.linalg.inv(variance)
    cov = np.linalg.inv(precision+np.linalg.inv(PRIOR))
    slope = cov @ (precision@local + np.linalg.solve(PRIOR, reference))
    modes = conditional_modes(grid, slope)
    info, rhs, diag = np.zeros((4, 4)), np.zeros(4), {}
    if len(modes) >= 4:
        info, rhs, diag = ridge(modes, slope, cov)
    log_bf = diag.get("log_evidence_ratio", -np.inf)
    prob = diag.get("span_probability", 0.)/(1+np.exp(-np.clip(log_bf, -700., 700.)))
    diag.update(local=local, local_count=count, local_covariance=variance,
                modes=modes, ridge_probability=prob)
    # If the line is unsupported, the first moment in linear exposure is a
    # weak, scene-biased offset observation. Do not use it to learn slopes.
    if prob < .5:
        info.fill(0)
        rhs.fill(0)
        # The straight line moves with the fit, but the toe starts at clear film.
        if raw is None:
            raw = grid
        a = np.array([slope[0], 1., slope[1]])
        power = grid / (GAMMA*a)
        toe = -np.expm1(-(np.maximum(raw/a, 0.)/TOE)**2)
        energy = np.mean(toe * 10**(power-np.max(power)), axis=(0, 1))
        if energy.min() > 0:
            flux = slope*GAMMA*np.log10(energy[[0, 2]]/energy[1])
            scatter = (.5+np.dot(flux, flux)/.06**2)*ellipse(.045, .021)
            info[2:, 2:] = np.linalg.inv(scatter)
            rhs[2:] = info[2:, 2:]@flux
            diag.update(flux=flux, flux_covariance=scatter)
    info[:2, :2] += precision
    rhs[:2] += precision@local
    return info, rhs, diag


def pool(observations, *, green=0.):
    """Schur complement solve for [shared slope, anchor], conditional local offsets."""
    if not observations:
        raise ValueError("Empty roll")
    components = [np.linalg.inv(c) for c in LIGHTS]

    def solve(broad):
        G = np.zeros((4, 4))
        G[:2, :2] = np.linalg.inv(PRIOR)
        G[2:, 2:] = np.linalg.inv(ANCHOR)
        v = G @ np.array([1., 1., 0., 0.])
        factors = []
        for p, (J, h, _) in zip(broad, observations):
            L = (1-p)*components[0]+p*components[1]
            G[:2, :2] += J[:2, :2]
            G[2:, 2:] += L
            v[:2] += h[:2]
            M = np.linalg.inv(J[2:, 2:]+L)
            K = np.vstack((J[:2, 2:], -L))
            G -= K @ M @ K.T
            v -= K @ M @ h[2:]
            factors.append((M, K, h[2:]))
        C = np.linalg.inv(G)
        theta = C@v
        offsets, variances = [], []
        for M, K, h in factors:
            offsets.append(M@(h-K.T@theta))
            # Jacobian of the offset restored at measured green zero.
            H = -M @ K.T
            H[:, :2] -= green*I
            variances.append(M + H @ C @ H.T)
        return theta, C, np.array(offsets), variances

    # Multiple starts for the narrow-core / lighting-change mixture.
    solutions = []
    for initial in (0., 1.):
        weights = np.full(len(observations), initial)
        for _ in range(32):
            theta, C, offsets, variances = solve(weights)
            d = offsets-theta[2:]
            scores = np.stack([np.log(m)+.5*logdet(L)-.5*np.sum((d@L)*d, 1)
                               for L, m in zip(components, MIX)], 1)
            log_p = np.logaddexp(*scores.T)
            new = np.exp(scores[:, 1]-log_p)
            if np.max(abs(new-weights)) < 1e-7:
                break
            weights = new
        cost = sum((x@J@x)/2-x@h for (J, h, _), b in zip(observations, offsets)
                   for x in [np.r_[theta[:2], b]]) - log_p.sum()
        cost += .5*np.sum((theta[:2]-1)**2)/PRIOR[0, 0]+.5*theta[2:]@np.linalg.solve(ANCHOR, theta[2:])
        solutions.append((cost, theta, C, offsets, variances, new))
    _, theta, C, offsets, variances, broad = min(solutions, key=lambda v: v[0])
    if not np.isfinite(theta).all() or min(theta[:2]) < .1:
        raise ValueError("Degenerate roll contrast")
    return dict(slopes=theta[:2], anchor=theta[2:], covariance=C, offsets=offsets,
                offset_covariances=variances, broad_probabilities=broad)


def infer(grids):
    """Pool unmixed survey grids. Fit in a gauge that moves with the measurements."""
    if not grids:
        raise ValueError("Empty roll")
    center = np.median([np.median(g.reshape(-1, 3), axis=0) for g in grids], axis=0)
    local = [shading(g) for g in grids]
    precision = np.linalg.inv(PRIOR)
    rhs = precision @ np.ones(2)
    for a, cov, _ in local:
        precision += np.linalg.inv(cov)
        rhs += np.linalg.solve(cov, a)
    seed = np.linalg.solve(precision, rhs)
    obs = [observe(g-center, stats, seed, raw=g) for g, stats in zip(grids, local)]
    solution = pool(obs, green=center[1])
    # Restore intercepts at measured green zero. No absolute intercept from
    # a stock, lamp or laboratory neutral enters this change of coordinates.
    shift = center[[0, 2]]-center[1]*solution["slopes"]
    solution["anchor"] += shift
    solution["offsets"] += shift
    T = np.eye(4)
    T[2:, :2] = -center[1]*I
    solution["covariance"] = T @ solution["covariance"] @ T.T
    solution["center"] = center
    return solution, [row[2] for row in obs]


def infer_roll(densities, scanner="auto", stock=GENERIC, *, mode="roll", wb="auto",
               rebate=None, bw=False, block=None):
    """Return one JSON-compatible calibration per HxWx3 Stage 1 density raster.

    A single HxWx3 array is also accepted. Use block=1 for survey grids.
    Passing an iterable allows full-size inputs to be discarded after averaging.
    """
    if mode not in ("roll", "auto") or wb not in ("auto", "as_lit"):
        raise ValueError("Expected roll/auto inference and auto/as_lit balance")
    if isinstance(densities, np.ndarray) and densities.ndim == 3:
        densities = [densities]
    scanner = resolve_scanner(scanner, rebate)
    grids = []
    for d in densities:
        d = np.asarray(d)
        if d.ndim != 3 or d.shape[-1] != 3 or not np.isfinite(d).all():
            raise ValueError("Expected finite HxWx3 density")
        k = max(1, round(min(d.shape[:2])/360)) if block is None else block
        if not 1 <= k <= min(d.shape[:2]):
            raise ValueError("Invalid survey block size")
        if bw:
            grids.append(None)
            del d  # Release a view's backing array before requesting the next frame.
            continue
        if k > 1:
            h, w = [n//k for n in d.shape[:2]]
            d = d[:k*h, :k*w].reshape(h, k, w, k, 3).mean((1, 3), dtype=np.float64)
        grids.append(unmix(d, scanner, stock, bw=bw))
    if not grids:
        raise ValueError("Empty roll")
    result = []
    for group in ([grids] if mode == "roll" else ([g] for g in grids)):
        if not bw:
            sol, obs = infer(group)
        for i in range(len(group)):
            a, anchor, offset = [1., 1.], [0., 0.], [0., 0.]
            diagnostics = {}
            if not bw:
                a, anchor, offset = (v.tolist() for v in
                                     (sol["slopes"], sol["anchor"], sol["offsets"][i]))
                diagnostics = dict(ridge_probability=float(obs[i]["ridge_probability"]),
                                   shading_count=obs[i]["local_count"],
                                   light_change_probability=float(sol["broad_probabilities"][i]))
            result.append(dict(scanner=scanner, stock=stock, bw=bw, mode=mode, wb=wb,
                               a=a, b_roll=anchor, b_i=offset, **diagnostics))
    return result
