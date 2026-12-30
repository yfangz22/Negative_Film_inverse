"""Base-relative density and film colorimetry. Only the spectral tables are external."""
import ast
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from scipy.optimize import root

DATA = Path(__file__).resolve().parent / "data"
WL = np.arange(380, 781, 5)
XYZ = np.array([[.4124564, .3575761, .1804375], [.2126729, .7151522, .0721750],
                [.0193339, .1191920, .9503041]])
XYZ[1] /= XYZ[1].sum()
WHITE = XYZ.sum(1)
RGB = np.linalg.inv(XYZ)
Q = np.array([[.90, .096, .004], [.05, .90, .05], [.004, .096, .90]])
# Gaussian centers and FWHM in nm, followed by a conservative veil fraction.
SCANNERS = {"white_led": ([625, 535, 455], [70, 65, 60], .0015),
            "rgb_led": ([642, 545, 452], [23, 24, 22], .003),
            "status_m": ([640, 540, 450], [38, 44, 46], 0.)}
GENERIC = "c41_generic"
GAMMA = 1 / 1.73  # D per log10 exposure, on the neutral green scale
TOE = .125


@lru_cache(None)
def table(file, name):
    path = DATA / "colorimetry" / f"_{file}_raw.py"
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            lhs = node.targets[0] if isinstance(node, ast.Assign) else node.target
            if getattr(lhs, "id", None) == name:
                return ast.literal_eval(node.value)
    raise KeyError(name)


def resample(row):
    return np.interp(WL, list(row), list(row.values()))


def lamp(name):
    return resample(table("illuminants", "DATA_ILLUMINANTS_CIE")[name])


def checker(ohta=False):
    name = "DATA_COLORCHECKER_N_OHTA" if ohta else "DATA_BABELCOLOR_AVERAGE"
    return np.array([resample(row) for row in table("colorcheckers", name).values()])


def observer():
    rows = table("cmfs", "DATA_CMFS_STANDARD_OBSERVER")["CIE 1931 2 Degree Standard Observer"]
    obs = np.array([rows[nm] for nm in WL]) * lamp("D65")[:, None]
    return obs * (WHITE / obs.sum(0))


@lru_cache(None)
def profiles():
    result = {}
    for path in sorted((DATA / "spektrafilm").glob("*.json")):
        if path.stem == "neutral_print_filters":
            continue
        record = json.loads(path.read_text())
        info = record["info"]
        if (info["type"], info["use"], info["channel_model"]) != ("negative", "still", "color"):
            continue
        data = record["data"]
        nm = np.asarray(data["wavelengths"])
        def extend(values):
            v = np.asarray(values, float)
            ok = np.isfinite(v)
            return np.interp(WL, nm[ok], v[ok])
        dyes = np.stack([extend(v) for v in np.asarray(data["channel_density"]).T], -1)
        sensitivity = np.nan_to_num(10.**np.asarray(data["log_sensitivity"], float))
        s = np.stack([np.interp(WL, nm, v) for v in sensitivity.T], -1)
        # Each layer gets one vote regardless of stock speed.
        result[path.stem] = extend(data["base_density"]), dyes, s / s.sum(0)
    return result


@lru_cache(None)
def film(stock=GENERIC):
    catalog = profiles()
    if stock == GENERIC:
        # Push variants are available explicitly but do not multiply a stock's weight.
        rows = [v for k, v in catalog.items() if "_push" not in k]
        base, dyes, sensitivity = (np.mean(v, axis=0) for v in zip(*rows))
    elif stock in catalog:
        base, dyes, sensitivity = catalog[stock]
    else:
        raise ValueError(f"Unknown still negative {stock}. Available stocks: {sorted(catalog)}")
    capture = sensitivity * lamp("D65")[:, None]
    capture /= capture.sum(0)
    # Fit smooth reflectances and the BabelColor training patches. Fit only
    # two independent columns, so white remains exactly neutral in linear RGB.
    centers = np.arange(400, 721, 8)[:, None]
    bands = np.exp(-.5*((WL-centers)/45)**2)
    surfaces = np.vstack((np.tile(checker(), (5, 1)), bands, 1-bands))
    e, target = surfaces @ capture, surfaces @ observer() @ RGB.T
    delta = e[:, [0, 2]] - e[:, 1:2]
    rb = np.linalg.solve(delta.T @ delta + .10*np.eye(2),
                         delta.T @ (target-e) ).T + np.eye(3)[:, [0, 2]]
    matrix = np.column_stack((rb[:, 0], 1-rb.sum(1), rb[:, 1]))
    return base, dyes, capture, matrix


def resolve_scanner(scanner="auto", rebate=None):
    if scanner in SCANNERS:
        return scanner
    if scanner != "auto":
        raise ValueError(f"Unknown scanner {scanner}")
    if rebate is not None:
        r, g, b = np.median(np.asarray(rebate, float).reshape(-1, 3), axis=0)
        # A balanced RGB backlight compensates blue mask loss. Require
        # evidence of both red suppression and blue recovery in sensor DN.
        if 0 < r < .47*g and b > 1.25*r:
            return "rgb_led"
    return "white_led"


def bands(base, centers, widths, illuminant=None):
    w = np.exp(-4*np.log(2)*((WL[:, None]-centers)/widths)**2)
    if illuminant:
        w *= lamp(illuminant)[:, None]
    w *= 10.**(-base[:, None])
    return w/w.sum(0)


def terms(g, u, v):
    """Cubic inverse residual. Every retained term vanishes on the grey axis."""
    return np.stack((u, v, g*u, g*v, u*u, u*v, v*v, g*g*u, g*g*v,
                     g*u*u, g*u*v, g*v*v, u*u*u, u*u*v, u*v*v, v*v*v), -1)


def soft_bound(x, low, high, span):
    core = np.clip(x, low, high)
    tail = x-core
    return core + tail/(1+np.abs(tail)/span)


class Scanner:
    def __init__(self, scanner, stock):
        self.name = scanner
        base, dyes, self.capture, self.matrix = film(stock)
        center, width, self.veil = SCANNERS[scanner]
        w = bands(base, center, width, "LED-B5" if scanner == "white_led" else None)
        self.response = w @ Q.T if scanner == "rgb_led" else w
        # Unit of dye amount is fixed by neutral transmission at 0.7 D.
        levels = root(lambda c: -np.log10(10.**(-dyes @ c) @ self.response)-.7, np.ones(3)*.6)
        if not levels.success or min(levels.x) <= 0:
            raise ArithmeticError("Unresolved neutral dye normalization")
        self.dyes = dyes * (levels.x/.7)
        # Learn the inverse of *integrated transmission* including CFA overlap.
        # Include pure G powers as nuisance terms to remove neutral curvature.
        rng = np.random.default_rng(145)
        c = rng.uniform(-.08, 2.1, (12000, 1)) + rng.normal(0, .23, (12000, 3))
        d = -np.log10(10.**(-c @ self.dyes.T) @ self.response)
        r, g, b = d.T
        X = np.column_stack((terms(g, r-g, b-g), g, g*g, g*g*g))
        # Shrink the correction toward a diagonal scanner for unknown hardware.
        self.poly = .80 * np.linalg.lstsq(X, c-d, rcond=None)[0][:-3]

    def scan(self, c):
        t = 10.**(-np.asarray(c) @ self.dyes.T) @ self.response
        return -np.log10(self.veil + (1-self.veil)*t)

    def inverse(self, d):
        od = np.asarray(d, float)
        if self.veil > 0:
            # Above 2 D, continue the veil inverse with a bounded tangent.
            d = soft_bound(od, -.1, 2.1, .5)
            x = np.minimum(d, 2.)
            f = self.veil * 10.**x
            od = x - np.log10((1-f)/(1-self.veil))
            od += (d-x)/((1-f)*(1+(d-x)/.55))
        r, g, b = np.moveaxis(od, -1, 0)
        g_feat = soft_bound(g, -.1, 2.1, .5)
        u = soft_bound(r-g, -.45, .45, .22)
        v = soft_bound(b-g, -.45, .45, .22)
        return od + terms(g_feat, u, v) @ self.poly


@lru_cache(None)
def model(scanner="white_led", stock=GENERIC):
    return Scanner(resolve_scanner(scanner), stock)


def unmix(d, scanner="auto", stock=GENERIC, *, rebate=None, bw=False):
    if bw:
        return np.asarray(d)
    return model(resolve_scanner(scanner, rebate), stock).inverse(d)
