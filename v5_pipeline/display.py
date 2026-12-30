"""Exposure reconstruction, constant-hue SDR rendering and post-display metering."""
import ctypes
from functools import lru_cache
import os

import numpy as np
from .optics import GAMMA, RGB, TOE, XYZ, WHITE, model, unmix

LMS = np.array([[.4122214708, .5363325363, .0514459929],
                [.2119034982, .6806995451, .1073969566],
                [.0883024619, .2817188376, .6299787005]])
OK = np.array([[.2104542553, .7936177850, -.0040720468],
               [1.9779984951, -2.4285922050, .4505937099],
               [.0259040371, .7827717662, -.8086757660]])
# Restore exact row sums lost to rounding in the published transforms.
LMS[:, 2] = 1-LMS[:, :2].sum(1)
OK[:, 2] = np.array([1., 0., 0.])-OK[:, :2].sum(1)
INV_OK, INV_LMS = np.linalg.inv(OK), np.linalg.inv(LMS)
Y = XYZ[1]
LOOKS = ('film', 'v5')
CONTRAST = {'v5': 1.55, 'film': 1.22}
BASE_NOISE = .010  # D, scale of clear-base uncertainty
F0 = np.expm1(np.log(10.)*BASE_NOISE/GAMMA)
PAPER = .0035      # linear reflectance at print D-max
BUDGET = np.array([168., 207., 251.])
WIDTH = np.array([3., 3., .65])


def encode(x):
    x = np.clip(x, 0., 1.)
    return np.where(x <= .0031308, 12.92*x, 1.055*x**(1/2.4)-.055)


def decode(x):
    return np.where(x <= .04045, x/12.92, ((x+.055)/1.055)**2.4)


def oklab(rgb):
    return np.cbrt(rgb @ LMS.T) @ OK.T


def _channels(x):
    # Explicit summation order shared with kernel.cpp (binary64).
    return ((x[:,0,None]*INV_LMS[:,0]+x[:,1,None]*INV_LMS[:,1])
            +x[:,2,None]*INV_LMS[:,2])


def gamut(ok, *, cone=False):
    """First exit along each cubic. In cone mode return the lower-face radius."""
    points = np.asarray(ok,float).reshape(-1,3)
    light = np.clip(points[:,0,None],0.,1.)
    u = light*INV_OK[:,0]
    v = points[:,1,None]*INV_OK[:,1]+points[:,2,None]*INV_OK[:,2]
    w = u+v
    rgb = _channels(w*w*w)
    start = _channels(u*u*u)
    limit = np.full((len(points),1), np.inf if cone else 1.)
    if cone:
        scales = np.ones(len(points))
    # Bernstein controls are M applied to u^3, u^2 w, u w^2, w^3.
    # The convex hull certifies whole rays, not just their endpoints.
    def unsafe(x):
        return ((x<0)|(x>limit)).any(axis=1)
    ids = np.flatnonzero(unsafe(rgb)|unsafe(_channels(u*u*w))|unsafe(_channels(u*w*w)))
    if len(ids):
        u,v = u[ids],v[ids]
        a,b,c,d = _channels(v*v*v),3*_channels(u*v*v),3*_channels(u*u*v),start[ids]
        # Split at all real stationary points. A tangent that only
        # touches a face is admissible. q avoids subtractive cancellation.
        disc = b*b-3*a*c
        q = -b-np.copysign(np.sqrt(np.maximum(0.,disc)),b)
        def root(numer,denom):
            t = np.divide(numer,denom,out=np.ones_like(a),where=(disc>0)&(denom!=0))
            return np.clip(t,0.,1.)
        x,y = root(q,3*a),root(c,q)
        lo = np.zeros_like(a)
        hi = np.ones_like(a)
        found = np.zeros_like(a,dtype=bool)
        for t in (np.minimum(x,y),np.maximum(x,y),np.ones_like(a)):
            p = ((a*t+b)*t+c)*t+d
            exit_here = (~found)&((p<0)|(p>limit[ids]))
            hi[exit_here] = t[exit_here]
            found |= exit_here
            lo[~found] = t[~found]
        row,col = np.nonzero(found)
        if len(row):
            a,b,c,d,lo,hi = [k[row,col] for k in (a,b,c,d,lo,hi)]
            ceiling = limit[ids[row],0]
            for _ in range(46):
                mid = .5*(lo+hi)
                p = ((a*mid+b)*mid+c)*mid+d
                outside = (p<0)|(p>ceiling)
                lo,hi = np.where(outside,lo,mid),np.where(outside,mid,hi)
            radius = np.ones(len(ids))
            np.minimum.at(radius,row,lo)
            if cone:
                scales[ids] = radius
            w = u+radius[:,None]*v
            rgb[ids] = _channels(w*w*w)
    if cone:
        return scales.reshape(ok.shape[:-1]+(1,))
    return np.clip(rgb.reshape(ok.shape),0.,1.)


def positive_xyz(xyz):
    """Homogeneous neutral lift tangent to the XYZ and LMS cone knees."""
    rel = xyz/WHITE
    lms = xyz @ (LMS @ RGB).T
    small = np.minimum(rel.min(-1, keepdims=True), lms.min(-1, keepdims=True))
    knee = .02*np.max(abs(rel), axis=-1, keepdims=True)
    d = np.maximum(0., knee-small)
    return xyz + WHITE*d*np.divide(d, d+.5*knee, out=np.zeros_like(d), where=d > 0)


def axes(cal, wb=None):
    a = cal["a"]
    choice = wb or cal["wb"]
    if choice not in ("auto", "as_lit"):
        raise ValueError("Invalid white balance")
    b = cal["b_roll" if choice == "as_lit" else "b_i"]
    return np.array([a[0], 1., a[1]]), np.array([b[0], 0., b[1]])


def exposure(c, a, b, look='film'):
    """Invert the negative toe before applying multiplicative white balance."""
    if look not in LOOKS:
        raise ValueError("Invalid display look")
    a, b = np.asarray(a, float), np.asarray(b, float)
    x = c/a
    wb = 10.**(-b/(a*GAMMA))
    if look == 'film':
        # Balance signed exposure first so every clear channel starts at F0.
        s = wb*np.expm1(np.log(10.)*np.minimum(x/GAMMA, 100.))
        return .5*(s+np.hypot(s, 2*F0))
    x = np.maximum(x, 0.)
    raw = -np.expm1(-(x/TOE)**2) * 10.**np.minimum(x/GAMMA, 100.)
    return raw * wb


def prepare_xyz(xyz, resolved=1.):
    xyz = np.asarray(xyz, float)
    scale = np.max(abs(xyz), -1, keepdims=True)
    unit = xyz / np.where(scale > 0, scale, 1.)
    ok = oklab(positive_xyz(unit) @ RGB.T)
    L = np.maximum(ok[..., :1], 0.)
    ab = ok[..., 1:]/np.maximum(L, 1.e-15)
    # Stay below the lower-face fold of the OKLab cube. No key-dependent
    # saturation term. The toe taper only sees local film density.
    c2 = np.sum(ab**2, -1, keepdims=True)
    ab *= 1.08*resolved / (1+c2**2/.44**4)**.25
    # Lower RGB faces are homogeneous in L. Resolve them once at unit L
    # before fading. Otherwise an out-of-gamut ray can ride a lower face
    # with *increasing* chroma well into the shoulder.
    ab *= gamut(np.concatenate((np.ones_like(L), ab), -1), cone=True)
    return np.concatenate((scale*L**3, ab), axis=-1)


def prepare(d, cal, wb=None, look='film'):
    if look not in LOOKS:
        raise ValueError("Invalid display look")
    if cal["bw"]:
        silver = np.asarray(d, float) @ np.array([.25, .5, .25])
        if not np.isfinite(silver).all():
            raise ArithmeticError("Nonfinite density")
        y = exposure(silver, 1., 0., look)
        return np.stack((y, np.zeros_like(y), np.zeros_like(y)), -1)
    scanner, stock = cal["scanner"], cal["stock"]
    c = unmix(d, scanner, stock)
    e = exposure(c, *axes(cal, wb), look)
    # A single resolved dye is sufficient. Quintic smoothstep has zero
    # slope and curvature at clear film and at five times the noise scale.
    x = np.clip(c.max(-1, keepdims=True)/(5*BASE_NOISE), 0., 1.)
    resolved = x*x*x*(10+x*(6*x-15))
    return prepare_xyz(e @ (XYZ @ model(scanner, stock).matrix).T, resolved)


def tone(y, chroma=0., look='film'):
    """Mid-grey at .18, smooth diffuse reserve, unit asymptote."""
    if look not in LOOKS:
        raise ValueError("Invalid display look")
    p = (.18/.82) * (np.minimum(y, 1.e100)/.18)**CONTRAST[look]
    t = p/(1+p)
    return t/(1+1.8*chroma*t*(1-t))


def chroma_gain(t):
    return (1-t**3)*(1-t)/(1-t+.05*t**4)


def drt(prepared, ev=0., look='film'):
    """Return linear sRGB. Only the radius changes on a fixed OKLab hue ray."""
    ab = prepared[..., 1:]
    t = tone(prepared[..., :1]*2.**ev, np.linalg.norm(ab, axis=-1, keepdims=True), look)
    L = np.cbrt(t)
    chroma = L*chroma_gain(t)*ab
    if look == 'film':
        # Paper contributes neutral light only. Keep the opponent signal
        # proportional to the cube root of image light, at fixed hue.
        L = np.cbrt(PAPER+(1-PAPER)*t)
    return gamut(np.concatenate((L, chroma), -1))


def scene_display(xyz, ev=0., look='film'):
    return drt(prepare_xyz(xyz), ev, look)


def meter(prepared, look='film', clear=None):
    """Meter actual gamut-mapped Y, including a clear-film reference."""
    if not np.isfinite(prepared).all():
        raise ValueError("Nonfinite metering input")
    target = 4/(255*12.92)
    # Prevent a nearly empty frame from metering grain to mid-grey.
    # v5 seats one noise unit at its black target. On paper, clear film
    # can add at most one paper floor of image light.
    base, limit = (0., PAPER) if look == 'film' else (BASE_NOISE, target)
    if clear is None:
        clear = exposure(base, 1., 0., look)
    if not np.size(prepared):
        prepared = np.zeros((1, 3))
    weight = 1.
    if look == 'film':
        # Use the floor percentile before exposure. Protect through two noise
        # units and fade out by the five-noise-unit resolved dye threshold.
        low_light = np.percentile(prepared[..., 0], .1)/clear
        near, resolved = exposure(BASE_NOISE*np.array([2., 5.]), 1., 0., look)/F0
        x = np.clip((resolved-low_light)/(resolved-near), 0., 1.)
        weight = x*x*(3-2*x)

    def measure(ev):
        y = drt(prepared, ev, look) @ Y
        floor, *q = np.percentile(y, [.1, 50, 90, 99.5])
        # Smoothly bound the veil estimate, keeping headroom for low-contrast rolls.
        raw = 0. if look == 'film' else max((floor-target)/(1-target), 0.)
        black = raw / (1+(raw/.22)**4)**.25
        levels = 255*encode((np.asarray(q)-black)/(1-black))
        risk = np.exp((levels-BUDGET)/WIDTH).sum()
        risk = max(risk, weight*tone(clear*2.**ev, look=look)/limit)
        return dict(ev=ev, black=black, floor_y=floor,
                    metered_srgb_p50_p90_p995=levels.tolist(), risk=risk)

    lo, hi = -16., 8.
    while (low := measure(lo))["risk"] > 1:
        if lo == -80.:
            return dict(low, bracketed=False)
        lo = max(-80., 2*lo)
    while (high := measure(hi))["risk"] < 1:
        if hi == 40.:
            return dict(high, bracketed=False)
        hi = min(40., 2*hi)
    for _ in range(21):
        ev = (lo+hi)/2
        reading = measure(ev)
        if reading["risk"] > 1:
            hi = ev
        else:
            lo = ev
    return dict(reading, bracketed=True)


def settings(d, cal, wb=None, look='film'):
    step = max(1, round(min(d.shape[:2])/115))
    base = 0. if look == 'film' else BASE_NOISE
    clear = float(prepare(np.full((1, 3), base), cal, wb, look)[0, 0])
    return meter(prepare(d[::step, ::step], cal, wb, look), look, clear=clear)


def print_linear(prepared, metering, look='film'):
    rgb = drt(prepared, metering["ev"], look)
    if look == 'film':
        return rgb
    black = metering["black"]
    y = rgb @ Y
    return rgb*(np.maximum(0., y-black)/np.maximum(1.e-30, (1-black)*y))[..., None]


def direct(d, cal, metering, wb=None, look='film'):
    """Floating reference, also used by the NumPy-only tiled path."""
    out = encode(print_linear(prepare(d, cal, wb, look), metering, look))
    if not np.isfinite(out).all():
        raise ArithmeticError("Nonfinite sRGB")
    return np.rint(out*65535).astype(np.uint16)


@lru_cache(None)
def kernel(path):
    fn = ctypes.CDLL(path).render
    ptr = np.ctypeslib.ndpointer
    fn.argtypes = [ctypes.c_size_t, ptr(np.float32, flags="C_CONTIGUOUS"),
                   ptr(np.uint16, flags="C_CONTIGUOUS"), ptr(np.float64, flags="C_CONTIGUOUS"),
                   ctypes.c_int]
    fn.restype = ctypes.c_int
    return fn


def parameters(cal, metering, wb, look='film'):
    a, b = axes(cal, wb)
    if cal["bw"]:
        veil, poly, matrix = 0., np.zeros((16, 3)), np.zeros((3, 3))
    else:
        m = model(cal["scanner"], cal["stock"])
        veil, poly, matrix = m.veil, m.poly, XYZ @ m.matrix
    matrices = [poly, matrix, LMS @ RGB, OK, INV_OK, INV_LMS, WHITE, Y]
    return np.concatenate(([veil, GAMMA, TOE, 2.**metering["ev"], metering["black"],
                            BASE_NOISE, CONTRAST[look], PAPER if look == 'film' else 0.],
                           a, b, *(x.ravel() for x in matrices)))


def render_density(d, cal, *, wb=None, look='film', metering=None, tile=48, native=True, out=None):
    """Return (uint16 sRGB, meter diagnostics). Optional output can be a memmap."""
    d = np.asarray(d)
    if look not in LOOKS:
        raise ValueError("Invalid display look")
    if d.ndim != 3 or d.shape[2] != 3 or tile < 1:
        raise ValueError("Expected HxWx3 densities and a positive tile height")
    if out is None:
        out = np.empty(d.shape, np.uint16)
    if out.shape != d.shape or out.dtype != np.uint16 or not out.flags.c_contiguous:
        raise ValueError("Expected a contiguous uint16 destination of the same shape")
    if not out.flags.writeable or np.shares_memory(d, out):
        raise ValueError("Destination must be writable and separate from the input")
    if metering is None:
        metering = settings(d, cal, wb, look)
    use_kernel = native and d.dtype == np.float32 and d.flags.aligned and out.flags.aligned
    path = os.getenv("V5_KERNEL") if use_kernel else None
    if path:
        fn, args = kernel(path), parameters(cal, metering, wb, look)
    for i in range(0, len(d), tile):
        section = slice(i, i+tile)
        if path:
            block = np.ascontiguousarray(d[section])
            if fn(block.size//3, block, out[section], args, cal["bw"]):
                raise ArithmeticError("Nonfinite or invalid display sample")
        else:
            out[section] = direct(d[section], cal, metering, wb, look)
    return out, metering
