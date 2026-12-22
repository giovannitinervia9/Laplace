"""Reference values for the formula component: primitives, power derivatives,
and complete formula derivatives to order 6, computed with mpmath and SymPy.

Usage (from the repository root):  python -I tools/reference/formula_reference.py

Files written to tests/data/reference/ (LF line endings, hexadecimal doubles):
    formula_primitives.csv  code,u,hi,lo
    formula_power.csv       code,t,p,hi,lo
    formula_points.csv      formula,point,values
    formula_values.csv      formula,point,order,position,hi

Methods:
  - Primitives (order 0..6; pnorm at order 0 only): order 0 is evaluated
    directly from the definition; orders 1..6 are evaluated by the Cauchy
    integral on a circle of analyticity using the trapezoidal rule at
    (N, digits) = (256, 80) and (512, 120), raised by extra digits based on
    max |log10|f|| on the circle. Rows are kept only if both agree to 1e-32
    relative and any nonzero value lies in [1e-290, 1e290].
  - Power derivatives d^(j+k) t^p / dt^j dp^k (j + k <= 6): evaluated by the
    Cauchy integral of z^p (log z)^k on the circle of radius t/2 around t,
    with the same convergence rule and exact-zero detection.
  - Formulas (orders 0..6): differentiated symbolically order by order in
    SymPy with cached prefixes, lambdified to mpmath with CSE, and evaluated
    with precision doubling from 200 bits until consecutive precisions agree
    to 2^-160 relative. Analytic limits are used at 0*inf edge points.
"""

import csv
from fractions import Fraction
import itertools
import math
from multiprocessing import Pool
from pathlib import Path
import random

import mpmath as mp
import sympy as sp

OUT = Path(__file__).resolve().parents[2] / "tests" / "data" / "reference"
SEED = 20261222
KMAX = 6
CAUCHY_RUNS = ((256, 80), (512, 120))
PRIM_AGREE = mp.mpf("1e-32")
ZERO_TOL = mp.mpf("1e-60")
MIN_MAG = mp.mpf("1e-290")
MAX_MAG = mp.mpf("1e290")
FORMULA_ZERO_MAG = 1e-300

PRIMITIVE_NAMES = (
    "plogis",
    "pnorm",
    "pgumbel",
    "pcloglog",
    "tanh",
    "softplus",
    "lgamma",
    "exprel",
    "reciprocal_gamma",
)


def split_dd(v):
    """Split an mpmath value into (hi, lo) doubles."""
    if v == 0:
        return 0.0, 0.0
    hi = float(v)
    if not math.isfinite(hi):
        return hi, 0.0
    lo = float(v - mp.mpf(hi))
    return hi, lo


def eval_primitive_complex(prim_idx, z):
    """Evaluate primitive prim_idx at complex argument z in mpmath."""
    if prim_idx == 0:  # plogis
        return 1 / (1 + mp.exp(-z))
    if prim_idx == 1:  # pnorm (order 0 only)
        return mp.ncdf(z)
    if prim_idx == 2:  # pgumbel
        return mp.exp(-mp.exp(-z))
    if prim_idx == 3:  # pcloglog
        return 1 - mp.exp(-mp.exp(z))
    if prim_idx == 4:  # tanh
        return mp.sinh(z) / mp.cosh(z)
    if prim_idx == 5:  # softplus
        return mp.log(1 + mp.exp(z))
    if prim_idx == 6:  # lgamma
        return mp.loggamma(z)
    if prim_idx == 7:  # exprel
        if z == 0:
            return mp.mpf(1)
        return mp.expm1(z) / z
    if prim_idx == 8:  # reciprocal_gamma
        return mp.rgamma(z)
    raise ValueError(f"Unknown primitive index: {prim_idx}")


def primitive_radius(prim_idx, u):
    """Return analyticity circle radius around real point u."""
    if prim_idx == 6:  # lgamma
        return mp.mpf(u) / 2
    if prim_idx in (2, 3):  # e^-u varies too fast on a circle of radius 1 for the trapezoidal rule
        return mp.mpf(1) / 4
    return mp.mpf(1)


def estimate_extra_digits_circle(fn, u, r):
    """Estimate extra decimal digits from 16 low-precision points on the circle."""
    with mp.workdps(30):
        mu = mp.mpf(u)
        mr = mp.mpf(r)
        max_log = 0.0
        for m in range(16):
            ang = 2 * mp.pi * m / 16
            w = mp.mpc(mp.cos(ang), mp.sin(ang))
            val = abs(fn(mu + mr * w))
            if val > 0:
                lg = abs(float(mp.log10(val)))
                if lg > max_log:
                    max_log = lg
        return 2 * math.ceil(max_log) + 20


def estimate_extra_digits_point(fn, u):
    """Estimate extra decimal digits from a single low-precision evaluation."""
    with mp.workdps(30):
        val = abs(fn(mp.mpf(u)))
        if val > 0:
            return 2 * math.ceil(abs(float(mp.log10(val)))) + 20
        return 20


def cauchy_derivatives(fn, u, r, orders, n_pts, dps):
    """Compute derivatives for the requested orders >= 1 via the Cauchy integral."""
    with mp.workdps(dps):
        mu = mp.mpf(u)
        mr = mp.mpf(r)
        two_pi_over_n = 2 * mp.pi / n_pts
        fvals = []
        ws_inv = []
        max_abs = mp.mpf(0)
        for m in range(n_pts):
            ang = two_pi_over_n * m
            c = mp.cos(ang)
            s = mp.sin(ang)
            w = mp.mpc(c, s)
            fv = fn(mu + mr * w)
            fvals.append(fv)
            ws_inv.append(mp.mpc(c, -s))
            af = abs(fv)
            if af > max_abs:
                max_abs = af
        out = {}
        for k in orders:
            total = mp.mpc(0)
            for fv, wi in zip(fvals, ws_inv):
                total += fv * (wi ** k)
            val = (mp.factorial(k) / (n_pts * (mr ** k)) * total).real
            out[k] = val
        return out, max_abs


def sample_primitive_points():
    """Build deterministic point lists for all 9 primitives."""
    rng = random.Random(SEED)
    pts = {}

    base_sym = [0.0]
    for v in (1e-6, 0.3, 1.0, 2.5, 7.0, 20.0, 36.0, 100.0, 300.0):
        base_sym.extend((v, -v))
    for idx in (0, 4, 5):  # plogis, tanh, softplus
        arr = list(base_sym)
        arr.extend(rng.uniform(-12.0, 12.0) for _ in range(30))
        pts[idx] = sorted(set(arr))

    pnorm_pts = [0.0, -20.0, -36.0]
    for v in (0.3, 1.0, 3.0, 8.0):
        pnorm_pts.extend((v, -v))
    pnorm_pts.extend(rng.uniform(-8.0, 8.0) for _ in range(20))
    pts[1] = sorted(set(pnorm_pts))

    pgumbel_pts = [0.0, 1.0, -1.0, 3.0, -3.0, 10.0, 40.0, 300.0, -5.0, -6.0]
    pgumbel_pts.extend(rng.uniform(-5.0, 12.0) for _ in range(30))
    pts[2] = sorted(set(pgumbel_pts))
    pts[3] = sorted(set(-u for u in pts[2]))

    lgamma_pts = [1e-6, 1e-3, 0.1, 0.5, 1.0, 1.5, 2.0, 3.0, 10.0, 100.0, 1e4, 1e8]
    lgamma_pts.extend(
        math.exp(rng.uniform(math.log(1e-3), math.log(1e3))) for _ in range(30)
    )
    pts[6] = sorted(set(lgamma_pts))

    exprel_pts = [0.0]
    for v in (1e-8, 1e-3, 0.5, 1.0, 2.0, 4.0, 8.0, 30.0, 300.0):
        exprel_pts.extend((v, -v))
    exprel_pts.extend(rng.uniform(-20.0, 20.0) for _ in range(30))
    pts[7] = sorted(set(exprel_pts))

    rgamma_pts = [
        0.0, 1e-12, 1e-6, 1e-3, 0.1, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 5.0, 10.0, 50.0, 100.0, 150.0,
    ]
    rgamma_pts.extend(rng.uniform(0.0, 3.0) for _ in range(40))
    rgamma_pts.extend(rng.uniform(3.0, 150.0) for _ in range(40))
    pts[8] = sorted(set(rgamma_pts))

    return pts


def compute_primitive_worker(task):
    """Evaluate all orders for one (primitive_index, u) pair."""
    prim_idx, u = task
    orders = (0,) if prim_idx == 1 else tuple(range(KMAX + 1))
    fn = lambda z: eval_primitive_complex(prim_idx, z)

    if prim_idx == 1:
        extra = estimate_extra_digits_point(fn, u)
        vals0 = []
        for _, base_dps in CAUCHY_RUNS:
            with mp.workdps(base_dps + extra):
                vals0.append(fn(mp.mpf(u)))
        run_vals = ({0: vals0[0]}, {0: vals0[1]})
    else:
        r = primitive_radius(prim_idx, u)
        extra = estimate_extra_digits_circle(fn, u, r)
        if prim_idx in (0, 2, 3, 4, 5) and abs(u) >= 20:
            extra += 300  # the derivatives are of order e^-|u| or e^-2|u|, far below the values on the circle
        deriv_orders = tuple(k for k in orders if k >= 1)
        runs = []
        for n_pts, base_dps in CAUCHY_RUNS:
            dps = base_dps + extra
            with mp.workdps(dps):
                v0 = fn(mp.mpf(u))
            dvals, _ = cauchy_derivatives(fn, u, r, deriv_orders, n_pts, dps)
            dvals[0] = v0
            runs.append(dvals)
        run_vals = (runs[0], runs[1])

    kept = []
    dropped = []
    for k in orders:
        a = run_vals[0][k]
        b = run_vals[1][k]
        if a == 0 and b == 0:
            kept.append((float(8 * prim_idx + k), float(u), 0.0, 0.0))
            continue
        if b == 0 or abs(a - b) > PRIM_AGREE * abs(b):
            dropped.append((PRIMITIVE_NAMES[prim_idx], k, float(u), "disagree"))
            continue
        ab = abs(b)
        if ab < MIN_MAG or ab > MAX_MAG:
            dropped.append((PRIMITIVE_NAMES[prim_idx], k, float(u), "range"))
            continue
        with mp.workdps(CAUCHY_RUNS[1][1] + extra):
            hi, lo = split_dd(b)
        if not math.isfinite(hi):
            dropped.append((PRIMITIVE_NAMES[prim_idx], k, float(u), "nonfinite"))
            continue
        kept.append((float(8 * prim_idx + k), float(u), hi, lo))
    return kept, dropped


def sample_power_points():
    """Build deterministic (t, p) point list for formula_power.csv."""
    rng = random.Random(SEED + 1)
    ts = (1e-10, 1e-3, 0.2, 1.0, 1.7, 30.0, 1e6)
    ps = (-1.5, 0.3, 1.0, 2.0, 2.5, 7.0)
    pairs = [(float(t), float(p)) for t in ts for p in ps]
    for _ in range(60):
        t = math.exp(rng.uniform(math.log(1e-3), math.log(1e3)))
        p = rng.uniform(-3.0, 6.0)
        pairs.append((float(t), float(p)))
    return pairs


def compute_power_worker(pair):
    """Evaluate all power derivatives j + k <= 6 for one (t, p) pair."""
    t, p = pair
    kept = []
    dropped = []

    for k in range(KMAX + 1):
        def fn(z, kk=k):
            lz = mp.log(z)
            base = mp.exp(mp.mpf(p) * lz)
            if kk == 0:
                return base
            return base * (lz ** kk)

        r = mp.mpf(t) / 2
        extra = estimate_extra_digits_circle(fn, t, r)
        j_orders = tuple(range(1, KMAX - k + 1))

        run_vals = []
        run_maxf = []
        for n_pts, base_dps in CAUCHY_RUNS:
            dps = base_dps + extra
            with mp.workdps(dps):
                mt = mp.mpf(t)
                if k == 0:
                    v0 = mp.exp(mp.mpf(p) * mp.log(mt))
                elif t == 1.0:
                    v0 = mp.mpf(0)
                else:
                    lt = mp.log(mt)
                    v0 = mp.exp(mp.mpf(p) * lt) * (lt ** k)
            if j_orders:
                dvals, max_abs = cauchy_derivatives(fn, t, r, j_orders, n_pts, dps)
            else:
                dvals, max_abs = {}, abs(v0)
            dvals[0] = v0
            run_vals.append(dvals)
            run_maxf.append(max_abs)

        for j in range(KMAX - k + 1):
            a = run_vals[0][j]
            b = run_vals[1][j]
            code = float(8 * j + k)
            if j == 0:
                if a == 0 and b == 0:
                    kept.append((code, t, p, 0.0, 0.0))
                    continue
            else:
                with mp.workdps(CAUCHY_RUNS[1][1] + extra):
                    scale0 = ZERO_TOL * mp.factorial(j) * run_maxf[0] / (r ** j)
                    scale1 = ZERO_TOL * mp.factorial(j) * run_maxf[1] / (r ** j)
                if abs(a) < scale0 and abs(b) < scale1:
                    kept.append((code, t, p, 0.0, 0.0))
                    continue
            if b == 0 or abs(a - b) > PRIM_AGREE * abs(b):
                dropped.append((j, k, t, p, "disagree"))
                continue
            ab = abs(b)
            if ab < MIN_MAG or ab > MAX_MAG:
                dropped.append((j, k, t, p, "range"))
                continue
            with mp.workdps(CAUCHY_RUNS[1][1] + extra):
                hi, lo = split_dd(b)
            if not math.isfinite(hi):
                dropped.append((j, k, t, p, "nonfinite"))
                continue
            kept.append((code, t, p, hi, lo))

    return kept, dropped


def build_formulas():
    """Return list of (name, param_names, data_names, param_syms, data_syms, expr)."""
    A, xm, s, t, z = sp.symbols("A xm s t z")
    Asym, Drop, lrc, pw = sp.symbols("Asym Drop lrc pw")
    E0, Emax, EC50, h, x = sp.symbols("E0 Emax EC50 h x")
    c, d, g, r = sp.symbols("c d g r")
    a, b = sp.symbols("a b")
    D, ka, ke = sp.symbols("D ka ke")
    Vm, Km = sp.symbols("Vm Km")

    return [
        (
            "logistic",
            ["A", "xm", "s"],
            ["t"],
            [A, xm, s],
            [t],
            A / (1 + sp.exp((xm - t) / s)),
        ),
        (
            "gompertz",
            ["A", "xm", "s"],
            ["t"],
            [A, xm, s],
            [t],
            A * sp.exp(-sp.exp((xm - t) / s)),
        ),
        (
            "weibull",
            ["Asym", "Drop", "lrc", "pw"],
            ["t"],
            [Asym, Drop, lrc, pw],
            [t],
            Asym - Drop * sp.exp(-sp.exp(lrc) * t ** pw),
        ),
        (
            "hill",
            ["E0", "Emax", "EC50", "h"],
            ["x"],
            [E0, Emax, EC50, h],
            [x],
            E0 + Emax * (x / EC50) ** h / (1 + (x / EC50) ** h),
        ),
        (
            "richards",
            ["c", "d", "A", "xm", "s", "g", "r"],
            ["t"],
            [c, d, A, xm, s, g, r],
            [t],
            c + d * t + A * sp.exp(-r * t) / (1 + sp.exp((xm - t) / s)) ** g,
        ),
        (
            "gammapulse",
            ["A", "a", "b"],
            ["t"],
            [A, a, b],
            [t],
            A * b ** a * t ** (a - 1) * sp.exp(-b * t) / sp.gamma(a),
        ),
        (
            "probit",
            ["A", "xm", "s"],
            ["t"],
            [A, xm, s],
            [t],
            A * sp.erfc((xm - t) / (s * sp.sqrt(2))) / 2,
        ),
        (
            "compartment",
            ["D", "ka", "ke"],
            ["t"],
            [D, ka, ke],
            [t],
            D * ka * (sp.exp(-ke * t) - sp.exp(-ka * t)) / (ka - ke),
        ),
        (
            "nested",
            ["Vm", "Km", "xm", "s"],
            ["t", "z"],
            [Vm, Km, xm, s],
            [t, z],
            (Vm * z / (Km + z)) / (1 + sp.exp((xm - t) / s)),
        ),
        (
            "elementary",
            ["a", "b", "c"],
            ["x"],
            [a, b, c],
            [x],
            a * sp.log(1 + b ** 2 * x)
            + c * sp.sqrt(1 + b ** 2 * x)
            + sp.sin(a * x) * sp.cos(c)
            + sp.log(1 + b * x) * (sp.exp(-c * x) - 1)
            + sp.erfc(a * x)
            + sp.tanh(b * x)
            + sp.loggamma(1 + c * x),
        ),
    ]


def build_formula_points(formula_name):
    """Return list of value tuples (parameters then data) for the given formula."""
    pts = []
    if formula_name == "logistic":
        par = (200.0, 700.0, 350.0)
        for u in (0, 0.5, -1.3, 5, -5, 20, -20, 38, -38, 200, -200):
            pts.append(par + (float(700.0 + 350.0 * u),))
    elif formula_name == "gompertz":
        par = (10.0, 4.0, 2.0)
        for u in (0, 1, -1, 3, -4, 10, 40, 300):
            pts.append(par + (float(4.0 + 2.0 * u),))
    elif formula_name == "weibull":
        par = (160.0, 115.0, -5.5, 2.5)
        for t in (1e-6, 0.01, 1.0, 6.0, 15.0, 40.0, 0.0):
            pts.append(par + (float(t),))
    elif formula_name == "hill":
        par1 = (1.0, 10.0, 2.0, 1.7)
        for x in (1e-4, 0.5, 2.0, 9.0, 1000.0):
            pts.append(par1 + (float(x),))
        par2 = (1.0, 10.0, 2.0, 0.6)
        pts.append(par2 + (3.0,))
        pts.append(par1 + (0.0,))
        pts.append(par2 + (0.0,))
    elif formula_name == "richards":
        par = (1.0, 0.05, 8.0, 4.0, 1.5, 1.3, 0.1)
        for u in (0, 1, -2.5, 40, -40):
            pts.append(par + (float(4.0 + 1.5 * u),))
    elif formula_name == "gammapulse":
        par1 = (5.0, 2.5, 0.8)
        for t in (1e-6, 0.5, 2.0, 10.0, 50.0):
            pts.append(par1 + (float(t),))
        par2 = (5.0, 60.0, 3.0)
        for t in (15.0, 30.0):
            pts.append(par2 + (float(t),))
        par3 = (5.0, 0.001, 1.0)
        pts.append(par3 + (0.5,))
        pts.append(par1 + (0.0,))
    elif formula_name == "probit":
        par = (10.0, 4.0, 2.0)
        for u in (0, 0.5, -1, 2, -5, 5, -20, 20, 37):
            pts.append(par + (float(4.0 + 2.0 * u),))
    elif formula_name == "compartment":
        par1 = (3.0, 1.5, 0.2)
        for t in (0.1, 1.0, 5.0, 40.0):
            pts.append(par1 + (float(t),))
        par2 = (3.0, 1.5, 1.4999999)
        for t in (1.0, 5.0):
            pts.append(par2 + (float(t),))
    elif formula_name == "nested":
        par = (200.0, 3.0, 700.0, 350.0)
        for u in (0, 1.3, -30, 200):
            for z in (0.5, 5.0):
                pts.append(par + (float(700.0 + 350.0 * u), float(z)))
    elif formula_name == "elementary":
        par = (0.7, 1.2, 0.4)
        for x in (0.01, 0.5, 2.0, 8.0):
            pts.append(par + (float(x),))
    else:
        raise ValueError(f"Unknown formula: {formula_name}")
    return pts


def diff_cached(multi, param_syms, cache):
    """Compute derivative for multi-index using cached prefix derivatives."""
    if multi in cache:
        return cache[multi]
    prev = diff_cached(multi[:-1], param_syms, cache)
    deriv = sp.diff(prev, param_syms[multi[-1]])
    cache[multi] = deriv
    return deriv


def is_hand_edge_limit(formula_name, values):
    """Return True if the point uses an analytic limit instead of direct evaluation."""
    if formula_name == "weibull" and values[4] == 0.0:
        return True
    if formula_name == "hill" and values[4] == 0.0:
        return True
    if formula_name == "gammapulse" and values[3] == 0.0:
        return True
    return False


def format_hi(w):
    """Convert an mpmath value to the nearest double; tiny values count as zero."""
    if w == 0:
        return 0.0
    try:
        hi = float(w)
    except OverflowError:
        hi = math.inf if w > 0 else -math.inf
    if math.isfinite(hi) and abs(hi) < FORMULA_ZERO_MAG:
        return 0.0
    return hi


def eval_hand_edge_limit(formula_name, values, tuples):
    """Evaluate exact analytic limits where direct expressions are 0 * inf."""
    with mp.workprec(200):
        out = []
        if formula_name == "weibull":
            asym = mp.mpf(values[0])
            drop = mp.mpf(values[1])
            for m in tuples:
                if len(m) == 0:
                    out.append(format_hi(asym - drop))
                elif m == (0,):
                    out.append(1.0)
                elif m == (1,):
                    out.append(-1.0)
                else:
                    out.append(0.0)
        elif formula_name == "hill":
            e0 = mp.mpf(values[0])
            for m in tuples:
                if len(m) == 0:
                    out.append(format_hi(e0))
                elif m == (0,):
                    out.append(1.0)
                else:
                    out.append(0.0)
        elif formula_name == "gammapulse":
            for _ in tuples:
                out.append(0.0)
        else:
            raise ValueError(f"No hand edge limit for {formula_name}")
        return out


def is_exact_zero_at_point(expr, all_syms, values):
    """Return True if expr is symbolically zero at the exact float inputs."""
    subs_map = {}
    for sym, val in zip(all_syms, values):
        frac = Fraction(val)
        subs_map[sym] = sp.Rational(frac.numerator, frac.denominator)
    subbed = expr.subs(subs_map)
    if subbed == sp.S.Zero:
        return True
    if sp.expand(subbed) == sp.S.Zero:
        return True
    if sp.simplify(subbed) == sp.S.Zero:
        return True
    return False


def eval_adaptive_hi(
    func, values, is_sym_zero, formula_name, point_idx, tuples, exprs, all_syms
):
    """Evaluate lambdified expressions with precision doubling until stable."""
    tol = mp.mpf(2) ** -160
    zero_mask = list(is_sym_zero)
    prec = 200
    with mp.workprec(prec):
        mp_args = [mp.mpf(v) for v in values]
        prev = list(func(*mp_args))
    prec = 400
    while True:
        with mp.workprec(prec):
            mp_args = [mp.mpf(v) for v in values]
            curr = list(func(*mp_args))
            bad_tuple = None
            for i, m in enumerate(tuples):
                if zero_mask[i]:
                    continue
                a = prev[i]
                b = curr[i]
                if a == 0 and b == 0:
                    continue
                not_converged = (
                    (a == 0 or b == 0)
                    or abs(a - b) / max(abs(a), abs(b)) > tol
                )
                if not_converged:
                    shrinking_to_zero = prec >= 800 and (
                        (b == 0 and a != 0)
                        or (a != 0 and abs(b) < abs(a) * tol)
                    )
                    if shrinking_to_zero and is_exact_zero_at_point(
                        exprs[i], all_syms, values
                    ):
                        zero_mask[i] = True
                        continue
                    bad_tuple = m
                    break
            if bad_tuple is None:
                res = []
                for i in range(len(tuples)):
                    if zero_mask[i] or (prev[i] == 0 and curr[i] == 0):
                        res.append(0.0)
                    else:
                        res.append(format_hi(curr[i]))
                return res
        if prec >= 12800:
            raise RuntimeError(
                f"Precision failed to converge by {prec} bits for "
                f"formula={formula_name}, point={point_idx}, tuple={bad_tuple}"
            )
        prev = curr
        prec *= 2


def compute_formula_worker(formula_index):
    """Evaluate all reference points and derivative orders for one formula."""
    formulas = build_formulas()
    name, _pnames, _dnames, param_syms, data_syms, expr = formulas[formula_index]
    npar = len(param_syms)
    all_syms = list(param_syms) + list(data_syms)
    points = build_formula_points(name)
    cache = {(): expr}
    rng = random.Random(SEED)

    point_rows = []
    for pt_idx, values in enumerate(points):
        values_str = ";".join(float(v).hex() for v in values)
        point_rows.append((name, pt_idx, values_str))

    value_rows = []
    for order in range(KMAX + 1):
        all_tuples = list(itertools.combinations_with_replacement(range(npar), order))
        keep_zeros = False
        if name == "richards" and order in (4, 5, 6):
            positions = sorted(rng.sample(range(len(all_tuples)), 60))
            keep_zeros = True
        else:
            positions = list(range(len(all_tuples)))
        tuples = [all_tuples[pos] for pos in positions]
        exprs = [diff_cached(m, param_syms, cache) for m in tuples]
        is_sym_zero = [e == sp.S.Zero for e in exprs]
        func = sp.lambdify(all_syms, exprs, modules="mpmath", cse=True)

        for pt_idx, values in enumerate(points):
            if is_hand_edge_limit(name, values):
                hi_list = eval_hand_edge_limit(name, values, tuples)
            else:
                hi_list = eval_adaptive_hi(
                    func,
                    values,
                    is_sym_zero,
                    name,
                    pt_idx,
                    tuples,
                    exprs,
                    all_syms,
                )
            for pos, hi in zip(positions, hi_list):
                if hi == 0.0:
                    if keep_zeros:
                        value_rows.append((name, pt_idx, order, pos, "0x0.0p+0"))
                    continue
                hi_s = hi.hex() if math.isfinite(hi) else ("inf" if hi > 0 else "-inf")
                value_rows.append((name, pt_idx, order, pos, hi_s))

    print(f"done: {name}", flush=True)
    return point_rows, value_rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    prim_pts = sample_primitive_points()
    prim_tasks = [
        (prim_idx, u)
        for prim_idx in range(len(PRIMITIVE_NAMES))
        for u in prim_pts[prim_idx]
    ]
    power_pairs = sample_power_points()
    n_formulas = len(build_formulas())

    with Pool(8) as pool:
        prim_results = pool.map(compute_primitive_worker, prim_tasks)
        power_results = pool.map(compute_power_worker, power_pairs)
        formula_results = pool.map(compute_formula_worker, range(n_formulas))

    prim_path = OUT / "formula_primitives.csv"
    n_prim = 0
    n_prim_dropped = 0
    with open(prim_path, "w", newline="\n", encoding="utf-8") as f:
        f.write("code,u,hi,lo\n")
        for kept, dropped in prim_results:
            for pname, k, u, reason in dropped:
                print(f"dropped primitive {pname}[{k}] at u={u!r} ({reason})")
                n_prim_dropped += 1
            for code, u, hi, lo in kept:
                f.write(f"{code.hex()},{u.hex()},{hi.hex()},{lo.hex()}\n")
                n_prim += 1
    print(f"{prim_path.name}: {n_prim} rows ({n_prim_dropped} dropped)")

    power_path = OUT / "formula_power.csv"
    n_power = 0
    n_power_dropped = 0
    with open(power_path, "w", newline="\n", encoding="utf-8") as f:
        f.write("code,t,p,hi,lo\n")
        for kept, dropped in power_results:
            for j, k, t, p, reason in dropped:
                print(f"dropped power ({j},{k}) at t={t!r}, p={p!r} ({reason})")
                n_power_dropped += 1
            for code, t, p, hi, lo in kept:
                f.write(f"{code.hex()},{t.hex()},{p.hex()},{hi.hex()},{lo.hex()}\n")
                n_power += 1
    print(f"{power_path.name}: {n_power} rows ({n_power_dropped} dropped)")

    points_path = OUT / "formula_points.csv"
    values_path = OUT / "formula_values.csv"
    n_pts = 0
    n_vals = 0
    with open(points_path, "w", newline="\n", encoding="utf-8") as fp, open(
        values_path, "w", newline="\n", encoding="utf-8"
    ) as fv:
        wp = csv.writer(fp, lineterminator="\n")
        wv = csv.writer(fv, lineterminator="\n")
        wp.writerow(["formula", "point", "values"])
        wv.writerow(["formula", "point", "order", "position", "hi"])
        for point_rows, value_rows in formula_results:
            for row in point_rows:
                wp.writerow(row)
                n_pts += 1
            for row in value_rows:
                wv.writerow(row)
                n_vals += 1
    print(f"{points_path.name}: {n_pts} rows")
    print(f"{values_path.name}: {n_vals} rows")


if __name__ == "__main__":
    main()
