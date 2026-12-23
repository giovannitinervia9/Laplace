"""Reference values for the special nonlinear models to derivative order 6,
computed with mpmath and SymPy from each curve's usual mathematical form.

Usage (from the repository root):  python -I tools/reference/nonlinear_models.py

Files written to tests/data/reference/ (LF line endings, hexadecimal doubles):
    nonlinear_models_points.csv  model,scale,point,values
    nonlinear_models_values.csv  model,scale,point,order,position,hi

Methods:
  - Each curve is differentiated symbolically order by order in SymPy in its
    usual form (never the cancellation-free form of nonlinear_models.hpp),
    with cached prefixes and CSE lambdification to mpmath.
  - Scale 1 replaces every positive parameter p by exp(eta_p) and
    differentiates with respect to eta_p; scale 0 differentiates with respect
    to the natural parameters.
  - Values are evaluated with precision doubling from 200 bits until two
    consecutive precisions agree to 2^-160 relative. Analytic limits are used
    at t = 0 for hill, weibull_growth, and gamma_pulse, and a 2^-600
    perturbation at >= 8000 bits is used for the removable 0/0 of
    compartment1 at ka = Cl / V.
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
FORMULA_ZERO_MAG = 1e-300


def build_models():
    """Return list of (name, param_names, positive_mask, data_names, param_syms, data_syms, expr)."""
    A, L, xm, s, nu, t = sp.symbols("A L xm s nu t")
    b, h, K, x = sp.symbols("b h K x")
    r, t0, A1, r1, A2, r2 = sp.symbols("r t0 A1 r1 A2 r2")
    ka, Cl, V, D, tm = sp.symbols("ka Cl V D tm")

    z = (t - xm) / s

    return [
        (
            "logistic3",
            ["A", "xm", "s"],
            [False, False, True],
            ["t"],
            [A, xm, s],
            [t],
            A / (1 + sp.exp(-z)),
        ),
        (
            "logistic4",
            ["L", "A", "xm", "s"],
            [False, False, False, True],
            ["t"],
            [L, A, xm, s],
            [t],
            L + (A - L) / (1 + sp.exp(-z)),
        ),
        (
            "richards5",
            ["L", "A", "xm", "s", "nu"],
            [False, False, False, True, True],
            ["t"],
            [L, A, xm, s, nu],
            [t],
            L + (A - L) * (1 + nu * sp.exp(-z)) ** (-1 / nu),
        ),
        (
            "gompertz",
            ["A", "xm", "s"],
            [False, False, True],
            ["t"],
            [A, xm, s],
            [t],
            A * sp.exp(-sp.exp(-z)),
        ),
        (
            "weibull_growth",
            ["L", "A", "b", "h"],
            [False, False, True, True],
            ["t"],
            [L, A, b, h],
            [t],
            L + (A - L) * (1 - sp.exp(-(t / b) ** h)),
        ),
        (
            "michaelis_menten",
            ["A", "K"],
            [False, True],
            ["x"],
            [A, K],
            [x],
            A * x / (K + x),
        ),
        (
            "hill",
            ["L", "A", "K", "h"],
            [False, False, True, True],
            ["x"],
            [L, A, K, h],
            [x],
            L + (A - L) * x ** h / (K ** h + x ** h),
        ),
        (
            "asymptotic_exponential",
            ["L", "A", "r"],
            [False, False, True],
            ["t"],
            [L, A, r],
            [t],
            A + (L - A) * sp.exp(-r * t),
        ),
        (
            "von_bertalanffy",
            ["A", "r", "t0"],
            [False, True, False],
            ["t"],
            [A, r, t0],
            [t],
            A * (1 - sp.exp(-r * (t - t0))),
        ),
        (
            "biexponential",
            ["A1", "r1", "A2", "r2"],
            [False, True, False, True],
            ["t"],
            [A1, r1, A2, r2],
            [t],
            A1 * sp.exp(-r1 * t) + A2 * sp.exp(-r2 * t),
        ),
        (
            "compartment1",
            ["ka", "Cl", "V"],
            [True, True, True],
            ["D", "t"],
            [ka, Cl, V],
            [D, t],
            D * ka / (V * (ka - Cl / V)) * (sp.exp(-Cl / V * t) - sp.exp(-ka * t)),
        ),
        (
            "gamma_pulse",
            ["A", "tm", "h"],
            [False, True, True],
            ["t"],
            [A, tm, h],
            [t],
            A * (t / tm) ** h * sp.exp(h * (1 - t / tm)),
        ),
    ]


def build_model_points(name, scale):
    """Return list of value tuples (coordinates then data) for (name, scale)."""
    pts = []
    if scale == 1:
        if name == "logistic3":
            for t in (1.5, -4.0, 30.0, -40.0, 800.0, -600.0):
                pts.append((3.0, 1.0, 0.0, float(t)))
            pts.append((3.0, 1.0, 1.2, 2.0))
        elif name == "logistic4":
            for t in (1.5, -4.0, 30.0, -40.0, 800.0):
                pts.append((0.5, 3.0, 1.0, 0.0, float(t)))
            pts.append((3.0, 0.0, 1.0, 0.0, 20.0))
        elif name == "richards5":
            for n in (-6.0, -1.0, 0.0, 1.5):
                for t in (1.5, -3.0, 30.0, -40.0):
                    pts.append((0.5, 3.0, 1.0, 0.0, float(n), float(t)))
        elif name == "gompertz":
            for t in (1.5, -2.0, 30.0, -4.0):
                pts.append((3.0, 1.0, 0.0, float(t)))
        elif name == "weibull_growth":
            for t in (1e-4, 0.3, 3.0, 20.0, 0.0):
                pts.append((0.5, 3.0, 1.0, 0.7, float(t)))
        elif name == "michaelis_menten":
            for x in (1e-6, 0.7, 5.0, 1e6, 0.0):
                pts.append((3.0, 0.0, float(x)))
        elif name == "hill":
            for x in (1e-4, 0.3, 3.0, 1000.0, 1e8, 0.0):
                pts.append((0.5, 3.0, 1.0, 0.7, float(x)))
        elif name == "asymptotic_exponential":
            for t in (1e-9, 0.5, 4.0, 100.0, 0.0):
                pts.append((0.0, 3.0, -1.0, float(t)))
            pts.append((0.5, 3.0, -1.0, 2.0))
        elif name == "von_bertalanffy":
            for t in (0.5000001, 1.0, 4.0, 100.0, -1.0):
                pts.append((3.0, -1.0, 0.5, float(t)))
        elif name == "biexponential":
            for t in (1e-4, 0.5, 4.0, 100.0, 0.0):
                pts.append((3.0, 1.0, 1.0, -1.0, float(t)))
        elif name == "compartment1":
            for pars in ((0.5, -1.0, 1.0), (-1.999, -1.0, 1.0), (-2.0, -1.0, 1.0), (-5.0, -1.0, 1.0)):
                for t in (1e-6, 0.5, 10.0, 200.0, 0.0):
                    pts.append(pars + (4.0, float(t)))
        elif name == "gamma_pulse":
            for pars in ((3.0, 1.0, 0.0), (3.0, 1.0, 3.0)):
                for t in (1e-4, 0.5, 2.7, 3.0, 40.0, 0.0):
                    pts.append(pars + (float(t),))
        else:
            raise ValueError(f"Unknown model: {name}")
    elif scale == 0:
        scale0_pts = {
            "logistic3": (3.0, 1.0, 0.8, 1.5),
            "logistic4": (0.5, 3.0, 1.0, 0.8, 1.5),
            "richards5": (0.5, 3.0, 1.0, 0.8, 0.6, 1.5),
            "gompertz": (3.0, 1.0, 0.8, 1.5),
            "weibull_growth": (0.5, 3.0, 2.0, 1.7, 1.5),
            "michaelis_menten": (3.0, 0.8, 1.5),
            "hill": (0.5, 3.0, 2.0, 1.7, 1.5),
            "asymptotic_exponential": (0.5, 3.0, 0.4, 1.5),
            "von_bertalanffy": (3.0, 0.4, 0.5, 1.5),
            "biexponential": (3.0, 2.0, 1.0, 0.3, 1.5),
            "compartment1": (1.4, 0.4, 2.5, 4.0, 1.5),
            "gamma_pulse": (3.0, 2.0, 1.7, 1.5),
        }
        pts.append(scale0_pts[name])
    else:
        raise ValueError(f"Unknown scale: {scale}")
    return pts


def diff_cached(multi, param_syms, cache):
    """Compute derivative for multi-index using cached prefix derivatives."""
    if multi in cache:
        return cache[multi]
    prev = diff_cached(multi[:-1], param_syms, cache)
    deriv = sp.diff(prev, param_syms[multi[-1]])
    cache[multi] = deriv
    return deriv


def is_hand_edge_limit(name, values):
    """Return True if the point uses an analytic limit at t = 0 (or x = 0)."""
    if name in ("weibull_growth", "hill") and values[4] == 0.0:
        return True
    if name == "gamma_pulse" and values[3] == 0.0:
        return True
    return False


def is_compartment_removable(name, scale, values):
    """Return True at compartment1's exact ka = Cl / V point (-2, -1, 1) on scale 1."""
    return name == "compartment1" and scale == 1 and values[:3] == (-2.0, -1.0, 1.0)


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


def eval_hand_edge_limit(name, values, tuples):
    """Evaluate exact analytic limits where direct expressions are 0 * inf."""
    with mp.workprec(200):
        out = []
        if name in ("weibull_growth", "hill"):
            level = mp.mpf(values[0])
            for m in tuples:
                if len(m) == 0:
                    out.append(format_hi(level))
                elif m == (0,):
                    out.append(1.0)
                else:
                    out.append(0.0)
        elif name == "gamma_pulse":
            for _ in tuples:
                out.append(0.0)
        else:
            raise ValueError(f"No hand edge limit for {name}")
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
    func,
    values,
    is_sym_zero,
    model_name,
    scale,
    point_idx,
    tuples,
    exprs,
    all_syms,
    perturb_ka=False,
):
    """Evaluate lambdified expressions with precision doubling until stable.

    When perturb_ka is True (compartment1 at ka = Cl / V exactly, a removable
    0/0 singularity), the coordinate ka is replaced by ka + 2^-600 at a working
    precision of at least 8000 bits: the perturbation error is of the order of
    2^-600 and the division by (ka - ke)^7 costs at most 4200 bits.
    """
    tol = mp.mpf(2) ** -160
    zero_mask = list(is_sym_zero)
    start_prec = 8000 if perturb_ka else 200
    max_prec = 32000 if perturb_ka else 12800

    def make_mp_args():
        args = [mp.mpf(v) for v in values]
        if perturb_ka:
            args[0] = args[0] + mp.ldexp(1, -600)
        return args

    prec = start_prec
    with mp.workprec(prec):
        prev = list(func(*make_mp_args()))
    prec = start_prec * 2
    while True:
        with mp.workprec(prec):
            curr = list(func(*make_mp_args()))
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
                    shrinking_to_zero = (not perturb_ka) and prec >= 800 and (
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
        if prec >= max_prec:
            raise RuntimeError(
                f"Precision failed to converge by {prec} bits for "
                f"model={model_name}, scale={scale}, point={point_idx}, tuple={bad_tuple}"
            )
        prev = curr
        prec *= 2


def compute_model_worker(task):
    """Evaluate all reference points and derivative orders for one (model, scale)."""
    model_index, scale = task
    models = build_models()
    name, _pnames, positive_mask, _dnames, param_syms, data_syms, expr = models[model_index]
    if scale == 1:
        subs_map = {sym: sp.exp(sym) for sym, pos in zip(param_syms, positive_mask) if pos}
        expr = expr.subs(subs_map, simultaneous=True)

    npar = len(param_syms)
    all_syms = list(param_syms) + list(data_syms)
    points = build_model_points(name, scale)
    cache = {(): expr}
    rng = random.Random(SEED)

    point_rows = []
    for pt_idx, values in enumerate(points):
        values_str = ";".join(float(v).hex() for v in values)
        point_rows.append((name, scale, pt_idx, values_str))

    value_rows = []
    for order in range(KMAX + 1):
        all_tuples = list(itertools.combinations_with_replacement(range(npar), order))
        keep_zeros = False
        if name == "richards5" and order in (4, 5, 6):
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
                    scale,
                    pt_idx,
                    tuples,
                    exprs,
                    all_syms,
                    perturb_ka=is_compartment_removable(name, scale, values),
                )
            for pos, hi in zip(positions, hi_list):
                if hi == 0.0:
                    if keep_zeros:
                        value_rows.append((name, scale, pt_idx, order, pos, "0x0.0p+0"))
                    continue
                hi_s = hi.hex() if math.isfinite(hi) else ("inf" if hi > 0 else "-inf")
                value_rows.append((name, scale, pt_idx, order, pos, hi_s))

    print(f"done: {name} scale {scale}", flush=True)
    return point_rows, value_rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    n_models = len(build_models())
    tasks = [(idx, scale) for idx in range(n_models) for scale in (1, 0)]

    with Pool(4) as pool:
        results = pool.map(compute_model_worker, tasks)

    points_path = OUT / "nonlinear_models_points.csv"
    values_path = OUT / "nonlinear_models_values.csv"
    n_pts = 0
    n_vals = 0
    with open(points_path, "w", newline="\n", encoding="utf-8") as fp, open(
        values_path, "w", newline="\n", encoding="utf-8"
    ) as fv:
        wp = csv.writer(fp, lineterminator="\n")
        wv = csv.writer(fv, lineterminator="\n")
        wp.writerow(["model", "scale", "point", "values"])
        wv.writerow(["model", "scale", "point", "order", "position", "hi"])
        for point_rows, value_rows in results:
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
