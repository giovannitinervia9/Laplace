"""Reference values of the regime2 recursion step, from its definition.

The step of a two-state hidden Markov chain: from the predicted log-odds z and the log-ratio of the
two component densities g = log f_0 - log f_1 (which may be +-inf when a density is zero), the
filtered law is p_0 = f_0 / (f_0 + f_1) = 1 / (1 + exp(-(z + g))), p_1 = 1 - p_0 (with
f_0 / f_1 = exp(z + g)), the transition rows are softmax(gamma_0, 0) and softmax(0, gamma_1), the
predicted law is p Gamma, and the step is the predicted log-odds log(pred_0 / pred_1). The rows are
on the stay chart: Gamma_00 = sigma(gamma_0), Gamma_11 = sigma(gamma_1). Written in SymPy from these
definitions (not from the factorization logit(q) of the C++), in e = exp(z + g) when z + g <= 0 or
g = -inf (derivative in z and in g: e d/de) and in h = exp(-(z + g)) otherwise (derivative: -h d/dh),
so that g = +-inf enters mpmath as e = 0 or h = 0 without infinity; differentiated to order 5 in
(z, g, gamma_0, gamma_1) and evaluated by mpmath at 50 digits at points stored as doubles.

Writes tests/data/reference/engine_regime_step.csv: the point (z, g, gamma_0, gamma_1) as hex doubles
(or inf / -inf), the order, five indices (-1 past the order), and the value as hi, lo hex doubles.
Order 0 is the value. Run with python -I from the repository root.
"""
import itertools
import math
import os

import mpmath as mp
import sympy as sp

mp.mp.dps = 50


def softmax2(x):
    e = sp.exp(x)
    return e / (e + 1), 1 / (e + 1)


def build_branch(sign):
    # sign == 1: symbol u = e = exp(z + g), p0 = u / (u + 1), d/dz = d/dg = u d/du
    # sign == -1: symbol u = h = exp(-(z + g)), p0 = 1 / (1 + u), d/dz = d/dg = -u d/du
    u, g0, g1 = sp.symbols("u g0 g1", real=True)
    if sign > 0:
        p0, p1 = u / (u + 1), 1 / (u + 1)
    else:
        p0, p1 = 1 / (1 + u), u / (1 + u)
    G00, G01 = softmax2(g0)
    G11, G10 = softmax2(g1)
    pred0 = p0 * G00 + p1 * G10
    pred1 = p0 * G01 + p1 * G11
    phi = sp.log(pred0) - sp.log(pred1)
    # Unique derivative counts (n, n0, n1) with n = count(z) + count(g) <= 5
    exprs = {(0, 0, 0): phi}
    for order in range(1, 6):
        for n in range(order + 1):
            for n0 in range(order - n + 1):
                n1 = order - n - n0
                if n1 > 0:
                    exprs[(n, n0, n1)] = sp.diff(exprs[(n, n0, n1 - 1)], g1)
                elif n0 > 0:
                    exprs[(n, n0, n1)] = sp.diff(exprs[(n, n0 - 1, n1)], g0)
                else:
                    exprs[(n, n0, n1)] = sign * u * sp.diff(exprs[(n - 1, n0, n1)], u)
    return {k: sp.lambdify((u, g0, g1), expr, modules="mpmath") for k, expr in exprs.items()}


def leave_gamma(leave):
    l = mp.mpf(leave)
    return float(mp.log((mp.mpf(1) - l) / l))


def make_points():
    # The five points of the original test, with g = log(p / (1 - p)) - z rounded to double:
    # middle, nearly observed state 1, nearly observed state 0, sticky rows, rows nearly equal
    base = [
        (0.3, 0.7, 2.0, 1.5),
        (-4.0, 1e-8, 1.0, 2.0),
        (6.0, 1 - 1e-9, 3.0, 0.5),
        (1.0, 0.5, 4.0, 4.0),
        (-0.5, 0.2, 0.1, -0.05),
    ]
    pts = []
    for zz, pp, a, b in base:
        p = mp.mpf(pp)
        gg = float(mp.log(p / (mp.mpf(1) - p)) - mp.mpf(zz))
        pts.append((float(zz), gg, float(a), float(b)))
    z = mp.mpf("0.4")
    g2 = leave_gamma("1e-2")
    g6 = leave_gamma("1e-6")
    p6 = mp.mpf("1e-6")
    q9 = mp.mpf("1e-9")
    pts.extend([
        (0.4, float(mp.log(p6 / (mp.mpf(1) - p6)) - z), g2, g2),
        (0.4, float(mp.log(p6 / (mp.mpf(1) - p6)) - z), g6, g6),
        (0.4, float(mp.log((mp.mpf(1) - q9) / q9) - z), g6, g6),
        (0.4, float("-inf"), g6, g6),
        (0.4, float("inf"), g6, g6),
    ])
    return pts


def split(x):
    hi = float(x)
    lo = float(x - mp.mpf(hi))
    return hi, lo


def fmt_double(v):
    if math.isinf(v):
        return "-inf" if v < 0 else "inf"
    return v.hex()


def main():
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    out = os.path.join(root, "tests", "data", "reference", "engine_regime_step.csv")
    fns_e = build_branch(1)
    fns_h = build_branch(-1)
    tuples = [()]
    for m in range(1, 6):
        tuples.extend(itertools.combinations_with_replacement(range(4), m))
    rows = []
    for zz, gg, a, b in make_points():
        pt = (zz, gg, a, b)
        if math.isinf(gg):
            fns = fns_e if gg < 0 else fns_h
            uval = mp.mpf(0)
        else:
            v = mp.mpf(zz) + mp.mpf(gg)
            if v <= 0:
                fns = fns_e
                uval = mp.exp(v)
            else:
                fns = fns_h
                uval = mp.exp(-v)
        args = (uval, mp.mpf(a), mp.mpf(b))
        vals = {k: f(*args) for k, f in fns.items()}
        pt_s = [fmt_double(v) for v in pt]
        for t in tuples:
            key = (t.count(0) + t.count(1), t.count(2), t.count(3))
            hi, lo = split(vals[key])
            idx = list(t) + [-1] * (5 - len(t))
            rows.append(pt_s + [str(len(t))] + [str(i) for i in idx] + [hi.hex(), lo.hex()])
    with open(out, "w", newline="\n") as fh:
        fh.write("z,g,gamma0,gamma1,order,i0,i1,i2,i3,i4,hi,lo\n")
        for r in rows:
            fh.write(",".join(r) + "\n")
    print(out, len(rows), "values")


if __name__ == "__main__":
    main()
