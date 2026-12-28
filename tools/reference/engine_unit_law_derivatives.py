"""mpmath references for the parameter derivatives of the quantities of the law of a unit
(laplace::engine::unit_law_operations), by central differences from the definition of each law.

Usage (from the repository root):  python -I tools/reference/engine_unit_law_derivatives.py

One row per cell and parameter index j:
    law, p0 .. p6 (the parameters, 0 where the law has fewer), size, after, up_to, y, probability, j,
    d_cdf, d_quantile, d_mean, d_variance
numbers as hexadecimal doubles, or -inf, inf, nan. The window is (after, up_to]; F(y), the quantile at
probability, the mean and the variance are those of the law given that the response is in it. Parameters
are taken at the exact values of the doubles nearest to the decimals, and derivatives are central
differences (g(p + h) - g(p - h)) / (2 h) at h = 1e-9 and 40 decimal digits.
"""
import importlib.util
from pathlib import Path

import mpmath as mp

_SPEC = importlib.util.spec_from_file_location(
    "engine_unit_law", Path(__file__).resolve().with_name("engine_unit_law.py")
)
u = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(u)

mp.mp.dps = 40
INF = mp.inf
NONE = (-INF, INF)
STEP = mp.mpf("1e-9")
OUT = Path(__file__).resolve().parents[2] / "tests" / "data" / "reference" / "engine_unit_law_derivatives.csv"

CELLS = [  # law, parameters, size, window, y, probability
    ("gaussian1", (0.4, 1.3), 0, NONE, 2.5, 0.9),
    ("gaussian1", (0.4, 1.3), 0, (-1.0, 2.0), 0.4, 0.3),
    ("gamma1", (2.0, 0.3), 0, NONE, 1.7, 0.25),
    ("gamma1", (2.0, 0.3), 0, (1.0, 3.0), 1.5, 0.8),
    ("student_t1", (3.0, 2.0, 2.5), 0, NONE, -20.0, 0.01),
    ("student_t1", (3.0, 2.0, 5.0), 0, (0.0, INF), 3.5, 0.5),
    ("skewt", (1.0, 0.7, -3.0, 6.0), 0, NONE, 0.5, 0.4),
    ("poisson", (3.5,), 0, NONE, 3.0, None),
    ("negbin2", (6.0, 0.8), 0, (0.0, 25.0), 4.0, None),
    ("gamma1_adjusted", (2.0, 0.3, -1.0), 0, NONE, 1.7, 0.7),
    ("gaussian1_mixture2", (-1.0, 0.5, 2.0, 1.2, 0.3), 0, NONE, 0.5, 0.6),
]


def exact_double(x):
    if x is None:
        return None
    if mp.isinf(x):
        return -INF if x < 0 else INF
    return mp.mpf(float(x))


def window_z(law, a, b):
    (la, ua), (lb, ub) = law.tails(a), law.tails(b)
    z = lb - la if la <= ua else ua - ub
    return la, z


def quantile(law, a, b, la, z, prob):
    if not isinstance(law, u.Continuous) or prob is None:
        return None
    for pt, _ in law.atoms:
        if a < pt <= b:
            fb = (law.before(pt)[0] - la) / z
            fa = (law.tails(pt)[0] - la) / z
            if fb <= prob <= fa:
                return None
    lo_lim = max(a, law.support)
    hi_lim = b
    c = law.c
    if lo_lim > -INF and hi_lim < INF:
        c = min(max(c, lo_lim + (hi_lim - lo_lim) / 1000), hi_lim - (hi_lim - lo_lim) / 1000)
    elif lo_lim > -INF:
        c = max(c, lo_lim + law.s / 10)
    elif hi_lim < INF:
        c = min(c, hi_lim - law.s / 10)
    f = lambda x: (law.tails(x)[0] - la) / z - prob
    lo, hi, step = c, c, law.s
    while f(lo) > 0:
        hi = lo
        lo = max(lo_lim, lo - step) if lo_lim > -INF else lo - step
        step *= 2
        if lo == lo_lim:
            break
    step = law.s
    while f(hi) < 0:
        lo = hi
        hi = min(hi_lim, hi + step) if hi_lim < INF else hi + step
        step *= 2
        if hi == hi_lim:
            break
    if f(lo) == 0:
        return lo
    if f(hi) == 0:
        return hi
    return mp.findroot(f, (lo, hi), solver="anderson", tol=mp.mpf("1e-30"))


def evaluate(name, p, size, a, b, y, prob):
    law = u.LAWS[name](p, size)
    la, z = window_z(law, a, b)
    cdf_val = (law.tails(y)[0] - la) / z
    q_val = quantile(law, a, b, la, z, prob)
    mean = law.moment(1, mp.mpf(0), a, b)
    variance = None
    if mean is not None:
        mean /= z
        variance = law.moment(2, mean, a, b) / z
    return cdf_val, q_val, mean, variance


def difference(vp, vm):
    if vp is None or vm is None or not mp.isfinite(vp) or not mp.isfinite(vm):
        return None
    return (vp - vm) / (2 * STEP)


def rows(cell):
    name, par, size, (a, b), y, prob = cell
    p = [exact_double(x) for x in par]
    a, b, y, prob = exact_double(a), exact_double(b), exact_double(y), exact_double(prob)
    head = [name] + [u.text(x) for x in p + [mp.mpf(0)] * (7 - len(p))] + [
        str(size), u.text(a), u.text(b), u.text(y), u.text(prob)
    ]
    for j in range(len(p)):
        pp = p[:j] + [p[j] + STEP] + p[j + 1:]
        pm = p[:j] + [p[j] - STEP] + p[j + 1:]
        plus = evaluate(name, pp, size, a, b, y, prob)
        minus = evaluate(name, pm, size, a, b, y, prob)
        derivs = [difference(vp, vm) for vp, vm in zip(plus, minus)]
        yield head + [str(j)] + [u.text(x) for x in derivs]


if __name__ == "__main__":
    lines = ["law,p0,p1,p2,p3,p4,p5,p6,size,after,up_to,y,probability,j,d_cdf,d_quantile,d_mean,d_variance"]
    for cell in CELLS:
        for r in rows(cell):
            lines.append(",".join(r))
        print(cell[:4], "last", lines[-1].split(",")[-4:], flush=True)
    OUT.write_text("\n".join(lines) + "\n", encoding="ascii", newline="\n")
