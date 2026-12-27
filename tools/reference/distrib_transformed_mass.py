"""Reference values of log f(y), log F(y), log S(y), log M and their parameter derivatives up to order 6
for Y = g(X) when g is a monotone map with restricted domain (0, d2).

Usage (from the repository root):  python -I tools/reference/distrib_transformed_mass.py

File tests/data/reference/distrib_transformed_mass.csv, one row per value:
    case, what, a, b, hi, lo, p1, p2, y
with hi, lo, p1, p2, y in hexadecimal:
    case 0: X ~ Gaussian(p1, p2), g(x) = log x, domain (0, inf)
    case 1: X ~ Gaussian(p1, p2), g(x) = 1/x (decreasing), domain (0, inf)
    case 2: X ~ Gamma(mean p1, dispersion p2; shape s = 1/p2, scale c = p1 p2),
            g(x) = log(x / (1 - x)), domain (0, 1)
    what 0: log f(y) = log f_X(h(y)) + log |h'(y)|, only (a, b) = (0, 0)
    what 1: log F(y) = log P(0 < X < d2 and g(X) <= y)
    what 2: log S(y) = log P(0 < X < d2 and g(X) > y)
    what 3: log M    = log P(0 < X < d2)  (y = 0)
For what = 1, 2, 3, every partial derivative d^(a+b)/(dp1^a dp2^b) with a, b >= 0 and a + b <= 6
is computed at fixed y = float(g(x0)), with x = h(y) evaluated at the working precision.

Method: P(u < X < v) via erf/erfc for Gaussian and mpmath.gammainc(s, u/c, v/c, regularized=True)
for gamma; partial derivatives by central differences of second order whose step is 2^-120 at 1200 bits (2^-100 at 1000),
so that their error is about the square of the step.

Checks: each value at 1000 and at 1200 bits, each precision with its own step, agreeing to 2^-110 relative (or, for a derivative,
to 2^-110 of the largest absolute component with the same a + b, what and point); F, S and M
for (a, b) = (0, 0) against 200-bit mpmath.quad of the density of X over the same interval,
to 1e-25 relative (splitting at p1 when inside, truncating infinity at p1 + 60 p2, and changing
variable to t = x^s for gamma with s < 1).
"""
import math
from pathlib import Path

import mpmath
from mpmath import mpf

OUT = Path(__file__).resolve().parents[2] / "tests" / "data" / "reference" / "distrib_transformed_mass.csv"
TOL = mpf(2) ** -110
QUAD_TOL = mpf("1e-25")
ORDERS = [(a, k - a) for k in range(7) for a in range(k + 1)]


def g_float(case, x0):
    if case == 0:
        return math.log(x0)
    if case == 1:
        return 1.0 / x0
    return math.log(x0 / (1.0 - x0))


def inv_g(case, y):
    if case == 0:
        return mpmath.exp(y)
    if case == 1:
        return mpf(1) / y
    return mpf(1) / (1 + mpmath.exp(-y))


def log_abs_h_prime(case, y):
    if case == 0:
        return y
    if case == 1:
        return -2 * mpmath.log(y)
    return -y - 2 * mpmath.log(1 + mpmath.exp(-y))


def interval(case, what, x):
    if what == 3:
        return mpf(0), (None if case in (0, 1) else mpf(1))
    if case == 1:
        return (x, None) if what == 1 else (mpf(0), x)
    d2 = None if case == 0 else mpf(1)
    return (mpf(0), x) if what == 1 else (x, d2)


def log_density(case, y, p1, p2):
    x = inv_g(case, y)
    if case in (0, 1):
        log_fx = -mpmath.log(2 * mpmath.pi) / 2 - mpmath.log(p2) - ((x - p1) / p2) ** 2 / 2
    else:
        s = 1 / p2
        c = p1 * p2
        log_fx = (s - 1) * mpmath.log(x) - x / c - mpmath.loggamma(s) - s * mpmath.log(c)
    return log_fx + log_abs_h_prime(case, y)


def log_prob(case, u, v, p1, p2):
    if case in (0, 1):
        scale = p2 * mpmath.sqrt(2)
        a = (u - p1) / scale
        if v is None:
            if a < 0:
                return mpmath.log1p(-mpmath.erfc(-a) / 2)
            return mpmath.log(mpmath.erfc(a) / 2)
        b = (v - p1) / scale
        if a >= 0:
            return mpmath.log((mpmath.erfc(a) - mpmath.erfc(b)) / 2)
        if b <= 0:
            return mpmath.log((mpmath.erfc(-b) - mpmath.erfc(-a)) / 2)
        if b - a > 2:
            return mpmath.log1p(-(mpmath.erfc(b) + mpmath.erfc(-a)) / 2)
        return mpmath.log((mpmath.erf(b) - mpmath.erf(a)) / 2)
    s = 1 / p2
    c = p1 * p2
    return mpmath.log(mpmath.gammainc(s, u / c, v / c, regularized=True))


def eval_derivatives(case, what, y, p1, p2):
    """{(a, b): d^(a+b) log P / (dp1^a dp2^b)} by central differences of order 2, step 2^-(prec / 10), on one grid"""
    x = None if what == 3 else inv_g(case, mpf(y))
    u, v = interval(case, what, x)
    h = mpf(2) ** -(mpmath.mp.prec // 10)
    h1, h2 = h * max(1, abs(mpf(p1))), h * mpf(p2)
    seen = {}

    def f(i, j):  # half steps
        if (i, j) not in seen:
            seen[i, j] = log_prob(case, u, v, mpf(p1) + i * h1 / 2, mpf(p2) + j * h2 / 2)
        return seen[i, j]

    out = {}
    for a, b in ORDERS:
        d = mpf(0)
        for i in range(a + 1):
            for j in range(b + 1):
                d += (-1) ** (i + j) * mpmath.binomial(a, i) * mpmath.binomial(b, j) * f(a - 2 * i, b - 2 * j)
        out[a, b] = d / h1 ** a / h2 ** b
    return out


def check_quad(case, what, p1, p2, y, log_val):
    with mpmath.workprec(200):
        p1_m, p2_m = mpf(p1), mpf(p2)
        x = None if what == 3 else inv_g(case, mpf(y))
        u, v = interval(case, what, x)
        if case in (0, 1):
            hi = p1_m + 60 * p2_m if v is None else v
            pts = [u, p1_m, hi] if u < p1_m < hi else [u, hi]
            inv_norm = 1 / (p2_m * mpmath.sqrt(2 * mpmath.pi))
            density = lambda t: inv_norm * mpmath.exp(-((t - p1_m) / p2_m) ** 2 / 2)
            q = mpmath.quad(density, pts, maxdegree=12)
        else:
            s = 1 / p2_m
            c = p1_m * p2_m
            hi = v
            if s < 1:
                pts = [u ** s, p1_m ** s, hi ** s] if u < p1_m < hi else [u ** s, hi ** s]
                denom = mpmath.gamma(s) * c ** s * s
                inv_s = 1 / s
                density = lambda t: mpmath.exp(-(t ** inv_s) / c) / denom
                q = mpmath.quad(density, pts, maxdegree=12)
            else:
                pts = [u, p1_m, hi] if u < p1_m < hi else [u, hi]
                denom = mpmath.gamma(s) * c ** s
                density = lambda t: t ** (s - 1) * mpmath.exp(-t / c) / denom
                q = mpmath.quad(density, pts, maxdegree=12)
        assert abs(q / mpmath.exp(log_val) - 1) < QUAD_TOL, (case, what, p1, p2, y)


def split(x):
    hi = float(x)
    return hi, float(x - mpf(hi))


def build_points():
    gauss_params = [
        (-10.0, 1.0, (0.01, 0.1, 0.5, 1.0)),
        (-1.0, 1.0, (0.01, 0.1, 0.5, 1.0)),
        (0.5, 1.3, (0.01, 0.1, 0.5, 1.0)),
        (5.0, 1.0, tuple(5.0 + z * 1.0 for z in (-2.0, -0.5, 0.5, 2.0))),
        (170.0, 10.0, tuple(170.0 + z * 10.0 for z in (-2.0, -0.5, 0.5, 2.0))),
    ]
    gamma_params = [
        (0.3, 0.5, (0.02, 0.3, 0.7, 0.98)),
        (1.0, 1.0, (0.02, 0.3, 0.7, 0.98)),
        (3.0, 0.2, (0.02, 0.3, 0.7, 0.98)),
        (0.05, 2.0, (0.02, 0.3, 0.7, 0.98)),
    ]
    points = []
    for case in (0, 1):
        for p1, p2, x0s in gauss_params:
            points.append((case, p1, p2, x0s))
    for p1, p2, x0s in gamma_params:
        points.append((2, p1, p2, x0s))
    return points


def main():
    rows = []
    counts = {0: 0, 1: 0, 2: 0}
    for case, p1, p2, x0s in build_points():
        p1, p2 = float(p1), float(p2)
        n_before = len(rows)
        ys = [g_float(case, x0) for x0 in x0s]

        for y in ys:
            mpmath.mp.prec = 1000
            v_lo = log_density(case, mpf(y), mpf(p1), mpf(p2))
            mpmath.mp.prec = 1200
            v_hi = log_density(case, mpf(y), mpf(p1), mpf(p2))
            assert abs(v_lo - v_hi) <= TOL * abs(v_hi), (case, 0, p1, p2, y)
            hi, lo = split(v_hi)
            rows.append(f"{case},0,0,0,{hi.hex()},{lo.hex()},{p1.hex()},{p2.hex()},{y.hex()}")

            for what in (1, 2):
                mpmath.mp.prec = 1000
                d_lo = eval_derivatives(case, what, y, p1, p2)
                mpmath.mp.prec = 1200
                d_hi = eval_derivatives(case, what, y, p1, p2)
                for k in range(7):
                    pairs = [(a, k - a) for a in range(k + 1)]
                    scale = max(abs(d_hi[ab]) for ab in pairs)
                    for a, b in pairs:
                        assert abs(d_lo[(a, b)] - d_hi[(a, b)]) <= TOL * scale, (case, what, p1, p2, y, a, b)
                check_quad(case, what, p1, p2, y, d_hi[(0, 0)])
                for a, b in ORDERS:
                    hi, lo = split(d_hi[(a, b)])
                    rows.append(f"{case},{what},{a},{b},{hi.hex()},{lo.hex()},{p1.hex()},{p2.hex()},{y.hex()}")

        y0 = 0.0
        mpmath.mp.prec = 1000
        d_lo = eval_derivatives(case, 3, y0, p1, p2)
        mpmath.mp.prec = 1200
        d_hi = eval_derivatives(case, 3, y0, p1, p2)
        for k in range(7):
            pairs = [(a, k - a) for a in range(k + 1)]
            scale = max(abs(d_hi[ab]) for ab in pairs)
            for a, b in pairs:
                assert abs(d_lo[(a, b)] - d_hi[(a, b)]) <= TOL * scale, (case, 3, p1, p2, y0, a, b)
        check_quad(case, 3, p1, p2, y0, d_hi[(0, 0)])
        for a, b in ORDERS:
            hi, lo = split(d_hi[(a, b)])
            rows.append(f"{case},3,{a},{b},{hi.hex()},{lo.hex()},{p1.hex()},{p2.hex()},{y0.hex()}")

        n_pair = len(rows) - n_before
        counts[case] += n_pair
        print(f"case {case} p1={p1} p2={p2}: {n_pair} values", flush=True)

    OUT.write_text("case,what,a,b,hi,lo,p1,p2,y\n" + "\n".join(rows) + "\n", newline="\n")
    print(f"{len(rows)} values (case 0: {counts[0]}, case 1: {counts[1]}, case 2: {counts[2]})")


if __name__ == "__main__":
    main()
