"""Reference values of log_weibull_distrib, the law of b = log(u) with u Weibull of mean exp(m) and shape sigma.

Usage (from the repository root):  python -I tools/reference/distrib_log_weibull.py

File tests/data/reference/distrib_log_weibull.csv, one row per value:
    kind,sigma,m,b,J,K,q,hi,lo
kind 0  log-density: J derivatives in b, K in (m, sigma) with q of them in sigma, J + K <= 6
kind 1  log F, K <= 6;   kind 2  log(1 - F), K <= 6
kind 3  quantile: the column b is the probability p
kind 4  mean (q = 0) and variance (q = 1) of b
The numbers are hexadecimal; the value is hi + lo.

Method: the DEFINITIONS, with k = sigma, a = exp(m) / Gamma(1 + 1/k), u = exp(b) and T = (u / a)^k:
the Weibull density of u times exp(b); log(1 - F) = -T and log F = log(-expm1(-T)) (or log1p(-exp(-T))
when T > 50); the quantile in closed form; the moments log(a) - euler / k and pi^2 / (6 k^2). The
derivatives are differences on seven nodes a side, with a step of 2^-60 at 600 bits and of 2^-70 at
700 bits; the other values are computed at 300 and 420 bits. A value is kept when the two computations
agree to 2^-75 relative.
"""
import math
from fractions import Fraction
from itertools import product
from multiprocessing import Pool
from pathlib import Path

import mpmath as mp

OUT = Path(__file__).resolve().parents[2] / "tests" / "data" / "reference" / "distrib_log_weibull.csv"
SIGMA = [0.1, 0.4, 1.0, 2.5, 30.0, 1000.0]
M = [0.0, 0.7]
EULER = 0.57721566490153286061


def points(sigma):
    mean0 = -(EULER + sigma * math.lgamma(1.0 + 1.0 / sigma)) / sigma
    sd = 1.2825498301618641 / sigma
    return [mean0 + k * sd for k in (-6.0, -2.0, -0.5, 0.0, 0.5, 2.0, 2.6)] + [-3.0, -12.0, -45.0, -800.0]


def log_density(b, m, sigma):
    k = sigma
    a = mp.exp(m) / mp.gamma(1 + 1 / k)
    u = mp.exp(b)
    T = (u / a) ** k
    return mp.log(k / a) + (k - 1) * mp.log(u / a) - T + b


def log_tail(upper, b, m, sigma):
    k = sigma
    a = mp.exp(m) / mp.gamma(1 + 1 / k)
    u = mp.exp(b)
    T = (u / a) ** k
    if upper:
        return -T
    if T > 50:
        return mp.log1p(-mp.exp(-T))
    return mp.log(-mp.expm1(-T))


# (step, bits) of the two computations of every value
PASSES = ((60, 600), (70, 700))


def weights():
    """w[k][i]: the weight of the node i - 3 in the derivative of order k at 0 with unit steps, exact on degree 6."""
    w = [[Fraction(0)] * 7 for _ in range(7)]
    for i in range(7):
        poly, denominator = [Fraction(1)], Fraction(1)  # Lagrange polynomial of the node, by rising powers
        for j in range(7):
            if j == i:
                continue
            up = [Fraction(0)] + poly
            poly = [u - (j - 3) * (poly[k] if k < len(poly) else 0) for k, u in enumerate(up)]
            denominator *= i - j
        for k in range(7):
            w[k][i] = math.factorial(k) * poly[k] / denominator
    return w


WEIGHTS = weights()


def derivatives(f, at, orders, step, bits):
    """The derivatives of f at `at`, one for each tuple of `orders` (total at most 6), all from one grid of 7 nodes a side."""
    with mp.workprec(bits):
        at = [mp.mpf(v) for v in at]
        h = [mp.ldexp(abs(v) if k == len(at) - 1 else mp.mpf(1), -step) for k, v in enumerate(at)]  # relative in sigma
        w = [[mp.mpf(v.numerator) / v.denominator for v in row] for row in WEIGHTS]
        grid = {n: f(*(v + (i - 3) * s for v, i, s in zip(at, n, h))) for n in product(range(7), repeat=len(at))}
        out = []
        for order in orders:
            total = mp.mpf(0)
            for n, v in grid.items():
                c = mp.mpf(1)
                for k, i in zip(order, n):
                    c *= w[k][i]
                total += c * v
            for k, s in zip(order, h):
                total /= s**k
            out.append(total)
        return out


def quantile(sigma, m, p, bits):
    with mp.workprec(bits):
        k = mp.mpf(sigma)
        a = mp.exp(mp.mpf(m)) / mp.gamma(1 + 1 / k)
        return mp.log(a * (-mp.log1p(-mp.mpf(p))) ** (1 / k))


def row(head, first, v):
    """The line of one value, or none where the two computations differ or the value is not a normal double."""
    if v == 0 or abs(first - v) > mp.ldexp(abs(v), -75):
        return ""  # also a derivative far below the value, which the differences do not resolve: no derivative of this law is zero
    hi = float(v)
    if not math.isfinite(hi) or 1e-300 < abs(hi) < 1e-290:
        return ""
    if abs(hi) <= 1e-300:  # below the normal doubles, or nearly
        hi, v = 0.0, mp.mpf(0)
    with mp.workprec(800):
        lo = float(v - mp.mpf(hi))
    return head + f",{hi.hex()},{lo.hex()}\n"


def task(args):
    kind, sigma, m, b = args
    head = f"{kind},{sigma.hex()},{m.hex()},{b.hex()}"
    if kind == 0:
        orders = [(J, K - q, q) for J in range(7) for K in range(7 - J) for q in range(K + 1)]
        first, v = (derivatives(log_density, (b, m, sigma), orders, *s) for s in PASSES)
        return [row(f"{head},{o[0]},{o[1] + o[2]},{o[2]}", x, y) for o, x, y in zip(orders, first, v)]
    if kind in (1, 2):
        orders = [(K - q, q) for K in range(7) for q in range(K + 1)]
        f = lambda m_, sigma_: log_tail(kind == 2, mp.mpf(b), m_, sigma_)
        first, v = (derivatives(f, (m, sigma), orders, *s) for s in PASSES)
        return [row(f"{head},0,{sum(o)},{o[1]}", x, y) for o, x, y in zip(orders, first, v)]
    if kind == 3:
        return [row(f"{head},0,0,0", quantile(sigma, m, b, 300), quantile(sigma, m, b, 420))]
    lines = []
    for q in (0, 1):
        both = []
        for bits in (300, 420):
            with mp.workprec(bits):
                k = mp.mpf(sigma)
                a = mp.exp(mp.mpf(m)) / mp.gamma(1 + 1 / k)
                both.append(mp.pi**2 / (6 * k**2) if q else mp.log(a) - mp.euler / k)
        lines.append(row(f"{head},0,0,{q}", *both))
    return lines


def main():
    jobs = []
    for sigma in SIGMA:
        pts = points(sigma)
        for m in M:
            for idx, w in enumerate(pts):
                if m == 0.0 or idx in (1, 5, len(pts) - 2):
                    jobs += [(kind, sigma, m, m + w) for kind in (0, 1, 2)]
            jobs += [(3, sigma, m, p) for p in (1e-300, 1e-12, 0.01, 0.3, 0.5, 0.9, 1 - 2.0**-30)]
            jobs.append((4, sigma, m, 0.0))
    kept = dropped = 0
    with Pool(8) as pool, open(OUT, "w", newline="\n") as f:
        f.write("kind,sigma,m,b,J,K,q,hi,lo\n")
        for n, lines in enumerate(pool.imap(task, jobs), 1):
            f.writelines(lines)
            kept += sum(map(bool, lines))
            dropped += len(lines) - sum(map(bool, lines))
            print(f"{n} of {len(jobs)} points, {kept} values, {dropped} dropped", flush=True)


if __name__ == "__main__":
    main()
