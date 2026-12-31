"""Reference values of log_gamma1_distrib, the law of b = log(u) with u gamma of mean exp(m) and dispersion phi.

Usage (from the repository root):  python -I tools/reference/distrib_log_gamma1.py

File tests/data/reference/distrib_log_gamma1.csv, one row per value:
    kind,phi,m,b,J,K,q,hi,lo
kind 0  log-density: J derivatives in b, K in (m, phi) with q of them in phi, J + K <= 6
kind 1  log F, K <= 6;   kind 2  log(1 - F), K <= 6
kind 3  quantile: the column b is the probability p
kind 4  mean (q = 0) and variance (q = 1) of b
The numbers are hexadecimal; the value is hi + lo.

Method: the DEFINITIONS, with s = 1/phi and x = s exp(b - m): the gamma density of u times exp(b); P(s, x) by its
hypergeometric series, and Q(s, x) = 1 - P or the upper incomplete gamma function; the quantile by bisection. The derivatives
are differences on seven nodes a side, with a step of 2^-60 at 600 bits and of 2^-70 at 700 bits; the other values are
computed at 300 and 420 bits. A value is kept when the two computations agree to 2^-75 relative.
"""
import math
from fractions import Fraction
from itertools import product
from multiprocessing import Pool
from pathlib import Path

import mpmath as mp

OUT = Path(__file__).resolve().parents[2] / "tests" / "data" / "reference" / "distrib_log_gamma1.csv"
PHI = [1e-4, 0.01, 0.3, 1.0, 2.5, 30.0, 1000.0]
M = [0.0, 0.7]


def points(phi):
    sd = min(math.sqrt(phi), 1.2)
    w = [k * sd for k in (-6.0, -2.0, -0.5, 0.0, 0.5, 2.0)]
    w += [4.0 * sd if phi > 0.1 else 6.0 * sd]
    if phi >= 0.01:
        w += [-3.0, -12.0, -18.6, -18.8, -45.0]
    if phi >= 0.3:
        w += [-800.0]
    return w


def log_density(b, m, phi):
    s = 1 / phi
    mean, u = mp.exp(m), mp.exp(b)
    return s * mp.log(s / mean) - mp.loggamma(s) + (s - 1) * mp.log(u) - s * u / mean + b


def log_tail(upper, b, m, phi):
    s = 1 / phi
    x = s * mp.exp(b - m)
    if upper and x > s + 1:
        return mp.log(mp.gammainc(s, x, regularized=True))
    log_p = s * mp.log(x) - x - mp.loggamma(s + 1) + mp.log(mp.hyp1f1(1, s + 1, x))
    return mp.log1p(-mp.exp(log_p)) if upper else log_p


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
        h = [mp.ldexp(abs(v) if k == len(at) - 1 else mp.mpf(1), -step) for k, v in enumerate(at)]  # relative in phi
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


def quantile(phi, m, p, bits):
    with mp.workprec(bits):
        phi, m, p = mp.mpf(phi), mp.mpf(m), mp.log(mp.mpf(p))
        s = 1 / phi
        low, high = m + (p + mp.loggamma(s + 1)) / s - mp.log(s), m + 6 + max(0, mp.log(phi))  # log M(1, s + 1, x) < x puts the root above low
        for _ in range(bits // 2):
            middle = (low + high) / 2
            low, high = (middle, high) if log_tail(False, middle, m, phi) < p else (low, middle)
        return low


def row(head, first, v):
    """The line of one value, or none where the two computations differ or the value is not a normal double."""
    if v != 0 and abs(first - v) > mp.ldexp(abs(v), -75):
        if max(abs(v), abs(first)) > mp.mpf(2) ** -150:
            return ""
        v = mp.mpf(0)  # the noise of the differences around a derivative that is zero
    hi = float(v)
    if not math.isfinite(hi) or 1e-300 < abs(hi) < 1e-290:
        return ""
    if abs(hi) <= 1e-300:  # below the normal doubles, or nearly
        hi, v = 0.0, mp.mpf(0)
    with mp.workprec(800):
        lo = float(v - mp.mpf(hi))
    return head + f",{hi.hex()},{lo.hex()}\n"


def task(args):
    kind, phi, m, b = args
    head = f"{kind},{phi.hex()},{m.hex()},{b.hex()}"
    if kind == 0:
        orders = [(J, K - q, q) for J in range(7) for K in range(7 - J) for q in range(K + 1)]
        first, v = (derivatives(log_density, (b, m, phi), orders, *s) for s in PASSES)
        return [row(f"{head},{o[0]},{o[1] + o[2]},{o[2]}", x, y) for o, x, y in zip(orders, first, v)]
    if kind in (1, 2):
        orders = [(K - q, q) for K in range(7) for q in range(K + 1)]
        f = lambda m_, phi_: log_tail(kind == 2, mp.mpf(b), m_, phi_)
        first, v = (derivatives(f, (m, phi), orders, *s) for s in PASSES)
        return [row(f"{head},0,{sum(o)},{o[1]}", x, y) for o, x, y in zip(orders, first, v)]
    if kind == 3:
        return [row(f"{head},0,0,0", quantile(phi, m, b, 300), quantile(phi, m, b, 420))]
    lines = []
    for q in (0, 1):
        both = []
        for bits in (300, 420):
            with mp.workprec(bits):
                s = 1 / mp.mpf(phi)
                both.append(mp.psi(1, s) if q else mp.mpf(m) + mp.psi(0, s) - mp.log(s))
        lines.append(row(f"{head},0,0,{q}", *both))
    return lines


def main():
    jobs = []
    for phi in PHI:
        for m in M:
            for w in points(phi):
                if m == 0.0 or w in (points(phi)[1], points(phi)[5], -45.0):
                    jobs += [(kind, phi, m, m + w) for kind in (0, 1, 2)]
            jobs += [(3, phi, m, p) for p in (1e-300, 1e-12, 0.01, 0.3, 0.5, 0.9, 1 - 2.0**-30)]
            jobs.append((4, phi, m, 0.0))
    kept = dropped = 0
    with Pool(8) as pool, open(OUT, "w", newline="\n") as f:
        f.write("kind,phi,m,b,J,K,q,hi,lo\n")
        for n, lines in enumerate(pool.imap(task, jobs), 1):
            f.writelines(lines)
            kept += sum(map(bool, lines))
            dropped += len(lines) - sum(map(bool, lines))
            print(f"{n} of {len(jobs)} points, {kept} values, {dropped} dropped", flush=True)


if __name__ == "__main__":
    main()
