"""Reference values of the censored and unit-truncated log-likelihood and its parameter
derivatives to order 6 (gaussian1, gamma1, poisson, negbin2).

Usage (from the repository root):  python -I tools/reference/distrib_censored.py

File tests/data/reference/distrib_censored.csv, one row per case:
    law, theta0, theta1, lower, upper, entry, exit, v0, ..., v27
all numbers in hexadecimal (infinities as inf and -inf). For poisson, theta1 is 0x0.0p+0
and only the first 7 values are used (orders 0 to 6, one value per order), the other 21
written as 0x0.0p+0. For two-parameter laws, order K has K + 1 values, the one at j being
d^K / dtheta0^(K - j) dtheta1^j.

Method: log P(lower <= Y <= upper, entry < Y <= exit) - log P(entry < Y <= exit) (or
log f(y) - log P(entry < Y <= exit) when lower == upper) from the definition in mpmath at
260 decimal digits, and derivatives by central differences on a 7 x 7 grid (7 points for
poisson) with step h_i = theta_i 1e-14.
"""
import math
import multiprocessing
from pathlib import Path

import mpmath

OUT = Path(__file__).resolve().parents[2] / "tests" / "data" / "reference" / "distrib_censored.csv"
ZERO_HEX = "0x0.0p+0"


def gamma_p(k, x):
    t = mpmath.mpf(1) / mpmath.gamma(k + 1)
    s = t
    tol = mpmath.mpf("1e-265")
    n = 0
    while True:
        n += 1
        t = t * x / (k + n)
        s += t
        if t < tol * s:
            break
    return mpmath.power(x, k) * mpmath.exp(-x) * s


def log_density_gaussian1(mu, sigma, y):
    z = (y - mu) / sigma
    return -mpmath.mpf("0.5") * mpmath.log(2 * mpmath.pi) - mpmath.log(sigma) - mpmath.mpf("0.5") * z * z


def log_prob_gaussian1(mu, sigma, a, b, a_open):
    if a == -mpmath.inf and b == mpmath.inf:
        return mpmath.mpf(0)
    s2 = mpmath.sqrt(2)
    if a == -mpmath.inf:
        zb = (b - mu) / sigma
        if zb > 0:
            return mpmath.log1p(-mpmath.erfc(zb / s2) / 2)
        return mpmath.log(mpmath.erfc(-zb / s2) / 2)
    if b == mpmath.inf:
        za = (a - mu) / sigma
        if za < 0:
            return mpmath.log1p(-mpmath.erfc(-za / s2) / 2)
        return mpmath.log(mpmath.erfc(za / s2) / 2)
    za = (a - mu) / sigma
    zb = (b - mu) / sigma
    if za + zb > 0:
        z = (mpmath.erfc(za / s2) - mpmath.erfc(zb / s2)) / 2
    else:
        z = (mpmath.erfc(-zb / s2) - mpmath.erfc(-za / s2)) / 2
    return mpmath.log(z)


def log_density_gamma1(mu, phi, y):
    k = mpmath.mpf(1) / phi
    scale = mu * phi
    return (k - 1) * mpmath.log(y) - y / scale - k * mpmath.log(scale) - mpmath.loggamma(k)


def gamma1_cdf(mu, phi, x):
    if x == mpmath.inf:
        return mpmath.mpf(1)
    if x <= 0:
        return mpmath.mpf(0)
    k = mpmath.mpf(1) / phi
    scale = mu * phi
    return gamma_p(k, x / scale)


def log_prob_gamma1(mu, phi, a, b, a_open):
    if a <= 0 and b == mpmath.inf:
        return mpmath.mpf(0)
    return mpmath.log(gamma1_cdf(mu, phi, b) - gamma1_cdf(mu, phi, a))


def discrete_first(a, a_open):
    if a == -mpmath.inf:
        return 0
    ia = int(mpmath.floor(a)) + 1 if a_open else int(mpmath.ceil(a))
    return max(0, ia)


def log_density_poisson(mu, y):
    k = int(y)
    return -mu + k * mpmath.log(mu) - mpmath.loggamma(k + 1)


def log_prob_poisson(mu, a, b, a_open):
    ia = discrete_first(a, a_open)
    if b == mpmath.inf:
        if ia == 0:
            return mpmath.mpf(0)
        below = mpmath.exp(-mu) * mpmath.fsum(mpmath.power(mu, k) / mpmath.factorial(k) for k in range(0, ia))
        return mpmath.log(1 - below)
    ib = int(mpmath.floor(b))
    s = mpmath.fsum(mpmath.power(mu, k) / mpmath.factorial(k) for k in range(ia, ib + 1))
    return -mu + mpmath.log(s)


def log_density_negbin2(mu, theta, y):
    k = int(y)
    p = theta / (theta + mu)
    q = mu / (theta + mu)
    return (
        mpmath.loggamma(theta + k)
        - mpmath.loggamma(theta)
        - mpmath.loggamma(k + 1)
        + theta * mpmath.log(p)
        + k * mpmath.log(q)
    )


def log_prob_negbin2(mu, theta, a, b, a_open):
    ia = discrete_first(a, a_open)
    p = theta / (theta + mu)
    q = mu / (theta + mu)
    if b == mpmath.inf:
        if ia == 0:
            return mpmath.mpf(0)
        below = mpmath.power(p, theta) * mpmath.fsum(
            mpmath.rf(theta, k) / mpmath.factorial(k) * mpmath.power(q, k) for k in range(0, ia)
        )
        return mpmath.log(1 - below)
    ib = int(mpmath.floor(b))
    s = mpmath.fsum(
        mpmath.rf(theta, k) / mpmath.factorial(k) * mpmath.power(q, k) for k in range(ia, ib + 1)
    )
    return theta * mpmath.log(p) + mpmath.log(s)


def eval_value(law, t0, t1, lo, hi, entry, exit_):
    if law == "poisson":
        log_dens = lambda y: log_density_poisson(t0, y)
        log_prob = lambda a, b, a_open: log_prob_poisson(t0, a, b, a_open)
    elif law == "gaussian1":
        log_dens = lambda y: log_density_gaussian1(t0, t1, y)
        log_prob = lambda a, b, a_open: log_prob_gaussian1(t0, t1, a, b, a_open)
    elif law == "gamma1":
        log_dens = lambda y: log_density_gamma1(t0, t1, y)
        log_prob = lambda a, b, a_open: log_prob_gamma1(t0, t1, a, b, a_open)
    else:
        log_dens = lambda y: log_density_negbin2(t0, t1, y)
        log_prob = lambda a, b, a_open: log_prob_negbin2(t0, t1, a, b, a_open)

    lw = log_prob(entry, exit_, True)
    if lo == hi:
        return log_dens(lo) - lw
    cut = lo <= entry
    ilo = entry if cut else lo
    ihi = exit_ if exit_ < hi else hi
    return log_prob(ilo, ihi, cut) - lw


def diff_weights():
    nodes = [mpmath.mpf(n) for n in range(-3, 4)]
    V = mpmath.matrix(7, 7)
    for r in range(7):
        fac = mpmath.factorial(r)
        for c in range(7):
            V[r, c] = mpmath.mpf(1) if r == 0 else (nodes[c] ** r) / fac
    return V ** -1


def compute_row(spec):
    law, theta0, theta1, lower, upper, entry, exit_ = spec
    prefix = (
        f"{law},{theta0.hex()},{theta1.hex() if law != 'poisson' else ZERO_HEX},"
        f"{lower.hex()},{upper.hex()},{entry.hex()},{exit_.hex()}"
    )
    if lower != upper and lower <= entry and upper >= exit_:
        return prefix + "," + ",".join([ZERO_HEX] * 28)

    with mpmath.workdps(260):
        W = diff_weights()
        step = mpmath.mpf("1e-14")
        LO = mpmath.mpf(lower)
        HI = mpmath.mpf(upper)
        EN = mpmath.mpf(entry)
        EX = mpmath.mpf(exit_)
        t0 = mpmath.mpf(theta0)
        h0 = t0 * step
        if law == "poisson":
            vals = [eval_value(law, t0 + n * h0, None, LO, HI, EN, EX) for n in range(-3, 4)]
            out = []
            for K in range(7):
                acc = mpmath.fsum(W[c, K] * vals[c] for c in range(7))
                out.append(float(acc / (h0 ** K)).hex())
            out.extend([ZERO_HEX] * 21)
            return prefix + "," + ",".join(out)

        t1 = mpmath.mpf(theta1)
        h1 = t1 * step
        grid = [
            [eval_value(law, t0 + i * h0, t1 + j * h1, LO, HI, EN, EX) for j in range(-3, 4)]
            for i in range(-3, 4)
        ]
        out = []
        for K in range(7):
            for j in range(K + 1):
                a_ord = K - j
                b_ord = j
                acc = mpmath.fsum(
                    W[ic, a_ord] * mpmath.fsum(W[jc, b_ord] * grid[ic][jc] for jc in range(7))
                    for ic in range(7)
                )
                val = acc / ((h0 ** a_ord) * (h1 ** b_ord))
                out.append(float(val).hex())
        return prefix + "," + ",".join(out)


def add_cases(specs, law, theta0, theta1, x, x2, e, f):
    inf = float("inf")
    ninf = float("-inf")
    intervals = ((x, x), (ninf, x), (x, inf), (x, x2))
    windows = ((ninf, inf), (e, inf), (e, f))
    for lo, hi in intervals:
        for en, ex in windows:
            specs.append((law, float(theta0), float(theta1), float(lo), float(hi), float(en), float(ex)))


def build_specs():
    specs = []
    for z in (-3, 0, 2, 8, 30):
        x = float(0.3 + 1.7 * z)
        x2 = float(x + 0.85)
        e = float(x - 1.7)
        f = float(x + 1.7)
        add_cases(specs, "gaussian1", 0.3, 1.7, x, x2, e, f)
    for phi in (0.1, 2.0):
        for x in (0.3, 2.0, 9.0):
            x = float(x)
            x2 = float(1.1 * x)
            e = float(0.6 * x)
            f = float(1.3 * x)
            add_cases(specs, "gamma1", 2.0, float(phi), x, x2, e, f)
    for mu in (4.0, 60.0):
        for x in (3.0, 50.0, 90.0):
            x = float(x)
            x2 = float(x + 3.0)
            e = float(x - 2.0)
            f = float(x + 2.0)
            add_cases(specs, "poisson", float(mu), 0.0, x, x2, e, f)
    for mu, theta in ((4.0, 1.5), (60.0, 8.0)):
        for x in (3.0, 50.0, 90.0):
            x = float(x)
            x2 = float(x + 3.0)
            e = float(x - 2.0)
            f = float(x + 2.0)
            add_cases(specs, "negbin2", float(mu), float(theta), x, x2, e, f)
    return specs


def main():
    specs = build_specs()
    header = "law,theta0,theta1,lower,upper,entry,exit," + ",".join(f"v{i}" for i in range(28))
    with multiprocessing.Pool(8) as pool:
        lines = pool.map(compute_row, specs)
    with OUT.open("w", encoding="utf-8", newline="\n") as f:
        f.write(header + "\n" + "\n".join(lines) + "\n")
    print(f"{len(lines)} rows")


if __name__ == "__main__":
    main()
