"""mpmath references for the predictive quantiles of fitted_model::predict(): the smallest q with E[F(q)] >= p, where F is
the distribution function of a law whose parameters have a Gaussian law on the scale of their links.

Usage (from the repository root):  python -I tools/reference/model_predictive_quantile.py

One row per case and probability: case, probability, q, as hexadecimal doubles. The mean is a trapezoid of step 1/4 (1/32 for
the wide Poisson law) on [-10, 10] in every independent direction, from the definition of each law, with 25 digits; q solves the
equation of the smaller tail by bisection, and is a whole number for counts. The cases, with their centres and covariances, are
those of tests/model/test_predictive_quantile.cpp.
"""
from pathlib import Path

import mpmath as mp

mp.mp.dps = 25
OUT = Path(__file__).resolve().parents[2] / "tests" / "data" / "reference" / "model_predictive_quantile.csv"


def d(x):
    return mp.mpf(float(x))  # the double that the test reads


def nodes(step):
    n = int(10 / step)
    z = [mp.mpf(k) * step for k in range(-n, n + 1)]
    w = [mp.exp(-x * x / 2) for x in z]
    total = sum(w)
    return [(x, y / total) for x, y in zip(z, w)]


def plane(m1, m2, v11, v12, v22, step=mp.mpf(1) / 4):
    """The points of two correlated Gaussian numbers and their weights."""
    a = mp.sqrt(d(v11))
    b = d(v12) / a
    c = mp.sqrt(d(v22) - b * b)
    one = nodes(step)
    return [(m1 + a * x, m2 + b * x + c * y, u * v) for x, u in one for y, v in one if u * v > mp.mpf("1e-30")]


def line(m, v, step=mp.mpf(1) / 4):
    return [(m + mp.sqrt(d(v)) * x, w) for x, w in nodes(step)]


def gaussian_tail(points):
    laws = [(m, mp.exp(s), w) for m, s, w in points]
    return lambda q, upper: mp.fsum(w * mp.ncdf((m - q) / s if upper else (q - m) / s) for m, s, w in laws)


def gamma_cdf(a, x):
    """The series of positive terms of the regularized lower incomplete gamma function."""
    term = total = 1 / a
    n = a
    while term > total * mp.mpf("1e-26") or n < x:
        n += 1
        term *= x / n
        total += term
    return total * mp.exp(a * mp.log(x) - x - mp.loggamma(a))


def gamma_tail(points):
    laws = [(mp.exp(-f), mp.exp(-m - f), w) for m, f, w in points]  # shape 1/phi and rate 1/(mu phi)

    def tail(q, upper):
        if q <= 0:
            return mp.mpf(1 if upper else 0)
        below = mp.fsum(w * gamma_cdf(a, r * q) for a, r, w in laws)
        return 1 - below if upper else below

    return tail


def poisson_cdf(q, m):
    """The sum of the probabilities on the side of q away from the mean."""
    below = q < m
    k = q if below else q + 1
    if abs(k - m) > 50 * (mp.sqrt(m) + 10):  # the sum is below 1e-100
        return mp.mpf(0 if below else 1)
    term = mp.exp(k * mp.log(m) - m - mp.loggamma(k + 1))
    total = mp.mpf(0)
    while term > total * mp.mpf("1e-26"):
        total += term
        term *= k / m if below else m / (k + 1)
        k += -1 if below else 1
    return total if below else 1 - total


def poisson_tail(points):
    laws = [(mp.exp(u), w) for u, w in points if w > mp.mpf("1e-30")]

    def tail(q, upper):
        below = mp.fsum(w * poisson_cdf(q, m) for m, w in laws)
        return 1 - below if upper else below

    return tail


def solve(tail, p, low, high, whole=False):
    p = d(p)
    upper = p > 0.5
    target = 1 - p if upper else p
    reached = (lambda q: tail(q, True) <= target) if upper else (lambda q: tail(q, False) >= target)
    if reached(low):
        return low
    if whole:
        while high - low > 1:
            middle = (low + high) // 2
            low, high = (low, middle) if reached(middle) else (middle, high)
        return high
    low, high = mp.mpf(low), mp.mpf(high)
    for _ in range(56):
        middle = (low + high) / 2
        low, high = (low, middle) if reached(middle) else (middle, high)
    return high


def main():
    rows = []

    def add(name, p, q):
        rows.append((name, float(p).hex(), float(q).hex()))
        print(name, p, mp.nstr(mp.mpf(q), 17), flush=True)

    gaussian = gaussian_tail(plane(d(1.5), mp.log(d(0.8)), 0.04, 0.01, 0.0225))
    for p in (1e-6, 0.025, 0.5, 0.975, 0.999999):
        add("gaussian", p, solve(gaussian, p, -30, 30))
    finer = gaussian_tail(plane(d(1.5), mp.log(d(0.8)), 0.04, 0.01, 0.0225, mp.mpf(1) / 8))
    print("change with half the step", mp.nstr(solve(finer, 0.975, -30, 30) - solve(gaussian, 0.975, -30, 30), 3))

    gamma = gamma_tail(plane(mp.log(2), mp.log(d(0.5)), 0.01, 0.005, 0.04, mp.mpf(1) / 2))
    for p in (0.025, 0.975, 0.9999):
        add("gamma", p, solve(gamma, p, 0, 60))

    poisson = poisson_tail(line(mp.log(d(3.7)), 0.09))
    for p in (0.025, 0.5, 0.975, 0.99999):
        add("poisson", p, solve(poisson, p, 0, 200, True))
    wide = poisson_tail(line(mp.log(250), 1.0, mp.mpf(1) / 32))
    for p in (0.025, 0.975):
        add("poisson_wide", p, solve(wide, p, 0, 20000, True))

    mass = mp.fsum(w / (1 + mp.exp(-a)) for a, w in line(d(-1.4), 0.09))
    adjusted = lambda q, upper: (1 - mass) * gamma(q, upper) if upper else mass + (1 - mass) * gamma(q, False)
    for p in (0.1, 0.5, 0.975):
        add("adjusted_gamma", p, solve(adjusted, p, 0, 60))

    share = mp.fsum(w / (1 + mp.exp(-a)) for a, w in line(d(0.3), 0.04))
    first = gaussian_tail(plane(mp.mpf(0), mp.mpf(0), 0.01, 0.0, 0.0225))
    second = gaussian_tail(plane(mp.mpf(3), d(-0.5), 0.01, 0.0, 0.0225))
    mixture = lambda q, upper: share * first(q, upper) + (1 - share) * second(q, upper)
    for p in (0.025, 0.5, 0.975):
        add("mixture", p, solve(mixture, p, -30, 30))

    with open(OUT, "w", newline="\n") as f:
        f.write("case,probability,q\n")
        f.writelines(",".join(r) + "\n" for r in rows)


main()
