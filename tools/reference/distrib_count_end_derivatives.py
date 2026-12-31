"""Reference values of the derivatives of the log mass of the count laws at a mean of 0 and at means near it, and of the
binomial laws at a probability of 0 or 1.

Usage (from the repository root):  python -I tools/reference/distrib_count_end_derivatives.py

File tests/data/reference/distrib_count_end_derivatives.csv, one row per derivative:
    law, y, order, component, value, p0, p1, p2, size      (value, p0, p1 and p2 in hexadecimal)
    law 0  poisson (mu)               law 5  binomial (mu), size
    law 1  geometric (mu)             law 6  betabinom (mu, sigma), size
    law 2  negbin1 (mu, theta)        law 7  poisson with an inflated point at 0 (mu, alr)
    law 3  negbin2 (mu, theta)        law 8  negbin2 with an inflated point at 0 (mu, theta, alr)
    law 4  pig (mu, alpha)
    component: the place in the packed symmetric tensor of the order (the tuples of parameters in lexicographic order)

Method: differences with mpmath of the logarithm of the probability from its definition. The factor mu of the probability of
a count of 1 is left out there, and the derivatives of log(mu) are added in closed form: what is left is regular at a mean
of 0. At a mean of 0 only a count with probability one is taken. A derivative beyond 1e300 is left out.
Check: each value at 60 and at 90 digits, the same to 1e-25.
"""
from itertools import combinations_with_replacement
from pathlib import Path

import mpmath
from mpmath import mpf

OUT = Path(__file__).resolve().parents[2] / "tests" / "data" / "reference" / "distrib_count_end_derivatives.csv"


def product(values):
    p = mpf(1)
    for v in values:
        p *= v
    return p


def log_mass(law, y, size):
    """log p, without the term log(mu) at y = 1 for the laws of a mean"""
    log, exp, f = mpmath.log, mpmath.exp, mpmath.factorial
    poisson = lambda m: exp(-m) / f(y)
    negbin2 = lambda m, t: product(t + i for i in range(y)) / f(y) * (1 / (m + t)) ** y * (t / (t + m)) ** t
    if law == 0:
        return lambda m: log(poisson(m))
    if law == 1:
        return lambda m: log(1 / (1 + m) ** (y + 1))
    if law == 2:
        return lambda m, t: log(product(m + i * t for i in range(1, y)) / f(y) * (1 + t) ** (-m / t - y))
    if law == 3:
        return lambda m, t: log(negbin2(m, t))
    if law == 4:  # p(1) / p(0) = mu alpha / (s + mu) with s^2 = mu^2 + alpha^2
        s = lambda m, a: mpmath.sqrt(m * m + a * a)
        return lambda m, a: s(m, a) - m - a + (log(a / (s(m, a) + m)) if y else 0)
    if law == 5:
        return lambda m: log(mpmath.binomial(size, y) * (m ** y if y > 1 else 1) * (1 - m) ** (size - y))
    if law == 6:
        return lambda m, s: log(mpmath.binomial(size, y) * product(m + i * s for i in range(1 if y == 1 else 0, y))
                                * product(1 - m + i * s for i in range(size - y)) / product(1 + i * s for i in range(size)))
    parent = poisson if law == 7 else negbin2
    share = lambda a: 1 / (1 + exp(-a))
    return lambda *p: log((share(p[-1]) if y == 0 else 0) + (1 - share(p[-1])) * parent(*p[:-1]))


def derivative(law, y, size, point, counts, digits):
    mpmath.mp.dps = digits
    f = log_mass(law, y, size)
    x = tuple(mpf(v) for v in point)
    v = mpmath.diff(f, x if len(x) > 1 else x[0], counts if len(x) > 1 else counts[0])
    k = counts[0]
    if y == 1 and k == sum(counts):
        v += (-1) ** (k - 1) * mpmath.factorial(k - 1) / x[0] ** k
    return v


def main():
    rest = {0: (), 1: (), 2: (0.7,), 3: (0.7,), 4: (1.7,), 5: (), 6: (0.3,), 7: (0.4,), 8: (0.7, 0.4)}
    cases = []
    for law, r in rest.items():
        size = 5 if law in (5, 6) else 0
        for mu in (0.0, 1e-310, 1e-200, 1e-100, 1e-20):
            cases.append((law, 0, size, (mu,) + r))
            if mu > 0.0:
                cases.append((law, 1, size, (mu,) + r))
        if size:
            cases += [(law, size, size, (1.0,) + r), (law, 0, size, (0.0,) + r)]
    rows = []
    for law, y, size, point in dict.fromkeys(cases):
        n = len(point)
        for order in range(1, 7 if n < 3 else 5):
            for at, idx in enumerate(combinations_with_replacement(range(n), order)):
                counts = tuple(idx.count(i) for i in range(n))
                v = derivative(law, y, size, point, counts, 60)
                if abs(v) > mpf(10) ** 300:
                    continue
                w = derivative(law, y, size, point, counts, 90)
                assert abs(v - w) <= mpf(10) ** -25 * max(abs(w), 1), (law, y, point, counts)
                p = [float(q).hex() for q in point + (0.0,) * (3 - n)]
                rows.append(f"{law},{y},{order},{at},{float(w).hex()},{p[0]},{p[1]},{p[2]},{size}")
        print(law, y, point, len(rows), flush=True)
    OUT.write_text("law,y,order,component,value,p0,p1,p2,size\n" + "\n".join(rows) + "\n", newline="\n")


if __name__ == "__main__":
    main()
