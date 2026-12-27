"""Reference values of the log mass of the count laws at means and probabilities near the smallest doubles, where
a ratio y / mean overflows or a term of the saddle-point form rounds to its limit.

Usage (from the repository root):  python -I tools/reference/distrib_count_ends.py

File tests/data/reference/distrib_count_ends.csv, one row per value:
    law, y0, y1, y2, hi, lo, a, b      (hi, lo, a, b in hexadecimal)
    law 0  poisson, count y0, mean a
    law 1  binomial, count y0, probability a, size b
    law 2  negbin1, count y0, mean a, dispersion b
    law 3  multinomial of 3 categories, counts (y0, y1, y2), log-ratios (a, b) to the last category
    law 4  ordinal of 3 categories, cumulative with logit link, counts (y0, y1, y2), thresholds (a, b)

Method: the logarithm of the probability from its definition, with mpmath (products of factorials and powers).
Check: each value at 2400 and at 3200 bits, the same to 2^-110 relative.
"""
from pathlib import Path

import mpmath
from mpmath import mpf

OUT = Path(__file__).resolve().parents[2] / "tests" / "data" / "reference" / "distrib_count_ends.csv"
TOL = mpf(2) ** -110
TINY = (5e-324, 1e-310, 1e-306)


def log_mass(law, y, a, b):
    """log p at the working precision; a and b are the doubles that the law receives"""
    a, b = mpf(a), mpf(b)
    f = mpmath.factorial
    if law == 0:
        return mpmath.log(a ** y[0] * mpmath.exp(-a) / f(y[0]))
    if law == 1:
        return mpmath.log(mpmath.binomial(b, y[0]) * a ** y[0] * (1 - a) ** (b - y[0]))
    if law == 2:
        p = (1 + b) ** (-a / b)
        for i in range(y[0]):
            p *= (i + a / b) / (i + 1) * b / (1 + b)
        return mpmath.log(p)
    if law == 3:
        w = [mpmath.exp(a), mpmath.exp(b), mpf(1)]
        q = [v / sum(w) for v in w]
    else:
        F = [1 / (1 + mpmath.exp(-a)), 1 / (1 + mpmath.exp(-b))]
        q = [F[0], F[1] - F[0], 1 - F[1]]
    p = f(sum(y))
    for k in range(3):
        p *= q[k] ** y[k] / f(y[k])
    return mpmath.log(p)


def main():
    points = [(0, (y, 0, 0), mu, 0.0) for mu in TINY for y in (1, 5, 1000)]
    points += [(1, (y, 0, 0), p, float(n)) for p in TINY for n in (5, 200) for y in (1, 3, n - 1)]
    points += [(2, (y, 0, 0), mu, th) for mu in (1e-14, 1e-16, 1e-17, 1e-20, 1e-100, 1e-300)
               for th in (1e-3, 0.3, 0.7, 50.0) for y in (1, 2, 5, 7, 12, 1000)]
    counts = ((1, 0, 0), (0, 0, 1), (2, 1, 3), (0, 4, 2))
    points += [(3, y, x, 0.4) for x in (-800.0, -740.0, -700.0, 700.0, 740.0, 800.0) for y in counts]
    points += [(4, y, x, 0.4) for x in (-800.0, -740.0, -700.0) for y in counts]
    rows = []
    for law, y, a, b in points:
        mpmath.mp.prec = 2400
        v = log_mass(law, y, a, b)
        mpmath.mp.prec = 3200
        w = log_mass(law, y, a, b)
        assert abs(v / w - 1) < TOL, (law, y, a, b)
        hi = float(w)
        lo = float(w - mpf(hi))
        rows.append(f"{law},{y[0]},{y[1]},{y[2]},{hi.hex()},{lo.hex()},{float(a).hex()},{float(b).hex()}")
    OUT.write_text("law,y0,y1,y2,hi,lo,a,b\n" + "\n".join(rows) + "\n", newline="\n")
    print(len(rows), "values")


if __name__ == "__main__":
    main()
