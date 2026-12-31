"""Reference values of the Gauss-Hermite points and weights for the mean of a function of a standard Gaussian number
(include/laplace/math/gauss_hermite_points.hpp).

Usage (from the repository root):  python -I tools/reference/gauss_hermite_points.py

Writes tests/data/reference/gauss_hermite_points.csv: n, i, point (hi, lo), weight (hi, lo), hex doubles. The points are the
zeros of the Hermite polynomial He_n, whose coefficients are exact integers (He_n(x) = sum_k (-1)^k n! / (k! (n - 2k)! 2^k)
x^(n - 2k)), found by Newton's method with mpmath at 1600 bits from the values of numpy; the weight is
n! / (n He_(n-1)(x))^2. The script stops unless the zeros are n distinct ones in order and the rule gives the means of x^(2j),
(2j - 1)!!, for every 2j below 2n.
"""
from pathlib import Path

import mpmath as mp
import numpy as np

mp.mp.prec = 1600
SIZES = [1, 2, 3, 4, 7, 9, 15, 16, 19, 31, 32, 63, 100, 201]


def coefficients(n):
    """of He_n from the highest power down, every second one 0"""
    out = [mp.mpf(0)] * (n + 1)
    c = 1
    for k in range(n // 2 + 1):
        out[2 * k] = mp.mpf(c)
        c = -c * (n - 2 * k) * (n - 2 * k - 1) // (2 * (k + 1))
    return out


def two_doubles(v):
    hi = float(v)
    return f"{hi.hex()},{float(v - mp.mpf(hi)).hex()}"


rows = ["n,i,point_hi,point_lo,weight_hi,weight_lo"]
for n in SIZES:
    he, below = coefficients(n), coefficients(n - 1)
    points = []
    for start in np.polynomial.hermite_e.hermegauss(n)[0]:
        x = mp.mpf(float(start))
        for _ in range(200):
            step = mp.polyval(he, x) / (n * mp.polyval(below, x))  # He_n' = n He_(n-1)
            x -= step
            if abs(step) < mp.mpf(2) ** -700:
                break
        else:
            raise SystemExit(f"n = {n}: no convergence")
        points.append(mp.mpf(0) if abs(x) < mp.mpf(2) ** -600 else x)
    assert all(b - a > 0.01 for a, b in zip(points, points[1:]))
    weights = [mp.factorial(n) / (n * mp.polyval(below, x)) ** 2 for x in points]
    for j in range(n):
        mean = mp.fsum(w * x ** (2 * j) for x, w in zip(points, weights))
        assert abs(mean / mp.fac2(2 * j - 1) - 1) < mp.mpf(2) ** -300, (n, j)
    rows += [f"{n},{i},{two_doubles(x)},{two_doubles(w)}" for i, (x, w) in enumerate(zip(points, weights))]
path = Path(__file__).resolve().parents[2] / "tests" / "data" / "reference" / "gauss_hermite_points.csv"
path.write_text("\n".join(rows) + "\n", encoding="utf-8", newline="\n")
print(len(rows) - 1, "rows")
