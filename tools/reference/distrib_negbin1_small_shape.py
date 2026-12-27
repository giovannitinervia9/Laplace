"""Reference values of the derivatives of the negbin1 log mass at small shapes r = mu / theta.

Usage (from the repository root):  python -I tools/reference/distrib_negbin1_small_shape.py

File tests/data/reference/distrib_negbin1_small_shape.csv, one row per value, numbers in hexadecimal:
    y, mu, theta, K, b, hi, lo
with b the number of derivatives in theta, K - b in mu, and
    hi + lo = mu^(K-b) theta^b d^K log p / dmu^(K-b) dtheta^b.
The powers of the parameters keep the values in the range of a double.

Method: mpmath.diff of the definition
    l = loggamma(y + r) - loggamma(r) - loggamma(y + 1) - r log(1 + theta) + y log(theta / (1 + theta)),
with r = mu / theta, in s = mu' / mu and t = theta' / theta at (1, 1). A row is kept when two precisions, the second 1.5 times the
first, agree to 2^-80 relative. The form of negbin_core.hpp does not enter: SymPy only checks that it is the same
function.
"""
from multiprocessing import Pool
from pathlib import Path

import mpmath
import sympy as sp
from mpmath import mpf

OUT = Path(__file__).resolve().parents[2] / "tests" / "data" / "reference" / "distrib_negbin1_small_shape.csv"


def check_form():
    mu, th = sp.symbols("mu theta", positive=True)
    for y in (1, 2, 5):
        r = mu / th
        rising = sp.prod([r + j for j in range(y)])  # Gamma(y + r) / Gamma(r)
        s = sp.prod([r + j for j in range(1, y)])  # Gamma(y + r) / Gamma(1 + r)
        ratio = rising * (th / (1 + th)) ** y / (mu * s * (th / (1 + th)) ** (y - 1) / (1 + th))
        assert sp.simplify(ratio) == 1, y
    u = sp.log(th / (1 + th))
    for q in range(1, 7):
        E = sum((th / (1 + th)) ** i for i in range(q)) / (1 + th)
        form = (-1) ** (q - 1) * sp.factorial(q - 1) * E / th ** q
        assert sp.simplify(form - sp.diff(u, th, q)) == 0, q


def log_mass(y, mu, th):
    r = mu / th
    if y > 10 ** 4:
        rising = mpmath.loggamma(y + r) - mpmath.loggamma(r)
    else:  # Gamma(y + r) / Gamma(r), multiplied out
        rising = mpf(1)
        for j in range(y):
            rising *= r + j
        rising = mpmath.log(rising)
    return rising - mpmath.loggamma(mpf(y) + 1) - r * mpmath.log(1 + th) + y * mpmath.log(th / (1 + th))


def rows(point):
    y, mu, th = point
    base = 400 if y > 10 ** 4 else 200 + max(0, int(-7 * mpmath.log(mpf(mu) / mpf(th), 2)))
    out = []
    for K in range(1, 7):
        for b in range(K + 1):
            v = []
            for prec in (base, base * 3 // 2):
                mpmath.mp.prec = prec
                v.append(mpmath.diff(lambda s, t: log_mass(y, mpf(mu) * s, mpf(th) * t), (mpf(1), mpf(1)), (K - b, b)))
            if v[1] == 0 or abs(v[0] / v[1] - 1) > mpf(2) ** -80:
                continue
            hi = float(v[1])
            out.append(f"{y},{mu.hex()},{th.hex()},{K},{b},{hi.hex()},{float(v[1] - mpf(hi)).hex()}")
    return out


def main():
    check_form()
    points = [(5, 1e-16, 50.0), (1000, 1e-14, 50.0), (10 ** 6, 1e-12, 0.5), (1, 1e-300, 0.7), (7, 1e-100, 0.7)]
    points += [(y, mu, th) for mu in (1e-20, 1e-12, 1e-6) for th in (1e-3, 0.7, 30.0) for y in (1, 3, 40, 10 ** 6)]
    points += [(y, r * th, th) for r in (1e-3, 0.05, 0.4, 0.99) for th in (1e-3, 0.7, 30.0) for y in (1, 2, 40, 5000)]
    points += [(y, r * th, th) for r in (1e-10, 0.04, 0.99) for th in (1e3, 1e5, 1e8) for y in (1, 2, 40)]
    points += [(0, r * th, th) for r in (1e-10, 0.04, 0.99, 1.0, 100.0) for th in (1e-3, 0.7, 30.0, 1e3, 1e5, 1e8)]
    points = list(dict.fromkeys(points))
    mpmath.mp.prec = 100
    with Pool(6) as pool:
        lines = [line for part in pool.map(rows, points, chunksize=1) for line in part]
    OUT.write_text("y,mu,theta,K,b,hi,lo\n" + "\n".join(lines) + "\n", newline="\n")
    print(len(points), "points,", len(lines), "of", 27 * len(points), "values kept")


if __name__ == "__main__":
    main()
