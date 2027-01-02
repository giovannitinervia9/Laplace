"""Reference values for mvpowerexp_marginal_log_ccdf(): the logarithm of P(T > t), T a standardized component of the
multivariate power exponential law of dimension d and shape beta.

Usage (from the repository root):  python -I tools/reference/mvpowerexp_marginal.py

File: tests/data/reference/mvpowerexp_marginal.csv, header t,d,beta,hi,lo: t, beta, hi and lo as float.hex, hi the nearest
double to the value and lo the nearest double to the remainder.

The value comes from the definition, with no gamma or beta law: the density of T at x is the integral of the joint density
exp(-(x^2 + q)^beta / 2) over the other d - 1 coordinates, q the square of their norm. Exchanging the order, with
y = the norm of the others, P(T > t) = N / (2 D),
    N = int_0^inf y^(d-2) int_t^inf exp(-(x^2 + y^2)^beta / 2) dx dy,   D = the same with t = 0,
both in polar coordinates x = r cos(h), y = r sin(h). The integral of sin(h)^(d-2) over h is elementary, by parts; mpmath
integrates over r by tanh-sinh on panels at 90 digits, since the recursion
cancels at small angles. A second pass at 105 digits with other panels must agree within 1e-18.
"""
import csv
from multiprocessing import Pool
from pathlib import Path

import mpmath as mp

OUT = Path(__file__).resolve().parents[1].parent / "tests" / "data" / "reference" / "mvpowerexp_marginal.csv"


def sines(n, h):
    """int_0^h sin(s)^n ds."""
    if n < 2:
        return 1 - mp.cos(h) if n else h
    return (-mp.sin(h) ** (n - 1) * mp.cos(h) + (n - 1) * sines(n - 2, h)) / n


def tail(t, d, beta, parts):
    """log int int over x > t and y > 0, without constants: r^(2 beta) / 2 is the exponent."""
    t, beta = mp.mpf(t), mp.mpf(beta)
    e0 = t ** (2 * beta) / 2

    def outer(r):
        # x > t is h < acos(t / r)
        angle = sines(d - 2, mp.acos(t / r) if t else mp.pi / 2)
        return r ** (d - 1) * mp.exp(e0 - r ** (2 * beta) / 2) * angle

    # r from t to where the exponent has fallen by 90 or more, in the variable z with r = t + unit (e^z - 1)
    far = (2 * e0 + 180 + 40 * d / beta) ** (1 / (2 * beta))
    lo = mp.mpf(0)
    hi = mp.log1p((far - t) * 1e6) if t == 0 else mp.log1p((far - t) / (t * mp.mpf(10) ** -6))
    unit = mp.mpf(10) ** -6 * (t if t else 1)

    def g(z):
        v = unit * mp.expm1(z)
        return 0 if z == 0 else outer(t + v) * unit * mp.exp(z)

    return mp.log(mp.quad(g, mp.linspace(lo, hi, parts), maxdegree=7)) - e0


def value(case):
    t, d, beta = case
    out = []
    for digits, parts in ((90, 12), (105, 17)):
        with mp.workdps(digits):
            out.append(tail(t, d, beta, parts) - tail(0.0, d, beta, parts) - mp.log(2))
    gap = abs(out[0] - out[1]) / (1 + abs(out[1]))
    if gap > mp.mpf(10) ** -18:
        raise ValueError(f"{case}: the two passes differ by {mp.nstr(gap, 3)}")
    hi = float(out[1])
    return [float(t).hex(), d, float(beta).hex(), hi.hex(), float(out[1] - mp.mpf(hi)).hex()]


def main():
    cases = []
    for d in (2, 3, 4, 7, 16):
        for beta in (0.2, 0.5, 0.9, 1.0, 1.7, 8.0):
            # quantities of the radius: its mean exponent is d / (2 beta)
            scale = (d / beta) ** (1 / (2 * beta))
            for k in (1e-6, 0.03, 0.4, 1.0, 2.5):
                cases.append((k * scale, d, beta))
            cases.append((700.0 ** (1 / (2 * beta)), d, beta))
    with Pool(8) as pool:
        rows = pool.map(value, cases, chunksize=2)
    with open(OUT, "w", newline="\n") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["t", "d", "beta", "hi", "lo"])
        w.writerows(rows)
    print(len(rows), "values")


if __name__ == "__main__":
    main()
