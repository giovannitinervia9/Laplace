"""Reference values of the inverse incomplete beta function at large shapes.

Usage: python -I tools/reference/ibeta_inv_large.py
Writes tests/data/reference/ibeta_inv_large.csv with the rows a, b, p, x, 1 - x (x and 1 - x rounded to double).

mpmath's incomplete beta function does not converge at shapes above about 1e8, so the quantile comes from two limits,
at 400 bits, each used only where its error is below 1e-19 relative:

  both shapes at least 1e10: log X/(1 - X) is the difference of the logarithms of two gamma variates, and its cumulants are
  polygamma functions of the two shapes; the Cornish-Fisher expansion to the fifth cumulant leaves an error of the order
  of the fifth power of the standard deviation;

  one shape c at most 50, the other d at least 1e16: -log of the part near 1 is a gamma variate of shape c over d + (c - 1)/2,
  with a relative error (c / d)^2 / 12; the gamma quantile is found by bisection on mpmath's incomplete gamma function.

The program under test uses the same two limits in double precision with fewer terms. The two routes were compared
with a bisection on the definition, by quadrature of the density, at the smallest shapes (check()).
"""
from pathlib import Path

import mpmath as mp

OUT = Path(__file__).resolve().parents[2] / "tests" / "data" / "reference" / "ibeta_inv_large.csv"


def polygamma(k, a):
    a = mp.mpf(a)
    if k == 0:
        return mp.log(a) - 1 / (2 * a) - 1 / (12 * a**2)
    sign = (-1) ** (k + 1)
    return sign * (mp.factorial(k - 1) / a**k + mp.factorial(k) / (2 * a ** (k + 1)) + mp.factorial(k + 1) / (12 * a ** (k + 2)))


def both_large(a, b, p):
    k = [polygamma(i, a) + (-1) ** (i + 1) * polygamma(i, b) for i in range(5)]
    z = mp.sqrt(2) * mp.erfinv(2 * mp.mpf(p) - 1)
    s = mp.sqrt(k[1])
    g1, g2, g3 = k[2] / s**3, k[3] / s**4, k[4] / s**5
    w = (z + (z**2 - 1) * g1 / 6 + (z**3 - 3 * z) * g2 / 24 - (2 * z**3 - 5 * z) * g1**2 / 36
         + (z**4 - 6 * z**2 + 3) * g3 / 120 - (z**4 - 5 * z**2 + 2) * g1 * g2 / 24
         + (12 * z**4 - 53 * z**2 + 17) * g1**3 / 324)
    u = k[0] + s * w
    return 1 / (1 + mp.exp(-u)), 1 / (1 + mp.exp(u))


def gamma_quantile(c, p, upper):
    def below(g):
        if upper:
            return mp.gammainc(c, g, mp.inf, regularized=True) > p
        return mp.gammainc(c, 0, g, regularized=True) < p
    lo, hi = mp.mpf("1e-5000"), mp.mpf(20 * c + 800)
    for _ in range(420):
        m = mp.sqrt(lo * hi) if hi > 4 * lo else (lo + hi) / 2
        if below(m):
            lo = m
        else:
            hi = m
    return lo


def one_large(a, b, p):
    a, b, p = mp.mpf(a), mp.mpf(b), mp.mpf(p)
    if a > b:
        t = gamma_quantile(b, p, True) / (a + (b - 1) / 2)
        return mp.exp(-t), -mp.expm1(-t)
    t = gamma_quantile(a, p, False) / (b + (a - 1) / 2)
    return -mp.expm1(-t), mp.exp(-t)


def check():
    """I_x(a, b) at the two routes' x, by quadrature of the density of the logit, against p."""
    for a, b, p, x, y in [(1e10, 3e10, 0.1, *both_large(1e10, 3e10, 0.1)), (1e16, 2.0, 0.3, *one_large(1e16, 2.0, 0.3)),
                          (50.0, 1e16, 0.9, *one_large(50.0, 1e16, 0.9))]:
        a, b = mp.mpf(a), mp.mpf(b)
        u0, sd = mp.log(x / y), mp.sqrt(1 / a + 1 / b)
        lc = mp.loggamma(a + b) - mp.loggamma(a) - mp.loggamma(b)
        f = lambda u: mp.exp(lc - a * mp.log1p(mp.exp(-u)) - b * mp.log1p(mp.exp(u)))
        q = mp.quad(f, [u0 - j * sd for j in range(60, -1, -2)])
        print(f"a={mp.nstr(a, 3)} b={mp.nstr(b, 3)}: I_x - p = {mp.nstr(q - mp.mpf(p), 3)}")


def main():
    mp.mp.prec = 400
    check()
    probabilities = [2.0**-54, 1e-5, 0.1, 0.5, 0.77, 0.999]
    shapes = []
    for e in (10, 13, 16, 20, 25, 30, 35, 60, 100, 200, 300, 307):
        a = float(f"1e{e}")
        for b in (a, 0.4 * a, 1e-6 * a, 3.0):
            if b >= 1e10 or (b == 3.0 and a >= 1e16):
                shapes += [(a, b)] if a == b else [(a, b), (b, a)]
    for a in (1e16, 1e18, 1e100, 1e307):
        for b in (0.01, 0.5, 50.0):
            shapes += [(a, b), (b, a)]
    with OUT.open("w", newline="\n") as fh:
        fh.write("a,b,p,x,y\n")
        for a, b in shapes:
            for p in probabilities:
                x, y = (both_large if min(a, b) >= 1e10 else one_large)(a, b, p)
                fh.write(",".join(float(v).hex() for v in (a, b, p, x, y)) + "\n")


if __name__ == "__main__":
    main()
