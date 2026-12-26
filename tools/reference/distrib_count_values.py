"""Reference values of the log mass, log F and log(1 - F) of negbin2, negbin1 and pig, where a mean or a
dispersion near 0 makes a probability close to 1, and in the heavy tail of pig.

Usage (from the repository root):  python -I tools/reference/distrib_count_values.py

File tests/data/reference/distrib_count_values.csv, one row per value:
    law (0 negbin2, 1 negbin1, 3 pig), what (0 log p(k), 1 log F(k), 2 log(1 - F(k))), k, hi, lo, mu, q
with q = theta for the negative binomials and alpha for pig; hi, lo, mu, q in hexadecimal.

Method: from the definition F(k) = sum_(y <= k) p(y), with mpmath. The masses come from their recurrences,
    negbin2 (shape r = theta):      p(0) = (1 + mu / theta)^-theta,
    negbin1 (shape r = mu / theta): p(0) = (1 + theta)^(-mu / theta),
    p(y + 1) = p(y) (y + r) / (y + 1) c, with c = mu / (theta + mu) (negbin2), theta / (1 + theta) (negbin1);
    pig, with s = sqrt(mu^2 + alpha^2) and c = mu alpha / (mu + s):
    p(0) = e^(s - mu - alpha), p(1) = c p(0), p(y + 1) = c / (y + 1) (c p(y - 1) / y + (2 y - 1) / alpha p(y)).
1 - F is formed as 1 - F at a precision that keeps the digits it loses.

Checks: each value at 1200 and at 1600 bits, the same to 2^-110 relative; F(k) against mpmath.betainc for the
negative binomials and p(k) against mpmath.besselk for pig, to 2^-110 relative.
Counts where log(1 - F) is below -600 are left out.
"""
from pathlib import Path

import mpmath
from mpmath import mpf

OUT = Path(__file__).resolve().parents[2] / "tests" / "data" / "reference" / "distrib_count_values.csv"
TOL = mpf(2) ** -110
FLOOR = mpmath.exp(-600)


def values(law, mu, q, ks):
    """{k: (log p, log F, log(1 - F))} at the working precision"""
    mu, q = mpf(mu), mpf(q)
    if law == 3:
        s = mpmath.sqrt(mu * mu + q * q)
        c = mu * q / (mu + s)
        p = [mpmath.exp(s - mu - q)]
        p.append(c * p[0])
        for y in range(1, max(ks) + 1):
            p.append(c / (y + 1) * (c * p[y - 1] / y + (2 * y - 1) / q * p[y]))
    else:
        r, c = (q, mu / (q + mu)) if law == 0 else (mu / q, q / (1 + q))
        p = [mpmath.exp(r * mpmath.log1p(-c))]
        for y in range(max(ks) + 1):
            p.append(p[y] * (y + r) / (y + 1) * c)
    out, F = {}, mpf(0)
    for y in range(max(ks) + 1):
        F += p[y]
        if y in ks and 1 - F > FLOOR:
            out[y] = (mpmath.log(p[y]), mpmath.log(F), mpmath.log(1 - F))
    return out


def check(law, mu, q, k, v):
    mu, q = mpf(mu), mpf(q)
    if law == 3:  # p(k) = sqrt(2 a / pi) e^(s - mu) c^k K_(k - 1/2)(a) / k!, a = alpha
        s = mpmath.sqrt(mu * mu + q * q)
        t = mpmath.sqrt(2 * q / mpmath.pi) * mpmath.exp(s - mu) * (mu * q / (mu + s)) ** k * mpmath.besselk(k - mpf(1) / 2, q)
        assert abs(t / mpmath.factorial(k) / mpmath.exp(v[0]) - 1) < TOL, (law, mu, q, k)
    else:
        r, c = (q, mu / (q + mu)) if law == 0 else (mu / q, q / (1 + q))
        t = mpmath.betainc(k + 1, r, 0, c, regularized=True)
        assert abs(t / mpmath.exp(v[2]) - 1) < TOL, (law, mu, q, k)


def split(x):
    hi = float(x)
    return hi, float(x - mpf(hi))


def main():
    points = []
    for mu in (1e-10, 1e-6, 1e-3, 0.01, 0.5, 3.0, 50.0):
        ks = {0, 1, 2, 5, int(mu), int(2 * mu) + 10}
        points += [(0, mu, th, ks) for th in (1e-3, 0.3, 2.0, 1e4, 1e8)]
        points += [(1, mu, th, ks) for th in (1e-10, 1e-6, 1e-3, 0.1, 2.0)]
    for mu in (1e-3, 0.05, 0.5, 5.0, 100.0):
        ks = {0, 1, int(mu), int(mu) + 1, int(3 * mu) + 2, int(20 * mu) + 20}
        points += [(3, mu, mu * r, ks) for r in (1e-8, 1e-6, 1e-4, 1e-3, 1e-2, 0.1, 0.5, 1.0, 1.4, 1.7, 3.0, 20.0)]
    rows = []
    for law, mu, q, ks in points:
        mpmath.mp.prec = 1200
        a = values(law, mu, q, ks)
        mpmath.mp.prec = 1600
        b = values(law, mu, q, ks)
        for k in sorted(b):
            check(law, mu, q, k, b[k])
            for what in range(3):
                x, y = a[k][what], b[k][what]
                assert abs(x / y - 1) < TOL, (law, mu, q, k, what)
                hi, lo = split(y)
                rows.append(f"{law},{what},{k},{hi.hex()},{lo.hex()},{float(mu).hex()},{float(q).hex()}")
    OUT.write_text("law,what,k,hi,lo,mu,q\n" + "\n".join(rows) + "\n", newline="\n")
    print(len(rows), "values")


if __name__ == "__main__":
    main()
