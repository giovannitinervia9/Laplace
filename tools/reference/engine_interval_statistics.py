"""The four statistics of a confidence interval, from their definition, with mpmath at 40 digits.

Ten group means y_g are Gaussian with mean mu and variance V + s^2, V = 0.2 known, s the standard deviation of the
effects. M(mu, x) is minus their log-density, with x = log s. The quantity is x or mu. For each value b, M_p(b) is the
minimum of M with the quantity held at b, found by a root of the derivative in the other number; its slope and its
curvature are derivatives of M_p itself (mpmath.diff), so that neither the gradient nor the Hessian of M is used.

Usage (from the repository root):  python -I tools/reference/engine_interval_statistics.py

Writes tests/data/reference/engine_interval_statistics.csv (LF line endings, hexadecimal doubles):
    quantity (0: x, 1: mu),b,Wald,likelihood ratio,score,gradient
The score is inf where the curvature of M_p is not positive. The row of x after the first two is the lower end of the
score interval at level 0.95.
"""

from pathlib import Path

import mpmath as mp

OUT = Path(__file__).resolve().parents[2] / "tests" / "data" / "reference" / "engine_interval_statistics.csv"
mp.mp.dps = 40
D = [mp.mpf(k) / 10 for k in (5, 5, 5, 6, 8)]
Y = [1 + d for d in D] + [1 - d for d in D]
V = mp.mpf(2) / 10


def M(mu, x):
    v = V + mp.exp(2 * x)
    return sum(mp.log(2 * mp.pi * v) / 2 + (y - mu) ** 2 / (2 * v) for y in Y)


def profile(quantity, b):
    if quantity == 0:
        return M(mp.findroot(lambda m: mp.diff(lambda t: M(t, b), m), mp.mpf("1.1")), b)
    return M(b, mp.findroot(lambda x: mp.diff(lambda t: M(b, t), x), mp.mpf("-0.8")))


def statistics(quantity, b, estimate):
    p = lambda t: profile(quantity, t)
    slope, curvature = mp.diff(p, b), mp.diff(p, b, 2)
    return (
        (b - estimate) ** 2 * mp.diff(p, estimate, 2),
        2 * (p(b) - p(estimate)),
        slope**2 / curvature if curvature > 0 else mp.inf,
        slope * (b - estimate),
    )


def main():
    x_hat = mp.findroot(lambda x: mp.diff(lambda t: profile(0, t), x), mp.mpf("-0.9"))
    mu_hat = mp.findroot(lambda m: mp.diff(lambda t: profile(1, t), m), mp.mpf("1.01"))
    inflection = mp.findroot(lambda x: mp.diff(lambda t: profile(0, t), x, 2), mp.log(mp.mpf("0.234")))
    bound = mp.findroot(lambda q: mp.erf(mp.sqrt(q / 2)) - mp.mpf("0.95"), mp.mpf("3.84"))
    end = mp.findroot(lambda x: statistics(0, x, x_hat)[2] - bound, (mp.log(mp.mpf("0.24")), mp.log(mp.mpf("0.36"))),
                      solver="bisect", tol=1e-50, verify=False)
    print("estimate of s", mp.nstr(mp.exp(x_hat), 8), " of mu", mp.nstr(mu_hat, 8))
    print("curvature 0 at s =", mp.nstr(mp.exp(inflection), 8), " score end", mp.nstr(mp.exp(end), 8))
    rows = [(0, mp.log(mp.mpf(s))) for s in ("0.8", "0.45")] + [(0, end)]
    rows += [(0, mp.log(mp.mpf(s))) for s in ("0.24", "0.233", "0.2", "0.1", "0.01")]
    rows += [(1, mp.mpf(m)) for m in ("0.5", "0.9", "1.2", "1.7")]
    lines = ["quantity,b,wald,lrt,score,gradient"]
    for quantity, b in rows:
        b = mp.mpf(float(b))
        t = statistics(quantity, b, x_hat if quantity == 0 else mu_hat)
        print(quantity, mp.nstr(b, 6), *(mp.nstr(k, 10) for k in t))
        lines.append(f"{quantity}," + ",".join("inf" if mp.isinf(k) else float(k).hex() for k in (b, *t)))
    OUT.write_text("\n".join(lines) + "\n", newline="\n")


main()
