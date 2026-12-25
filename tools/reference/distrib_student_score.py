"""Reference values of the Student score z = T_nu^-1(F(y; theta)) and of its derivatives of
orders 1..4 in (theta, nu), for gaussian1, gamma1, weibull and student_t1.

Usage (from the repository root):  python -I tools/reference/distrib_student_score.py

File tests/data/reference/distrib_student_score.csv, header then one row per case:
    law, theta0, theta1, theta2, nu, y, v0, v1, ...
all numbers in hexadecimal doubles (theta2 = 0x0.0p+0 for the laws of two parameters). The values
are z and the derivatives of orders 1, 2, 3, 4 in (theta, nu), nu last, each order packed
lexicographically: 35 values for two parameters and 70 for three. The rows whose law is
gamma1_ill have a gamma1 law of dispersion 1e-4, whose log F changes by about
|y dz/dy| = 100 roundings for one rounding of y.

Method: the definition. z solves log T_nu(t) = log(tail) on the smaller tail of the base point, by
Newton's method; the derivatives are central differences of that solution with steps
1e-20 (relative) on a memoized grid of half steps, at 110 decimal digits plus those that the
tails cancel. T_nu is the incomplete beta function summed by its series of positive terms, checked
here against mpmath.betainc. No formula of the library is used.
"""
import itertools
import math
import multiprocessing
from pathlib import Path

import mpmath
from mpmath import mp, mpf

OUT = Path(__file__).resolve().parents[2] / "tests" / "data" / "reference" / "distrib_student_score.csv"
DIGITS = 110


def beta_series(a, b, x):
    """I_x(a, b) by x^a (1 - x)^b / (a B(a, b)) sum_n (a + b)_n / (a + 1)_n x^n (positive terms)."""
    if x == 0:
        return mpf(0)
    # the sum in fixed point on Python integers
    bits = mp.prec + 40
    one = 1 << bits
    X, AB, A1 = (int(mpmath.ldexp(v, bits)) for v in (x, a + b, a + 1))
    s = term = one
    while term > 0:
        term = ((term * X >> bits) * AB) // A1
        s += term
        AB += one
        A1 += one
    log_beta = mpmath.loggamma(a) + mpmath.loggamma(b) - mpmath.loggamma(a + b)
    return mpmath.exp(a * mpmath.log(x) + b * mpmath.log1p(-x) - log_beta) / a * mpmath.ldexp(mpf(s), -bits)


def student_cdf(t, nu):
    y = t * t / (nu + t * t)
    if y > 0.5:  # t is far from 0
        tail = beta_series(nu / 2, mpf(0.5), nu / (nu + t * t)) / 2
        return tail if t < 0 else 1 - tail
    # 1/2 -+ I_y / 2 cancels in the lower tail: at most 0.22 t^2 digits
    with mp.workdps(mp.dps + 10 + int(0.22 * float(t * t))):
        g = beta_series(mpf(0.5), nu / 2, y) / 2
        r = mpf(0.5) + (g if t > 0 else -g)
    return +r


def student_logpdf(t, nu):
    return (mpmath.loggamma((nu + 1) / 2) - mpmath.loggamma(nu / 2) - mpmath.log(nu * mpmath.pi) / 2
            - (nu + 1) / 2 * mpmath.log1p(t * t / nu))


def log_tail(law, theta, y, upper):
    if law == "gaussian1":
        u = (y - theta[0]) / theta[1]
        return mpmath.log(mpmath.erfc((u if upper else -u) / mpmath.sqrt(2)) / 2)
    if law.startswith("gamma1"):
        k = 1 / theta[1]
        x = y / (theta[0] * theta[1])
        return mpmath.log(mpmath.gammainc(k, x, mpmath.inf, regularized=True) if upper
                          else mpmath.gammainc(k, 0, x, regularized=True))
    if law == "weibull":
        T = mpmath.power(y * mpmath.gamma(1 + 1 / theta[1]) / theta[0], theta[1])
        return -T if upper else mpmath.log(-mpmath.expm1(-T))
    u = (y - theta[0]) / theta[1]
    return mpmath.log(student_cdf(-u if upper else u, theta[2]))


def solve_from(t, l, nu):
    """Newton's method in t from a start that is close."""
    for _ in range(12):
        T = student_cdf(t, nu)
        step = (mpmath.log(T) - l) * T / mpmath.exp(student_logpdf(t, nu))
        t -= step
        if abs(step) <= mpf(10) ** (-DIGITS / 2 - 5) * max(1, abs(t)):  # the next step is its square
            return t
    raise RuntimeError("Newton did not converge")


def solve_base(l, nu):
    """The root of log T_nu(t) = l, l <= -log 2: Newton in log(-t), in which log T_nu is concave."""
    if abs(l + mpmath.log(2)) < mpf(10) ** (-DIGITS + 10):
        return mpf(0)
    with mp.workdps(40):
        w = mpmath.log(max(-2 * l - mpmath.log(-4 * mpmath.pi * l), mpf(0.01))) / 2  # near the normal quantile
        for _ in range(500):
            t = -mpmath.exp(w)
            T = student_cdf(t, nu)
            step = (mpmath.log(T) - l) * T / (mpmath.exp(student_logpdf(t, nu)) * t)
            w -= step
            if abs(step) < mpf(10) ** -25:
                break
        else:
            raise RuntimeError("the base point did not converge")
        t = -mpmath.exp(w)
    return solve_from(t, l, nu)


def compute_row(task):
    idx, (law, theta_f, nu_f, y_f) = task
    mp.dps = DIGITS
    q0 = [mpf(v) for v in theta_f] + [mpf(nu_f)]
    y = mpf(y_f)
    Q = len(q0)
    upper = log_tail(law, q0[:-1], y, False) > -mpmath.log(2)
    if law == "gaussian1" and y_f == theta_f[0]:
        upper = False
    h = [mpf(10) ** -20 * (abs(v) if v != 0 else 1) for v in q0]
    base = solve_base(log_tail(law, q0[:-1], y, upper), q0[-1])
    cache = {}

    def score(key):
        if key not in cache:
            q = [q0[p] + key[p] * h[p] / 2 for p in range(Q)]
            t = solve_from(base, log_tail(law, q[:-1], y, upper), q[-1])
            cache[key] = -t if upper else t
        return cache[key]

    vals = [score((0,) * Q)]
    for K in range(1, 5):
        for mi in itertools.combinations_with_replacement(range(Q), K):
            k = [mi.count(p) for p in range(Q)]
            stencils = [[(n - 2 * i, (-1) ** i * math.comb(n, i)) for i in range(n + 1)] for n in k]
            total = mpf(0)
            for combo in itertools.product(*stencils):
                total += math.prod(c[1] for c in combo) * score(tuple(c[0] for c in combo))
            vals.append(total / math.prod(h[p] ** k[p] for p in range(Q)))
    head = [float(v).hex() for v in (list(theta_f) + [0.0])[:3] + [nu_f, y_f]]
    return idx, ",".join([law] + head + [float(v).hex() for v in vals])


def build_specs():
    specs = []
    mu, sigma = 0.3, 1.7
    # both tails to log F = -696.7 where |z| and its derivatives are finite, and the switch of tail at z = 0
    for nu, us in (
        (0.3, (-19.0, -10.0, -2.0, -0.5, 0.0, 0.3, 3.0, 19.0)),
        (0.8, (-25.0, -5.0, -0.7, 1e-3, 1.5, 25.0)),
        (1.0, (-30.0, -8.0, 1.0, 30.0)),
        (4.0, (-37.2, -20.0, -10.0, -4.0, -1.0, -1e-3, -1e-9, 0.0, 1e-9, 1e-3, 0.4, 2.0, 6.0, 37.2)),
        (30.0, (-37.2, -10.0, -2.0, -1e-9, 0.5, 5.0, 37.2)),
        (1000.0, (-37.2, -10.0, -1.0, 1e-3, 3.0, 37.2)),
        (1e6, (-37.2, -20.0, -5.0, -0.5, 0.0, 1e-3, 1.0, 8.0, 37.2)),
    ):
        specs += [("gaussian1", (mu, sigma), nu, float(mu + sigma * u)) for u in us]
    for nu in (0.7, 5.0, 1e6):
        specs += [("gamma1", (2.0, 0.5), nu, y) for y in (1e-12, 1e-3, 0.3, 1.7, 6.0, 30.0, 200.0)]
        specs += [("gamma1", (0.7, 0.05), nu, y) for y in (0.3, 0.69, 1.5)]
        specs += [("weibull", (1.5, 0.8), nu, y) for y in (1e-8, 0.3, 1.4, 8.0, 60.0)]
        specs += [("weibull", (1.5, 3.0), nu, y) for y in (1e-3, 1.2, 3.0, 8.0)]
        specs += [("student_t1", (mu, sigma, 4.0), nu, y) for y in (-1000.0, -3.0, -0.4, 1.1, 10.0)]
        specs += [("student_t1", (mu, sigma, 30.0), nu, y) for y in (-20.0, 0.31, 2.0, 1000.0)]
    specs += [("gamma1_ill", (2.0, 1e-4), nu, y) for nu in (0.7, 5.0, 1e6) for y in (1.85, 1.97, 2.001, 2.05, 2.2)]
    return specs


def main():
    mp.dps = 60
    for t, nu in ((mpf(-3), mpf(4)), (mpf("-0.2"), mpf("0.3")), (mpf(-12), mpf(30))):
        ref = mpmath.betainc(nu / 2, mpf(0.5), 0, nu / (nu + t * t), regularized=True) / 2
        assert abs(student_cdf(t, nu) / ref - 1) < mpf(10) ** -50
    tasks = list(enumerate(build_specs()))
    rows = [None] * len(tasks)
    with multiprocessing.Pool(4) as pool:
        for n, (idx, line) in enumerate(pool.imap_unordered(compute_row, tasks), 1):
            rows[idx] = line
            print(f"[{n}/{len(tasks)}] {tasks[idx][1]}", flush=True)
    header = "law,theta0,theta1,theta2,nu,y," + ",".join(f"v{i}" for i in range(70))
    with OUT.open("w", encoding="utf-8", newline="\n") as f:
        f.write(header + "\n" + "\n".join(rows) + "\n")
    print(f"wrote {len(rows)} rows to {OUT}", flush=True)


if __name__ == "__main__":
    main()
