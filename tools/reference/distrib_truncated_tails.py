"""Reference values of log Z and its parameter derivatives to order 6 for truncated
windows in the tails and across widths (gaussian1, gamma1, poisson, negbin2).

Usage (from the repository root):  python -I tools/reference/distrib_truncated_tails.py

File tests/data/reference/distrib_truncated_tails.csv, one row per window:
    law, theta0, theta1, a, b, v0, ..., v27
all numbers in hexadecimal. For poisson, theta1 is 0x0.0p+0 and only the first 7
values are used (orders 0 to 6, one value per order), the other 21 written as 0x0.0p+0.
For two-parameter laws, order K has K + 1 values, the one at j being
d^K / dtheta0^(K - j) dtheta1^j.

Method: log Z from the definition in mpmath at 140 decimal digits, and derivatives by
central differences on a 7 x 7 grid (7 points for poisson) with step h_i = theta_i 1e-14.
"""
import multiprocessing
from pathlib import Path

import mpmath

OUT = Path(__file__).resolve().parents[2] / "tests" / "data" / "reference" / "distrib_truncated_tails.csv"
ZERO_HEX = "0x0.0p+0"


def gamma_p(k, x):
    t = mpmath.mpf(1) / mpmath.gamma(k + 1)
    s = t
    tol = mpmath.mpf("1e-145")
    n = 0
    while True:
        n += 1
        t = t * x / (k + n)
        s += t
        if t < tol * s:
            break
    return mpmath.power(x, k) * mpmath.exp(-x) * s


def log_z_gaussian1(mu, sigma, a, b):
    za = (a - mu) / sigma
    zb = (b - mu) / sigma
    s2 = mpmath.sqrt(2)
    if za + zb > 0:
        z = (mpmath.erfc(za / s2) - mpmath.erfc(zb / s2)) / 2
    else:
        z = (mpmath.erfc(-zb / s2) - mpmath.erfc(-za / s2)) / 2
    return mpmath.log(z)


def log_z_gamma1(mu, phi, a, b):
    k = mpmath.mpf(1) / phi
    scale = mu * phi
    return mpmath.log(gamma_p(k, b / scale) - gamma_p(k, a / scale))


def log_z_poisson(mu, a, b):
    ia, ib = int(a), int(b)
    s = mpmath.fsum(mpmath.power(mu, k) / mpmath.factorial(k) for k in range(ia, ib + 1))
    return -mu + mpmath.log(s)


def log_z_negbin2(mu, theta, a, b):
    ia, ib = int(a), int(b)
    p = theta / (theta + mu)
    q = mu / (theta + mu)
    s = mpmath.fsum(
        mpmath.rf(theta, k) / mpmath.factorial(k) * mpmath.power(q, k) for k in range(ia, ib + 1)
    )
    return theta * mpmath.log(p) + mpmath.log(s)


def diff_weights():
    nodes = [mpmath.mpf(n) for n in range(-3, 4)]
    V = mpmath.matrix(7, 7)
    for r in range(7):
        fac = mpmath.factorial(r)
        for c in range(7):
            V[r, c] = mpmath.mpf(1) if r == 0 else (nodes[c] ** r) / fac
    return V ** -1


def compute_row(spec):
    law, theta0, theta1, a, b = spec
    with mpmath.workdps(140):
        W = diff_weights()
        step = mpmath.mpf("1e-14")
        A = mpmath.mpf(a)
        B = mpmath.mpf(b)
        t0 = mpmath.mpf(theta0)
        h0 = t0 * step
        if law == "poisson":
            vals = [log_z_poisson(t0 + n * h0, A, B) for n in range(-3, 4)]
            out = []
            for K in range(7):
                acc = mpmath.fsum(W[c, K] * vals[c] for c in range(7))
                out.append(float(acc / (h0 ** K)).hex())
            out.extend([ZERO_HEX] * 21)
            return f"{law},{theta0.hex()},{ZERO_HEX},{a.hex()},{b.hex()}," + ",".join(out)

        t1 = mpmath.mpf(theta1)
        h1 = t1 * step
        if law == "gaussian1":
            fn = log_z_gaussian1
        elif law == "gamma1":
            fn = log_z_gamma1
        else:
            fn = log_z_negbin2

        grid = [[fn(t0 + i * h0, t1 + j * h1, A, B) for j in range(-3, 4)] for i in range(-3, 4)]
        out = []
        for K in range(7):
            for j in range(K + 1):
                a_ord = K - j
                b_ord = j
                acc = mpmath.fsum(
                    W[ic, a_ord] * mpmath.fsum(W[jc, b_ord] * grid[ic][jc] for jc in range(7))
                    for ic in range(7)
                )
                val = acc / ((h0 ** a_ord) * (h1 ** b_ord))
                out.append(float(val).hex())
        return f"{law},{theta0.hex()},{theta1.hex()},{a.hex()},{b.hex()}," + ",".join(out)


def build_specs():
    specs = []
    for z in (-30, -8, 0, 3, 30):
        for h in (1e-12, 1e-4, 1e-2, 0.3, 3):
            a = 0.3 + 1.7 * z
            b = 0.3 + 1.7 * z + 1.7 * h
            specs.append(("gaussian1", 0.3, 1.7, float(a), float(b)))
    for phi in (0.1, 2):
        for a in (0.05, 2):
            for h in (1e-8, 0.05, 2):
                b = a * (1 + h)
                specs.append(("gamma1", 2.0, float(phi), float(a), float(b)))
    for r in (1.5, 4, 16, 100, 1000):
        a = 0.01
        b = a * r
        specs.append(("gamma1", 2.0, 10.0, float(a), float(b)))
    for mu in (4, 60):
        for a in (0, 30, 55, 120):
            for w in (1, 10):
                b = a + w
                specs.append(("poisson", float(mu), 0.0, float(a), float(b)))
    for mu, theta in ((4, 1.5), (60, 8)):
        for a in (0, 30, 400):
            for w in (1, 60):
                b = a + w
                specs.append(("negbin2", float(mu), float(theta), float(a), float(b)))
    return specs


def main():
    specs = build_specs()
    header = "law,theta0,theta1,a,b," + ",".join(f"v{i}" for i in range(28))
    with multiprocessing.Pool(8) as pool:
        lines = pool.map(compute_row, specs)
    with OUT.open("w", encoding="utf-8", newline="\n") as f:
        f.write(header + "\n" + "\n".join(lines) + "\n")
    print(f"{len(lines)} rows")


if __name__ == "__main__":
    main()
