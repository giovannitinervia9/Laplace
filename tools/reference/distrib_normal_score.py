"""Reference values of the normal score z = Phi^-1(F(y; theta)) and its derivatives
in theta (orders 1..4) and in y and theta (J = 1..6, K = 0..min(2, 6 - J)) for
gaussian1, gamma1, weibull, and student_t1.

Usage (from the repository root):  python -I tools/reference/distrib_normal_score.py

File tests/data/reference/distrib_normal_score.csv, header then one row per case:
    law, theta0, theta1, theta2, y, v0, v1, ...
all numbers in hexadecimal doubles (theta2 = 0x0.0p+0 for two-parameter laws; rows of
different laws have different lengths: 43 values for P = 2 and 80 for P = 3).

Order of values in each row:
  - z
  - parameter-only derivatives of orders 1, 2, 3, 4, each packed lexicographically
  - for J = 1..6, for K = 0..min(2, 6 - J): d^J/dy^J of the packed tensor of order K.

Method: mpmath at 260 decimal digits. For non-Gaussian laws, z solves log Phi(t) = log tail
by Newton's method on the smaller tail at the base point (kept fixed over the stencil grid),
and derivatives are evaluated by central differences with step h_i = scale_i * 1e-20 on a
memoized grid of integer half-steps.
"""
import itertools
import math
import multiprocessing
from pathlib import Path

import mpmath

OUT = Path(__file__).resolve().parents[2] / "tests" / "data" / "reference" / "distrib_normal_score.csv"
ZERO_HEX = "0x0.0p+0"


def log_tail_gamma1(mu, phi, y, upper):
    k = mpmath.mpf(1) / phi
    x = y / (mu * phi)
    if upper:
        return mpmath.log(mpmath.gammainc(k, x, mpmath.inf, regularized=True))
    return mpmath.log(mpmath.gammainc(k, 0, x, regularized=True))


def log_tail_weibull(m, sigma, y, upper):
    b = m / mpmath.gamma(1 + mpmath.mpf(1) / sigma)
    T = mpmath.power(y / b, sigma)
    if upper:
        return -T
    return mpmath.log(-mpmath.expm1(-T))


def log_tail_student_t1(mu, sigma, nu, y, upper):
    u = (y - mu) / sigma
    tail = mpmath.betainc(nu / 2, mpmath.mpf("0.5"), 0, nu / (nu + u * u), regularized=True) / 2
    if upper:
        return mpmath.log(tail) if u >= 0 else mpmath.log1p(-tail)
    return mpmath.log(tail) if u <= 0 else mpmath.log1p(-tail)


def solve_normal_score_from_log_tail(L, upper):
    sqrt2 = mpmath.sqrt(2)
    sqrt_2pi = mpmath.sqrt(2 * mpmath.pi)
    tol = mpmath.mpf("1e-250")
    t = mpmath.mpf(-math.sqrt(max(-2.0 * float(L), 0.01)))
    for _ in range(300):
        phi = mpmath.exp(-t * t / 2) / sqrt_2pi
        Phi = mpmath.erfc(-t / sqrt2) / 2
        step = (mpmath.log(Phi) - L) * Phi / phi
        t -= step
        if abs(step) < tol:
            return -t if upper else t
    raise RuntimeError(f"Newton did not converge for L={float(L)} (upper={upper})")


def eval_z(law, theta, y, upper):
    if law == "gaussian1":
        return (y - theta[0]) / theta[1]
    if law == "gamma1":
        L = log_tail_gamma1(theta[0], theta[1], y, upper)
    elif law == "weibull":
        L = log_tail_weibull(theta[0], theta[1], y, upper)
    elif law == "student_t1":
        L = log_tail_student_t1(theta[0], theta[1], theta[2], y, upper)
    else:
        raise ValueError(f"Unknown law: {law}")
    return solve_normal_score_from_log_tail(L, upper)


def choose_upper_side(law, theta, y):
    if law == "gaussian1":
        return y > theta[0]
    if law == "gamma1":
        k = mpmath.mpf(1) / theta[1]
        x = y / (theta[0] * theta[1])
        cdf = mpmath.gammainc(k, 0, x, regularized=True)
        return cdf > mpmath.mpf("0.5")
    if law == "weibull":
        b = theta[0] / mpmath.gamma(1 + mpmath.mpf(1) / theta[1])
        T = mpmath.power(y / b, theta[1])
        return T > mpmath.log(2)
    if law == "student_t1":
        return y > theta[0]
    raise ValueError(f"Unknown law: {law}")


def compute_row(task):
    idx, spec = task
    law, theta_f, y_f = spec
    P = len(theta_f)

    with mpmath.workdps(260):
        theta0 = [mpmath.mpf(v) for v in theta_f]
        y0 = mpmath.mpf(y_f)
        upper = choose_upper_side(law, theta0, y0)

        rel_h = mpmath.mpf("1e-20")
        h_theta = [rel_h * (abs(v) if v != 0 else mpmath.mpf(1)) for v in theta0]
        if law in ("gaussian1", "student_t1"):
            scale_y = theta0[1]
        else:
            scale_y = abs(y0) if y0 != 0 else mpmath.mpf(1)
        h_y = rel_h * scale_y

        half_h_y = h_y / 2
        half_h_theta = [h / 2 for h in h_theta]
        cache = {}

        def f_at(key):
            val = cache.get(key)
            if val is None:
                oy = key[0]
                yy = y0 + oy * half_h_y
                tt = [theta0[p] + key[1 + p] * half_h_theta[p] for p in range(P)]
                val = eval_z(law, tt, yy, upper)
                cache[key] = val
            return val

        def deriv(ky, kt):
            stencils = []
            orders = [ky] + list(kt)
            steps = [h_y] + h_theta
            for k in orders:
                stencils.append([(k - 2 * i, (-1 if i % 2 else 1) * math.comb(k, i)) for i in range(k + 1)])
            terms = []
            for combo in itertools.product(*stencils):
                key = tuple(c[0] for c in combo)
                w = 1
                for c in combo:
                    w *= c[1]
                terms.append(w * f_at(key))
            denom = mpmath.mpf(1)
            for k, h in zip(orders, steps):
                if k:
                    denom *= h ** k
            return mpmath.fsum(terms) / denom

        vals = [f_at((0,) * (P + 1))]
        # Parameter-only derivatives of orders 1..4
        for K in range(1, 5):
            for mi in itertools.combinations_with_replacement(range(P), K):
                kt = [mi.count(p) for p in range(P)]
                vals.append(deriv(0, kt))
        # Mixed y and theta derivatives: J = 1..6, K = 0..min(2, 6 - J)
        for J in range(1, 7):
            for K in range(0, min(2, 6 - J) + 1):
                for mi in itertools.combinations_with_replacement(range(P), K):
                    kt = [mi.count(p) for p in range(P)]
                    vals.append(deriv(J, kt))

        t0_hex = float(theta_f[0]).hex()
        t1_hex = float(theta_f[1]).hex()
        t2_hex = float(theta_f[2]).hex() if P == 3 else ZERO_HEX
        y_hex = float(y_f).hex()
        v_hex = ",".join(float(v).hex() for v in vals)
        line = f"{law},{t0_hex},{t1_hex},{t2_hex},{y_hex},{v_hex}"
        return idx, law, theta_f, y_f, line


def build_specs():
    specs = []
    # gaussian1
    for mu, sigma in ((0.3, 1.7), (-2.0, 0.4)):
        for u in (-30, -10, -5, -2, -0.5, -0.001, 0.3, 1, 3, 6, 12, 30):
            y = float(mu + sigma * u)
            specs.append(("gaussian1", (float(mu), float(sigma)), y))
    # gamma1
    for mu, phi in ((2.0, 0.5), (2.0, 1.25), (0.7, 0.05)):
        for y in (1e-12, 1e-4, 0.3, 0.7, 1.7, 6.0, 30.0, 200.0):
            if phi == 0.05 and (y == 200.0 or y < 1e-4):
                continue
            specs.append(("gamma1", (float(mu), float(phi)), float(y)))
    # weibull
    for m, sigma in ((1.5, 0.8), (1.5, 3.0)):
        ys = [1e-8, 1e-3, 0.3, 1.2, 1.4, 3.0, 8.0]
        if sigma == 0.8:
            ys.append(60.0)
        for y in ys:
            specs.append(("weibull", (float(m), float(sigma)), float(y)))
    # student_t1
    for mu, sigma, nu in ((0.3, 1.7, 4.0), (0.3, 1.7, 30.0)):
        for y in (-1000.0, -20.0, -3.0, -0.4, 1.1, 2.0, 10.0, 1000.0):
            specs.append(("student_t1", (float(mu), float(sigma), float(nu)), float(y)))
    return specs


def main():
    specs = build_specs()
    tasks = list(enumerate(specs))
    total = len(tasks)
    results = [None] * total
    done = 0
    with multiprocessing.Pool(4) as pool:
        for idx, law, theta_f, y_f, line in pool.imap_unordered(compute_row, tasks):
            results[idx] = line
            done += 1
            print(f"[{done}/{total}] {law} theta={theta_f} y={y_f}", flush=True)
    header = "law,theta0,theta1,theta2,y," + ",".join(f"v{i}" for i in range(80))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8", newline="\n") as f:
        f.write(header + "\n" + "\n".join(results) + "\n")
    print(f"wrote {len(results)} rows to {OUT}", flush=True)


if __name__ == "__main__":
    main()
