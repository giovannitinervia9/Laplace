"""Reference values for the restricted likelihood (REML) of a break-point model:
V(theta), b_hat(theta), half log det H, and dV/dtheta at two parameter points.

Usage (from the repository root):
    python -I tools/reference/engine_break_point_restricted.py

Output: tests/data/reference/engine_break_point_restricted.csv
Two kinds of rows, with IEEE-754 hex doubles (vectors joined by ';'):
    y,subject,unit,z,y
    place,index,theta,b_hat,V,half_log_det,dV

Method: mpmath at 36 decimal digits directly from the definition of the marginal
likelihood and Laplace restricted likelihood. Subject integrals over psi use
mpmath.quad split at the unit z values inside m +- 12 sp and at m +- 2 sp,
m +- 6 sp. b_hat is found by Newton steps on central differences of the
log-likelihood with step 1e-8, which also give H, and dV/dtheta by central
differences of V with step 1e-6.
"""
import math
import multiprocessing
import random
import time
from pathlib import Path

import mpmath as mp

OUT = Path(__file__).resolve().parents[2] / "tests" / "data" / "reference" / "engine_break_point_restricted.csv"
DPS = 36
STEP = mp.mpf("1e-8")
Z = [0.6, 1.8, 3.1, 4.2, 5.4, 6.7, 7.9, 9.2]
N_SUBJECTS = 6
N_UNITS = len(Z)


# Data generation: 6 subjects, 8 Gaussian units each, from a = 1, delta = 0.8,
# m = 5, sl = 0.4, sp = 0.9, s = 0.3 with random.Random(20261226), rounded to
# 3 decimal digits.
def generate_data():
    rng = random.Random(20261226)
    a, delta, m, sl, sp, s = 1.0, 0.8, 5.0, 0.4, 0.9, 0.3
    y_by_subject = []
    for _ in range(N_SUBJECTS):
        l_g = rng.gauss(0.0, sl)
        psi_g = rng.gauss(m, sp)
        row = []
        for z in Z:
            mu = a + l_g + delta * max(z - psi_g, 0.0)
            row.append(round(mu + rng.gauss(0.0, s), 3))
        y_by_subject.append(row)
    return y_by_subject


Y = generate_data()

PLACES = [
    [math.log(0.4), math.log(0.9), math.log(0.3), 0.8],
    [math.log(0.6), math.log(0.5), math.log(0.35), 0.6],
]


def fmt_hex(v):
    x = float(v)
    if x == 0.0:
        x = 0.0
    return float.hex(x)


def join_hex(vals):
    return ";".join(fmt_hex(v) for v in vals)


def subject_log_density(args):
    """Log marginal density of one subject's 8 units at (theta, b)."""
    y_g, theta_str, b_str = args
    with mp.workdps(DPS):
        log_sl, log_sp, log_s, delta = [mp.mpf(v) for v in theta_str]
        a, m = [mp.mpf(v) for v in b_str]
        sl = mp.exp(log_sl)
        sp = mp.exp(log_sp)
        s = mp.exp(log_s)
        s2 = s * s
        sl2 = sl * sl
        n = N_UNITS
        denom = s2 + n * sl2
        log_det = 2 * (n - 1) * log_s + mp.log(denom)
        log_const_y = mp.mpf("-0.5") * (n * mp.log(2 * mp.pi) + log_det)
        log_const_psi = mp.mpf("-0.5") * mp.log(2 * mp.pi) - log_sp
        inv_s2 = mp.mpf(1) / s2
        rank1 = sl2 / (s2 * denom)
        y_mp = [mp.mpf(str(v)) for v in y_g]
        z_mp = [mp.mpf(str(v)) for v in Z]

        def log_integrand(psi):
            sum_r = mp.mpf(0)
            sum_r2 = mp.mpf(0)
            for yj, zj in zip(y_mp, z_mp):
                hinge = zj - psi if zj > psi else mp.mpf(0)
                r = yj - a - delta * hinge
                sum_r += r
                sum_r2 += r * r
            quad = sum_r2 * inv_s2 - rank1 * sum_r * sum_r
            u = (psi - m) / sp
            return log_const_y - mp.mpf("0.5") * quad + log_const_psi - mp.mpf("0.5") * u * u

        lo = m - 12 * sp
        hi = m + 12 * sp
        knots = [lo, m - 6 * sp, m - 2 * sp, m, m + 2 * sp, m + 6 * sp, hi]
        for zj in z_mp:
            if lo < zj < hi:
                knots.append(zj)
        knots.sort()
        pts = [knots[0]]
        for p in knots[1:]:
            if p - pts[-1] > mp.mpf("1e-30"):
                pts.append(p)

        shift = max(log_integrand(p) for p in pts)
        val = mp.quad(lambda psi: mp.exp(log_integrand(psi) - shift), pts)
        return str(shift + mp.log(val))


def neg_log_likelihoods(pool, theta, places):
    """Minus the log-likelihood at theta and each of the coefficients (a, m) in places."""
    theta_str = [mp.nstr(v, DPS + 5) for v in theta]
    tasks = [(Y[g], theta_str, [mp.nstr(v, DPS + 5) for v in b]) for b in places for g in range(N_SUBJECTS)]
    vals = [mp.mpf(v) for v in pool.map(subject_log_density, tasks, chunksize=1)]
    return [-mp.fsum(vals[k * N_SUBJECTS:(k + 1) * N_SUBJECTS]) for k in range(len(places))]


def compute_V(pool, theta, b):
    """b_hat by Newton steps, H and V(theta) from the definition, by central differences with step STEP."""
    a, m = b
    h = STEP
    for _ in range(30):
        c, au, ad, mu, md, pp, pm, mp_, mm = neg_log_likelihoods(pool, theta, [
            (a, m), (a + h, m), (a - h, m), (a, m + h), (a, m - h),
            (a + h, m + h), (a + h, m - h), (a - h, m + h), (a - h, m - h)])
        ga, gm = (au - ad) / (2 * h), (mu - md) / (2 * h)
        h00, h11 = (au + ad - 2 * c) / h**2, (mu + md - 2 * c) / h**2
        h01 = (pp - pm - mp_ + mm) / (4 * h**2)
        det_H = h00 * h11 - h01 * h01
        da, dm = -(h11 * ga - h01 * gm) / det_H, -(h00 * gm - h01 * ga) / det_H
        if max(abs(da), abs(dm)) < mp.mpf("1e-13"):
            half_log_det = mp.log(det_H) / 2
            return [a, m], c + half_log_det - mp.log(2 * mp.pi), half_log_det
        a, m = a + da, m + dm
    raise RuntimeError("no b_hat")


def main():
    t0 = time.time()
    lines = ["# engine_break_point_restricted reference values", "# y,subject,unit,z,y"]
    for g in range(N_SUBJECTS):
        for j in range(N_UNITS):
            lines.append(f"y,{g},{j},{fmt_hex(Z[j])},{fmt_hex(Y[g][j])}")
    lines.append("# place,index,theta,b_hat,V,half_log_det,dV")

    with multiprocessing.Pool(processes=4) as pool:
        with mp.workdps(DPS):
            h = mp.mpf("1e-6")
            for idx, theta_f in enumerate(PLACES):
                theta = [mp.mpf(v) for v in theta_f]
                b_hat, V, half_log_det = compute_V(pool, theta, [mp.mpf("1.0"), mp.mpf("5.0")])
                dV = []
                for k in range(len(theta)):
                    th_up = list(theta)
                    th_dn = list(theta)
                    th_up[k] += h
                    th_dn[k] -= h
                    _, V_up, _ = compute_V(pool, th_up, b_hat)
                    _, V_dn, _ = compute_V(pool, th_dn, b_hat)
                    dV.append((V_up - V_dn) / (2 * h))
                lines.append(",".join([
                    "place",
                    str(idx),
                    join_hex(theta_f),
                    join_hex(b_hat),
                    fmt_hex(V),
                    fmt_hex(half_log_det),
                    join_hex(dV),
                ]))
                print(
                    f"place {idx}: V={float(V):.12g} b_hat=({float(b_hat[0]):.6g}, {float(b_hat[1]):.6g}) "
                    f"elapsed={time.time() - t0:.1f} s",
                    flush=True,
                )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {OUT} in {time.time() - t0:.1f} s", flush=True)


if __name__ == "__main__":
    main()
