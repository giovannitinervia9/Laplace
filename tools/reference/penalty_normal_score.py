"""Reference values of normal_score_penalty P and criterion term C and their derivatives
for d = 3: margin 0 gamma1(mu, phi), margin 1 student_t1(mu, sigma, nu), margin 2
gaussian1(mu, sigma), coupled by AR(1) with S_ij = rho^|i - j|, rho = tanh(eta).

Usage (from the repository root):  python -I tools/reference/penalty_normal_score.py

File tests/data/reference/penalty_normal_score.csv:
    point,what,J,K,i0,i1,values...
all values in hexadecimal doubles.
"""
import itertools
import math
import multiprocessing
from pathlib import Path

import mpmath
from scipy import stats

OUT = Path(__file__).resolve().parents[2] / "tests" / "data" / "reference" / "penalty_normal_score.csv"

POINTS = [
    ("a", (2.0, 0.5, 0.3, 1.7, 5.0, -0.2, 0.8, 0.4), (0.4, -0.7, 1.1)),
    ("b", (1.0, 0.1, 0.0, 0.5, 20.0, 0.0, 0.2, 0.3), (6.0, -5.5, 7.0)),
    ("c", (1.0, 0.6, 0.0, 0.5, 8.0, 0.0, 0.2, -0.5), (-5.0, 7.5, -0.6)),
]


def double_beta_from_z(theta, z_given):
    mu_g, phi_g, mu_t, sig_t, nu_t, mu_n, sig_n, _eta = theta
    d0 = stats.gamma(a=1.0 / phi_g, scale=mu_g * phi_g)
    d1 = stats.t(df=nu_t, loc=mu_t, scale=sig_t)
    d2 = stats.norm(loc=mu_n, scale=sig_n)
    out = []
    for dist, z in ((d0, z_given[0]), (d1, z_given[1]), (d2, z_given[2])):
        if z > 0.0:
            b = float(dist.isf(stats.norm.sf(z)))
        else:
            b = float(dist.ppf(stats.norm.cdf(z)))
        out.append(b)
    return tuple(out)


def solve_normal_score_from_log_tail(L, upper):
    sqrt2 = mpmath.sqrt(2)
    sqrt_2pi = mpmath.sqrt(2 * mpmath.pi)
    tol = mpmath.mpf("1e-140")
    t = mpmath.mpf(-math.sqrt(max(-2.0 * float(L), 0.01)))
    for _ in range(300):
        phi = mpmath.exp(-t * t / 2) / sqrt_2pi
        Phi = mpmath.erfc(-t / sqrt2) / 2
        step = (mpmath.log(Phi) - L) * Phi / phi
        t -= step
        if abs(step) < tol:
            return -t if upper else t
    raise RuntimeError(f"Newton did not converge for L={float(L)} (upper={upper})")


def eval_gamma1(mu, phi, b, upper):
    k = mpmath.mpf(1) / phi
    scale = mu * phi
    x = b / scale
    if upper:
        L = mpmath.log(mpmath.gammainc(k, x, mpmath.inf, regularized=True))
    else:
        L = mpmath.log(mpmath.gammainc(k, 0, x, regularized=True))
    z = solve_normal_score_from_log_tail(L, upper)
    logf = (k - 1) * mpmath.log(b) - x - k * mpmath.log(scale) - mpmath.loggamma(k)
    w = logf + z * z / 2 + mpmath.log(2 * mpmath.pi) / 2
    return z, w


def eval_student_t1(mu, sigma, nu, b, upper):
    u = (b - mu) / sigma
    tail = mpmath.betainc(nu / 2, mpmath.mpf("0.5"), 0, nu / (nu + u * u), regularized=True) / 2
    if upper:
        L = mpmath.log(tail) if u >= 0 else mpmath.log1p(-tail)
    else:
        L = mpmath.log(tail) if u <= 0 else mpmath.log1p(-tail)
    z = solve_normal_score_from_log_tail(L, upper)
    logf = (
        mpmath.loggamma((nu + 1) / 2)
        - mpmath.loggamma(nu / 2)
        - mpmath.log(mpmath.pi * nu) / 2
        - mpmath.log(sigma)
        - ((nu + 1) / 2) * mpmath.log1p(u * u / nu)
    )
    w = logf + z * z / 2 + mpmath.log(2 * mpmath.pi) / 2
    return z, w


def eval_gaussian1(mu, sigma, b):
    z = (b - mu) / sigma
    w = -mpmath.log(sigma)
    return z, w


def compute_point(spec):
    name, theta_f, z_given = spec
    beta_f = double_beta_from_z(theta_f, z_given)
    upper = [zg > 0.0 for zg in z_given]

    with mpmath.workdps(150):
        theta0 = [mpmath.mpf(v) for v in theta_f]
        beta0 = [mpmath.mpf(v) for v in beta_f]
        rel_h = mpmath.mpf("1e-15")
        floor_s = mpmath.mpf("0.1")
        h_beta = [rel_h * max(abs(v), floor_s) for v in beta0]
        h_theta = [rel_h * max(abs(v), floor_s) for v in theta0]
        hh_beta = [h / 2 for h in h_beta]
        hh_theta = [h / 2 for h in h_theta]

        half_log_2pi_3 = mpmath.mpf(3) * mpmath.log(2 * mpmath.pi) / 2

        cache_m0 = {}
        cache_m1 = {}
        cache_m2 = {}
        cache_coup = {}

        def get_m0(ob0, ot0, ot1):
            key = (ob0, ot0, ot1)
            val = cache_m0.get(key)
            if val is None:
                val = eval_gamma1(
                    theta0[0] + ot0 * hh_theta[0],
                    theta0[1] + ot1 * hh_theta[1],
                    beta0[0] + ob0 * hh_beta[0],
                    upper[0],
                )
                cache_m0[key] = val
            return val

        def get_m1(ob1, ot2, ot3, ot4):
            key = (ob1, ot2, ot3, ot4)
            val = cache_m1.get(key)
            if val is None:
                val = eval_student_t1(
                    theta0[2] + ot2 * hh_theta[2],
                    theta0[3] + ot3 * hh_theta[3],
                    theta0[4] + ot4 * hh_theta[4],
                    beta0[1] + ob1 * hh_beta[1],
                    upper[1],
                )
                cache_m1[key] = val
            return val

        def get_m2(ob2, ot5, ot6):
            key = (ob2, ot5, ot6)
            val = cache_m2.get(key)
            if val is None:
                val = eval_gaussian1(
                    theta0[5] + ot5 * hh_theta[5],
                    theta0[6] + ot6 * hh_theta[6],
                    beta0[2] + ob2 * hh_beta[2],
                )
                cache_m2[key] = val
            return val

        def get_coup(ot7):
            val = cache_coup.get(ot7)
            if val is None:
                eta = theta0[7] + ot7 * hh_theta[7]
                ch = mpmath.cosh(eta)
                a00 = ch * ch
                a11 = mpmath.cosh(2 * eta)
                a01 = -mpmath.sinh(2 * eta) / 2
                logdet = -4 * mpmath.log(ch)
                val = (a00, a11, a01, logdet)
                cache_coup[ot7] = val
            return val

        def eval_P(ob, ot):
            z0, _ = get_m0(ob[0], ot[0], ot[1])
            z1, _ = get_m1(ob[1], ot[2], ot[3], ot[4])
            z2, _ = get_m2(ob[2], ot[5], ot[6])
            a00, a11, a01, logdet = get_coup(ot[7])
            quad = a00 * (z0 * z0 + z2 * z2) + a11 * z1 * z1 + 2 * a01 * z1 * (z0 + z2)
            return (quad + logdet) / 2 + half_log_2pi_3

        def eval_C(ob, ot):
            _, w0 = get_m0(ob[0], ot[0], ot[1])
            _, w1 = get_m1(ob[1], ot[2], ot[3], ot[4])
            _, w2 = get_m2(ob[2], ot[5], ot[6])
            return -(w0 + w1 + w2)

        def diff(fn, kb, kt):
            orders = list(kb) + list(kt)
            steps = h_beta + h_theta
            active = [(idx, k, steps[idx]) for idx, k in enumerate(orders) if k > 0]
            if not active:
                return fn((0, 0, 0), (0,) * 8)
            stencils = [
                [(k - 2 * i, (-1 if i % 2 else 1) * math.comb(k, i)) for i in range(k + 1)]
                for _, k, _ in active
            ]
            denom = mpmath.mpf(1)
            for _, k, h in active:
                denom *= h ** k
            terms = []
            ob = [0, 0, 0]
            ot = [0] * 8
            for combo in itertools.product(*stencils):
                w = 1
                for (var_idx, _, _), (off, coef) in zip(active, combo):
                    w *= coef
                    if var_idx < 3:
                        ob[var_idx] = off
                    else:
                        ot[var_idx - 3] = off
                terms.append(w * fn(ob, ot))
            return mpmath.fsum(terms) / denom

        def b_tuples_P(J):
            if J == 0:
                return [()]
            if J == 2:
                return [(0, 0), (0, 1), (1, 1), (0, 2), (1, 2), (2, 2)]
            return list(itertools.combinations_with_replacement(range(3), J))

        def b_tuples_C(J):
            if J == 0:
                return [()]
            return [(i,) * J for i in range(3)]

        def k_tuples(K):
            if K == 0:
                return [()]
            return list(itertools.combinations_with_replacement(range(8), K))

        rows = []
        # Header metadata rows for this point
        rows.append(f"{name},theta,0,0,-1,-1," + ",".join(float(v).hex() for v in theta_f))
        rows.append(f"{name},beta,0,0,-1,-1," + ",".join(float(v).hex() for v in beta_f))

        # P derivatives: J <= 5, K <= 2, J + K <= 6
        for J in range(6):
            btups = b_tuples_P(J)
            for K in range(3):
                if J + K > 6:
                    continue
                for kidx in k_tuples(K):
                    kt = [0] * 8
                    for q in kidx:
                        kt[q] += 1
                    vals = []
                    for bt in btups:
                        kb = [0, 0, 0]
                        for c in bt:
                            kb[c] += 1
                        vals.append(diff(eval_P, kb, kt))
                    i0 = kidx[0] if K >= 1 else -1
                    i1 = kidx[1] if K >= 2 else -1
                    rows.append(f"{name},P,{J},{K},{i0},{i1}," + ",".join(float(v).hex() for v in vals))

        # C derivatives: J + K <= 2
        for J in range(3):
            btups = b_tuples_C(J)
            for K in range(3 - J):
                for kidx in k_tuples(K):
                    kt = [0] * 8
                    for q in kidx:
                        kt[q] += 1
                    vals = []
                    for bt in btups:
                        kb = [0, 0, 0]
                        for c in bt:
                            kb[c] += 1
                        vals.append(diff(eval_C, kb, kt))
                    i0 = kidx[0] if K >= 1 else -1
                    i1 = kidx[1] if K >= 2 else -1
                    rows.append(f"{name},C,{J},{K},{i0},{i1}," + ",".join(float(v).hex() for v in vals))

        return name, rows


def main():
    results = {}
    with multiprocessing.Pool(4) as pool:
        for name, rows in pool.imap_unordered(compute_point, POINTS):
            results[name] = rows
            print(f"done point {name} ({len(rows)} rows)", flush=True)

    meta_rows = []
    data_rows = []
    for name, _, _ in POINTS:
        meta_rows.extend(results[name][:2])
        data_rows.extend(results[name][2:])

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8", newline="\n") as f:
        f.write("point,what,J,K,i0,i1,values\n")
        for line in meta_rows + data_rows:
            f.write(line + "\n")
    print(f"wrote {len(meta_rows) + len(data_rows)} rows to {OUT}", flush=True)


if __name__ == "__main__":
    main()
