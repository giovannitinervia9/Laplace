"""Reference values for the Gaussian copula unit kernel (elliptical_copula_distrib):
value, d1, d2, c3, C, and n for six copula cases (five covariance, one precision), five
points each, one point for the case of eight components.

Usage (from the repository root):
    python -I tools/reference/distrib_elliptical_copula.py

Output: tests/data/reference/distrib_elliptical_copula.csv
14 columns:
    law,form,d,A,y,par,M,xi,value,d1,d2,c3,C,n
with IEEE-754 hex doubles joined by ';' (d2 and C packed p <= q by rows, C one
block per direction, n for a <= b).

Method: mpmath at 260 decimal digits directly from the definition of the copula
log-density, with directional central differences of step h = 1e-40.
"""
import itertools
import math
import multiprocessing
import random
import sys
import time
from pathlib import Path

import mpmath as mp

OUT = Path(__file__).resolve().parents[2] / "tests" / "data" / "reference" / "distrib_elliptical_copula.csv"
DPS = 260
STEP_H = "1e-40"
A_DIRS = 2


# ---- Univariate margins: log-tails, normal scores, log-densities ----

def log_tail_gamma1(mu, phi, y, upper):
    k = mp.mpf(1) / phi
    x = y / (mu * phi)
    if upper:
        return mp.log(mp.gammainc(k, x, mp.inf, regularized=True))
    return mp.log(mp.gammainc(k, 0, x, regularized=True))


def log_tail_weibull(m, sigma, y, upper):
    b = m / mp.gamma(1 + mp.mpf(1) / sigma)
    T = mp.power(y / b, sigma)
    if upper:
        return -T
    return mp.log(-mp.expm1(-T))


def log_tail_student_t1(mu, sigma, nu, y, upper):
    u = (y - mu) / sigma
    tail = mp.betainc(nu / 2, mp.mpf("0.5"), 0, nu / (nu + u * u), regularized=True) / 2
    if upper:
        return mp.log(tail) if u >= 0 else mp.log1p(-tail)
    return mp.log(tail) if u <= 0 else mp.log1p(-tail)


def solve_normal_score_from_log_tail(L, upper):
    sqrt2 = mp.sqrt(2)
    sqrt_2pi = mp.sqrt(2 * mp.pi)
    tol = mp.mpf("1e-250")
    t = mp.mpf(-math.sqrt(max(-2.0 * float(L), 0.01)))
    for _ in range(300):
        phi = mp.exp(-t * t / 2) / sqrt_2pi
        Phi = mp.erfc(-t / sqrt2) / 2
        step = (mp.log(Phi) - L) * Phi / phi
        t -= step
        if abs(step) < tol:
            return -t if upper else t
    raise RuntimeError(f"Newton did not converge for L={float(L)} (upper={upper})")


def eval_margin_z_and_logf(law, theta, y, upper):
    half_log_2pi = mp.mpf("0.5") * mp.log(2 * mp.pi)
    if law == "gaussian1":
        mu, sigma = theta
        z = (y - mu) / sigma
        logf = -mp.log(sigma) - half_log_2pi - mp.mpf("0.5") * z * z
        return z, logf
    if law == "gamma1":
        mu, phi = theta
        k = mp.mpf(1) / phi
        scale = mu * phi
        L = log_tail_gamma1(mu, phi, y, upper)
        z = solve_normal_score_from_log_tail(L, upper)
        logf = (k - 1) * mp.log(y) - y / scale - k * mp.log(scale) - mp.loggamma(k)
        return z, logf
    if law == "weibull":
        m, sigma = theta
        b = m / mp.gamma(1 + mp.mpf(1) / sigma)
        r = y / b
        L = log_tail_weibull(m, sigma, y, upper)
        z = solve_normal_score_from_log_tail(L, upper)
        logf = mp.log(sigma) - mp.log(b) + (sigma - 1) * mp.log(r) - mp.power(r, sigma)
        return z, logf
    if law == "student_t1":
        mu, sigma, nu = theta
        u = (y - mu) / sigma
        L = log_tail_student_t1(mu, sigma, nu, y, upper)
        z = solve_normal_score_from_log_tail(L, upper)
        logf = (
            mp.loggamma((nu + 1) / 2)
            - mp.loggamma(nu / 2)
            - mp.mpf("0.5") * mp.log(nu * mp.pi)
            - mp.log(sigma)
            - ((nu + 1) / 2) * mp.log1p(u * u / nu)
        )
        return z, logf
    raise ValueError(f"Unknown margin law: {law}")


def choose_upper_side(law, theta, y):
    if law in ("gaussian1", "student_t1"):
        return y > theta[0]
    if law == "gamma1":
        k = mp.mpf(1) / theta[1]
        x = y / (theta[0] * theta[1])
        cdf = mp.gammainc(k, 0, x, regularized=True)
        return cdf > mp.mpf("0.5")
    if law == "weibull":
        b = theta[0] / mp.gamma(1 + mp.mpf(1) / theta[1])
        T = mp.power(y / b, theta[1])
        return T > mp.log(2)
    raise ValueError(f"Unknown margin law: {law}")


def quantile_for_score(law, theta_f, z_target):
    """Double-precision quantile search on the mpmath CDF for Phi(z_target), rounded to 4 digits."""
    with mp.workdps(50):
        theta = [mp.mpf(v) for v in theta_f]
        zt = mp.mpf(z_target)
        upper = z_target > 0.0
        target_log_tail = mp.log(mp.erfc(abs(zt) / mp.sqrt(2)) / 2)

        if law == "gaussian1":
            y = float(theta[0] + theta[1] * zt)
            return float(f"{y:.4g}")

        if law == "weibull":
            m, sigma = theta
            b = m / mp.gamma(1 + mp.mpf(1) / sigma)
            if upper:
                T = -target_log_tail
            else:
                T = -mp.log1p(-mp.exp(target_log_tail))
            y = float(b * mp.power(T, mp.mpf(1) / sigma))
            return float(f"{y:.4g}")

        def g(y_val):
            yv = mp.mpf(y_val)
            if law == "gamma1":
                lt = log_tail_gamma1(theta[0], theta[1], yv, upper)
            elif law == "student_t1":
                lt = log_tail_student_t1(theta[0], theta[1], theta[2], yv, upper)
            else:
                raise ValueError(law)
            # Increasing in y: for upper tail, -lt increases; for lower tail, lt increases.
            return (target_log_tail - lt) if upper else (lt - target_log_tail)

        positive = law in ("gamma1", "weibull")
        center = float(theta[0])
        scale = float(theta[0] * math.sqrt(theta[1])) if law == "gamma1" else float(theta[1])
        if positive:
            lo = center
            while g(lo) > 0:
                lo *= 0.5
            hi = center
            while g(hi) < 0:
                hi *= 2.0
        else:
            step = max(scale, 1.0)
            lo = center
            while g(lo) > 0:
                lo -= step
                step *= 2.0
            step = max(scale, 1.0)
            hi = center
            while g(hi) < 0:
                hi += step
                step *= 2.0

        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if mid == lo or mid == hi:
                break
            if g(mid) < 0:
                lo = mid
            else:
                hi = mid
        y = 0.5 * (lo + hi)
        yr = float(f"{y:.4g}")
        if positive and yr <= 0.0:
            yr = y
        return yr


# ---- Matrix structures (definitions copied from pdmat_correlation.py) ----

def ar1_corr(p, theta):
    rho = mp.tanh(theta[0])
    C = mp.matrix(p, p)
    for i in range(p):
        for j in range(p):
            C[i, j] = rho ** abs(i - j)
    return C


def partial_corr_matrix(p, theta):
    L = mp.matrix(p, p)
    idx = 0
    for a in range(p):
        pr = mp.mpf(1)
        for b in range(a):
            u = theta[idx]
            idx += 1
            L[a, b] = mp.tanh(u) * pr
            pr *= mp.sech(u)
        L[a, a] = pr
    return L * L.T


def unit_diag_inverse_from_corr(C):
    p = C.rows
    Cinv = mp.inverse(C)
    d = [mp.sqrt(Cinv[i, i]) for i in range(p)]
    M = mp.matrix(p, p)
    for i in range(p):
        for j in range(p):
            M[i, j] = d[i] * C[i, j] * d[j]
    return M


def dd_exp_mp(x, y):
    d = x - y
    if abs(d) < mp.mpf("1e-120"):
        m = (x + y) / 2
        return mp.exp(m) * (1 + d * d / 24 + d ** 4 / 1920)
    return (mp.exp(x) - mp.exp(y)) / d


def matrix_log_corr_solve(p, theta):
    X0 = mp.matrix(p, p)
    idx = 0
    for i in range(1, p):
        for j in range(i):
            X0[i, j] = theta[idx]
            X0[j, i] = theta[idx]
            idx += 1
    lam, V = mp.eigsy(X0)
    l_max = max(lam[k] for k in range(p))
    x = []
    for i in range(p):
        ex_ii = sum(V[i, k] * V[i, k] * mp.exp(lam[k] - l_max) for k in range(p))
        x.append(-l_max - mp.log(ex_ii))

    tol = mp.mpf("1e-240")
    for _ in range(120):
        X = X0.copy()
        for i in range(p):
            X[i, i] = x[i]
        lam, V = mp.eigsy(X)
        elam = [mp.exp(lam[k]) for k in range(p)]
        f = sum(elam) - sum(x)
        g = [sum(V[i, k] * V[i, k] * elam[k] for k in range(p)) - 1 for i in range(p)]
        if max(abs(gi) for gi in g) <= tol:
            R = mp.matrix(p, p)
            for i in range(p):
                for j in range(i + 1):
                    s = sum(V[i, k] * elam[k] * V[j, k] for k in range(p))
                    R[i, j] = s
                    R[j, i] = s
            return X, R, lam
        dd = [[dd_exp_mp(lam[a], lam[b]) for b in range(p)] for a in range(p)]
        J = mp.matrix(p, p)
        for i in range(p):
            for j in range(i + 1):
                s = mp.mpf(0)
                for a in range(p):
                    wia = V[i, a] * V[j, a]
                    for b in range(p):
                        s += wia * V[i, b] * V[j, b] * dd[a][b]
                J[i, j] = s
                J[j, i] = s
        step_vec = mp.lu_solve(J, mp.matrix([-gi for gi in g]))
        gs = sum(g[i] * step_vec[i] for i in range(p))
        t = mp.mpf(1)
        for _ls in range(40):
            x_try = [x[i] + t * step_vec[i] for i in range(p)]
            Xt = X0.copy()
            for i in range(p):
                Xt[i, i] = x_try[i]
            lamt, _ = mp.eigsy(Xt)
            f_try = sum(mp.exp(lamt[k]) for k in range(p)) - sum(x_try)
            if f_try <= f + mp.mpf("1e-4") * t * gs + mp.mpf("1e-245") * abs(f):
                break
            t *= mp.mpf("0.5")
        x = [x[i] + t * step_vec[i] for i in range(p)]
    raise RuntimeError("matrix_log_corr Newton failed to converge")


def eval_structure_factor(struct_name, d, eta):
    if struct_name == "corr":
        M = partial_corr_matrix(d, eta)
    elif struct_name == "ar1":
        M = ar1_corr(d, eta)
    elif struct_name == "mlog":
        _, M, _ = matrix_log_corr_solve(d, eta)
    elif struct_name == "uinv":
        M = unit_diag_inverse_from_corr(ar1_corr(d, eta))
    else:
        raise ValueError(f"Unknown structure: {struct_name}")
    L = mp.cholesky(M)
    log_det = 2 * sum(mp.log(L[i, i]) for i in range(d))
    return L, log_det


def eval_log_gaussian(L, log_det, z, is_prec):
    d = len(z)
    if is_prec:
        # Q = L L', u = L' z, z' Q z = u' u.
        quad = mp.mpf(0)
        for j in range(d):
            s = mp.mpf(0)
            for i in range(j, d):
                s += L[i, j] * z[i]
            quad += s * s
        return mp.mpf("-0.5") * (d * mp.log(2 * mp.pi) - log_det + quad)
    # R = L L', solve L u = z, z' R^-1 z = u' u.
    u = [mp.mpf(0)] * d
    quad = mp.mpf(0)
    for i in range(d):
        s = z[i]
        for j in range(i):
            s -= L[i, j] * u[j]
        ui = s / L[i, i]
        u[i] = ui
        quad += ui * ui
    return mp.mpf("-0.5") * (d * mp.log(2 * mp.pi) + log_det + quad)


# ---- Case specifications ----

MARGIN_NPARAMS = {
    "gaussian1": 2,
    "gamma1": 2,
    "weibull": 2,
    "student_t1": 3,
}

CASES = [
    ("gauss_gamma_corr", "cov", "corr", ("gaussian1", "gamma1")),
    ("weibull_student_gamma_corr", "cov", "corr", ("weibull", "student_t1", "gamma1")),
    ("gamma_gamma_student_ar1", "cov", "ar1", ("gamma1", "gamma1", "student_t1")),
    ("gauss_gamma_mlog", "cov", "mlog", ("gaussian1", "gamma1", "gaussian1")),
    ("gamma_student_gauss_uinv", "prec", "uinv", ("gamma1", "student_t1", "gaussian1")),
    ("eight_components_corr", "cov", "corr", ("gaussian1", "gamma1") * 4),
]


def n_points(cidx):
    return 1 if len(CASES[cidx][3]) == 8 else 5


def struct_nparams(struct_name, d):
    if struct_name in ("ar1", "uinv"):
        return 1
    return d * (d - 1) // 2


def draw_margin_params(law, rng):
    if law == "gaussian1":
        return [round(rng.uniform(-1.5, 1.5), 2), round(rng.uniform(0.5, 2.5), 2)]
    if law == "gamma1":
        return [round(rng.uniform(0.8, 4.0), 2), round(rng.uniform(0.15, 1.2), 2)]
    if law == "weibull":
        return [round(rng.uniform(0.8, 4.0), 2), round(rng.uniform(0.7, 3.0), 2)]
    if law == "student_t1":
        return [round(rng.uniform(-1.5, 1.5), 2), round(rng.uniform(0.5, 2.5), 2), round(rng.uniform(3.5, 15.0), 2)]
    raise ValueError(law)


def build_points():
    tasks = []
    for cidx, (case_name, form, struct_name, margins) in enumerate(CASES):
        d = len(margins)
        q = struct_nparams(struct_name, d)
        rng = random.Random(2026122300 + 100 * cidx)
        for pt in range(n_points(cidx)):
            par = []
            margin_thetas = []
            for m_law in margins:
                th = draw_margin_params(m_law, rng)
                margin_thetas.append(th)
                par.extend(th)
            if pt < 4:
                eta = [round(rng.uniform(-0.9, 0.9), 2) for _ in range(q)]
            else:
                # Strong positive correlation.
                eta = [round(rng.uniform(1.1, 1.6), 2) for _ in range(q)]
            par.extend(eta)

            if pt < 3:
                scores = [rng.uniform(-2.0, 2.0) for _ in range(d)]
            elif pt == 3:
                base_scores = (4.0, -4.0, 3.0)
                scores = [base_scores[k] for k in range(d)]
            else:
                scores = [5.0] * d

            y = [quantile_for_score(margins[k], margin_thetas[k], scores[k]) for k in range(d)]

            P = len(par)
            # Directions in units of 1/16 so M and xi are exact IEEE-754 doubles.
            u_int = [[rng.randint(-12, 12) for _ in range(P)] for _ in range(3)]
            xi_int = [[rng.randint(-12, 12) for _ in range(P)] for _ in range(A_DIRS)]
            tasks.append((cidx, pt, case_name, form, struct_name, margins, y, par, u_int, xi_int))
    return tasks


def fmt_hex(v):
    x = float(v)
    if x == 0.0:
        x = 0.0
    return float.hex(x)


def join_hex(vals):
    return ";".join(fmt_hex(v) for v in vals)


def compute_point(task):
    cidx, pt, case_name, form, struct_name, margins, y_f, par_f, u_int, xi_int = task
    t0 = time.time()
    d = len(margins)
    P = len(par_f)
    is_prec = (form == "prec")

    offsets = []
    pos = 0
    for m_law in margins:
        offsets.append((pos, MARGIN_NPARAMS[m_law]))
        pos += MARGIN_NPARAMS[m_law]
    eta_off = pos

    with mp.workdps(DPS):
        h = mp.mpf(STEP_H)
        h_unit = h / 16
        half_log_2pi = mp.mpf("0.5") * mp.log(2 * mp.pi)
        y0 = [mp.mpf(v) for v in y_f]
        par0 = [mp.mpf(v) for v in par_f]
        uppers = [
            choose_upper_side(margins[k], par0[offsets[k][0] : offsets[k][0] + offsets[k][1]], y0[k])
            for k in range(d)
        ]

        margin_cache = [{} for _ in range(d)]
        struct_cache = {}

        def eval_at_int_shift(shift_int):
            z = []
            marg_sum = mp.mpf(0)
            for k in range(d):
                o, pk = offsets[k]
                key = tuple(shift_int[o : o + pk])
                cached = margin_cache[k].get(key)
                if cached is None:
                    th = [par0[o + j] + key[j] * h_unit for j in range(pk)]
                    cached = eval_margin_z_and_logf(margins[k], th, y0[k], uppers[k])
                    margin_cache[k][key] = cached
                zk, logfk = cached
                z.append(zk)
                marg_sum += logfk + mp.mpf("0.5") * zk * zk + half_log_2pi

            ekey = tuple(shift_int[eta_off:])
            sc = struct_cache.get(ekey)
            if sc is None:
                eta = [par0[eta_off + j] + ekey[j] * h_unit for j in range(P - eta_off)]
                sc = eval_structure_factor(struct_name, d, eta)
                struct_cache[ekey] = sc
            L, log_det = sc
            return eval_log_gaussian(L, log_det, z, is_prec) + marg_sum

        def dir_deriv(vecs_int):
            k = len(vecs_int)
            total = mp.mpf(0)
            for signs in itertools.product((-1, 1), repeat=k):
                sgn = 1
                shift = [0] * P
                for s, v in zip(signs, vecs_int):
                    sgn *= s
                    for j in range(P):
                        if v[j]:
                            shift[j] += s * v[j]
                total += sgn * eval_at_int_shift(shift)
            return total / ((2 * h) ** k)

        e_int = [[16 if j == p else 0 for j in range(P)] for p in range(P)]

        val = eval_at_int_shift([0] * P)
        d1 = [dir_deriv([e_int[p]]) for p in range(P)]
        d2 = []
        for p in range(P):
            for q in range(p, P):
                d2.append(dir_deriv([e_int[p], e_int[q]]))

        u_signs = (1, 1, -1)
        c3 = []
        for t in range(P):
            acc = mp.mpf(0)
            for sgn, ur in zip(u_signs, u_int):
                acc += sgn * dir_deriv([ur, ur, e_int[t]])
            c3.append(acc)

        C_packed = []
        for a in range(A_DIRS):
            for p in range(P):
                for q in range(p, P):
                    C_packed.append(dir_deriv([xi_int[a], e_int[p], e_int[q]]))

        n_vals = []
        for a in range(A_DIRS):
            for b in range(a, A_DIRS):
                acc = mp.mpf(0)
                for sgn, ur in zip(u_signs, u_int):
                    acc += sgn * dir_deriv([ur, ur, xi_int[a], xi_int[b]])
                n_vals.append(acc)

        # Build exact double M and xi for CSV output.
        M_full = []
        for p in range(P):
            for q in range(P):
                s = 0.0
                for sgn, ur in zip(u_signs, u_int):
                    s += sgn * (ur[p] / 16.0) * (ur[q] / 16.0)
                M_full.append(s)
        xi_flat = [v / 16.0 for row in xi_int for v in row]

        row = ",".join([
            case_name,
            form,
            str(d),
            str(A_DIRS),
            join_hex(y_f),
            join_hex(par_f),
            join_hex(M_full),
            join_hex(xi_flat),
            fmt_hex(val),
            join_hex(d1),
            join_hex(d2),
            join_hex(c3),
            join_hex(C_packed),
            join_hex(n_vals),
        ])
    return cidx, pt, case_name, row, time.time() - t0


def main():
    t0 = time.time()
    tasks = build_points()
    results = {}
    done = 0
    total = len(tasks)
    with multiprocessing.Pool(processes=4) as pool:
        for cidx, pt, case_name, row, elapsed in pool.imap_unordered(compute_point, tasks):
            results[(cidx, pt)] = row
            done += 1
            print(f"[{done}/{total}] {case_name} point {pt} done in {elapsed:.1f} s", flush=True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    header = "# law,form,d,A,y,par,M,xi,value,d1,d2,c3,C,n"
    lines = [header]
    for cidx in range(len(CASES)):
        for pt in range(n_points(cidx)):
            lines.append(results[(cidx, pt)])
    with OUT.open("w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {len(lines) - 1} rows to {OUT} in {time.time() - t0:.1f} s", flush=True)


if __name__ == "__main__":
    main()
