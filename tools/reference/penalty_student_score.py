"""Reference values of the penalty on normal scores with a Student t coupling
and its derivatives for d = 3: margin 0 gamma1(mu, phi), margin 1
student_t1(mu, sigma, nu), margin 2 gaussian1(mu, sigma), coupled by an AR(1)
Student t copula with S_ij = rho^|i - j|, rho = tanh(eta) and degrees of
freedom nu.

First verifies the Faa di Bruno composition formula over set partitions with
SymPy and mpmath, then computes reference derivatives with mpmath at 150 digits.

Usage (from the repository root):  python -I tools/reference/penalty_student_score.py

File tests/data/reference/penalty_student_score.csv:
    point,what,J,K,i0,i1,values...
what is P, the penalty, or S, minus the log-density of b (P plus the term of the change of variable), to order 1.
All values in hexadecimal doubles.
"""
import importlib.util
import itertools
import math
import multiprocessing
import time
from pathlib import Path

import mpmath
from scipy import stats
import sympy as sp

OUT = Path(__file__).resolve().parents[2] / "tests" / "data" / "reference" / "penalty_student_score.csv"

POINTS = [
    ("a", (2.0, 0.5, 0.3, 1.7, 5.0, -0.2, 0.8, 0.4, 4.0), (0.4, -0.7, 1.1)),
    ("b", (1.0, 0.6, 0.0, 0.5, 8.0, 0.0, 0.2, -0.5, 3.0), (-5.0, 7.5, -0.6)),
    ("c", (2.0, 0.5, 0.3, 1.7, 5.0, -0.2, 0.8, 1.5, 1.2), (2.0, 1.5, -1.0)),
    ("d", (2.0, 0.5, 0.3, 1.7, 5.0, -0.2, 0.8, 0.4, 200.0), (0.9, -2.5, 1.6)),
    ("e", (2.0, 0.5, 0.3, 1.7, 5.0, -0.2, 0.8, 0.4, 1.0), (12.6, -12.0, 0.5)),
]


def _load_normal_score_module():
    path = Path(__file__).with_name("penalty_normal_score.py")
    spec = importlib.util.spec_from_file_location("penalty_normal_score", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_pns = _load_normal_score_module()
double_beta_from_z = _pns.double_beta_from_z
eval_gamma1 = _pns.eval_gamma1
eval_student_t1 = _pns.eval_student_t1
eval_gaussian1 = _pns.eval_gaussian1


def _set_partitions(items):
    if not items:
        yield []
        return
    first = items[0]
    for rest in _set_partitions(items[1:]):
        for i in range(len(rest)):
            yield rest[:i] + [rest[i] + [first]] + rest[i + 1:]
        yield [[first]] + rest


def check_composition():
    x0, x1, z0, z1, nu, eta = sp.symbols("x0 x1 z0 z1 nu eta")
    x_vars = (x0, x1)

    G0_expr = x0**3 * nu + sp.sin(x0) + x0 * nu**2
    G1_expr = x1**2 / nu + x1 * nu**2
    F_expr = (
        sp.exp(z0 * z1 / 3 + z0 / 5) * (1 + eta * z1)
        + nu * z0**2 * z1**2
        + sp.sin(z1 * nu)
    )
    l_expr = F_expr.subs({z0: G0_expr, z1: G1_expr})

    exact_x = {
        x0: sp.Rational(7, 10),
        x1: sp.Rational(-2, 5),
        nu: sp.Rational(13, 10),
        eta: sp.Rational(1, 5),
    }
    exact_z = {
        z0: G0_expr.subs(exact_x),
        z1: G1_expr.subs(exact_x),
        nu: exact_x[nu],
        eta: exact_x[eta],
    }

    l_diff_expr = {(0, 0, 0, 0): l_expr}
    F_diff_expr = {(0, 0, 0, 0): F_expr}
    G_diff_expr = {(0, 0, 0): G0_expr, (1, 0, 0): G1_expr}

    l_val_cache = {}
    F_val_cache = {}
    G_val_cache = {}

    def get_l_expr(nx0, nx1, n_eta, n_nu):
        key = (nx0, nx1, n_eta, n_nu)
        expr = l_diff_expr.get(key)
        if expr is not None:
            return expr
        if nx0 > 0:
            expr = sp.diff(get_l_expr(nx0 - 1, nx1, n_eta, n_nu), x0)
        elif nx1 > 0:
            expr = sp.diff(get_l_expr(nx0, nx1 - 1, n_eta, n_nu), x1)
        elif n_eta > 0:
            expr = sp.diff(get_l_expr(nx0, nx1, n_eta - 1, n_nu), eta)
        else:
            expr = sp.diff(get_l_expr(nx0, nx1, n_eta, n_nu - 1), nu)
        l_diff_expr[key] = expr
        return expr

    def get_F_expr(nz0, nz1, n_nu, n_eta):
        key = (nz0, nz1, n_nu, n_eta)
        expr = F_diff_expr.get(key)
        if expr is not None:
            return expr
        if nz0 > 0:
            expr = sp.diff(get_F_expr(nz0 - 1, nz1, n_nu, n_eta), z0)
        elif nz1 > 0:
            expr = sp.diff(get_F_expr(nz0, nz1 - 1, n_nu, n_eta), z1)
        elif n_nu > 0:
            expr = sp.diff(get_F_expr(nz0, nz1, n_nu - 1, n_eta), nu)
        else:
            expr = sp.diff(get_F_expr(nz0, nz1, n_nu, n_eta - 1), eta)
        F_diff_expr[key] = expr
        return expr

    def get_G_expr(k, j, c):
        key = (k, j, c)
        expr = G_diff_expr.get(key)
        if expr is not None:
            return expr
        if j > 0:
            expr = sp.diff(get_G_expr(k, j - 1, c), x_vars[k])
        else:
            expr = sp.diff(get_G_expr(k, j, c - 1), nu)
        G_diff_expr[key] = expr
        return expr

    with mpmath.workdps(40):
        tol = mpmath.mpf("1e-30")

        def eval_mp(expr, subs):
            return mpmath.mpf(str(sp.N(expr.subs(subs), 40)))

        def get_l_val(nx0, nx1, n_eta, n_nu):
            key = (nx0, nx1, n_eta, n_nu)
            val = l_val_cache.get(key)
            if val is None:
                val = eval_mp(get_l_expr(nx0, nx1, n_eta, n_nu), exact_x)
                l_val_cache[key] = val
            return val

        def get_F_val(nz0, nz1, n_nu, n_eta):
            key = (nz0, nz1, n_nu, n_eta)
            val = F_val_cache.get(key)
            if val is None:
                val = eval_mp(get_F_expr(nz0, nz1, n_nu, n_eta), exact_z)
                F_val_cache[key] = val
            return val

        def get_G_val(k, j, c):
            key = (k, j, c)
            val = G_val_cache.get(key)
            if val is None:
                val = eval_mp(get_G_expr(k, j, c), exact_x)
                G_val_cache[key] = val
            return val

        checked = 0
        for J in range(5):
            for K in range(3):
                if not (1 <= J + K <= 4):
                    continue
                for a_tup in itertools.combinations_with_replacement((0, 1), J):
                    nx0 = sum(1 for a in a_tup if a == 0)
                    nx1 = J - nx0
                    for k_tup in itertools.combinations_with_replacement((0, 1), K):
                        n_eta = sum(1 for p in k_tup if p == 0)
                        n_nu = K - n_eta
                        lhs = get_l_val(nx0, nx1, n_eta, n_nu)

                        nu_positions = [idx for idx, p in enumerate(k_tup) if p == 1]
                        rhs = mpmath.mpf(0)
                        for r in range(len(nu_positions) + 1):
                            for d_nu in itertools.combinations(nu_positions, r):
                                n_nu_direct = len(d_nu)
                                n_nu_rem = len(nu_positions) - n_nu_direct
                                positions = [("x", a) for a in a_tup] + [("nu", None)] * n_nu_rem
                                for partition in _set_partitions(positions):
                                    valid = True
                                    choices_per_block = []
                                    block_orders = []
                                    for block in partition:
                                        x_coords = {arg for kind, arg in block if kind == "x"}
                                        if len(x_coords) > 1:
                                            valid = False
                                            break
                                        j_B = sum(1 for kind, _ in block if kind == "x")
                                        c_B = len(block) - j_B
                                        block_orders.append((j_B, c_B))
                                        if x_coords:
                                            choices_per_block.append((next(iter(x_coords)),))
                                        else:
                                            choices_per_block.append((0, 1))
                                    if not valid:
                                        continue
                                    for ks in itertools.product(*choices_per_block):
                                        nz0 = sum(1 for k in ks if k == 0)
                                        nz1 = len(ks) - nz0
                                        term = get_F_val(nz0, nz1, n_nu_direct, n_eta)
                                        for (j_B, c_B), k_B in zip(block_orders, ks):
                                            term *= get_G_val(k_B, j_B, c_B)
                                        rhs += term

                        denom = abs(lhs) if lhs != 0 else mpmath.mpf(1)
                        rel = abs(lhs - rhs) / denom
                        if rel >= tol:
                            raise RuntimeError(
                                f"check_composition failed for J={J}, K={K}, "
                                f"a={a_tup}, k={k_tup}: rel={mpmath.nstr(rel, 6)}"
                            )
                        checked += 1

    print(f"check_composition: {checked} components checked", flush=True)


def solve_student_t_quantile(x, nu):
    if x == 0:
        return mpmath.mpf(0)
    u = abs(x)
    L = mpmath.log(mpmath.erfc(u / mpmath.sqrt(2)) / 2)
    half = mpmath.mpf("0.5")
    nu_half = nu / 2
    half_nu1 = (nu + 1) / 2
    log_c = mpmath.loggamma(half_nu1) - mpmath.loggamma(nu_half) - mpmath.log(nu * mpmath.pi) / 2
    tol = mpmath.mpf("1e-140")

    t = mpmath.mpf(float(stats.t.isf(stats.norm.sf(float(u)), float(nu))))
    if u > half:
        s = mpmath.log(t)
        for _ in range(60):
            T = mpmath.betainc(nu_half, half, 0, nu / (nu + t * t), regularized=True) / 2
            f = mpmath.exp(log_c - half_nu1 * mpmath.log1p(t * t / nu))
            step = (mpmath.log(T) - L) * T / (t * f)
            s += step
            t = mpmath.exp(s)
            if abs(step) < tol:
                return t if x > 0 else -t
    else:
        for _ in range(60):
            T = mpmath.betainc(nu_half, half, 0, nu / (nu + t * t), regularized=True) / 2
            f = mpmath.exp(log_c - half_nu1 * mpmath.log1p(t * t / nu))
            step = (mpmath.log(T) - L) * T / f
            t += step
            if abs(step) < tol * abs(t):
                return t if x > 0 else -t

    raise RuntimeError(f"Newton did not converge for x={float(x)}, nu={float(nu)}")


def compute_point(spec):
    name, theta_f, z_given = spec
    beta_f = double_beta_from_z(theta_f[:8], z_given)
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
        three_halves = mpmath.mpf("1.5")

        cache_m0 = {}
        cache_m1 = {}
        cache_m2 = {}
        cache_coup = {}
        cache_nu = {}
        cache_z0 = {}
        cache_z1 = {}
        cache_z2 = {}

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

        def get_nu_consts(ot8):
            val = cache_nu.get(ot8)
            if val is None:
                nu = theta0[8] + ot8 * hh_theta[8]
                lg_nu3 = mpmath.loggamma((nu + 3) / 2)
                lg_nu1 = mpmath.loggamma((nu + 1) / 2)
                lg_nu = mpmath.loggamma(nu / 2)
                log_nu_pi = mpmath.log(nu * mpmath.pi)
                val = (nu, lg_nu3, lg_nu1, lg_nu, log_nu_pi)
                cache_nu[ot8] = val
            return val

        def get_zeta0(ob0, ot0, ot1, ot8):
            key = (ob0, ot0, ot1, ot8)
            val = cache_z0.get(key)
            if val is None:
                x0, _ = get_m0(ob0, ot0, ot1)
                nu = get_nu_consts(ot8)[0]
                val = solve_student_t_quantile(x0, nu)
                cache_z0[key] = val
            return val

        def get_zeta1(ob1, ot2, ot3, ot4, ot8):
            key = (ob1, ot2, ot3, ot4, ot8)
            val = cache_z1.get(key)
            if val is None:
                x1, _ = get_m1(ob1, ot2, ot3, ot4)
                nu = get_nu_consts(ot8)[0]
                val = solve_student_t_quantile(x1, nu)
                cache_z1[key] = val
            return val

        def get_zeta2(ob2, ot5, ot6, ot8):
            key = (ob2, ot5, ot6, ot8)
            val = cache_z2.get(key)
            if val is None:
                x2, _ = get_m2(ob2, ot5, ot6)
                nu = get_nu_consts(ot8)[0]
                val = solve_student_t_quantile(x2, nu)
                cache_z2[key] = val
            return val

        def eval_P(ob, ot):
            x0, _ = get_m0(ob[0], ot[0], ot[1])
            x1, _ = get_m1(ob[1], ot[2], ot[3], ot[4])
            x2, _ = get_m2(ob[2], ot[5], ot[6])
            zeta0 = get_zeta0(ob[0], ot[0], ot[1], ot[8])
            zeta1 = get_zeta1(ob[1], ot[2], ot[3], ot[4], ot[8])
            zeta2 = get_zeta2(ob[2], ot[5], ot[6], ot[8])
            a00, a11, a01, logdet = get_coup(ot[7])
            nu, lg_nu3, lg_nu1, lg_nu, log_nu_pi = get_nu_consts(ot[8])

            q = (
                a00 * (zeta0 * zeta0 + zeta2 * zeta2)
                + a11 * zeta1 * zeta1
                + 2 * a01 * zeta1 * (zeta0 + zeta2)
            )
            log_t3 = (
                lg_nu3
                - lg_nu
                - three_halves * log_nu_pi
                - logdet / 2
                - ((nu + 3) / 2) * mpmath.log1p(q / nu)
            )
            t1_const = lg_nu1 - lg_nu - log_nu_pi / 2
            half_nu1 = (nu + 1) / 2
            sum_log_t1 = (
                3 * t1_const
                - half_nu1
                * (
                    mpmath.log1p(zeta0 * zeta0 / nu)
                    + mpmath.log1p(zeta1 * zeta1 / nu)
                    + mpmath.log1p(zeta2 * zeta2 / nu)
                )
            )
            sum_log_phi = -(x0 * x0 + x1 * x1 + x2 * x2) / 2 - half_log_2pi_3
            return -(log_t3 - sum_log_t1 + sum_log_phi)

        def eval_S(ob, ot):
            """Minus the log-density of b written from the laws of its coordinates: -log t_3(zeta) + sum log t_1(zeta_k)
            - sum log f_k(b_k), with zeta_k = T_nu^-1(F_k(b_k))."""
            margins = (get_m0(ob[0], ot[0], ot[1]), get_m1(ob[1], ot[2], ot[3], ot[4]), get_m2(ob[2], ot[5], ot[6]))
            zeta = (get_zeta0(ob[0], ot[0], ot[1], ot[8]), get_zeta1(ob[1], ot[2], ot[3], ot[4], ot[8]),
                    get_zeta2(ob[2], ot[5], ot[6], ot[8]))
            log_f = [w - x * x / 2 - mpmath.log(2 * mpmath.pi) / 2 for x, w in margins]
            rho = mpmath.tanh(theta0[7] + ot[7] * hh_theta[7])
            nu = theta0[8] + ot[8] * hh_theta[8]
            S = mpmath.matrix([[1, rho, rho**2], [rho, 1, rho], [rho**2, rho, 1]])
            z = mpmath.matrix(zeta)
            q = (z.T * mpmath.lu_solve(S, z))[0]

            def log_t(d, delta, log_det):
                return (mpmath.loggamma((nu + d) / 2) - mpmath.loggamma(nu / 2) - mpmath.mpf(d) / 2 * mpmath.log(nu * mpmath.pi)
                        - log_det / 2 - (nu + d) / 2 * mpmath.log1p(delta / nu))

            return -log_t(3, q, mpmath.log(mpmath.det(S))) + mpmath.fsum(log_t(1, v * v, 0) for v in zeta) - mpmath.fsum(log_f)

        def diff(fn, kb, kt):
            orders = list(kb) + list(kt)
            steps = h_beta + h_theta
            active = [(idx, k, steps[idx]) for idx, k in enumerate(orders) if k > 0]
            if not active:
                return fn((0, 0, 0), (0,) * 9)
            stencils = [
                [(k - 2 * i, (-1 if i % 2 else 1) * math.comb(k, i)) for i in range(k + 1)]
                for _, k, _ in active
            ]
            denom = mpmath.mpf(1)
            for _, k, h in active:
                denom *= h ** k
            terms = []
            ob = [0, 0, 0]
            ot = [0] * 9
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

        def k_tuples(K):
            if K == 0:
                return [()]
            return list(itertools.combinations_with_replacement(range(9), K))

        rows = []
        rows.append(f"{name},theta,0,0,-1,-1," + ",".join(float(v).hex() for v in theta_f))
        rows.append(f"{name},beta,0,0,-1,-1," + ",".join(float(v).hex() for v in beta_f))

        # P derivatives: J <= 4, K <= 2, J + K <= 4
        for J in range(5):
            btups = b_tuples_P(J)
            for K in range(3):
                if J + K > 4:
                    continue
                t0 = time.perf_counter()
                for kidx in k_tuples(K):
                    kt = [0] * 9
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
                    if J + K <= 1:
                        sums = []
                        for bt in btups:
                            kb = [bt.count(k) for k in range(3)]
                            sums.append(diff(eval_S, kb, kt))
                        rows.append(f"{name},S,{J},{K},{i0},{i1}," + ",".join(float(v).hex() for v in sums))
                elapsed = time.perf_counter() - t0
                print(f"point {name} J={J} K={K} ({elapsed:.1f}s)", flush=True)

        return name, rows


def main():
    check_composition()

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
