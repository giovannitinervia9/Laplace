"""Reference values for the Student t copula unit kernel (elliptical_copula_distrib over
mvstudent_t1_distrib or mvstudent_t2_distrib): value, d1, d2, c3, C and n.

Usage (from the repository root):
    python -I tools/reference/distrib_student_copula.py

Output: tests/data/reference/distrib_student_copula.csv, 14 columns:
    law,form,d,A,y,par,M,xi,value,d1,d2,c3,C,n
as in distrib_elliptical_copula.csv; par = (theta_1, ..., theta_d, eta, nu).

Method: mpmath at 260 decimal digits from the definition of the log-density,
    log t_d(z; R, nu) + sum_k [log f_k(y_k) - log t_nu(z_k)],  T_nu(z_k) = F_k(y_k),
with directional central differences of step h = 1e-40. The scores solve
log T_nu(-exp(x)) = log F by Newton in x, T_nu being the regularized incomplete beta function.

The cases "*_extreme" have nu = 0.5 (one point nu = 4) and components with log F or log(1 - F) near
-700, where |z| reaches exp(1400); "*_large_nu" has nu = 1e6.
"""
import itertools
import multiprocessing
import random
import sys
import time
from pathlib import Path

import mpmath as mp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import distrib_elliptical_copula as gc  # noqa: E402  laws of the components, structures, formatting

OUT = Path(__file__).resolve().parents[2] / "tests" / "data" / "reference" / "distrib_student_copula.csv"
A_DIRS = 2
FAR = 37.3  # log Phi(-37.3) = -700

G2 = ("gaussian1", "gamma1")
G3 = ("gamma1", "student_t1", "gaussian1")
CASES = [
    ("t_gauss_gamma_corr", "cov", "corr", G2),
    ("t_weibull_student_gamma_corr", "cov", "corr", ("weibull", "student_t1", "gamma1")),
    ("t_gamma_gamma_student_ar1", "cov", "ar1", ("gamma1", "gamma1", "student_t1")),
    ("t_gamma_student_gauss_uinv", "prec", "uinv", G3),
    ("t_gauss_gamma_extreme", "cov", "corr", G2),
    ("t_gamma_student_gauss_extreme", "prec", "uinv", G3),
    ("t_gauss_gamma_large_nu", "cov", "corr", G2),
]
# (nu, normal scores of the components) of the points that are not drawn
FIXED = {
    "t_gauss_gamma_extreme": [
        (0.5, (-FAR, 0.7)), (0.5, (-FAR, -FAR)), (0.5, (-FAR, FAR)), (0.5, (-0.4, FAR)), (4.0, (FAR, FAR)),
    ],
    "t_gamma_student_gauss_extreme": [(0.5, (-FAR, 0.5, FAR)), (0.5, (0.3, -0.8, FAR))],
    "t_gauss_gamma_large_nu": [(1e6, (0.8, -1.3)), (1e6, (-3.0, 2.0)), (1e6, (4.0, 4.5))],
}


def log_dt(nu, x):
    """log t_nu(+-exp(x))"""
    return (mp.loggamma((nu + 1) / 2) - mp.loggamma(nu / 2) - mp.log(nu * mp.pi) / 2
            - (nu + 1) / 2 * mp.log1p(mp.exp(2 * x) / nu))


def log_cdf_t(nu, x):
    """log T_nu(-exp(x))"""
    return mp.log(mp.betainc(nu / 2, mp.mpf("0.5"), 0, nu / (nu + mp.exp(2 * x)), regularized=True) / 2)


def solve_score(L, nu, x0=None):
    """x with log T_nu(-exp(x)) = L"""
    if x0 is None:
        with mp.workdps(30):
            lo, hi = mp.mpf(-20), (2 - L) / nu + 10 + mp.log(1 + nu)
            for _ in range(60):
                mid = (lo + hi) / 2
                if log_cdf_t(nu, mid) > L:
                    lo = mid
                else:
                    hi = mid
            x0 = (lo + hi) / 2
    x = +x0
    for _ in range(100):
        F = log_cdf_t(nu, x)
        step = (F - L) / (-mp.exp(log_dt(nu, x) + x - F))
        x -= step
        if abs(step) < mp.mpf("1e-245") * (1 + abs(x)):
            return x
    raise RuntimeError("Newton did not converge")


def log_tail(law, th, y, upper):
    if law == "gaussian1":
        u = (y - th[0]) / th[1]
        return mp.log(mp.erfc((u if upper else -u) / mp.sqrt(2)) / 2)
    return {"gamma1": gc.log_tail_gamma1, "weibull": gc.log_tail_weibull,
            "student_t1": gc.log_tail_student_t1}[law](*th, y, upper)


def log_f(law, th, y):
    if law == "gaussian1":
        return -mp.log(th[1]) - mp.log(2 * mp.pi) / 2 - ((y - th[0]) / th[1]) ** 2 / 2
    if law == "gamma1":
        k, scale = 1 / th[1], th[0] * th[1]
        return (k - 1) * mp.log(y) - y / scale - k * mp.log(scale) - mp.loggamma(k)
    if law == "weibull":
        b = th[0] / mp.gamma(1 + 1 / th[1])
        return mp.log(th[1] / b) + (th[1] - 1) * mp.log(y / b) - mp.power(y / b, th[1])
    mu, sigma, nu = th
    return log_dt(nu, mp.log(abs((y - mu) / sigma))) - mp.log(sigma)


def build_points():
    tasks = []
    for cidx, (name, form, struct, laws) in enumerate(CASES):
        d, q = len(laws), gc.struct_nparams(struct, len(laws))
        rng = random.Random(2026122500 + 100 * cidx)
        fixed = FIXED.get(name)
        for pt in range(len(fixed) if fixed else 5):
            thetas = [gc.draw_margin_params(law, rng) for law in laws]
            eta = [round(rng.uniform(-0.9, 0.9) if pt < 4 else rng.uniform(1.1, 1.6), 2) for _ in range(q)]
            if fixed:
                nu, scores = fixed[pt]
            else:
                nu = round(rng.uniform(1.5, 20.0), 2)
                scores = ([rng.uniform(-2.0, 2.0) for _ in range(d)] if pt < 3
                          else (4.0, -4.0, 3.0)[:d] if pt == 3 else [5.0] * d)
            y = [gc.quantile_for_score(laws[k], thetas[k], scores[k]) for k in range(d)]
            par = [v for th in thetas for v in th] + eta + [nu]
            P = len(par)
            u_int = [[rng.randint(-12, 12) for _ in range(P)] for _ in range(3)]
            xi_int = [[rng.randint(-12, 12) for _ in range(P)] for _ in range(A_DIRS)]
            tasks.append((cidx, pt, name, form, struct, laws, y, par, u_int, xi_int))
    return tasks


def compute_point(task):
    cidx, pt, name, form, struct, laws, y_f, par_f, u_int, xi_int = task
    t0 = time.time()
    d, P = len(laws), len(par_f)
    sizes = [gc.MARGIN_NPARAMS[law] for law in laws]
    off = [sum(sizes[:k]) for k in range(d + 1)]
    with mp.workdps(gc.DPS):
        h = mp.mpf(gc.STEP_H)
        y0, par0 = [mp.mpf(v) for v in y_f], [mp.mpf(v) for v in par_f]
        uppers = [gc.choose_upper_side(laws[k], par0[off[k]:off[k + 1]], y0[k]) for k in range(d)]
        x0 = [solve_score(log_tail(laws[k], par0[off[k]:off[k + 1]], y0[k], uppers[k]), par0[-1]) for k in range(d)]
        comp_cache, struct_cache, full_cache = [{} for _ in range(d)], {}, {}

        def at(shift):
            key = tuple(shift)
            if key in full_cache:
                return full_cache[key]
            par = [par0[j] + key[j] * h / 16 for j in range(P)]
            nu, z, s = par[-1], [], mp.mpf(0)
            for k in range(d):
                ck = (key[off[k]:off[k + 1]], key[-1])
                if ck not in comp_cache[k]:
                    th = par[off[k]:off[k + 1]]
                    x = solve_score(log_tail(laws[k], th, y0[k], uppers[k]), nu, x0[k])
                    comp_cache[k][ck] = ((1 if uppers[k] else -1) * mp.exp(x),
                                         log_f(laws[k], th, y0[k]) - log_dt(nu, x))
                zk, sk = comp_cache[k][ck]
                z.append(zk)
                s += sk
            ek = key[off[d]:-1]
            if ek not in struct_cache:
                struct_cache[ek] = gc.eval_structure_factor(struct, d, par[off[d]:-1])
            L, log_det = struct_cache[ek]
            if form == "prec":
                w = [sum(L[i, j] * z[i] for i in range(j, d)) for j in range(d)]
                half_log_det = log_det / 2
            else:
                w = []
                for i in range(d):
                    w.append((z[i] - sum(L[i, j] * w[j] for j in range(i))) / L[i, i])
                half_log_det = -log_det / 2
            quad = sum(v * v for v in w)
            s += (mp.loggamma((nu + d) / 2) - mp.loggamma(nu / 2) - mp.mpf(d) / 2 * mp.log(nu * mp.pi) + half_log_det
                  - (nu + d) / 2 * mp.log1p(quad / nu))
            full_cache[key] = s
            return s

        def D(vecs):
            total = mp.mpf(0)
            for signs in itertools.product((-1, 1), repeat=len(vecs)):
                sgn, shift = 1, [0] * P
                for sg, v in zip(signs, vecs):
                    sgn *= sg
                    shift = [a + sg * b for a, b in zip(shift, v)]
                total += sgn * at(shift)
            return total / (2 * h) ** len(vecs)

        e = [[16 if j == p else 0 for j in range(P)] for p in range(P)]
        pairs = [(p, q) for p in range(P) for q in range(p, P)]
        signs = (1, 1, -1)  # M = u1 u1' + u2 u2' - u3 u3'
        val = at([0] * P)
        d1 = [D([e[p]]) for p in range(P)]
        d2 = [D([e[p], e[q]]) for p, q in pairs]
        c3 = [sum(sg * D([u, u, e[t]]) for sg, u in zip(signs, u_int)) for t in range(P)]
        C = [D([xi_int[a], e[p], e[q]]) for a in range(A_DIRS) for p, q in pairs]
        n = [sum(sg * D([u, u, xi_int[a], xi_int[b]]) for sg, u in zip(signs, u_int))
             for a in range(A_DIRS) for b in range(a, A_DIRS)]
        M = [sum(sg * (u[p] / 16.0) * (u[q] / 16.0) for sg, u in zip(signs, u_int)) for p in range(P) for q in range(P)]
        xi = [v / 16.0 for row in xi_int for v in row]
        row = ",".join([name, form, str(d), str(A_DIRS)] + [gc.join_hex(v) for v in (y_f, par_f, M, xi)]
                       + [gc.fmt_hex(val)] + [gc.join_hex(v) for v in (d1, d2, c3, C, n)])
    return cidx, pt, name, row, time.time() - t0


def main():
    tasks, results = build_points(), {}
    with multiprocessing.Pool(processes=4) as pool:
        for cidx, pt, name, row, dt in pool.imap_unordered(compute_point, tasks):
            results[(cidx, pt)] = row
            print(f"[{len(results)}/{len(tasks)}] {name} point {pt}: {dt:.1f} s", flush=True)
    with OUT.open("w", encoding="utf-8", newline="\n") as f:
        f.write("# law,form,d,A,y,par,M,xi,value,d1,d2,c3,C,n\n")
        f.write("".join(results[k] + "\n" for k in sorted(results)))
    print(f"wrote {len(results)} rows to {OUT}", flush=True)


if __name__ == "__main__":
    main()
