"""Reference values for the unit kernels of the Gaussian and Student t copulas when some components
of the response are missing: value, d1, d2, c3, C and n in the parameters of the complete law.

Usage (from the repository root):
    python -I tools/reference/distrib_copula_missing.py

Output: tests/data/reference/distrib_copula_missing.csv, 14 columns:
    law,form,d,A,y,par,M,xi,value,d1,d2,c3,C,n
as in distrib_elliptical_copula.csv, a missing component of y being nan.

Method: mpmath at 260 decimal digits from the definition. The matrix of the copula is formed (and
inverted in the precision form), the rows and columns of the observed components are taken, and the
log-density is that of the copula of those components with their own laws. The derivatives are
directional central differences of step h = 1e-40.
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
import distrib_student_copula as sc  # noqa: E402  Student t scores

OUT = Path(__file__).resolve().parents[2] / "tests" / "data" / "reference" / "distrib_copula_missing.csv"
A_DIRS = 2
FAR = sc.FAR

W3 = ("weibull", "student_t1", "gamma1")
G3 = ("gamma1", "student_t1", "gaussian1")
G4 = ("gaussian1", "gamma1") * 2
# name, form, structure, laws, Student t, points: (scores or None to draw them, missing components[, nu])
CASES = [
    ("missing_corr", "cov", "corr", W3, False,
     [(None, (0,)), (None, (1,)), (None, (2,)), (None, (0, 2)), ((4.0, -4.0, 3.0), (1,)), ((5.0,) * 3, (0,))]),
    ("missing_uinv", "prec", "uinv", G3, False,
     [(None, (0,)), (None, (1,)), (None, (2,)), (None, (0, 1)), ((4.0, -4.0, 3.0), (1,))]),
    ("missing_four", "cov", "corr", G4, False, [(None, (1,)), (None, (0, 3))]),
    ("t_missing_corr", "cov", "corr", W3, True,
     [(None, (0,)), (None, (1,)), (None, (2,)), (None, (0, 2)), ((4.0, -4.0, 3.0), (1,))]),
    ("t_missing_uinv", "prec", "uinv", G3, True,
     [(None, (0,)), (None, (1,)), (None, (2,)), (None, (0, 1))]),
    ("t_missing_extreme", "prec", "uinv", G3, True, [((-FAR, 0.5, FAR), (1,), 0.5), ((0.3, -0.8, FAR), (0,), 0.5)]),
]


def build_points():
    tasks = []
    for cidx, (name, form, struct, laws, student, points) in enumerate(CASES):
        d, q = len(laws), gc.struct_nparams(struct, len(laws))
        rng = random.Random(2026122700 + 100 * cidx)
        for pt, point in enumerate(points):
            scores, missing = point[0], point[1]
            thetas = [gc.draw_margin_params(law, rng) for law in laws]
            eta = [round(rng.uniform(-0.9, 0.9), 2) for _ in range(q)]
            nu = point[2] if len(point) > 2 else round(rng.uniform(1.5, 20.0), 2)
            if scores is None:
                scores = [rng.uniform(-2.0, 2.0) for _ in range(d)]
            y = [float("nan") if k in missing else gc.quantile_for_score(laws[k], thetas[k], scores[k])
                 for k in range(d)]
            par = [v for th in thetas for v in th] + eta + ([nu] if student else [])
            P = len(par)
            u_int = [[rng.randint(-12, 12) for _ in range(P)] for _ in range(3)]
            xi_int = [[rng.randint(-12, 12) for _ in range(P)] for _ in range(A_DIRS)]
            tasks.append((cidx, pt, name, form, struct, laws, student, missing, y, par, u_int, xi_int))
    return tasks


def compute_point(task):
    cidx, pt, name, form, struct, laws, student, missing, y_f, par_f, u_int, xi_int = task
    t0 = time.time()
    d, P = len(laws), len(par_f)
    seen = [k for k in range(d) if k not in missing]
    o = len(seen)
    sizes = [gc.MARGIN_NPARAMS[law] for law in laws]
    off = [sum(sizes[:k]) for k in range(d + 1)]
    end = P - 1 if student else P  # of eta
    with mp.workdps(gc.DPS):
        h = mp.mpf(gc.STEP_H)
        par0 = [mp.mpf(v) for v in par_f]
        y0 = {k: mp.mpf(y_f[k]) for k in seen}
        upper = {k: gc.choose_upper_side(laws[k], par0[off[k]:off[k + 1]], y0[k]) for k in seen}
        x0 = {k: sc.solve_score(sc.log_tail(laws[k], par0[off[k]:off[k + 1]], y0[k], upper[k]), par0[-1])
              for k in seen} if student else {}
        comp_cache, struct_cache, full_cache = {}, {}, {}

        def component(k, th, nu):
            """z_k and log f_k minus the log-density of the score"""
            if student:
                x = sc.solve_score(sc.log_tail(laws[k], th, y0[k], upper[k]), nu, x0[k])
                return (1 if upper[k] else -1) * mp.exp(x), sc.log_f(laws[k], th, y0[k]) - sc.log_dt(nu, x)
            z, f = gc.eval_margin_z_and_logf(laws[k], th, y0[k], upper[k])
            return z, f + z * z / 2 + mp.log(2 * mp.pi) / 2

        def observed_factor(eta):
            """Cholesky factor of the correlation matrix of the observed components"""
            L, _ = gc.eval_structure_factor(struct, d, eta)
            R = L * L.T
            if form == "prec":
                R = mp.inverse(R)
            return mp.cholesky(mp.matrix([[(R[i, j] + R[j, i]) / 2 for j in seen] for i in seen]))

        def at(shift):
            key = tuple(shift)
            if key in full_cache:
                return full_cache[key]
            par = [par0[j] + key[j] * h / 16 for j in range(P)]
            nu, z, s = par[-1], [], mp.mpf(0)
            for k in seen:
                ck = (k, key[off[k]:off[k + 1]], key[-1] if student else 0)
                if ck not in comp_cache:
                    comp_cache[ck] = component(k, par[off[k]:off[k + 1]], nu)
                z.append(comp_cache[ck][0])
                s += comp_cache[ck][1]
            ek = key[off[d]:end]
            if ek not in struct_cache:
                struct_cache[ek] = observed_factor(par[off[d]:end])
            L, w = struct_cache[ek], []
            for i in range(o):
                w.append((z[i] - sum(L[i, j] * w[j] for j in range(i))) / L[i, i])
                s -= mp.log(L[i, i])
            quad = sum(v * v for v in w)
            if student:
                s += (mp.loggamma((nu + o) / 2) - mp.loggamma(nu / 2) - mp.mpf(o) / 2 * mp.log(nu * mp.pi)
                      - (nu + o) / 2 * mp.log1p(quad / nu))
            else:
                s -= (o * mp.log(2 * mp.pi) + quad) / 2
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
