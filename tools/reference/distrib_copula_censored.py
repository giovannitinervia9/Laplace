"""Reference values for the unit kernel of the Gaussian copula with components known on one side
only (left- or right-censored continuous components, and binary components), and missing
components: value, d1, d2, c3, C and n in the parameters of the complete law.

Usage (from the repository root):
    python -I tools/reference/distrib_copula_censored.py
    python -I tools/reference/distrib_copula_censored.py --quick

Output: tests/data/reference/distrib_copula_censored.csv, 14 columns:
    law,form,d,A,y,par,M,xi,value,d1,d2,c3,C,n
where y holds 2 d numbers: the d lower ends and then the d upper ones (equal ends for an observed
continuous or binary component, (-inf, c) for left-censored, (c, inf) for right-censored,
(nan, nan) for missing).

Method: mpmath at 260 decimal digits from the definition. The thresholds of the one-sided
components are the normal scores z_k(c) = Phi^-1(F_k(c; theta_k)) of the finite ends (for a
Bernoulli component with mean p, z_k = Phi^-1(1 - p), with X_k <= z_k for 0 and X_k > z_k for 1).
Given the observed components X_o = z_o, the conditional log-probability of the event on
X_c - z_c enters through its degree-5 Taylor polynomial in (m - z_c, V) built once per point at
90 digits by mv_unit_censored_reference.taylor. The derivatives in the parameters are directional
central differences of step h = 1e-40.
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
import mv_unit_censored_reference as cr  # noqa: E402  Taylor polynomial of the rectangle log-probability

OUT = Path(__file__).resolve().parents[2] / "tests" / "data" / "reference" / "distrib_copula_censored.csv"
A_DIRS = 2
INF = float("inf")
NAN = float("nan")

MARGIN_NPARAMS = {**gc.MARGIN_NPARAMS, "bernoulli": 1}

# (name, form, structure, laws, points), point = (pattern, scores or None, probabilities or None)
CASES = [
    ("cens_two", "cov", "corr", ("gaussian1", "gamma1"),
     [("or", None, None), ("ol", None, None), ("lr", None, None),
      ("rr", (3.0, 2.5), None), ("lo", (-6.0, 1.0), None)]),
    ("cens_three", "cov", "corr", ("weibull", "student_t1", "gamma1"),
     [("orl", None, None), ("llr", None, None), ("mlo", None, None),
      ("rol", None, None), ("orr", (0.5, 4.0, 3.0), None)]),
    ("cens_prec", "prec", "uinv", ("gamma1", "student_t1", "gaussian1"),
     [("olr", None, None), ("rol", None, None), ("lmr", None, None), ("rlo", None, None)]),
    ("cens_four", "cov", "corr", ("gaussian1", "gamma1", "gaussian1", "gamma1"),
     [("olor", None, None)]),
    ("binary", "cov", "corr", ("gaussian1", "bernoulli", "gamma1"),
     [("o1o", None, None), ("o0o", None, None), ("o1o", None, (1e-8,)),
      ("o0o", None, (0.999999,)), ("m1o", None, None)]),
    ("binary_two", "cov", "corr", ("bernoulli", "gamma1", "bernoulli"),
     [("1o0", None, None), ("0o0", None, None), ("1m1", None, None)]),
    ("binary_cens", "cov", "corr", ("bernoulli", "gamma1", "bernoulli"),
     [("1l0", None, None), ("0r1", None, None), ("mr1", None, None)]),
]


def draw_params(law, rng, prob_iter):
    if law == "bernoulli":
        p = next(prob_iter) if prob_iter is not None else round(rng.uniform(0.15, 0.85), 2)
        return [p]
    return gc.draw_margin_params(law, rng)


def corr_matrix(form, struct, d, eta):
    L, _ = gc.eval_structure_factor(struct, d, eta)
    R = L * L.T
    if form == "prec":
        R = mp.inverse(R)
    return mp.matrix([[(R[i, j] + R[j, i]) / 2 for j in range(d)] for i in range(d)])


def matrix_part(form, struct, d, obs, cen, eta):
    """Cholesky factor C of R_oo, U = C^-1 R_oc (columns by cen), and packed V = R_cc - U' U."""
    R = corr_matrix(form, struct, d, eta)
    o, nc = len(obs), len(cen)
    if o > 0:
        C = mp.cholesky(mp.matrix([[R[i, j] for j in obs] for i in obs]))
        U = []
        for a in cen:
            u = []
            for i in range(o):
                s = R[obs[i], a] - sum(C[i, j] * u[j] for j in range(i))
                u.append(s / C[i, i])
            U.append(u)
    else:
        C = None
        U = [[] for _ in range(nc)]
    V = []
    for a in range(nc):
        for b in range(a + 1):
            dot = sum(U[a][i] * U[b][i] for i in range(o))
            V.append(R[cen[a], cen[b]] - dot)
    return C, U, V


def cond_cov_from_eta(form, struct, d, obs, cen, eta_f):
    with mp.workdps(50):
        _, _, V = matrix_part(form, struct, d, obs, cen, [mp.mpf(v) for v in eta_f])
        return V


def build_points():
    tasks = []
    for cidx, (name, form, struct, laws, points) in enumerate(CASES):
        d, q = len(laws), gc.struct_nparams(struct, len(laws))
        rng = random.Random(2026123100 + 100 * cidx)
        for pt, (pattern, scores, probs) in enumerate(points):
            prob_iter = iter(probs) if probs is not None else None
            thetas = [draw_params(law, rng, prob_iter) for law in laws]
            obs = [k for k, ch in enumerate(pattern) if ch == "o"]
            cen = [k for k, ch in enumerate(pattern) if ch in "lr01"]
            while True:
                eta = [round(rng.uniform(-0.9, 0.9), 2) for _ in range(q)]
                if not cen:
                    break
                V0 = cond_cov_from_eta(form, struct, d, obs, cen, eta)
                if cr.factor(cr.full(len(cen), V0), 0.05) is not None:
                    break
            if scores is None:
                scores = [rng.uniform(-2.0, 2.0) for _ in range(d)]
            lower, upper = [], []
            for k, ch in enumerate(pattern):
                if ch == "m":
                    lower.append(NAN)
                    upper.append(NAN)
                elif ch in "01":
                    v = float(int(ch))
                    lower.append(v)
                    upper.append(v)
                else:
                    c = gc.quantile_for_score(laws[k], thetas[k], scores[k])
                    if ch == "o":
                        lower.append(c)
                        upper.append(c)
                    elif ch == "l":
                        lower.append(-INF)
                        upper.append(c)
                    elif ch == "r":
                        lower.append(c)
                        upper.append(INF)
                    else:
                        raise ValueError(f"Unknown pattern character: {ch}")
            y = lower + upper
            par = [v for th in thetas for v in th] + eta
            P = len(par)
            u_int = [[rng.randint(-12, 12) for _ in range(P)] for _ in range(3)]
            xi_int = [[rng.randint(-12, 12) for _ in range(P)] for _ in range(A_DIRS)]
            tasks.append((cidx, pt, name, form, struct, laws, pattern, y, par, u_int, xi_int))
    return tasks


def compute_point(task):
    cidx, pt, name, form, struct, laws, pattern, y_f, par_f, u_int, xi_int = task
    t0 = time.time()
    d, P = len(laws), len(par_f)
    obs = [k for k, ch in enumerate(pattern) if ch == "o"]
    cen = [k for k, ch in enumerate(pattern) if ch in "lr01"]
    o, nc = len(obs), len(cen)
    sizes = [MARGIN_NPARAMS[law] for law in laws]
    off = [sum(sizes[:k]) for k in range(d + 1)]
    with mp.workdps(gc.DPS):
        h = mp.mpf(gc.STEP_H)
        half_log_2pi = mp.mpf("0.5") * mp.log(2 * mp.pi)
        par0 = [mp.mpf(v) for v in par_f]
        end0 = {}
        side = {}
        for k, ch in enumerate(pattern):
            if ch == "m":
                continue
            if laws[k] == "bernoulli":
                side[k] = par0[off[k]] < mp.mpf("0.5")
            else:
                val = y_f[d + k] if ch == "l" else y_f[k]
                end0[k] = mp.mpf(val)
                side[k] = gc.choose_upper_side(laws[k], par0[off[k]:off[k + 1]], end0[k])

        def component(k, th):
            if laws[k] == "bernoulli":
                p = th[0]
                L = mp.log(p) if side[k] else mp.log1p(-p)
                return gc.solve_normal_score_from_log_tail(L, side[k]), mp.mpf(0)
            z, f = gc.eval_margin_z_and_logf(laws[k], th, end0[k], side[k])
            if pattern[k] == "o":
                return z, f + z * z / 2 + half_log_2pi
            return z, mp.mpf(0)

        # Build the Taylor polynomial once at par0 (90 digits for the quadrature, 260-digit centre).
        C0, U0, V0 = matrix_part(form, struct, d, obs, cen, par0[off[d]:])
        z0 = {k: component(k, par0[off[k]:off[k + 1]])[0] for k in obs + cen}
        w0 = []
        for i in range(o):
            w0.append((z0[obs[i]] - sum(C0[i, j] * w0[j] for j in range(i))) / C0[i, i])
        m0_shift = [sum(U0[a][i] * w0[i] for i in range(o)) - z0[cen[a]] for a in range(nc)]
        lo = [mp.mpf(0) if pattern[k] in "r1" else -mp.inf for k in cen]
        hi = [mp.inf if pattern[k] in "r1" else mp.mpf(0) for k in cen]
        if nc > 0:
            with mp.workdps(90):
                poly = cr.taylor(m0_shift, V0, lo, hi)
        else:
            poly = None

        comp_cache, struct_cache, full_cache = {}, {}, {}

        def at(shift):
            key = tuple(shift)
            if key in full_cache:
                return full_cache[key]
            par = [par0[j] + key[j] * h / 16 for j in range(P)]
            z = {}
            s = mp.mpf(0)
            for k in obs + cen:
                ck = (k, key[off[k]:off[k + 1]])
                if ck not in comp_cache:
                    comp_cache[ck] = component(k, par[off[k]:off[k + 1]])
                z[k] = comp_cache[ck][0]
                s += comp_cache[ck][1]
            ek = key[off[d]:]
            if ek not in struct_cache:
                struct_cache[ek] = matrix_part(form, struct, d, obs, cen, par[off[d]:])
            C, U, V = struct_cache[ek]
            w = []
            for i in range(o):
                w.append((z[obs[i]] - sum(C[i, j] * w[j] for j in range(i))) / C[i, i])
                s -= mp.log(C[i, i])
            if o > 0:
                quad = sum(v * v for v in w)
                s -= (o * mp.log(2 * mp.pi) + quad) / 2
            if nc > 0:
                m_shift = [sum(U[a][i] * w[i] for i in range(o)) - z[cen[a]] for a in range(nc)]
                s += poly(m_shift, V)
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
        C_out = [D([xi_int[a], e[p], e[q]]) for a in range(A_DIRS) for p, q in pairs]
        n = [sum(sg * D([u, u, xi_int[a], xi_int[b]]) for sg, u in zip(signs, u_int))
             for a in range(A_DIRS) for b in range(a, A_DIRS)]
        M = [sum(sg * (u[p] / 16.0) * (u[q] / 16.0) for sg, u in zip(signs, u_int))
             for p in range(P) for q in range(P)]
        xi = [v / 16.0 for row in xi_int for v in row]
        row = ",".join([name, form, str(d), str(A_DIRS)] + [gc.join_hex(v) for v in (y_f, par_f, M, xi)]
                       + [gc.fmt_hex(val)] + [gc.join_hex(v) for v in (d1, d2, c3, C_out, n)])
    return cidx, pt, name, float(val), row, time.time() - t0


def main():
    quick = "--quick" in sys.argv
    tasks = build_points()
    if quick:
        tasks = [t for t in tasks if t[1] == 0]
        for task in tasks:
            _, pt, name, val, _, dt = compute_point(task)
            print(f"{name} point {pt}: value={val:.12g} ({dt:.1f} s)", flush=True)
        return
    results = {}
    with multiprocessing.Pool(processes=4) as pool:
        for cidx, pt, name, _, row, dt in pool.imap_unordered(compute_point, tasks):
            results[(cidx, pt)] = row
            print(f"[{len(results)}/{len(tasks)}] {name} point {pt}: {dt:.1f} s", flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8", newline="\n") as f:
        f.write("# law,form,d,A,y,par,M,xi,value,d1,d2,c3,C,n\n")
        f.write("".join(results[k] + "\n" for k in sorted(results)))
    print(f"wrote {len(results)} rows to {OUT}", flush=True)


if __name__ == "__main__":
    main()
