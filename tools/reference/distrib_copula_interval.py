"""Reference values for the unit kernel of the Gaussian copula with interval-censored
continuous components and count components (Poisson and negative binomial), alongside
observed, one-sided and missing components: value, d1, d2, c3, C and n in the parameters
of the complete law.

Usage (from the repository root):
    python -I tools/reference/distrib_copula_interval.py
    python -I tools/reference/distrib_copula_interval.py --quick

Output: tests/data/reference/distrib_copula_interval.csv, 14 columns:
    law,form,d,A,y,par,M,xi,value,d1,d2,c3,C,n
where y holds 2 d numbers: the d lower ends and then the d upper ones (equal ends for an
observed continuous component or a count, [c1, c2] for an interval of a continuous law,
(-inf, c) for left-censored, (c, inf) for right-censored, (nan, nan) for missing).

Method: mpmath at 260 decimal digits from the definition. An interval component a < Y_k <= b
has normal scores z_a = Phi^-1(F_k(a; theta_k)) and z_b = Phi^-1(F_k(b; theta_k)), with
log-width e_k = log(z_b - z_a) (0 for one-sided components). The conditional log-probability
of the scaled box enters through its degree-5 Taylor polynomial in (m', V') built once per
point at 90 digits by mv_unit_censored_reference.taylor, with m'_i = m_i exp(-e_i) and
V'_ij = V_ij exp(-e_i - e_j). Derivatives in the parameters are directional central
differences of step h = 1e-40.
"""
import itertools
import multiprocessing
import random
import sys
import time
from pathlib import Path

import mpmath as mp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import distrib_copula_censored as cc  # noqa: E402  corr_matrix, matrix_part, cond_cov_from_eta
import distrib_elliptical_copula as gc  # noqa: E402  laws of the components, structures, formatting
import mv_unit_censored_reference as cr  # noqa: E402  Taylor polynomial of the rectangle log-probability

OUT = Path(__file__).resolve().parents[2] / "tests" / "data" / "reference" / "distrib_copula_interval.csv"
A_DIRS = 2
INF = float("inf")
NAN = float("nan")

MARGIN_NPARAMS = {**gc.MARGIN_NPARAMS, "poisson": 1, "negbin2": 2}

# (name, form, structure, laws, points)
# Each point is (pattern, spec), where spec is a dict with optional keys:
#   params: {comp_idx: list_of_params}
#   counts: {comp_idx: int_count}
#   scores: {comp_idx: float_score}
#   widths: {comp_idx: float_width}
#   strong_corr: bool (if True, draw eta until all correlations > 0.9, skip 7.5-sd width check)
CASES = [
    ("count_one", "cov", "corr", ("gaussian1", "poisson"), [
        ("oc", {"params": {1: [3.0]}, "counts": {1: 2}}),
        ("oc", {"params": {1: [0.7]}, "counts": {1: 1}}),
        ("oc", {"params": {1: [150.0]}, "counts": {1: 160}}),
        ("oc", {"params": {1: [5.0]}, "counts": {1: 17}}),
        ("mc", {"params": {1: [4.0]}, "counts": {1: 3}}),
    ]),
    ("count_two", "cov", "corr", ("poisson", "gamma1", "negbin2"), [
        ("coc", {"params": {0: [4.0], 2: [6.0, 2.0]}, "counts": {0: 5, 2: 3}}),
        ("coc", {"params": {0: [1.2], 2: [2.0, 0.8]}, "counts": {0: 1, 2: 6}}),
        ("clc", {"params": {0: [3.0], 2: [5.0, 1.5]}, "counts": {0: 2, 2: 4}}),
        ("coc", {"params": {0: [2.0], 2: [4.0, 2.0]}, "counts": {0: 0, 2: 3}}),
    ]),
    ("count_three", "cov", "corr", ("poisson", "poisson", "poisson"), [
        ("ccc", {"params": {0: [2.0], 1: [3.0], 2: [1.5]}, "counts": {0: 2, 1: 4, 2: 1}}),
        ("ccc", {"params": {0: [20.0], 1: [30.0], 2: [15.0]}, "counts": {0: 22, 1: 25, 2: 18}}),
        ("ccc", {"params": {0: [1.0], 1: [1.0], 2: [1.0]}, "counts": {0: 1, 1: 1, 2: 1}, "strong_corr": True}),
    ]),
    ("interval", "cov", "corr", ("weibull", "student_t1", "gamma1"), [
        ("oii", {"widths": {1: 0.5, 2: 2.0}}),
        ("iro", {"widths": {0: 1.0}}),
        ("ooi", {"scores": {2: 3.0}, "widths": {2: 0.5}}),
        ("iio", {"widths": {0: 0.01, 1: 0.01}}),
    ]),
    ("interval_prec", "prec", "uinv", ("gamma1", "student_t1", "gaussian1"), [
        ("oio", {"widths": {1: 0.7}}),
        ("ioi", {"widths": {0: 0.7, 2: 0.7}}),
    ]),
]


def discrete_cdf(law, th, y_int):
    """Finite sum of masses F(y_int) by recursion on j at current working precision."""
    if y_int < 0:
        return mp.mpf(0)
    if law == "poisson":
        mu = th[0]
        p = mp.exp(-mu)
        total = p
        for j in range(y_int):
            p = p * mu / (j + 1)
            total += p
        return total
    if law == "negbin2":
        mu, theta = th[0], th[1]
        q = mu / (theta + mu)
        p = mp.power(theta / (theta + mu), theta)
        total = p
        for j in range(y_int):
            p = p * (j + theta) / (j + 1) * q
            total += p
        return total
    raise ValueError(f"Unknown discrete law: {law}")


def discrete_score(law, th, y_int, upper):
    F = discrete_cdf(law, th, y_int)
    L = mp.log1p(-F) if upper else mp.log(F)
    return gc.solve_normal_score_from_log_tail(L, upper)


def discrete_choose_upper(law, th, y_int):
    return discrete_cdf(law, th, y_int) >= mp.mpf("0.5")


def interval_width_at_centre(laws, thetas, pattern, lower, upper):
    """Return list of widths (z_b - z_a) for interval components among censored ones, None for one-sided."""
    cen = [k for k, ch in enumerate(pattern) if ch in "lric"]
    widths = []
    with mp.workdps(gc.DPS):
        for k in cen:
            ch = pattern[k]
            th = [mp.mpf(v) for v in thetas[k]]
            if ch in "lr":
                widths.append(None)
            elif ch == "c":
                y_int = int(round(lower[k]))
                if y_int == 0:
                    widths.append(None)
                else:
                    za = discrete_score(laws[k], th, y_int - 1, discrete_choose_upper(laws[k], th, y_int - 1))
                    zb = discrete_score(laws[k], th, y_int, discrete_choose_upper(laws[k], th, y_int))
                    widths.append(zb - za)
            elif ch == "i":
                a, b = mp.mpf(lower[k]), mp.mpf(upper[k])
                za = gc.eval_margin_z_and_logf(laws[k], th, a, gc.choose_upper_side(laws[k], th, a))[0]
                zb = gc.eval_margin_z_and_logf(laws[k], th, b, gc.choose_upper_side(laws[k], th, b))[0]
                widths.append(zb - za)
    return widths


def build_points():
    tasks = []
    for cidx, (name, form, struct, laws, points) in enumerate(CASES):
        d, q = len(laws), gc.struct_nparams(struct, len(laws))
        rng = random.Random(2026122500 + 100 * cidx)
        for pt, (pattern, spec) in enumerate(points):
            given_params = spec.get("params", {})
            given_counts = spec.get("counts", {})
            given_scores = spec.get("scores", {})
            given_widths = spec.get("widths", {})
            strong_corr = spec.get("strong_corr", False)

            thetas = []
            for k, law in enumerate(laws):
                if k in given_params:
                    thetas.append(list(given_params[k]))
                else:
                    thetas.append(gc.draw_margin_params(law, rng))

            obs = [k for k, ch in enumerate(pattern) if ch == "o"]
            cen = [k for k, ch in enumerate(pattern) if ch in "lric"]

            lower, upper = [], []
            for k, ch in enumerate(pattern):
                if ch == "m":
                    lower.append(NAN)
                    upper.append(NAN)
                elif ch == "c":
                    v = float(given_counts[k])
                    lower.append(v)
                    upper.append(v)
                elif ch == "i":
                    s = given_scores[k] if k in given_scores else rng.uniform(-1.5, 1.5)
                    w = given_widths[k]
                    c1 = gc.quantile_for_score(laws[k], thetas[k], s)
                    c2 = gc.quantile_for_score(laws[k], thetas[k], s + w)
                    lower.append(c1)
                    upper.append(c2)
                else:
                    s = given_scores[k] if k in given_scores else rng.uniform(-2.0, 2.0)
                    c = gc.quantile_for_score(laws[k], thetas[k], s)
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

            deltas = interval_width_at_centre(laws, thetas, pattern, lower, upper)

            while True:
                if strong_corr:
                    eta = [round(rng.uniform(1.5, 2.0), 2), round(rng.uniform(1.5, 2.0), 2),
                           round(rng.uniform(0.3, 1.2), 2)]
                    with mp.workdps(50):
                        R = cc.corr_matrix(form, struct, d, [mp.mpf(v) for v in eta])
                        min_r = min(R[i, j] for i in range(d) for j in range(i))
                        if min_r <= mp.mpf("0.9"):
                            continue
                    V0 = cc.cond_cov_from_eta(form, struct, d, obs, cen, eta)
                    if cr.factor(cr.full(len(cen), V0), 0.01) is not None:
                        break
                else:
                    eta = [round(rng.uniform(-0.9, 0.9), 2) for _ in range(q)]
                    if not cen:
                        break
                    V0 = cc.cond_cov_from_eta(form, struct, d, obs, cen, eta)
                    if cr.factor(cr.full(len(cen), V0), 0.05) is None:
                        continue
                    with mp.workdps(50):
                        Q = mp.inverse(mp.matrix(cr.full(len(cen), V0)))
                        ok = True
                        for a, w in enumerate(deltas):
                            if w is not None and w * mp.sqrt(Q[a, a]) > mp.mpf("7.5"):
                                ok = False
                                break
                        if ok:
                            break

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
    cen = [k for k, ch in enumerate(pattern) if ch in "lric"]
    o, nc = len(obs), len(cen)
    sizes = [MARGIN_NPARAMS[law] for law in laws]
    off = [sum(sizes[:k]) for k in range(d + 1)]

    with mp.workdps(gc.DPS):
        h = mp.mpf(gc.STEP_H)
        half_log_2pi = mp.mpf("0.5") * mp.log(2 * mp.pi)
        par0 = [mp.mpf(v) for v in par_f]

        # Classify each non-missing component and choose tail side(s) once at par0.
        kind = {}
        end_a, end_b = {}, {}
        side_a, side_b = {}, {}
        for k, ch in enumerate(pattern):
            if ch == "m":
                continue
            th0 = par0[off[k]:off[k + 1]]
            if ch == "o":
                kind[k] = "o"
                end_a[k] = mp.mpf(y_f[k])
                side_a[k] = gc.choose_upper_side(laws[k], th0, end_a[k])
            elif ch == "l":
                kind[k] = "l"
                end_a[k] = mp.mpf(y_f[d + k])
                side_a[k] = gc.choose_upper_side(laws[k], th0, end_a[k])
            elif ch == "r":
                kind[k] = "r"
                end_a[k] = mp.mpf(y_f[k])
                side_a[k] = gc.choose_upper_side(laws[k], th0, end_a[k])
            elif ch == "i":
                kind[k] = "i"
                end_a[k] = mp.mpf(y_f[k])
                end_b[k] = mp.mpf(y_f[d + k])
                side_a[k] = gc.choose_upper_side(laws[k], th0, end_a[k])
                side_b[k] = gc.choose_upper_side(laws[k], th0, end_b[k])
            elif ch == "c":
                y_int = int(round(y_f[k]))
                if y_int == 0:
                    kind[k] = "l"
                    end_a[k] = 0
                    side_a[k] = discrete_choose_upper(laws[k], th0, 0)
                else:
                    kind[k] = "i"
                    end_a[k] = y_int - 1
                    end_b[k] = y_int
                    side_a[k] = discrete_choose_upper(laws[k], th0, y_int - 1)
                    side_b[k] = discrete_choose_upper(laws[k], th0, y_int)

        def component(k, th):
            kd = kind[k]
            if kd == "o":
                z, f = gc.eval_margin_z_and_logf(laws[k], th, end_a[k], side_a[k])
                return z, mp.mpf(0), f + z * z / 2 + half_log_2pi
            if kd in ("l", "r"):
                if pattern[k] == "c":
                    z = discrete_score(laws[k], th, end_a[k], side_a[k])
                else:
                    z = gc.eval_margin_z_and_logf(laws[k], th, end_a[k], side_a[k])[0]
                return z, mp.mpf(0), mp.mpf(0)
            # Interval component: z_a and e = log(z_b - z_a).
            if pattern[k] == "c":
                za = discrete_score(laws[k], th, end_a[k], side_a[k])
                zb = discrete_score(laws[k], th, end_b[k], side_b[k])
            else:
                za = gc.eval_margin_z_and_logf(laws[k], th, end_a[k], side_a[k])[0]
                zb = gc.eval_margin_z_and_logf(laws[k], th, end_b[k], side_b[k])[0]
            return za, mp.log(zb - za), mp.mpf(0)

        # Build the Taylor polynomial on the scaled box once at par0.
        C0, U0, V0 = cc.matrix_part(form, struct, d, obs, cen, par0[off[d]:])
        c0 = {k: component(k, par0[off[k]:off[k + 1]]) for k in obs + cen}
        w0 = []
        for i in range(o):
            w0.append((c0[obs[i]][0] - sum(C0[i, j] * w0[j] for j in range(i))) / C0[i, i])
        E0 = [mp.exp(-c0[k][1]) for k in cen]
        m0_sc = [(sum(U0[a][i] * w0[i] for i in range(o)) - c0[cen[a]][0]) * E0[a] for a in range(nc)]
        V0_sc = []
        idx = 0
        for a in range(nc):
            for b in range(a + 1):
                V0_sc.append(V0[idx] * E0[a] * E0[b])
                idx += 1
        lo, hi = [], []
        for k in cen:
            if kind[k] == "i":
                lo.append(mp.mpf(0))
                hi.append(mp.mpf(1))
            elif kind[k] == "r":
                lo.append(mp.mpf(0))
                hi.append(mp.inf)
            else:
                lo.append(-mp.inf)
                hi.append(mp.mpf(0))
        if nc > 0:
            with mp.workdps(90):
                poly = cr.taylor(m0_sc, V0_sc, lo, hi)
        else:
            poly = None

        comp_cache, struct_cache, full_cache = {}, {}, {}

        def at(shift):
            key = tuple(shift)
            if key in full_cache:
                return full_cache[key]
            par = [par0[j] + key[j] * h / 16 for j in range(P)]
            z, e_val = {}, {}
            s = mp.mpf(0)
            for k in obs + cen:
                ck = (k, key[off[k]:off[k + 1]])
                if ck not in comp_cache:
                    comp_cache[ck] = component(k, par[off[k]:off[k + 1]])
                zk, ek, mk = comp_cache[ck]
                z[k] = zk
                e_val[k] = ek
                s += mk
            ekey = key[off[d]:]
            if ekey not in struct_cache:
                struct_cache[ekey] = cc.matrix_part(form, struct, d, obs, cen, par[off[d]:])
            C, U, V = struct_cache[ekey]
            w = []
            for i in range(o):
                w.append((z[obs[i]] - sum(C[i, j] * w[j] for j in range(i))) / C[i, i])
                s -= mp.log(C[i, i])
            if o > 0:
                quad = sum(v * v for v in w)
                s -= (o * mp.log(2 * mp.pi) + quad) / 2
            if nc > 0:
                E = [mp.exp(-e_val[k]) for k in cen]
                m_sc = [(sum(U[a][i] * w[i] for i in range(o)) - z[cen[a]]) * E[a] for a in range(nc)]
                V_sc = []
                idx = 0
                for a in range(nc):
                    for b in range(a + 1):
                        V_sc.append(V[idx] * E[a] * E[b])
                        idx += 1
                s += poly(m_sc, V_sc)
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
