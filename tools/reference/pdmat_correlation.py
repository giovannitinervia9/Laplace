"""Reference values for the correlation matrix structures:
  - unit_diagonal_inverse_pdmat over ar1_pdmat, unstructured_corr_pdmat, and graph_pdmat
  - graph_pdmat (chain and cycle)
  - matrix_log_corr_pdmat and matrix_log_corr_bijector (p = 3 and p = 4)
  - unit_diagonal_scaled_pdmat over unit_diagonal_inverse_pdmat
    (inv_scaled_ar1, inv_scaled_ar1_common, inv_scaled_graph, inv_scaled_corr)

Computed with mpmath at 110 decimal digits directly from the mathematical
definitions (not from the C++ recursions).

Usage (from the repository root):
    python -I tools/reference/pdmat_correlation.py

Output: tests/data/reference/pdmat_correlation.csv
Row format:
    case,point,quantity,K,i0,i1,i2,i3,i4,i5,values...
where i0..i5 are the sorted derivative indices (-1 when absent) and values are
IEEE-754 hex doubles (packed lower triangle by rows for matrices). The first
rows of each case store the parameter vectors with quantity = theta, K = 0.
"""
import math
import multiprocessing as mp_proc
import random
import sys
import time
from pathlib import Path

import mpmath as mp

OUT = Path(__file__).resolve().parents[2] / "tests" / "data" / "reference" / "pdmat_correlation.csv"
DPS = 110
KMAX = 6
H = "1e-12"
JAC_H = "1e-35"
HEADER = "case,point,quantity,K,i0,i1,i2,i3,i4,i5,values"


def packed_lower(M):
    p = M.rows
    return [M[i, j] for i in range(p) for j in range(i + 1)]


def strict_lower(M):
    p = M.rows
    return [M[i, j] for i in range(1, p) for j in range(i)]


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


def graph_corr_matrix(p, edges, theta):
    edge_set = set()
    for a, b in edges:
        i, j = (a, b) if a > b else (b, a)
        edge_set.add((i, j))
    edge_param = {}
    pos = 0
    for i in range(1, p):
        for j in range(i):
            if (i, j) in edge_set:
                edge_param[(i, j)] = pos
                pos += 1

    # Build L row by row from the definition:
    # row i is a unit vector with L_ij / L_ii = theta_(ij) on edges
    # and sum_{l <= j} L_il L_jl = 0 on non-edges.
    L = mp.matrix(p, p)
    L[0, 0] = mp.mpf(1)
    for i in range(1, p):
        A = mp.matrix(i, i)
        b = mp.matrix(i, 1)
        for j in range(i):
            if (i, j) in edge_set:
                A[j, j] = mp.mpf(1)
                b[j] = theta[edge_param[(i, j)]]
            else:
                for l in range(j + 1):
                    A[j, l] = L[j, l]
                b[j] = mp.mpf(0)
        v = mp.lu_solve(A, b)
        norm = mp.sqrt(mp.mpf(1) + sum(v[l] * v[l] for l in range(i)))
        for l in range(i):
            L[i, l] = v[l] / norm
        L[i, i] = mp.mpf(1) / norm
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


def scaled_inverse_matrix(C, s):
    """The inverse of S R S, with S = diag(e^s_i) and R the inverse of C scaled to unit diagonal."""
    p = C.rows
    Cinv = mp.inverse(C)
    cov = mp.matrix(p, p)
    for i in range(p):
        for j in range(p):
            cov[i, j] = mp.exp(s[i] + s[j]) * Cinv[i, j] / mp.sqrt(Cinv[i, i] * Cinv[j, j])
    return mp.inverse(cov)


def dd_exp_mp(x, y):
    d = x - y
    if abs(d) < mp.mpf("1e-50"):
        m = (x + y) / 2
        return mp.exp(m) * (1 + d * d / 24 + d ** 4 / 1920)
    return (mp.exp(x) - mp.exp(y)) / d


def matrix_log_corr_solve(p, theta):
    # Solve diag(exp X(x)) = 1 for the diagonal x of X with off-diagonal theta.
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

    tol = mp.mpf("1e-100")
    for _ in range(100):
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
            if f_try <= f + mp.mpf("1e-4") * t * gs + mp.mpf("1e-105") * abs(f):
                break
            t *= mp.mpf("0.5")
        x = [x[i] + t * step_vec[i] for i in range(p)]
    raise RuntimeError("matrix_log_corr Newton failed to converge to 1e-100")


def matrix_log_corr_logjac(p, theta):
    n = len(theta)
    h = mp.mpf(JAC_H)
    J = mp.matrix(n, n)
    for col in range(n):
        tp = list(theta)
        tm = list(theta)
        tp[col] += h
        tm[col] -= h
        _, Rp, _ = matrix_log_corr_solve(p, tp)
        _, Rm, _ = matrix_log_corr_solve(p, tm)
        sp = strict_lower(Rp)
        sm = strict_lower(Rm)
        for row in range(n):
            J[row, col] = (sp[row] - sm[row]) / (2 * h)
    return mp.log(abs(mp.det(J)))


CHAIN4_EDGES = [(1, 0), (2, 1), (3, 2)]
CYCLE5_EDGES = [(1, 0), (2, 1), (3, 2), (4, 0), (4, 3)]

CASES = [
    ("inv_ar1", 4, [
        (0.3,),
        (-1.2,),
        (2.5,),
    ]),
    ("inv_corr", 3, [
        (0.2, -0.4, 0.5),
        (1.5, -1.0, 0.8),
        (-2.0, 2.0, 1.5),
    ]),
    ("inv_graph", 4, [
        (0.5, -0.7, 0.4),
        (2.0, 1.5, -2.5),
    ]),
    ("chain", 4, [
        (0.2, -0.25, 0.18),
        (0.9, -1.1, 0.85),
        (3.5, -2.8, 4.0),
    ]),
    ("cycle", 5, [
        (0.2, -0.18, 0.22, -0.15, 0.25),
        (0.8, -1.0, 0.9, -0.7, 1.1),
        (3.0, -2.5, 4.0, -1.8, 3.2),
    ]),
    ("log3", 3, [
        (0.2, -0.15, 0.25),
        (0.7, -0.6, 0.8),
        (2.2, -1.8, 2.5),
    ]),
    ("log4", 4, [
        (0.2, -0.18, 0.15, -0.22, 0.25, -0.12),
        (0.7, -0.6, 0.8, -0.5, 0.65, -0.75),
        (2.0, -1.5, 2.5, -1.2, 1.8, -2.2),
    ]),
    ("inv_scaled_ar1", 4, [(0.2, -0.3, 0.5, -0.1, 0.4), (-7.1, 0.4, 6.9, -2.3, -1.2)]),
    ("inv_scaled_ar1_common", 4, [(0.7, 0.4), (-6.3, -1.2)]),
    ("inv_scaled_graph", 4, [(0.2, -0.3, 0.5, -0.1, 0.5, -0.7, 0.4), (6.8, -7.2, 0.3, 2.1, 2.0, 1.5, -2.5)]),
    ("inv_scaled_corr", 3, [(0.2, -0.3, 0.5, 0.2, -0.4, 0.5), (-7.0, 0.6, 7.1, 1.5, -1.0, 0.8)]),
]


def eval_base(case_name, p, theta):
    if case_name == "inv_ar1":
        M = unit_diag_inverse_from_corr(ar1_corr(p, theta))
    elif case_name == "inv_corr":
        M = unit_diag_inverse_from_corr(partial_corr_matrix(p, theta))
    elif case_name == "inv_graph":
        M = unit_diag_inverse_from_corr(graph_corr_matrix(p, CHAIN4_EDGES, theta))
    elif case_name == "inv_scaled_ar1":
        M = scaled_inverse_matrix(ar1_corr(p, theta[p:]), theta[:p])
    elif case_name == "inv_scaled_ar1_common":
        M = scaled_inverse_matrix(ar1_corr(p, theta[1:]), [theta[0]] * p)
    elif case_name == "inv_scaled_graph":
        M = scaled_inverse_matrix(graph_corr_matrix(p, CHAIN4_EDGES, theta[p:]), theta[:p])
    elif case_name == "inv_scaled_corr":
        M = scaled_inverse_matrix(partial_corr_matrix(p, theta[p:]), theta[:p])
    elif case_name == "chain":
        M = graph_corr_matrix(p, CHAIN4_EDGES, theta)
    elif case_name == "cycle":
        M = graph_corr_matrix(p, CYCLE5_EDGES, theta)
    elif case_name in ("log3", "log4"):
        _, M, lam = matrix_log_corr_solve(p, theta)
        Minv = mp.inverse(M)
        logdet = sum(lam[k] for k in range(p))
        return {
            "M": packed_lower(M),
            "Minv": packed_lower(Minv),
            "logdet": [logdet],
        }
    else:
        raise ValueError("unknown case: " + case_name)

    Minv = mp.inverse(M)
    L = mp.cholesky(M)
    logdet = 2 * sum(mp.log(L[i, i]) for i in range(p))
    return {
        "M": packed_lower(M),
        "Minv": packed_lower(Minv),
        "L": packed_lower(L),
        "logdet": [logdet],
    }


def make_tuples(q, seed):
    rng = random.Random(seed)
    out = [()]
    for K in range(1, KMAX + 1):
        out.append((0,) * K)
        if q > 1:
            out.append((q - 1,) * K)
        if K >= 2 and q >= 2:
            total_mixed = math.comb(q + K - 1, K) - q
            want = min(3, total_mixed)
            mixed = set()
            while len(mixed) < want:
                t = tuple(sorted(rng.randrange(q) for _ in range(K)))
                if len(set(t)) > 1:
                    mixed.add(t)
            out.extend(sorted(mixed))
    return out


def central_diff(eval_fn, theta, tup, h, cache):
    mult = {}
    for v in tup:
        mult[v] = mult.get(v, 0) + 1
    vars_ = sorted(mult)
    acc = None

    def rec(d, coef, shift):
        nonlocal acc
        if d == len(vars_):
            key = tuple(sorted(shift.items()))
            if key not in cache:
                x = list(theta)
                for v, s in shift.items():
                    x[v] += s * h / 2
                cache[key] = eval_fn(x)
            vals = cache[key]
            if acc is None:
                acc = {k: [mp.mpf(0)] * len(v) for k, v in vals.items()}
            for k, v in vals.items():
                ak = acc[k]
                for i in range(len(v)):
                    ak[i] += coef * v[i]
            return
        v = vars_[d]
        mv = mult[v]
        for k in range(mv + 1):
            s = dict(shift)
            s[v] = mv - 2 * k
            rec(d + 1, coef * ((-1) ** k) * math.comb(mv, k), s)

    rec(0, mp.mpf(1), {})
    scale = h ** len(tup)
    return {k: [x / scale for x in v] for k, v in acc.items()}


def fmt_hex(v):
    x = float(v)
    if x == 0.0:
        x = 0.0
    return float.hex(x)


def fmt_row(case_name, pt_idx, quantity, tup, values):
    idx = list(tup) + [-1] * (KMAX - len(tup))
    vals = ",".join(fmt_hex(v) for v in values)
    return "%s,%d,%s,%d,%s,%s" % (
        case_name,
        pt_idx,
        quantity,
        len(tup),
        ",".join(str(i) for i in idx),
        vals,
    )


def run_point(job):
    case_idx, case_name, p, pt_idx, theta_f = job
    t0 = time.time()
    with mp.workdps(DPS):
        theta = [mp.mpf(x) for x in theta_f]
        h = mp.mpf(H)
        tups = make_tuples(len(theta), 20261223 + 100 * case_idx + pt_idx)
        base_cache = {}
        jac_cache = {}
        rows = []
        has_logjac = case_name in ("log3", "log4")
        q_order = ("M", "Minv", "logdet") if has_logjac else ("M", "Minv", "L", "logdet")
        for tup in tups:
            res = central_diff(lambda x: eval_base(case_name, p, x), theta, tup, h, base_cache)
            for qname in q_order:
                rows.append(fmt_row(case_name, pt_idx, qname, tup, res[qname]))
            if has_logjac and len(tup) <= 2:
                jres = central_diff(lambda x: {"logjac": [matrix_log_corr_logjac(p, x)]}, theta, tup, h, jac_cache)
                rows.append(fmt_row(case_name, pt_idx, "logjac", tup, jres["logjac"]))
    return case_idx, case_name, pt_idx, rows, time.time() - t0


def main():
    t0 = time.time()
    jobs = []
    for cidx, (case_name, p, pts) in enumerate(CASES):
        for pt_idx, tf in enumerate(pts):
            jobs.append((cidx, case_name, p, pt_idx, tf))

    results = {}
    with mp_proc.Pool(processes=2) as pool:
        for case_idx, case_name, pt_idx, rows, elapsed in pool.imap_unordered(run_point, jobs):
            results[(case_idx, pt_idx)] = rows
            print("%s point %d: %d rows in %.1f s" % (case_name, pt_idx, len(rows), elapsed))
            sys.stdout.flush()

    OUT.parent.mkdir(parents=True, exist_ok=True)
    total_rows = 0
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write(HEADER + "\n")
        for cidx, (case_name, _p, pts) in enumerate(CASES):
            for pt_idx, tf in enumerate(pts):
                f.write(fmt_row(case_name, pt_idx, "theta", (), tf) + "\n")
                total_rows += 1
            for pt_idx in range(len(pts)):
                for row in results[(cidx, pt_idx)]:
                    f.write(row + "\n")
                    total_rows += 1
    print("wrote %d rows to %s in %.1f s" % (total_rows, OUT, time.time() - t0))
    sys.stdout.flush()


if __name__ == "__main__":
    main()
