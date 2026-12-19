"""Reference inner and outer derivatives of Poisson row models with PACF-AR coordinate charts.

Computes exact 60-digit reference values from the definition phi(y) = f(h(y)) for two
Poisson log-link models with pacf_ar_bijector coordinate charts:
  - Model A: n = 40 units, N = 4 global coordinates, pacf_ar(3) chart on coordinates (1, 2, 3).
  - Model B: n = 48 units, N = 9 coordinates (global intercept plus 4 groups of width 2),
    pacf_ar(2) chart on each group's (intercept, slope) pair.

For both models, computes value, gradient g, observed Hessian H, expected information Hexp,
tau, T1, T2, T11, T12, T22, q11, q12, q22 by symbolic differentiation in SymPy evaluated in
mpmath at 60 decimal digits. Writes tests/data/reference/engine_coordinate_chart_data.csv
and tests/data/reference/engine_coordinate_chart.csv with hex doubles (hi, lo for references).

Run with python -I. Prints the SymPy and mpmath versions at run time.
"""

import itertools
import math
import os
import sys
import time
import mpmath as mp
import sympy as sp

mp.mp.dps = 60


def split(x):
    hi = float(x)
    lo = float(x - mp.mpf(hi))
    return hi, lo


def pacf_ar_inverse(ys):
    q = len(ys)
    r = [sp.tanh(y) for y in ys]
    phi = [r[0]]
    for k in range(1, q):
        rk = r[k]
        nxt = [phi[j] - rk * phi[k - 1 - j] for j in range(k)]
        nxt.append(rk)
        phi = nxt
    return phi


def make_W_and_v(N, in_mask):
    w1 = [0.3 * math.cos(0.7 * j + 0.1) for j in range(N)]
    w2 = [0.2 * math.sin(1.3 * j + 0.4) for j in range(N)]
    W = [[0.0] * N for _ in range(N)]
    for r in range(N):
        for c in range(N):
            if in_mask(r, c):
                W[r][c] = w1[r] * w1[c] + w2[r] * w2[c] + (0.05 if r == c else 0.0)
    v1 = [math.sin(0.11 * (j + 1) + 0.3) for j in range(N)]
    v2 = [math.cos(0.23 * (j + 1) - 0.2) for j in range(N)]
    return W, v1, v2


def build_model_A():
    n = 40
    N = 4
    t = [-1.0 + 2.0 * (i + 0.5) / 40.0 for i in range(n)]
    resp = [
        float(max(0, math.floor(math.exp(0.4 + 0.5 * t[i]) * (1.0 + 0.6 * math.sin(7 * i + 1)))))
        for i in range(n)
    ]
    y = [0.2, 0.4, -0.3, 0.25]

    def in_mask(r, c):
        return True

    W, v1, v2 = make_W_and_v(N, in_mask)

    y_syms = sp.symbols("y0 y1 y2 y3")
    tt, yy = sp.symbols("tt yy")
    x0 = y_syms[0]
    x1, x2, x3 = pacf_ar_inverse(y_syms[1:])
    x_syms = [x0, x1, x2, x3]
    design_syms = [sp.Integer(1), tt, tt**2 - sp.Rational(1, 3), sp.sin(3 * tt)]
    eta = sum(d * x for d, x in zip(design_syms, x_syms))
    term = sp.exp(eta) - yy * eta

    unit_coords = [(0, 1, 2, 3) for _ in range(n)]
    return {
        "name": "A",
        "n": n,
        "N": N,
        "t": t,
        "resp": resp,
        "group": None,
        "y": y,
        "W": W,
        "v1": v1,
        "v2": v2,
        "in_mask": in_mask,
        "y_syms": y_syms,
        "tt": tt,
        "yy": yy,
        "x_syms": x_syms,
        "design_syms": design_syms,
        "eta": eta,
        "term": term,
        "unit_coords": unit_coords,
    }


def build_model_B():
    n = 48
    N = 9
    group = [i % 4 for i in range(n)]
    t = [-1.0 + 2.0 * (i + 0.5) / 48.0 for i in range(n)]
    resp = [
        float(max(0, math.floor(math.exp(0.3 + 0.4 * t[i]) * (1.0 + 0.5 * math.cos(5 * i + 0.3)))))
        for i in range(n)
    ]
    y = [0.0] * N
    y[0] = 0.1
    for g in range(4):
        y[1 + 2 * g] = 0.3 + 0.1 * g
        y[2 + 2 * g] = -0.2 + 0.05 * g

    def in_mask(r, c):
        if r == c or r == 0 or c == 0:
            return True
        return (r - 1) // 2 == (c - 1) // 2

    W, v1, v2 = make_W_and_v(N, in_mask)

    y_syms = sp.symbols("y0 ya yb")
    tt, yy = sp.symbols("tt yy")
    x0 = y_syms[0]
    xa, xb = pacf_ar_inverse(y_syms[1:])
    x_syms = [x0, xa, xb]
    design_syms = [sp.Integer(1), sp.Integer(1), tt]
    eta = x0 + xa + tt * xb
    term = sp.exp(eta) - yy * eta

    unit_coords = [(0, 1 + 2 * group[i], 2 + 2 * group[i]) for i in range(n)]
    return {
        "name": "B",
        "n": n,
        "N": N,
        "t": t,
        "resp": resp,
        "group": group,
        "y": y,
        "W": W,
        "v1": v1,
        "v2": v2,
        "in_mask": in_mask,
        "y_syms": y_syms,
        "tt": tt,
        "yy": yy,
        "x_syms": x_syms,
        "design_syms": design_syms,
        "eta": eta,
        "term": term,
        "unit_coords": unit_coords,
    }


def compute_model(spec):
    N = spec["N"]
    n = spec["n"]
    y_syms = spec["y_syms"]
    m = len(y_syms)
    tt = spec["tt"]
    yy = spec["yy"]
    args = tuple(y_syms) + (tt, yy)

    # Differentiate incrementally by order over sorted multi-indices in 0..m-1
    deriv_exprs = {(): spec["term"]}
    for order in range(1, 5):
        for idx in itertools.combinations_with_replacement(range(m), order):
            prev = deriv_exprs[idx[:-1]]
            deriv_exprs[idx] = sp.diff(prev, y_syms[idx[-1]])

    deriv_funcs = {idx: sp.lambdify(args, expr, modules="mpmath") for idx, expr in deriv_exprs.items()}

    # For expected information: eta, design entries, and local Jacobian J = dx/dy
    eta_func = sp.lambdify(tuple(y_syms) + (tt,), spec["eta"], modules="mpmath")
    design_funcs = [sp.lambdify((tt,), d, modules="mpmath") for d in spec["design_syms"]]
    J_mat = sp.Matrix(spec["x_syms"]).jacobian(sp.Matrix(y_syms))
    J_funcs = [
        [sp.lambdify(tuple(y_syms), J_mat[a, b], modules="mpmath") for b in range(m)]
        for a in range(m)
    ]

    y_mp = [mp.mpf(v) for v in spec["y"]]
    W_mp = [[mp.mpf(spec["W"][r][c]) for c in range(N)] for r in range(N)]
    v1_mp = [mp.mpf(v) for v in spec["v1"]]
    v2_mp = [mp.mpf(v) for v in spec["v2"]]

    val = mp.mpf(0)
    g = [mp.mpf(0) for _ in range(N)]
    H = [[mp.mpf(0) for _ in range(N)] for _ in range(N)]
    D3 = [[[mp.mpf(0) for _ in range(N)] for _ in range(N)] for _ in range(N)]
    D4 = [[[[mp.mpf(0) for _ in range(N)] for _ in range(N)] for _ in range(N)] for _ in range(N)]
    Ix = [[mp.mpf(0) for _ in range(N)] for _ in range(N)]
    J_full = [[mp.mpf(0) for _ in range(N)] for _ in range(N)]

    for i in range(n):
        coords = spec["unit_coords"][i]
        ti = mp.mpf(spec["t"][i])
        yi = mp.mpf(spec["resp"][i])
        yl = tuple(y_mp[c] for c in coords)
        call_args = yl + (ti, yi)

        val += deriv_funcs[()](*call_args) + mp.loggamma(yi + mp.mpf(1))

        for a in range(m):
            g[coords[a]] += deriv_funcs[(a,)](*call_args)

        for a, b in itertools.combinations_with_replacement(range(m), 2):
            v = deriv_funcs[(a, b)](*call_args)
            ca, cb = coords[a], coords[b]
            H[ca][cb] += v
            if ca != cb:
                H[cb][ca] += v

        for idx in itertools.combinations_with_replacement(range(m), 3):
            v = deriv_funcs[idx](*call_args)
            gidx = tuple(coords[a] for a in idx)
            for p in set(itertools.permutations(gidx)):
                D3[p[0]][p[1]][p[2]] += v

        for idx in itertools.combinations_with_replacement(range(m), 4):
            v = deriv_funcs[idx](*call_args)
            gidx = tuple(coords[a] for a in idx)
            for p in set(itertools.permutations(gidx)):
                D4[p[0]][p[1]][p[2]][p[3]] += v

        # Expected information in x: sum_i exp(eta_i) X_i X_i'
        w_exp = mp.exp(eta_func(*(yl + (ti,))))
        Xi = [fn(ti) for fn in design_funcs]
        for a in range(m):
            ca = coords[a]
            for b in range(m):
                Ix[ca][coords[b]] += w_exp * Xi[a] * Xi[b]

        # Fill J_full (identical across units sharing the same coords)
        for a in range(m):
            ca = coords[a]
            for b in range(m):
                J_full[ca][coords[b]] = J_funcs[a][b](*yl)

    # Assert off-mask entries are zero to 1e-50 where cross-group entries must vanish
    in_mask = spec["in_mask"]
    tol_zero = mp.mpf("1e-50")
    for r in range(N):
        for c in range(N):
            if not in_mask(r, c):
                assert abs(H[r][c]) <= tol_zero, "non-zero off-mask H[%d,%d] = %s" % (r, c, H[r][c])
                for t_idx in range(N):
                    assert abs(D3[r][c][t_idx]) <= tol_zero, "non-zero off-mask D3[%d,%d,%d]" % (r, c, t_idx)
                    for u_idx in range(N):
                        assert abs(D4[r][c][t_idx][u_idx]) <= tol_zero, "non-zero off-mask D4"

    # Expected information in y: I_y = J' I_x J
    IxJ = [[sum(Ix[i][k] * J_full[k][j] for k in range(N)) for j in range(N)] for i in range(N)]
    Hexp = [[sum(J_full[k][i] * IxJ[k][j] for k in range(N)) for j in range(N)] for i in range(N)]

    # Outer contractions
    tau = [
        sum(W_mp[r][s] * D3[r][s][i] for r in range(N) for s in range(N))
        for i in range(N)
    ]
    T1 = [
        [sum(D3[i][j][c] * v1_mp[c] for c in range(N)) for j in range(N)]
        for i in range(N)
    ]
    T2 = [
        [sum(D3[i][j][c] * v2_mp[c] for c in range(N)) for j in range(N)]
        for i in range(N)
    ]

    def contract_TT(va, vb):
        return [
            sum(D3[i][r][s] * va[r] * vb[s] for r in range(N) for s in range(N))
            for i in range(N)
        ]

    def contract_q(va, vb):
        total = mp.mpf(0)
        for r in range(N):
            for s in range(N):
                wrs = W_mp[r][s]
                if wrs == 0:
                    continue
                inner = mp.mpf(0)
                for t_idx in range(N):
                    vt = va[t_idx]
                    for u_idx in range(N):
                        inner += D4[r][s][t_idx][u_idx] * vt * vb[u_idx]
                total += wrs * inner
        return total

    T11 = contract_TT(v1_mp, v1_mp)
    T12 = contract_TT(v1_mp, v2_mp)
    T22 = contract_TT(v2_mp, v2_mp)
    q11 = contract_q(v1_mp, v1_mp)
    q12 = contract_q(v1_mp, v2_mp)
    q22 = contract_q(v2_mp, v2_mp)

    rows = []
    rows.append(("value", 0, 0, val))
    for i in range(N):
        rows.append(("g", i, 0, g[i]))
    for i in range(N):
        for j in range(i + 1):
            if in_mask(i, j):
                rows.append(("H", i, j, H[i][j]))
    for i in range(N):
        for j in range(i + 1):
            if in_mask(i, j):
                rows.append(("Hexp", i, j, Hexp[i][j]))
    for i in range(N):
        rows.append(("tau", i, 0, tau[i]))
    for i in range(N):
        for j in range(i + 1):
            if in_mask(i, j):
                rows.append(("T1", i, j, T1[i][j]))
    for i in range(N):
        for j in range(i + 1):
            if in_mask(i, j):
                rows.append(("T2", i, j, T2[i][j]))
    for kind, vec in (("T11", T11), ("T12", T12), ("T22", T22)):
        for i in range(N):
            rows.append((kind, i, 0, vec[i]))
    rows.append(("q11", 0, 0, q11))
    rows.append(("q12", 0, 0, q12))
    rows.append(("q22", 0, 0, q22))
    return rows


def main():
    print("SymPy %s, mpmath %s" % (sp.__version__, mp.__version__))
    out_dir = os.path.join(os.path.dirname(__file__), "..", "..", "tests", "data", "reference")
    os.makedirs(out_dir, exist_ok=True)
    data_path = os.path.join(out_dir, "engine_coordinate_chart_data.csv")
    ref_path = os.path.join(out_dir, "engine_coordinate_chart.csv")

    specs = [build_model_A(), build_model_B()]

    with open(data_path, "w", newline="\n") as df:
        df.write("model,kind,i,j,value\n")
        for spec in specs:
            name = spec["name"]
            N = spec["N"]
            n = spec["n"]
            in_mask = spec["in_mask"]
            for i, val in enumerate(spec["y"]):
                df.write("%s,y,%d,0,%s\n" % (name, i, float(val).hex()))
            for i, val in enumerate(spec["t"]):
                df.write("%s,unit,%d,0,%s\n" % (name, i, float(val).hex()))
            for i, val in enumerate(spec["resp"]):
                df.write("%s,resp,%d,0,%s\n" % (name, i, float(val).hex()))
            if spec["group"] is not None:
                for i, val in enumerate(spec["group"]):
                    df.write("%s,group,%d,0,%s\n" % (name, i, float(val).hex()))
            for i in range(N):
                for j in range(i + 1):
                    if in_mask(i, j):
                        df.write("%s,W,%d,%d,%s\n" % (name, i, j, float(spec["W"][i][j]).hex()))
            for i, val in enumerate(spec["v1"]):
                df.write("%s,v1,%d,0,%s\n" % (name, i, float(val).hex()))
            for i, val in enumerate(spec["v2"]):
                df.write("%s,v2,%d,0,%s\n" % (name, i, float(val).hex()))

    with open(ref_path, "w", newline="\n") as rf:
        rf.write("model,kind,i,j,hi,lo\n")
        for spec in specs:
            t0 = time.perf_counter()
            rows = compute_model(spec)
            for kind, i, j, val in rows:
                hi, lo = split(val)
                rf.write("%s,%s,%d,%d,%s,%s\n" % (spec["name"], kind, i, j, hi.hex(), lo.hex()))
            elapsed = time.perf_counter() - t0
            print("model %s: %d values written in %.2f s" % (spec["name"], len(rows), elapsed))


if __name__ == "__main__":
    main()
