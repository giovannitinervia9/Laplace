"""Reference values of the exact marginal negative log-likelihood V(u), its gradient g,
and its Hessian H for a Gaussian linear mixed model whose random-effect standard deviation
and correlation depend on an explanatory variable w_g of the group.

Usage (from the repository root):  python -I tools/reference/engine_penalty_design.py

File tests/data/reference/engine_penalty_design.csv:
    point,field,values...
with fields y, w, u, V, g, H (upper triangle, a <= b, by rows), formatted as %.17g.
"""
import math
from pathlib import Path

import mpmath
import numpy as np

OUT = Path(__file__).resolve().parents[2] / "tests" / "data" / "reference" / "engine_penalty_design.csv"

X_GROUP = (-1.0, -0.2, 0.4, 1.0)
W_GROUP = (0.0, 0.5, 1.0, 0.5, -0.8, 1.7)
POINTS = (
    ("centre", (-0.7, 0.5, -0.5, 0.2, 0.4, 1.0)),
    ("far", (0.3, -0.6, -1.5, -0.8, 0.9, 0.7)),
)


def simulate_y():
    rng = np.random.default_rng(20261223)
    a0, a1, s2, c0, c1, b0 = POINTS[0][1]
    sd2 = math.exp(s2)
    y = []
    for wg in W_GROUP:
        sd1 = math.exp(a0 + a1 * wg)
        rho = math.tanh(c0 + c1 * wg)
        cov = np.array([[sd1 * sd1, rho * sd1 * sd2], [rho * sd1 * sd2, sd2 * sd2]])
        e1, e2 = rng.multivariate_normal([0.0, 0.0], cov)
        for xi in X_GROUP:
            yi = b0 + e1 + e2 * xi + rng.normal(0.0, 1.0)
            y.append(round(float(yi), 3))
    return y


def eval_V(u, y_groups, x_mp, w_mp):
    a0, a1, s2, c0, c1, b0 = u
    sd2 = mpmath.exp(s2)
    s22 = sd2 * sd2
    r_len = len(x_mp)
    log2pi = mpmath.log(2 * mpmath.pi)
    total = mpmath.mpf(0)

    for g, yg in enumerate(y_groups):
        sd1 = mpmath.exp(a0 + a1 * w_mp[g])
        rho = mpmath.tanh(c0 + c1 * w_mp[g])
        s11 = sd1 * sd1
        s12 = rho * sd1 * sd2

        Sigma = mpmath.matrix(r_len, r_len)
        for i in range(r_len):
            xi = x_mp[i]
            for j in range(r_len):
                xj = x_mp[j]
                val = s11 + s12 * (xi + xj) + s22 * xi * xj
                if i == j:
                    val += 1
                Sigma[i, j] = val

        L = mpmath.cholesky(Sigma)
        logdet = mpmath.mpf(0)
        for i in range(r_len):
            logdet += 2 * mpmath.log(L[i, i])

        r = mpmath.matrix([yg[i] - b0 for i in range(r_len)])
        sol = mpmath.cholesky_solve(Sigma, r)
        quad = mpmath.mpf(0)
        for i in range(r_len):
            quad += r[i] * sol[i]

        total += (r_len * log2pi + logdet + quad) / 2
    return total


def fmt(values):
    return ",".join(f"{float(v):.17g}" for v in values)


def main():
    y_all = simulate_y()
    r_len = len(X_GROUP)
    n_groups = len(W_GROUP)

    rows = []
    with mpmath.workdps(60):
        x_mp = [mpmath.mpf(v) for v in X_GROUP]
        w_mp = [mpmath.mpf(v) for v in W_GROUP]
        y_groups = [[mpmath.mpf(y_all[g * r_len + i]) for i in range(r_len)] for g in range(n_groups)]

        h1 = mpmath.mpf("1e-15")
        h2 = mpmath.mpf("1e-12")

        for name, u_f in POINTS:
            u0 = [mpmath.mpf(v) for v in u_f]
            A = len(u0)
            V0 = eval_V(u0, y_groups, x_mp, w_mp)

            g_vec = []
            for a in range(A):
                up = list(u0)
                um = list(u0)
                up[a] += h1
                um[a] -= h1
                g_vec.append((eval_V(up, y_groups, x_mp, w_mp) - eval_V(um, y_groups, x_mp, w_mp)) / (2 * h1))

            Vp1 = []
            Vm1 = []
            for a in range(A):
                up = list(u0)
                um = list(u0)
                up[a] += h2
                um[a] -= h2
                Vp1.append(eval_V(up, y_groups, x_mp, w_mp))
                Vm1.append(eval_V(um, y_groups, x_mp, w_mp))

            H_upper = []
            for a in range(A):
                for b in range(a, A):
                    if a == b:
                        val = (Vp1[a] - 2 * V0 + Vm1[a]) / (h2 * h2)
                    else:
                        upp = list(u0)
                        upm = list(u0)
                        ump = list(u0)
                        umm = list(u0)
                        upp[a] += h2
                        upp[b] += h2
                        upm[a] += h2
                        upm[b] -= h2
                        ump[a] -= h2
                        ump[b] += h2
                        umm[a] -= h2
                        umm[b] -= h2
                        vpp = eval_V(upp, y_groups, x_mp, w_mp)
                        vpm = eval_V(upm, y_groups, x_mp, w_mp)
                        vmp = eval_V(ump, y_groups, x_mp, w_mp)
                        vmm = eval_V(umm, y_groups, x_mp, w_mp)
                        val = (vpp - vpm - vmp + vmm) / (4 * h2 * h2)
                    H_upper.append(val)

            rows.append(f"{name},y," + fmt(y_all))
            rows.append(f"{name},w," + fmt(W_GROUP))
            rows.append(f"{name},u," + fmt(u_f))
            rows.append(f"{name},V," + fmt([V0]))
            rows.append(f"{name},g," + fmt(g_vec))
            rows.append(f"{name},H," + fmt(H_upper))
            print(f"{name}: V={float(V0):.12f}", flush=True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8", newline="\n") as f:
        f.write("point,field,values\n")
        for line in rows:
            f.write(line + "\n")
    print(f"wrote {len(rows)} rows to {OUT}", flush=True)


if __name__ == "__main__":
    main()
