"""Effective degrees of freedom of a Gaussian or Poisson model with a group Euclidean norm penalty, with mpmath at 60
digits. Minimizes -log-likelihood(b) + tau * sum_g |b_g| on 14 rows with a constant at column 0 and 6 predictors
grouped as (1, 2, 3), (4, 5), (6). On the active set A (constant and non-zero groups), with W = 1 (gaussian) or mu
(poisson), H = X'WX and P_g = tau / |b_g| (I - b_g b_g' / |b_g|^2), df = trace((H_AA + P_AA)^-1 H_AA), checked
against the divergence sum_i d mu_i / d y_i by central differences of refits on A.

Usage (from the repository root):  python -I tools/reference/model_group_degrees.py

Writes tests/data/reference/model_group_degrees.csv (LF line endings, hexadecimal doubles):
    x,<14 x 6 entries without the constant, by rows>
    y,gaussian,<14 values>
    y,poisson,<14 values>
    fit,<law>,<tau>,<df>,<7 coefficients>
"""

import random
from pathlib import Path

import mpmath as mp

OUT = Path(__file__).resolve().parents[2] / "tests" / "data" / "reference" / "model_group_degrees.csv"
mp.mp.dps = 60
N, GROUPS = 14, ((1, 2, 3), (4, 5), (6,))
TAUS = {"gaussian": (0.5, 1.5, 3.0, 6.0, 9.0), "poisson": (0.5, 2.0, 4.0, 7.0)}


def prox_grad(X_f, y_f, tau, law):
    """Proximal gradient in Python floats to find the active groups and a starting point."""
    p = len(X_f[0])
    L = sum(v * v for row in X_f for v in row) * (1.0 if law == "gaussian" else 8.0)
    b = [0.0] * p
    for _ in range(400000):
        grad = [0.0] * p
        for row, yi in zip(X_f, y_f):
            eta = sum(row[j] * b[j] for j in range(p))
            r = (eta if law == "gaussian" else mp.fp.exp(eta)) - yi
            for j in range(p):
                grad[j] += row[j] * r
        v = [b[j] - grad[j] / L for j in range(p)]
        for g in GROUPS:
            nv = sum(v[j] * v[j] for j in g) ** 0.5
            scale = 0.0 if nv <= tau / L else 1.0 - tau / (L * nv)
            for j in g:
                v[j] = 0.0 if scale == 0.0 else v[j] * scale
        if max(abs(v[j] - b[j]) for j in range(p)) < 1e-14:
            return v
        b = v
    raise RuntimeError(f"proximal gradient did not converge for {law} tau={tau}")


def system(X, y, b, active, A, tau, law):
    """Fitted means, Hessian, penalty Hessian and score on the active set A."""
    n, m = X.rows, len(A)
    eta = X * b
    mu = eta if law == "gaussian" else mp.matrix([mp.exp(t) for t in eta])
    w = [mp.mpf(1)] * n if law == "gaussian" else list(mu)
    s_A, H_AA, P_AA = mp.matrix(m, 1), mp.matrix(m, m), mp.zeros(m, m)
    for a, ca in enumerate(A):
        s_A[a] = sum(X[i, ca] * (y[i] - mu[i]) for i in range(n))
        for c in range(a, m):
            H_AA[a, c] = H_AA[c, a] = sum(X[i, ca] * w[i] * X[i, A[c]] for i in range(n))
    pos = {col: idx for idx, col in enumerate(A)}
    for g in active:
        r = mp.sqrt(sum(b[j] ** 2 for j in g))
        for i in g:
            s_A[pos[i]] -= tau * b[i] / r
            for j in g:
                P_AA[pos[i], pos[j]] = tau / r * ((1 if i == j else 0) - b[i] * b[j] / (r * r))
    return mu, H_AA, P_AA, s_A


def newton(X, y, active, A, tau, law, start):
    """Newton refinement on the active set A in mpmath."""
    b = start.copy()
    for _ in range(30):
        _, H_AA, P_AA, s_A = system(X, y, b, active, A, tau, law)
        d = mp.lu_solve(H_AA + P_AA, s_A)
        for idx, col in enumerate(A):
            b[col] += d[idx]
        if max(abs(t) for t in d) < mp.mpf("1e-50"):
            mu, H_AA, P_AA, _ = system(X, y, b, active, A, tau, law)
            return b, mu, H_AA, P_AA
    raise RuntimeError(f"Newton did not converge for {law} tau={tau}")


def main():
    random.seed(4)
    x_cols = [[random.randint(-2000, 2000) / 1024 for _ in range(6)] for _ in range(N)]
    X_f = [[1.0] + row for row in x_cols]
    X = mp.matrix([[mp.mpf(v) for v in row] for row in X_f])
    y_data = {
        "gaussian": [r[1] / 2 - 5 * r[2] / 8 + r[4] / 4 + random.randint(-2000, 2000) / 4096 for r in X_f],
        "poisson": [float(random.randint(0, 5)) for _ in range(N)],
    }
    lines = ([["x"] + [v.hex() for row in x_cols for v in row]]
             + [["y", law] + [v.hex() for v in y_data[law]] for law in ("gaussian", "poisson")])
    h = mp.mpf("1e-15")
    for law in ("gaussian", "poisson"):
        y_f, y = y_data[law], mp.matrix([mp.mpf(v) for v in y_data[law]])
        for tau in TAUS[law]:
            tau_mp = mp.mpf(tau)
            b0 = prox_grad(X_f, y_f, tau, law)
            active = [g for g in GROUPS if any(b0[j] != 0.0 for j in g)]
            A = [0] + [j for g in active for j in g]
            b, mu, H_AA, P_AA = newton(X, y, active, A, tau_mp, law, mp.matrix([mp.mpf(v) for v in b0]))
            for g in (g for g in GROUPS if g not in active):
                ng = mp.sqrt(sum(sum(X[i, j] * (y[i] - mu[i]) for i in range(N)) ** 2 for j in g))
                if not (ng < tau_mp):
                    raise RuntimeError(f"zero group {g} violates optimality for {law} tau={tau}: {ng}")
            M = (H_AA + P_AA) ** -1 * H_AA
            df, div = sum(M[i, i] for i in range(len(A))), mp.mpf(0)
            for i in range(N):
                zp, zm = y.copy(), y.copy()
                zp[i], zm[i] = zp[i] + h, zm[i] - h
                div += (newton(X, zp, active, A, tau_mp, law, b)[1][i]
                        - newton(X, zm, active, A, tau_mp, law, b)[1][i]) / (2 * h)
            diff = df - div
            if abs(diff) > mp.mpf("1e-25"):
                raise RuntimeError(f"df check failed for {law} tau={tau}: diff={diff}")
            norms = [float(mp.sqrt(sum(b[j] ** 2 for j in g))) for g in GROUPS]
            print(law, tau, "norms", norms, "df", mp.nstr(df, 17), "diff", mp.nstr(diff, 3), flush=True)
            lines.append(["fit", law, float(tau).hex(), float(df).hex()] + [float(v).hex() for v in b])
    OUT.write_text("\n".join(",".join(row) for row in lines) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
