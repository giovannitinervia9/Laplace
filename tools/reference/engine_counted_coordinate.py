"""Reference values of the marginal criterion with a held coordinate that its determinant counts.

Written with mpmath from the definition: the coordinates of I (two coefficients and four group effects)
minimize F = -log-likelihood - log prior, the counted coordinate d stays at 0, and
    V = F + log det H_DD / 2 - |D| log(2 pi) / 2,   D = I and d.
Gradient and Hessian of V are numerical derivatives of V at 50 digits, the mode found again at each point.

    python -I tools/reference/engine_counted_coordinate.py
"""
import math
import os

import mpmath as mp

mp.mp.dps = 50
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tests", "data", "reference")
N, G = 24, 4
EFFECT = (0.5, -0.4, 0.2, -0.3)

t = [round(-1.15 + 0.1 * j, 2) for j in range(N)]
c = [0.7 if 8 <= j <= 11 else 0.0 for j in range(N)]
y = [[0.3 + 0.8 * t[j] + EFFECT[j % G] + 0.4 * math.sin(3.0 * j) for j in range(N)],
     [float(round(math.exp(0.8 + 0.5 * t[j] + 0.5 * EFFECT[j % G] + 0.3 * math.sin(2.0 * j)))) for j in range(N)]]
# the columns of b0, b1, e_0 .. e_3 and d
X = [[mp.mpf(1), mp.mpf(t[j])] + [mp.mpf(int(j % G == g)) for g in range(G)] + [mp.mpf(c[j])] for j in range(N)]
Q = 2 + G


def terms(model, j, eta, u):
    """-log density of unit j and its first two derivatives in the predictor."""
    yj = mp.mpf(y[model][j])
    if model == 0:
        w = mp.exp(-2 * u[1])
        r = eta - yj
        return w * r * r / 2 + u[1] + mp.log(2 * mp.pi) / 2, w * r, w
    m = mp.exp(eta)
    return m - yj * eta + mp.loggamma(yj + 1), m - yj, m


def evaluate(model, x, u):
    p = mp.exp(-2 * u[0])
    F, g, H = mp.mpf(0), mp.matrix(Q + 1, 1), mp.matrix(Q + 1, Q + 1)
    for j in range(N):
        eta = mp.fsum(X[j][k] * x[k] for k in range(Q))
        f, f1, f2 = terms(model, j, eta, u)
        F += f
        for a in range(Q + 1):
            g[a] += f1 * X[j][a]
            for b in range(Q + 1):
                H[a, b] += f2 * X[j][a] * X[j][b]
    for a in range(2, Q):
        F += p * x[a] ** 2 / 2 + u[0] + mp.log(2 * mp.pi) / 2
        g[a] += p * x[a]
        H[a, a] += p
    return F, g, H


def criterion(model, u, counted=True):
    x = [mp.mpf(0)] * Q
    for _ in range(60):
        F, g, H = evaluate(model, x, u)
        step = mp.lu_solve(H[:Q, :Q], -g[:Q, 0])
        x = [x[a] + step[a] for a in range(Q)]
        if max(abs(s) for s in step) < mp.mpf(10) ** (-45):
            break
    else:
        raise RuntimeError("no mode")
    F, g, H = evaluate(model, x, u)
    q = Q + 1 if counted else Q
    return F + mp.log(mp.det(H[:q, :q])) / 2 - q * mp.log(2 * mp.pi) / 2, H


def main():
    with open(os.path.join(OUT, "engine_counted_coordinate_data.csv"), "w", newline="\n") as f:
        f.write("t,c,y_gaussian,y_poisson\n")
        for j in range(N):
            f.write(f"{t[j]!r},{c[j]!r},{y[0][j]!r},{y[1][j]!r}\n")
    with open(os.path.join(OUT, "engine_counted_coordinate.csv"), "w", newline="\n") as f:
        f.write("model,u1,u2,value,value_not_counted,g1,g2,h11,h12,h22\n")
        for model, u in ((0, (-0.4, -0.3)), (0, (0.2, 0.1)), (1, (-0.4,)), (1, (0.2,))):
            at = tuple(mp.mpf(v) for v in u)
            V, H = criterion(model, at)
            V0, _ = criterion(model, at, False)
            schur = H[Q, Q] - (H[Q, :Q] * mp.lu_solve(H[:Q, :Q], H[:Q, Q]))[0]
            assert abs(V - V0 - mp.log(schur) / 2 + mp.log(2 * mp.pi) / 2) < mp.mpf(10) ** (-30)
            fun = lambda *v: criterion(model, v)[0]
            if model == 0:
                d = [mp.diff(fun, at, k) for k in ((1, 0), (0, 1), (2, 0), (1, 1), (0, 2))]
            else:
                d = [mp.diff(fun, at[0], 1), 0, mp.diff(fun, at[0], 2), 0, 0]
            row = [V, V0] + d
            f.write(f"{model},{u[0]!r},{(u[1] if model == 0 else 0.0)!r}," + ",".join(repr(float(v)) for v in row) + "\n")
            print(model, u, mp.nstr(V, 17), mp.nstr(V - V0, 17))


if __name__ == "__main__":
    main()
