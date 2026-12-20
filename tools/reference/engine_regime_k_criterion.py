"""Reference Laplace marginal criterion of a three-state Poisson hidden Markov model (regime step, K = 3).

Model: series s = 0 .. S-1 of T points; hidden states in {0, 1, 2}, a chain whose rows are softmax with the diagonal
(stay) entry as reference and one value gamma for every off-diagonal entry (gamma_jm = log(Gamma_jj / Gamma_jm) =
gamma, so Gamma_jj = 1 / (1 + 2 e^-gamma)), a uniform initial law; emissions y_t ~ Poisson(mu_k,t),
log mu_k,t = b_k + r_s, r_s ~ N(0, tau^2), tau = exp(u). Coordinates x = (b0, b1, b2, gamma, r_0 .. r_{S-1}), N = 8.
Data simulated here (NumPy default_rng(53)), written to tests/data/reference/engine_regime_k_criterion_data.csv
(series, t, x, y; x is 0, unused).

Inner objective F(x; u) = -sum_s log L_s(x) + sum_s (r_s^2 / (2 tau^2) + log tau + log(2 pi) / 2), log L_s by the
forward recursion (engine_regime_k_inner.py checks the recursion against the sum over all state paths). Its
gradient and Hessian by mpmath's differences (mp.diff). Marginal criterion V(u) = F(xhat; u) + (1/2) log det H -
(N/2) log(2 pi), H the Hessian of F at the inner minimum xhat (Newton from X_START). V' and V'' by mp.diff of V.
Evaluated at u0 = log 0.4 at 40 and 60 digits; exits with status 1 if Newton does not converge, H is not positive
definite, or the two precisions differ by more than 1e-20 max(1, |value|).

Writes tests/data/reference/engine_regime_k_criterion.csv (kind,i,hi,lo; kind V, dV, d2V, xhat).
Run with python -I from the repository root; mpmath 1.3.0.
"""
import os
import sys

import mpmath as mp
import numpy as np

K, S, T = 3, 4, 15
N = K + 1 + S
TRUTH = dict(b=[0.0, 1.2, 2.4], gamma=2.5, tau=0.4)
X_START = ("0.1", "1.1", "2.3", "2.0", "0", "0", "0", "0")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REF = os.path.join(ROOT, "tests", "data", "reference")


def simulate():
    rng = np.random.default_rng(53)
    r = rng.normal(0.0, TRUTH["tau"], S)
    e = np.exp(-TRUTH["gamma"])
    G = np.full((K, K), e) + np.eye(K) * (1.0 - e)
    G /= G.sum(axis=1, keepdims=True)
    rows = []
    for s in range(S):
        k = int(rng.integers(0, K))
        for t in range(T):
            if t > 0:
                k = int(rng.choice(K, p=G[k]))
            y = int(rng.poisson(np.exp(TRUTH["b"][k] + r[s])))
            rows.append((s, t, 0.0, y))
    return rows


DATA = simulate()


def log_poisson(y, eta):
    return y * eta - mp.exp(eta) - mp.loggamma(y + 1)


def objective(c, u):
    b, gamma = c[:K], c[K]
    stay = 1 / (1 + (K - 1) * mp.exp(-gamma))
    move = mp.exp(-gamma) * stay
    F = mp.mpf(0)
    for s in range(S):
        r = c[K + 1 + s]
        pred = [mp.mpf(1) / K] * K
        for _, t, x, y in DATA[s * T:(s + 1) * T]:
            joint = [pred[k] * mp.exp(log_poisson(y, b[k] + r)) for k in range(K)]
            ct = mp.fsum(joint)
            F -= mp.log(ct)
            p = [v / ct for v in joint]
            pred = [p[m] * stay + (1 - p[m]) * move for m in range(K)]
        F += r ** 2 / (2 * mp.exp(2 * u)) + u + mp.log(2 * mp.pi) / 2
    return F


def gradient(c, u):
    f = lambda *v: objective(list(v), u)
    return mp.matrix([mp.diff(f, c, tuple(int(k == i) for k in range(N))) for i in range(N)])


def hessian(c, u):
    f = lambda *v: objective(list(v), u)
    H = mp.matrix(N, N)
    for i in range(N):
        for j in range(i + 1):
            H[i, j] = H[j, i] = mp.diff(f, c, tuple((k == i) + (k == j) for k in range(N)))
    return H


def inner(u):
    # Newton with backtracking on F; the last steps are plain Newton steps
    x = [mp.mpf(v) for v in X_START]
    f = objective(x, u)
    for _ in range(100):
        H = hessian(x, u)
        shift = mp.mpf(0)  # H shifted towards the identity while it is not positive definite (away from the mode)
        while True:
            try:
                mp.cholesky(H + shift * mp.eye(N))
                break
            except (ZeroDivisionError, ValueError):
                shift = max(2 * shift, mp.mpf("1e-3"))
        step = mp.lu_solve(H + shift * mp.eye(N), gradient(x, u))
        t = mp.mpf(1)
        while True:
            xn = [x[j] - t * step[j] for j in range(N)]
            fn = objective(xn, u)
            if fn <= f + mp.mpf(10) ** (-(mp.mp.dps - 10)) or t < mp.mpf("1e-12"):
                break
            t /= 2
        x, f = xn, fn
        if shift == 0 and t == 1 and mp.norm(step) < mp.mpf(10) ** (-(mp.mp.dps - 8)):
            break
    else:
        print("no convergence")
        sys.exit(1)
    H = hessian(x, u)
    try:
        mp.cholesky(H)
    except (ZeroDivisionError, ValueError):
        print("H not positive definite")
        sys.exit(1)
    return x, H


def V(u):
    x, H = inner(u)
    return objective(x, u) + mp.log(mp.det(H)) / 2 - N * mp.log(2 * mp.pi) / 2


def at(dps):
    mp.mp.dps = dps + 20
    u0 = mp.log(mp.mpf("0.4"))
    v = V(u0)
    d1 = mp.diff(V, u0, 1)
    d2 = mp.diff(V, u0, 2)
    xh, _ = inner(u0)
    mp.mp.dps = dps
    return [+v], [+d1], [+d2], [+t for t in xh]


def split(v):
    h = float(v)
    return h, float(v - mp.mpf(h))


def main():
    with open(os.path.join(REF, "engine_regime_k_criterion_data.csv"), "w", newline="\n") as fh:
        fh.write("series,t,x,y\n")
        for s, t, x, y in DATA:
            fh.write(f"{s},{t},{x.hex()},{y}\n")
    lo_, hi_ = at(40), at(60)
    worst = mp.mpf(0)
    for a_, b_ in zip(lo_, hi_):
        for p, q in zip(a_, b_):
            worst = max(worst, abs(p - q) / max(1, abs(q)))
    print("40 vs 60 digits:", mp.nstr(worst, 3))
    if worst > mp.mpf("1e-20"):
        print("precisions differ")
        sys.exit(1)
    mp.mp.dps = 60
    with open(os.path.join(REF, "engine_regime_k_criterion.csv"), "w", newline="\n") as fh:
        fh.write("kind,i,hi,lo\n")
        for kind, vals in zip(("V", "dV", "d2V", "xhat"), hi_):
            for i, v in enumerate(vals):
                h, l = split(v)
                fh.write("%s,%d,%s,%s\n" % (kind, i, h.hex(), l.hex()))
    print("V", mp.nstr(hi_[0][0], 20), "dV", mp.nstr(hi_[1][0], 20), "d2V", mp.nstr(hi_[2][0], 20))
    print("xhat", [mp.nstr(t, 8) for t in hi_[3]])


if __name__ == "__main__":
    main()
