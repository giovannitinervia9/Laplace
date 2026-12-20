"""Reference of the inner objective of a two-state Poisson hidden Markov model, from the definition.

Model: series s = 0 .. S-1 of T points; hidden states S_t in {0, 1}, a symmetric chain with stay probability
sigma(gamma) (Gamma_00 = Gamma_11 = sigma(gamma)), a uniform initial law; emissions
y_t ~ Poisson(mu_k,t), log mu_k,t = b_k0 + b_k1 x_t + r_s. Coordinates x = (b00, b01, b10, b11, gamma, r_0 .. r_{S-1}).
F(x) = -sum_s log L_s, with L_s the sum over all 2^T state paths of the joint probability (the definition), checked
against the forward recursion; the gradient and Hessian of F by mpmath's differences (mp.diff) at 60 digits.

Writes tests/data/reference/engine_regime_inner_data.csv (series, t, x, y; NumPy default_rng(41)) and
engine_regime_inner.csv (kind, i, j, hi, lo: kind x the point, F the value, g the gradient, H the lower triangle).
Run with python -I from the repository root.
"""
import itertools
import os

import mpmath as mp
import numpy as np

S, T = 3, 8
TRUTH = dict(b00=0.2, b01=0.3, b10=1.5, b11=0.3, gamma=1.7, tau=0.3)


def simulate():
    rng = np.random.default_rng(41)
    r = rng.normal(0.0, TRUTH["tau"], S)
    stay = 1.0 / (1.0 + np.exp(-TRUTH["gamma"]))
    rows = []
    for s in range(S):
        k = int(rng.integers(0, 2))
        for t in range(T):
            if t > 0 and rng.random() > stay:
                k = 1 - k
            x = float(rng.normal())
            b0, b1 = (TRUTH["b00"], TRUTH["b01"]) if k == 0 else (TRUTH["b10"], TRUTH["b11"])
            y = int(rng.poisson(np.exp(b0 + b1 * x + r[s])))
            rows.append((s, t, x, y))
    return rows


def log_poisson(y, mu):
    return y * mp.log(mu) - mu - mp.loggamma(y + 1)


def emissions(c, data):
    b00, b01, b10, b11, gamma = c[:5]
    out = []
    for s, t, x, y in data:
        r = c[5 + s]
        out.append((log_poisson(y, mp.exp(b00 + b01 * x + r)), log_poisson(y, mp.exp(b10 + b11 * x + r))))
    return out


def objective_paths(c, data):
    stay = 1 / (1 + mp.exp(-c[4]))
    lg = [[mp.log(stay), mp.log(1 - stay)], [mp.log(1 - stay), mp.log(stay)]]
    em = emissions(c, data)
    F = mp.mpf(0)
    for s in range(S):
        e = em[s * T:(s + 1) * T]
        terms = []
        for path in itertools.product((0, 1), repeat=T):
            a = mp.log(mp.mpf(1) / 2) + e[0][path[0]]
            for t in range(1, T):
                a += lg[path[t - 1]][path[t]] + e[t][path[t]]
            terms.append(a)
        m = max(terms)
        F -= m + mp.log(mp.fsum(mp.exp(a - m) for a in terms))
    return F


def objective_forward(c, data):
    stay = 1 / (1 + mp.exp(-c[4]))
    G = [[stay, 1 - stay], [1 - stay, stay]]
    em = emissions(c, data)
    F = mp.mpf(0)
    for s in range(S):
        e = em[s * T:(s + 1) * T]
        pred = [mp.mpf(1) / 2, mp.mpf(1) / 2]
        for t in range(T):
            joint = [pred[k] * mp.exp(e[t][k]) for k in (0, 1)]
            c_t = joint[0] + joint[1]
            F -= mp.log(c_t)
            filt = [joint[k] / c_t for k in (0, 1)]
            pred = [filt[0] * G[0][k] + filt[1] * G[1][k] for k in (0, 1)]
    return F


def split(x):
    hi = float(x)
    return hi, float(x - mp.mpf(hi))


def main():
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ref = os.path.join(root, "tests", "data", "reference")
    data = simulate()
    with open(os.path.join(ref, "engine_regime_inner_data.csv"), "w", newline="\n") as fh:
        fh.write("series,t,x,y\n")
        for s, t, x, y in data:
            fh.write(f"{s},{t},{x.hex()},{y}\n")
    x0 = [0.1, 0.25, 1.4, 0.35, 1.5, 0.1, -0.2, 0.05]  # a point near the truth, not a stationary point
    N = len(x0)
    out = [("x", i, -1, float(v), 0.0) for i, v in enumerate(x0)]
    for dps in (40, 60):
        mp.mp.dps = dps
        c = [mp.mpf(v) for v in x0]
        Fp, Ff = objective_paths(c, data), objective_forward(c, data)
        f = lambda *v: objective_forward(list(v), data)
        g = [mp.diff(f, c, tuple(1 if k == i else 0 for k in range(N))) for i in range(N)]
        H = {(i, j): mp.diff(f, c, tuple((k == i) + (k == j) for k in range(N))) for i in range(N) for j in range(i + 1)}
        print(f"dps {dps}: F paths - forward {mp.nstr(Fp - Ff, 3)}, F {mp.nstr(Fp, 20)}")
        if dps == 40:
            F40, g40, H40 = Fp, g, H
    print("40 vs 60 digits: F", mp.nstr(abs(Fp - F40), 3), "g", mp.nstr(max(abs(a - b) for a, b in zip(g, g40)), 3),
          "H", mp.nstr(max(abs(H[k] - H40[k]) for k in H), 3))
    out.append(("F", -1, -1) + split(Fp))
    out += [("g", i, -1) + split(v) for i, v in enumerate(g)]
    out += [("H", i, j) + split(H[(i, j)]) for i in range(N) for j in range(i + 1)]
    with open(os.path.join(ref, "engine_regime_inner.csv"), "w", newline="\n") as fh:
        fh.write("kind,i,j,hi,lo\n")
        for k, i, j, hi, lo in out:
            fh.write(f"{k},{i},{j},{hi.hex()},{lo.hex()}\n")


if __name__ == "__main__":
    main()
