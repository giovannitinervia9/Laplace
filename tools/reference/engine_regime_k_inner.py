"""Reference of the inner objective of K-state Poisson hidden Markov models (K = 3, 4), from the definition.

Model: series s = 0 .. S-1 of T points; hidden states S_t in {0 .. K-1}, a chain whose rows are softmax with the
diagonal (stay) entry as reference, gamma_jm = log(Gamma_jj / Gamma_jm) for m != j (row-major, diagonal skipped),
a uniform initial law; emissions y_t ~ Poisson(mu_k,t) with
  K = 3: log mu_k,t = b_k0 + b_k1 x_t + r_s, coordinates (b00, b01, b10, b11, b20, b21, gamma (6), r_0 .. r_{S-1});
  K = 4: log mu_k,t = b_k + r_s,             coordinates (b0, b1, b2, b3, gamma (12), r_0 .. r_{S-1}).
F(x) = -sum_s log L_s, with L_s the sum over all K^T state paths of the joint probability (the definition), checked
against the forward recursion; the gradient and Hessian of F by mpmath's differences (mp.diff) of the forward
recursion at 40 and 60 digits.

Writes tests/data/reference/engine_regime_k<K>_inner_data.csv (series, t, x, y; NumPy default_rng(43 + K)) and
engine_regime_k<K>_inner.csv (kind, i, j, hi, lo: kind x the point, F the value, g the gradient, H the lower
triangle). Run with python -I from the repository root.
"""
import itertools
import os

import mpmath as mp
import numpy as np

CASES = {
    3: dict(S=3, T=8, slope=True, b=[(0.2, 0.3), (1.2, 0.3), (2.0, -0.2)], gamma=[2.0, 2.5, 1.8, 2.0, 2.2, 1.6],
            tau=0.3, x0_b=[0.1, 0.25, 1.1, 0.35, 1.9, -0.1], x0_gamma=[1.8, 2.4, 1.7, 2.1, 2.0, 1.5],
            x0_r=[0.1, -0.2, 0.05]),
    4: dict(S=3, T=6, slope=False, b=[0.0, 0.9, 1.7, 2.4], gamma=[2.0, 2.5, 2.8, 1.8, 2.0, 2.4, 2.2, 1.6, 2.0,
                                                                  2.6, 2.1, 1.7],
            tau=0.3, x0_b=[0.1, 0.8, 1.8, 2.3], x0_gamma=[1.9, 2.4, 2.7, 1.7, 2.1, 2.3, 2.1, 1.7, 1.9, 2.5, 2.0, 1.8],
            x0_r=[0.1, -0.2, 0.05]),
}


def transition(K, gam, exp, one):
    G = []
    for j in range(K):
        a = [one * 0 if m == j else -gam[j * (K - 1) + (m if m < j else m - 1)] for m in range(K)]
        e = [exp(v) for v in a]
        tot = sum(e)
        G.append([v / tot for v in e])
    return G


def simulate(K, c):
    rng = np.random.default_rng(43 + K)
    r = rng.normal(0.0, c["tau"], c["S"])
    G = np.array(transition(K, c["gamma"], np.exp, 1.0))
    rows = []
    for s in range(c["S"]):
        k = int(rng.integers(0, K))
        for t in range(c["T"]):
            if t > 0:
                k = int(rng.choice(K, p=G[k]))
            x = float(rng.normal())
            eta = (c["b"][k][0] + c["b"][k][1] * x) if c["slope"] else c["b"][k]
            y = int(rng.poisson(np.exp(eta + r[s])))
            rows.append((s, t, x, y))
    return rows


def log_poisson(y, mu):
    return y * mp.log(mu) - mu - mp.loggamma(y + 1)


def unpack(K, c, x):
    nb = 2 * K if c["slope"] else K
    b, gam, r = x[:nb], x[nb:nb + K * (K - 1)], x[nb + K * (K - 1):]
    return b, gam, r


def emissions(K, c, x, data):
    b, _, r = unpack(K, c, x)
    out = []
    for s, t, xx, y in data:
        etas = [(b[2 * k] + b[2 * k + 1] * xx) if c["slope"] else b[k] for k in range(K)]
        out.append([log_poisson(y, mp.exp(e + r[s])) for e in etas])
    return out


def objective_paths(K, c, x, data):
    _, gam, _ = unpack(K, c, x)
    G = transition(K, gam, mp.exp, mp.mpf(1))
    lg = [[mp.log(v) for v in row] for row in G]
    em = emissions(K, c, x, data)
    T = c["T"]
    F = mp.mpf(0)
    for s in range(c["S"]):
        e = em[s * T:(s + 1) * T]
        terms = []
        for path in itertools.product(range(K), repeat=T):
            a = -mp.log(K) + e[0][path[0]]
            for t in range(1, T):
                a += lg[path[t - 1]][path[t]] + e[t][path[t]]
            terms.append(a)
        m = max(terms)
        F -= m + mp.log(mp.fsum(mp.exp(a - m) for a in terms))
    return F


def objective_forward(K, c, x, data):
    _, gam, _ = unpack(K, c, x)
    G = transition(K, gam, mp.exp, mp.mpf(1))
    em = emissions(K, c, x, data)
    T = c["T"]
    F = mp.mpf(0)
    for s in range(c["S"]):
        e = em[s * T:(s + 1) * T]
        pred = [mp.mpf(1) / K] * K
        for t in range(T):
            joint = [pred[k] * mp.exp(e[t][k]) for k in range(K)]
            ct = mp.fsum(joint)
            F -= mp.log(ct)
            filt = [v / ct for v in joint]
            pred = [mp.fsum(filt[j] * G[j][k] for j in range(K)) for k in range(K)]
    return F


def split(x):
    hi = float(x)
    return hi, float(x - mp.mpf(hi))


def main():
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ref = os.path.join(root, "tests", "data", "reference")
    for K, c in CASES.items():
        data = simulate(K, c)
        with open(os.path.join(ref, f"engine_regime_k{K}_inner_data.csv"), "w", newline="\n") as fh:
            fh.write("series,t,x,y\n")
            for s, t, x, y in data:
                fh.write(f"{s},{t},{x.hex()},{y}\n")
        x0 = c["x0_b"] + c["x0_gamma"] + c["x0_r"]
        N = len(x0)
        out = [("x", i, -1, float(v), 0.0) for i, v in enumerate(x0)]
        for dps in (40, 60):
            mp.mp.dps = dps
            cx = [mp.mpf(v) for v in x0]
            Fp, Ff = objective_paths(K, c, cx, data), objective_forward(K, c, cx, data)
            f = lambda *v: objective_forward(K, c, list(v), data)
            g = [mp.diff(f, cx, tuple(1 if k == i else 0 for k in range(N))) for i in range(N)]
            H = {(i, j): mp.diff(f, cx, tuple((k == i) + (k == j) for k in range(N)))
                 for i in range(N) for j in range(i + 1)}
            print(f"K {K} dps {dps}: F paths - forward {mp.nstr(Fp - Ff, 3)}, F {mp.nstr(Fp, 20)}", flush=True)
            if dps == 40:
                F40, g40, H40 = Fp, g, H
        print(f"K {K} 40 vs 60 digits: F", mp.nstr(abs(Fp - F40), 3), "g",
              mp.nstr(max(abs(a - b) for a, b in zip(g, g40)), 3), "H",
              mp.nstr(max(abs(H[k] - H40[k]) for k in H), 3), flush=True)
        out.append(("F", -1, -1) + split(Fp))
        out += [("g", i, -1) + split(v) for i, v in enumerate(g)]
        out += [("H", i, j) + split(H[(i, j)]) for i in range(N) for j in range(i + 1)]
        with open(os.path.join(ref, f"engine_regime_k{K}_inner.csv"), "w", newline="\n") as fh:
            fh.write("kind,i,j,hi,lo\n")
            for k, i, j, hi, lo in out:
                fh.write(f"{k},{i},{j},{hi.hex()},{lo.hex()}\n")


if __name__ == "__main__":
    main()
