"""Reference values of the regime recursion step of a K-state chain (K = 3, 4), from its definition.

The step of a hidden Markov chain of K states, S = K - 1: the predicted law of the current state is
softmax(z_0, .., z_{S-1}, 0); the filtered law is p_k = s_k + prior_k (k < S), p_S = 1 - sum_{k<S} p_k; each
row j of the transition matrix is softmax over m of a_jm, a_jj = 0, a_jm = -gamma_jm (gamma_jm = log(G_jj / G_jm));
the predicted law of the next state is p G; the step is its alr map, Phi_k = log(pred_k / pred_S), k < S.
Written in SymPy from these definitions (not from the C++ factorization through q and the Leibniz recursion of
the softmax partials), differentiated by SymPy, evaluated by mpmath at 50 digits at points stored as doubles.
Inputs w = (z_0 .. z_{S-1}, s_0 .. s_{S-1}, gamma_e), gamma row-major with the diagonal skipped.

Entries: K = 3, every entry of orders 0 to 3 and a fixed sample (seeded) of 120 per output at orders 4 and 5;
K = 4, every entry of orders 0 to 2 and a fixed sample of 80 per output at orders 3, 4 and 5.
Points: (a) overlapping states, (b) a nearly certain state (filtered p_0 = 1 - 1e-12), (c) a column of the
transition matrix whose largest over smallest entry is about 1e6 (Gamma_01 small), (d) the same transition with
state 0 nearly certain, where q_1 is close to the small entry and the bound of the rounding loss is reached.

Writes tests/data/reference/engine_regime_k_step_points.csv (K, point, input j, w_j as a hex double) and
tests/data/reference/engine_regime_k_step.csv (K, point, output k, order, five indices (-1 past the order),
the value as hi, lo hex doubles). Run with python -I from the repository root.
"""
import itertools
import os
import random

import mpmath as mp
import sympy as sp

mp.mp.dps = 50


def softmax(xs):
    e = [sp.exp(x) for x in xs]
    tot = sum(e)
    return [v / tot for v in e]


def build(K):
    S = K - 1
    z = sp.symbols("z0:%d" % S, real=True)
    s = sp.symbols("s0:%d" % S, real=True)
    gs = sp.symbols("g0:%d" % (K * S), real=True)
    prior = softmax(list(z) + [sp.Integer(0)])
    p = [s[k] + prior[k] for k in range(S)]
    p.append(1 - sum(p))
    G = []
    for j in range(K):
        a = []
        for m in range(K):
            a.append(sp.Integer(0) if m == j else -gs[j * S + (m if m < j else m - 1)])
        G.append(softmax(a))
    pred = [sum(p[j] * G[j][k] for j in range(K)) for k in range(K)]
    phi = [sp.log(pred[k]) - sp.log(pred[S]) for k in range(S)]
    return list(z) + list(s) + list(gs), phi


def point(K, zz, pp, gam):
    """Inputs as doubles: z, s = p - prior(z) (formed at 50 digits, then rounded), gamma."""
    S = K - 1
    zm = [mp.mpf(v) for v in zz] + [mp.mpf(0)]
    mx = max(zm)
    e = [mp.exp(v - mx) for v in zm]
    tot = sum(e)
    prior = [v / tot for v in e]
    s = [float(mp.mpf(pp[k]) - prior[k]) for k in range(S)]
    return [float(v) for v in zz] + s + [float(v) for v in gam]


def points(K):
    if K == 3:
        # gamma = (g_01, g_02, g_10, g_12, g_20, g_21)
        return [point(3, (0.4, -0.3), (0.5, 0.3), (1.5, 2.0, 1.0, 1.8, 2.5, 1.2)),
                point(3, (3.0, -1.0), (1 - 1e-12, 4e-13), (2.0, 2.5, 1.5, 2.0, 1.0, 3.0)),
                point(3, (0.2, 0.1), (0.3, 0.4), (14.0, 1.0, 0.5, 1.0, 0.5, 1.0)),
                point(3, (3.0, -1.0), (1 - 1e-12, 4e-13), (14.0, 1.0, 0.5, 1.0, 0.5, 1.0))]
    # K = 4: gamma = (g_01, g_02, g_03, g_10, g_12, g_13, g_20, g_21, g_23, g_30, g_31, g_32)
    return [point(4, (0.4, -0.3, 0.1), (0.3, 0.2, 0.25),
                  (1.5, 2.0, 1.8, 1.0, 1.8, 2.2, 2.5, 1.2, 1.6, 2.0, 1.4, 1.1)),
            point(4, (3.0, -1.0, 0.5), (1 - 1e-12, 3e-13, 4e-13),
                  (2.0, 2.5, 2.2, 1.5, 2.0, 1.7, 1.0, 3.0, 2.1, 1.8, 2.4, 1.3)),
            point(4, (0.2, 0.1, -0.2), (0.3, 0.2, 0.3),
                  (14.0, 1.0, 1.2, 0.5, 1.0, 0.8, 0.5, 1.0, 1.1, 0.7, 0.9, 1.3)),
            point(4, (3.0, -1.0, 0.5), (1 - 1e-12, 3e-13, 4e-13),
                  (14.0, 1.0, 1.2, 0.5, 1.0, 0.8, 0.5, 1.0, 1.1, 0.7, 0.9, 1.3))]


def split(x):
    hi = float(x)
    lo = float(x - mp.mpf(hi))
    return hi, lo


def entries(K, n):
    """The (order, tuple) list per output: full orders, then a seeded sample."""
    full, sampled, n_sample = (3, (4, 5), 120) if K == 3 else (2, (3, 4, 5), 80)
    out = [()]
    for m in range(1, full + 1):
        out += list(itertools.combinations_with_replacement(range(n), m))
    rng = random.Random(1000 + K)
    for m in sampled:
        allt = list(itertools.combinations_with_replacement(range(n), m))
        out += sorted(rng.sample(allt, n_sample))
    return out


def main():
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ref = os.path.join(root, "tests", "data", "reference")
    prows, vrows = [], []
    for K in (3, 4):
        W, phi = build(K)
        n = len(W)
        pts = points(K)
        for ip, pt in enumerate(pts):
            for j, v in enumerate(pt):
                prows.append("%d,%d,%d,%s" % (K, ip, j, v.hex()))
        tuples = entries(K, n)
        for k in range(K - 1):
            cache = {(): phi[k]}

            def expr(t):
                if t not in cache:
                    cache[t] = sp.diff(expr(t[:-1]), W[t[-1]])
                return cache[t]

            for t in tuples:
                f = sp.lambdify(W, expr(t), modules="mpmath")
                for ip, pt in enumerate(pts):
                    hi, lo = split(f(*[mp.mpf(v) for v in pt]))
                    idx = list(t) + [-1] * (5 - len(t))
                    vrows.append(",".join([str(K), str(ip), str(k), str(len(t))] + [str(i) for i in idx] +
                                          [hi.hex(), lo.hex()]))
            print("K", K, "output", k, len(tuples), "entries", flush=True)
    with open(os.path.join(ref, "engine_regime_k_step_points.csv"), "w", newline="\n") as fh:
        fh.write("K,point,j,w\n" + "\n".join(prows) + "\n")
    with open(os.path.join(ref, "engine_regime_k_step.csv"), "w", newline="\n") as fh:
        fh.write("K,point,k,order,i0,i1,i2,i3,i4,hi,lo\n" + "\n".join(vrows) + "\n")
    print(len(vrows), "values")


if __name__ == "__main__":
    main()
