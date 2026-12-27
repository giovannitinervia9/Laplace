"""Reference values of the regime recursion step of a K-state chain (K = 2, 3, 4), from its definition.

The step of a hidden Markov chain of K states, S = K - 1: from the K log terms a_k = z_k + log f_k(y) (shifted so
that the largest is 0; terms other than the largest may be -inf), the filtered law is p = softmax(a_0, .., a_S);
each row j of the transition matrix is softmax over m of c_jm, c_jj = 0, c_jm = -gamma_jm (gamma_jm = log(G_jj / G_jm));
the predicted law of the next state is q = p G; the step is its alr map, Phi_k = log q_k - log q_S, k < S.
Written in SymPy from these definitions with e_k = exp(a_k) as symbols (de_k/da_k = e_k, so that a_k = -inf enters
mpmath as e_k = 0 without infinity), differentiated in ((a_k) for k != c in increasing order, gamma) with a_c held, c the
first state of the largest log term of the point, and evaluated by mpmath at 50 digits at points stored as doubles. Inputs w = (a_0 .. a_S, gamma_e), gamma row-major with the diagonal skipped.

Entries: K = 2, every entry of orders 0 to 5; K = 3, every entry of orders 0 to 3 and a seeded sample of 120 per
output at orders 4 and 5; K = 4, every entry of orders 0 to 2 and a seeded sample of 80 per output at orders 3, 4, 5.
Points per K: (0) overlapping states, moderate moves; (1) one state nearly certain; (2) column ratio 1e6; (3) the
same with state 0 nearly certain; (4) leaving probability 1e-2, other states at 1e-6; (5) leaving probability 1e-6,
other states at 1e-6; (6) leaving probability 1e-6, other states at 1e-9, state S certain; (7) a_0 = -inf, others
moderate, leaving 1e-6; (8) a_S = -inf, others moderate, leaving 1e-6.

Writes tests/data/reference/engine_regime_k_step_points.csv (K, point, input j, w_j as a hex double or -inf) and
tests/data/reference/engine_regime_k_step.csv (K, point, output k, order, five indices (-1 past the order),
the value as hi, lo hex doubles). Run with python -I from the repository root.
"""
import itertools
import math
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
    e = sp.symbols("e0:%d" % K, real=True)
    gs = sp.symbols("g0:%d" % (K * S), real=True)
    tot = sum(e)
    p = [v / tot for v in e]
    G = []
    for j in range(K):
        c = []
        for m in range(K):
            c.append(sp.Integer(0) if m == j else -gs[j * S + (m if m < j else m - 1)])
        G.append(softmax(c))
    pred = [sum(p[j] * G[j][k] for j in range(K)) for k in range(K)]
    phi = [sp.log(pred[k]) - sp.log(pred[S]) for k in range(S)]
    return list(e), list(gs), phi


def shift_a(vals):
    """Shift log terms so that the largest finite entry is 0, then round to double (None -> -inf)."""
    mx = max(v for v in vals if v is not None)
    return [float("-inf") if v is None else float(v - mx) for v in vals]


def a_from_p(probs):
    return shift_a([mp.log(mp.mpf(v)) for v in probs])


def gam_leave(K, leave):
    l = mp.mpf(leave)
    g = float(mp.log((mp.mpf(1) - l) * (K - 1) / l))
    return [g] * (K * (K - 1))


def points(K):
    S = K - 1
    if K == 2:
        a0 = a_from_p(["0.6", "0.4"])
        a1 = a_from_p([mp.mpf(1) - mp.mpf("1e-12"), mp.mpf("1e-12")])
        a2 = a_from_p(["0.4", "0.6"])
        g0 = [1.5, 2.0]
        g1 = [2.0, 1.5]
        g2 = [14.0, 0.5]
        a7 = shift_a([None, mp.mpf(0)])
        a8 = shift_a([mp.mpf(0), None])
    elif K == 3:
        a0 = a_from_p(["0.5", "0.3", "0.2"])
        a1 = a_from_p([mp.mpf(1) - mp.mpf("1e-12"), mp.mpf("4e-13"), mp.mpf("6e-13")])
        a2 = a_from_p(["0.3", "0.4", "0.3"])
        g0 = [1.5, 2.0, 1.0, 1.8, 2.5, 1.2]
        g1 = [2.0, 2.5, 1.5, 2.0, 1.0, 3.0]
        g2 = [14.0, 1.0, 0.5, 1.0, 0.5, 1.0]
        a7 = shift_a([None, mp.mpf("0.3"), mp.mpf("-0.2")])
        a8 = shift_a([mp.mpf("0.3"), mp.mpf("-0.2"), None])
    else:
        a0 = a_from_p(["0.3", "0.2", "0.25", "0.25"])
        a1 = a_from_p([mp.mpf(1) - mp.mpf("1e-12"), mp.mpf("3e-13"), mp.mpf("4e-13"), mp.mpf("3e-13")])
        a2 = a_from_p(["0.3", "0.2", "0.3", "0.2"])
        g0 = [1.5, 2.0, 1.8, 1.0, 1.8, 2.2, 2.5, 1.2, 1.6, 2.0, 1.4, 1.1]
        g1 = [2.0, 2.5, 2.2, 1.5, 2.0, 1.7, 1.0, 3.0, 2.1, 1.8, 2.4, 1.3]
        g2 = [14.0, 1.0, 1.2, 0.5, 1.0, 0.8, 0.5, 1.0, 1.1, 0.7, 0.9, 1.3]
        a7 = shift_a([None, mp.mpf("0.3"), mp.mpf("-0.2"), mp.mpf("0.1")])
        a8 = shift_a([mp.mpf("0.3"), mp.mpf("-0.2"), mp.mpf("0.1"), None])
    p6 = [mp.mpf(1) - S * mp.mpf("1e-6")] + [mp.mpf("1e-6")] * S
    a45 = a_from_p(p6)
    p9 = [mp.mpf("1e-9")] * S + [mp.mpf(1) - S * mp.mpf("1e-9")]
    a6 = a_from_p(p9)
    gl2 = gam_leave(K, "1e-2")
    gl6 = gam_leave(K, "1e-6")
    return [
        a0 + g0,
        a1 + g1,
        a2 + g2,
        a1 + g2,
        a45 + gl2,
        a45 + gl6,
        a6 + gl6,
        a7 + gl6,
        a8 + gl6,
    ]


def split(x):
    hi = float(x)
    lo = float(x - mp.mpf(hi))
    return hi, lo


def entries(K, n):
    """The (order, tuple) list per output: full orders, then a seeded sample."""
    if K == 2:
        full, sampled, n_sample = 5, (), 0
    elif K == 3:
        full, sampled, n_sample = 3, (4, 5), 120
    else:
        full, sampled, n_sample = 2, (3, 4, 5), 80
    out = [()]
    for m in range(1, full + 1):
        out += list(itertools.combinations_with_replacement(range(n), m))
    rng = random.Random(1000 + K)
    for m in sampled:
        allt = list(itertools.combinations_with_replacement(range(n), m))
        out += sorted(rng.sample(allt, n_sample))
    return out


def format_double(v):
    if math.isinf(v) and v < 0:
        return "-inf"
    return v.hex()


def main():
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ref = os.path.join(root, "tests", "data", "reference")
    prows, vrows = [], []
    for K in (2, 3, 4):
        S = K - 1
        e, gs, phi = build(K)
        n = S + K * S
        syms = e + gs
        pts = points(K)
        for ip, pt in enumerate(pts):
            for j, v in enumerate(pt):
                prows.append("%d,%d,%d,%s" % (K, ip, j, format_double(v)))
        tuples = entries(K, n)
        for k in range(S):
            cache = {(): phi[k]}

            def expr(t):
                if t not in cache:
                    prev = expr(t[:-1])
                    j = t[-1]
                    cache[t] = e[j] * sp.diff(prev, e[j]) if j < K else sp.diff(prev, gs[j - K])
                return cache[t]

            held = [max(range(K), key=lambda j: pt[j]) for pt in pts]  # the first of the largest
            for t in tuples:
                f = {}
                for c in sorted(set(held)):
                    states = tuple((j if j < c else j + 1) if j < S else j + 1 for j in t)  # 0 .. K-1 states, then gamma
                    f[c] = sp.lambdify(syms, expr(states), modules="mpmath")
                for ip, pt in enumerate(pts):
                    args = [mp.mpf(0) if math.isinf(v) else mp.exp(mp.mpf(v)) for v in pt[:K]] + [
                        mp.mpf(v) for v in pt[K:]
                    ]
                    hi, lo = split(f[held[ip]](*args))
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
