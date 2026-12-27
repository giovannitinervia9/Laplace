"""Reference of hidden Markov chains whose first state has the stationary law of their transition probabilities.

1. The map from the transition coordinates gamma (gamma_jm = log(Gamma_jj / Gamma_jm), row-major, diagonal skipped) to
   z_k = log(pi_k / pi_{K-1}), pi = pi Gamma, for K = 2, 3, 4, with its derivatives of orders 1 to 5. From the
   definition: pi is the solution of the linear system pi (Gamma - I) = 0, sum pi = 1, with gamma moved by one
   independent square-zero number per position of the derivative's index, so that the coefficient of their product is
   the derivative. The first derivatives and one of order 2 are compared with mpmath's differences of the solution.
2. The objective of the models of engine_regime_k_inner.py (K = 3, 4; same data, of which the last series keeps its
   first unit only) with that law at the first unit of every series: value, gradient and Hessian by mpmath's
   differences of the forward recursion.

Writes tests/data/reference/engine_regime_stationary_law_map.csv (K, point, k, order, i0 .. i4, hi, lo; k = -1 for the
coordinates of a point, the index in i0) and engine_regime_stationary_law_k<K>.csv (kind, i, j, hi, lo, as
engine_regime_k_inner.py). Run with python -I from the repository root; mpmath 1.3.0.
"""
import importlib.util
import os
import random

import mpmath as mp

HERE = os.path.dirname(os.path.abspath(__file__))
REF = os.path.join(os.path.dirname(os.path.dirname(HERE)), "tests", "data", "reference")
spec = importlib.util.spec_from_file_location("inner", os.path.join(HERE, "engine_regime_k_inner.py"))
inner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(inner)


# numbers with m square-zero parts: a list of 2^m coefficients, one per subset
def mul(a, b):
    return [mp.fsum(a[U] * b[T ^ U] for U in range(T + 1) if U & T == U) for T in range(len(a))]


def reciprocal(a):
    r = [1 / a[0]]
    for T in range(1, len(a)):
        r.append(-mp.fsum(r[U] * a[T ^ U] for U in range(T) if U & T == U) / a[0])
    return r


def logarithm(a):
    # with l = log a, d_b a = a d_b l for the highest part b of T
    l = [mp.log(a[0])]
    for T in range(1, len(a)):
        b = 1 << (T.bit_length() - 1)
        l.append((a[T] - mp.fsum(a[T ^ U] * l[U] for U in range(T) if U & T == U and U & b)) / a[0])
    return l


def solve(A, rhs):
    # A x = rhs, A a K x K matrix of such numbers, rhs constant
    K, size = len(A), len(A[0][0])
    A0 = mp.matrix(K, K)
    for i in range(K):
        for j in range(K):
            A0[i, j] = A[i][j][0]
    inverse = A0 ** -1
    x = []
    for T in range(size):
        b = mp.matrix(K, 1)
        for i in range(K):
            b[i] = (rhs[i] if T == 0 else 0) - mp.fsum(
                A[i][j][T ^ U] * x[U][j] for U in range(T) if U & T == U for j in range(K))
        x.append(inverse * b)
    return [[x[T][j] for T in range(size)] for j in range(K)]


def stationary_map(K, gamma, idx):
    m = len(idx)
    size = 1 << m
    unit = lambda v: [mp.mpf(v)] + [mp.mpf(0)] * (size - 1)
    G = []
    for j in range(K):
        row = []
        for c in range(K):
            v = unit(1)
            if c != j:
                e = j * (K - 1) + (c if c < j else c - 1)
                v = unit(mp.exp(-gamma[e]))
                for p, i in enumerate(idx):
                    if i == e:  # exp(-t) = 1 - t
                        t = unit(1)
                        t[1 << p] = mp.mpf(-1)
                        v = mul(v, t)
            row.append(v)
        total = [mp.fsum(v[T] for v in row) for T in range(size)]
        inverse = reciprocal(total)
        G.append([mul(v, inverse) for v in row])
    A = [[[G[j][i][T] - (1 if i == j and T == 0 else 0) for T in range(size)] for j in range(K)] for i in range(K)]
    A[K - 1] = [unit(1) for _ in range(K)]
    l = [logarithm(p) for p in solve(A, [0] * (K - 1) + [1])]
    return [l[k][size - 1] - l[K - 1][size - 1] for k in range(K - 1)]


def stationary_probabilities(K, G):
    A = mp.matrix(K, K)
    for i in range(K):
        for j in range(K):
            A[i, j] = mp.mpf(1) if i == K - 1 else G[j][i] - (1 if i == j else 0)
    b = mp.matrix(K, 1)
    b[K - 1] = 1
    x = mp.lu_solve(A, b)
    return [x[k] for k in range(K)]


def objective(K, c, x, data):
    _, gam, _ = inner.unpack(K, c, x)
    G = inner.transition(K, gam, mp.exp, mp.mpf(1))
    first = stationary_probabilities(K, G)
    em = inner.emissions(K, c, x, data)
    F, pred, last = mp.mpf(0), None, None
    for (s, _, _, _), e in zip(data, em):
        if s != last:
            pred, last = first, s
        joint = [pred[k] * mp.exp(e[k]) for k in range(K)]
        ct = mp.fsum(joint)
        F -= mp.log(ct)
        pred = [mp.fsum(joint[j] / ct * G[j][k] for j in range(K)) for k in range(K)]
    return F


def write_map():
    rng = random.Random(7)
    mp.mp.dps = 90
    rows = []
    for K in (2, 3, 4):
        n = K * (K - 1)
        for point, leaving in enumerate((0.3, 1e-2, 1e-6, None)):
            gamma = [float(-mp.log(leaving)) + rng.uniform(-1, 1) if leaving else rng.uniform(-3, 14) for _ in range(n)]
            rows += [(K, point, -1, 0, (e, 0, 0, 0, 0), g, 0.0) for e, g in enumerate(gamma)]
            g = [mp.mpf(v) for v in gamma]
            for m in range(6):
                tuples = {()} if m == 0 else set()
                if 0 < m <= 5:
                    tuples |= {tuple(sorted(rng.randrange(n) for _ in range(m))) for _ in range(14)}
                    row = rng.randrange(K) * (K - 1)  # moves out of one state, repeated ones too
                    tuples |= {tuple(sorted(row + rng.randrange(K - 1) for _ in range(m))) for _ in range(4)}
                for idx in sorted(tuples):
                    for k, v in enumerate(stationary_map(K, g, idx)):
                        rows.append((K, point, k, m, tuple(idx) + (0,) * (5 - m)) + inner.split(v))
            if point == 1:
                def z0(*v):
                    p = stationary_probabilities(K, inner.transition(K, list(v), mp.exp, mp.mpf(1)))
                    return mp.log(p[0] / p[K - 1])
                worst = max(abs(mp.diff(z0, g, tuple(int(i == e) for i in range(n))) - stationary_map(K, g, (e,))[0])
                            for e in range(n))
                pair = mp.diff(z0, g, tuple(int(i in (0, n - 1)) for i in range(n))) - stationary_map(K, g, (0, n - 1))[0]
                print(f"K {K}: against differences, order 1 {mp.nstr(worst, 3)}, order 2 {mp.nstr(abs(pair), 3)}", flush=True)
    with open(os.path.join(REF, "engine_regime_stationary_law_map.csv"), "w", newline="\n") as fh:
        fh.write("K,point,k,order,i0,i1,i2,i3,i4,hi,lo\n")
        for K, point, k, m, idx, hi, lo in rows:
            fh.write(f"{K},{point},{k},{m},{','.join(map(str, idx))},{hi.hex()},{lo.hex()}\n")


def write_models():
    for K, c in inner.CASES.items():
        data = [r for r in inner.simulate(K, c) if r[0] < c["S"] - 1 or r[1] == 0]
        x0 = c["x0_b"] + c["x0_gamma"] + c["x0_r"]
        N = len(x0)
        res = []
        for dps in (40, 60):
            mp.mp.dps = dps
            cx = [mp.mpf(v) for v in x0]
            f = lambda *v: objective(K, c, list(v), data)
            g = [mp.diff(f, cx, tuple(int(k == i) for k in range(N))) for i in range(N)]
            H = [mp.diff(f, cx, tuple((k == i) + (k == j) for k in range(N))) for i in range(N) for j in range(i + 1)]
            res.append([f(*cx)] + g + H)
        print(f"K {K}: 40 against 60 digits {mp.nstr(max(abs(a - b) for a, b in zip(*res)), 3)}, F {mp.nstr(res[1][0], 20)}",
              flush=True)
        out = [("x", i, -1, float(v), 0.0) for i, v in enumerate(x0)]
        keys = [("F", -1, -1)] + [("g", i, -1) for i in range(N)] + [("H", i, j) for i in range(N) for j in range(i + 1)]
        out += [k + inner.split(v) for k, v in zip(keys, res[1])]
        with open(os.path.join(REF, f"engine_regime_stationary_law_k{K}.csv"), "w", newline="\n") as fh:
            fh.write("kind,i,j,hi,lo\n")
            for kind, i, j, hi, lo in out:
                fh.write(f"{kind},{i},{j},{hi.hex()},{lo.hex()}\n")


if __name__ == "__main__":
    write_map()
    write_models()
