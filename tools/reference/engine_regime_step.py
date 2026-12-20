"""Reference values of the regime2 recursion step, from its definition.

The step of a two-state hidden Markov chain: the prior of the current state is softmax(z, 0) (so
pi_0 = 1 / (1 + exp(-z))), the filtered law is p_0 = s + pi_0, p_1 = 1 - p_0, the transition rows are
softmax(gamma_0, 0) and softmax(0, gamma_1), the predicted law is p Gamma, and the step is the predicted
log-odds log(pred_0 / pred_1). The rows are on the stay chart: Gamma_00 = sigma(gamma_0),
Gamma_11 = sigma(gamma_1). Written in SymPy from these definitions (not from the factorization
logit(q) of the C++), differentiated by SymPy to order 5 in (z, s, gamma_0, gamma_1), evaluated by mpmath
at 50 digits at points stored as doubles.

Writes tests/data/reference/engine_regime_step.csv: the point (z, s, gamma_0, gamma_1) as hex doubles,
the order, five indices (-1 past the order), and the value as hi, lo hex doubles. Order 0 is the value.
Run with python -I from the repository root.
"""
import itertools
import os

import mpmath as mp
import sympy as sp

mp.mp.dps = 50

z, s, g0, g1 = sp.symbols("z s g0 g1", real=True)
W = (z, s, g0, g1)


def softmax2(x):
    e = sp.exp(x)
    return e / (e + 1), 1 / (e + 1)


prior0, _ = softmax2(z)
p0 = s + prior0
p1 = 1 - p0
G00, G01 = softmax2(g0)
G11, G10 = softmax2(g1)
pred0 = p0 * G00 + p1 * G10
pred1 = p0 * G01 + p1 * G11
Phi = sp.log(pred0) - sp.log(pred1)


def sigma(x):
    return 1 / (1 + mp.exp(-x))


# (z, filtered p_0, gamma_0, gamma_1): middle, nearly observed state 1, nearly observed state 0, sticky rows,
# rows nearly equal (Gamma_00 close to Gamma_10)
POINTS = [(0.3, 0.7, 2.0, 1.5), (-4.0, 1e-8, 1.0, 2.0), (6.0, 1 - 1e-9, 3.0, 0.5), (1.0, 0.5, 4.0, 4.0),
          (-0.5, 0.2, 0.1, -0.05)]


def split(x):
    hi = float(x)
    lo = float(x - mp.mpf(hi))
    return hi, lo


def main():
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    out = os.path.join(root, "tests", "data", "reference", "engine_regime_step.csv")
    exprs = {(): Phi}
    for m in range(1, 6):
        for t in itertools.combinations_with_replacement(range(4), m):
            exprs[t] = sp.diff(exprs[t[:-1]], W[t[-1]])
    fns = {t: sp.lambdify(W, e, modules="mpmath") for t, e in exprs.items()}
    rows = []
    for zz, pp, a, b in POINTS:
        ss = float(mp.mpf(pp) - sigma(mp.mpf(zz)))
        pt = (float(zz), ss, float(a), float(b))
        args = [mp.mpf(v) for v in pt]
        for t, f in fns.items():
            hi, lo = split(f(*args))
            idx = list(t) + [-1] * (5 - len(t))
            rows.append([v.hex() for v in pt] + [str(len(t))] + [str(i) for i in idx] + [hi.hex(), lo.hex()])
    with open(out, "w", newline="\n") as fh:
        fh.write("z,s,gamma0,gamma1,order,i0,i1,i2,i3,i4,hi,lo\n")
        for r in rows:
            fh.write(",".join(r) + "\n")
    print(out, len(rows), "values")


if __name__ == "__main__":
    main()
