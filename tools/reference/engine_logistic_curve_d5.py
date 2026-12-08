"""Reference values of the fifth partial derivatives of the logistic growth curve.

f(A, x_m, s; t) = A / (1 + exp((x_m - t) / s)), include/laplace/engine/pointwise_node.hpp,
logistic_curve_d5. Each of the 21 derivatives on the sorted quintuples of (A, x_m, s) is SymPy's
own derivative of f, evaluated by mpmath at 200 bits (independent of the closed forms of the
header, which tools/reference/engine_nodes.py checks symbolically). The points put z = (x_m - t) / s
at 0, in the body and in both tails (|z| up to 30), with s of both signs.

Writes tests/data/reference/engine_logistic_curve_d5.csv: A, xm, s, t as hex doubles, then for each
derivative its hi and lo parts (hi = the double nearest the value, lo = the double nearest the rest).
Run with python -I from the repository root.
"""

import itertools
import mpmath as mp
import sympy as sp

mp.mp.prec = 200
A, xm, s, t = sp.symbols("A x_m s t", real=True)
f = A / (1 + sp.exp((xm - t) / s))
v = (A, xm, s)
tuples = list(itertools.combinations_with_replacement(range(3), 5))  # lexicographic sorted quintuples
assert len(tuples) == 21
fns = [sp.lambdify((A, xm, s, t), sp.diff(f, *[v[i] for i in tup]), "mpmath") for tup in tuples]

points = []
for a_ in (1.5, -0.75, 12.0):
    for s_ in (0.6, 2.5, -1.3):
        for z_ in (0.0, 0.37, -1.9, 4.2, -8.5, 17.0, -30.0):
            t_ = 0.8
            points.append((a_, z_ * s_ + t_, s_, t_))


def split(x):
    hi = float(x)
    lo = float(x - mp.mpf(hi))
    return hi, lo


with open("tests/data/reference/engine_logistic_curve_d5.csv", "w", newline="\n") as out:
    out.write("A,xm,s,t," + ",".join("hi%d,lo%d" % (k, k) for k in range(21)) + "\n")
    for a_, x_, s_, t_ in points:
        a_, x_, s_, t_ = float(a_), float(x_), float(s_), float(t_)  # the doubles the test reads
        row = [a_.hex(), x_.hex(), s_.hex(), t_.hex()]
        for fn in fns:
            hi, lo = split(fn(mp.mpf(a_), mp.mpf(x_), mp.mpf(s_), mp.mpf(t_)))
            row += [hi.hex(), lo.hex()]
        out.write(",".join(row) + "\n")
print(len(points), "points")
