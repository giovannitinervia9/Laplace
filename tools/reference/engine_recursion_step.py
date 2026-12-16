"""Reference values of the gas recursion step and its partial derivatives of orders 1 to 5.

Phi(z, u, kappa, xi) = kappa * u + xi * z, include/laplace/engine/recursion_step.hpp,
gas_step_type. Each value is SymPy's own derivative of Phi on the sorted tuples of
(z, u, kappa, xi) in lexicographic order (1 + 4 + 10 + 20 + 35 + 56 = 126 of them),
evaluated by mpmath at 200 bits.

Writes tests/data/reference/engine_recursion_step.csv: z, u, kappa, xi as hex doubles, then
for each of the 126 values (order 0, then the orders 1 to 5) its hi and lo parts (hi = the
double nearest the value, lo = the double nearest the rest). Run with python -I from the
repository root.
"""

import itertools
import mpmath as mp
import sympy as sp

mp.mp.prec = 200
z, u, kappa, xi = sp.symbols("z u kappa xi", real=True)
phi = kappa * u + xi * z
v = (z, u, kappa, xi)
tuples = [()]
for k in range(1, 6):
    tuples += list(itertools.combinations_with_replacement(range(4), k))  # lexicographic sorted tuples
assert len(tuples) == 126
fns = [sp.lambdify((z, u, kappa, xi), sp.diff(phi, *[v[i] for i in tup]) if tup else phi, "mpmath") for tup in tuples]

points = []
for z_ in (0.0, 1.25, -3.5e7):
    for u_ in (0.7, -2.0e-9, 4.0e12):
        for kappa_ in (0.0, 0.35, -1.75):
            for xi_ in (0.9, -0.999, 1.0e-5):
                points.append((z_, u_, kappa_, xi_))


def split(x):
    hi = float(x)
    lo = float(x - mp.mpf(hi))
    return hi, lo


with open("tests/data/reference/engine_recursion_step.csv", "w", newline="\n") as out:
    out.write("z,u,kappa,xi," + ",".join("hi%d,lo%d" % (k, k) for k in range(126)) + "\n")
    for z_, u_, kappa_, xi_ in points:
        z_, u_, kappa_, xi_ = float(z_), float(u_), float(kappa_), float(xi_)  # the doubles the test reads
        row = [z_.hex(), u_.hex(), kappa_.hex(), xi_.hex()]
        for fn in fns:
            hi, lo = split(fn(mp.mpf(z_), mp.mpf(u_), mp.mpf(kappa_), mp.mpf(xi_)))
            row += [hi.hex(), lo.hex()]
        out.write(",".join(row) + "\n")
print(len(points), "points")
