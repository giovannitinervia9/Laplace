"""Symbolic derivation and verification of the Box-Cox node derivatives in pointwise_node.hpp.

For y > 0, L = log(y), and h(lambda) = (y^lambda - 1) / lambda (extended at lambda = 0 by L),
checks for each derivative order k = 0..5:
  1. SymPy's own derivative d^k h / d lambda^k minus the closed form
     exp(lambda * L) * sum_{j=0}^k (-1)^(k-j) (k! / j!) L^j lambda^(j-k-1) - (-1)^k k! lambda^(-k-1)
     simplifies identically to 0.
  2. The power series sum_{m=0}^{79} L^(m+k+1) lambda^m / ((m + k + 1) * m!) agrees with d^k h / d lambda^k
     (and its limit at lambda = 0) to at least 40 digits at (lambda, y) in
     {(0.3, 1.7), (-0.2, 0.5), (1e-6, 30), (0.0, 1.7)}, evaluated at 60 decimal digits.

Run with python -I; prints one line per order k and exits nonzero on any failure.
"""

import sys
import mpmath as mp
import sympy as sp

mp.mp.dps = 60

lam = sp.Symbol("lambda", real=True)
y = sp.Symbol("y", positive=True)
L = sp.log(y)
h = (y**lam - 1) / lam

points = [
    (sp.Rational(3, 10), sp.Rational(17, 10)),
    (sp.Rational(-1, 5), sp.Rational(1, 2)),
    (sp.Rational(1, 10**6), sp.Integer(30)),
    (sp.Integer(0), sp.Rational(17, 10)),
]

failed = False
for k in range(6):
    d_k = sp.diff(h, lam, k)
    closed_k = (
        sp.exp(lam * L)
        * sum(
            (-1) ** (k - j) * sp.factorial(k) / sp.factorial(j) * L**j * lam ** (j - k - 1)
            for j in range(k + 1)
        )
        - (-1) ** k * sp.factorial(k) * lam ** (-k - 1)
    )
    diff_sym = sp.simplify(d_k - closed_k)
    if diff_sym != 0:
        print(f"k={k} FAIL closed form diff={diff_sym}")
        failed = True
        continue

    lim_k = sp.limit(d_k, lam, 0)
    worst_err = mp.mpf(0)
    worst_pt = None
    for lv, yv in points:
        ref_expr = lim_k.subs(y, yv) if lv == 0 else d_k.subs({lam: lv, y: yv})
        ref = mp.mpf(str(ref_expr.evalf(60)))
        lam_m = mp.mpf(lv.p) / mp.mpf(lv.q)
        y_m = mp.mpf(yv.p) / mp.mpf(yv.q)
        L_m = mp.log(y_m)
        ser = mp.fsum(
            L_m ** (m + k + 1) * lam_m**m / ((m + k + 1) * mp.factorial(m))
            for m in range(80)
        )
        scale = max(abs(ref), mp.mpf(1))
        err = abs(ser - ref) / scale
        if err > worst_err:
            worst_err = err
            worst_pt = (float(lv), float(yv))
    if worst_err >= mp.mpf("1e-40"):
        print(f"k={k} FAIL series err={worst_err} at {worst_pt}")
        failed = True
    else:
        print(f"k={k} OK")

if failed:
    sys.exit(1)
