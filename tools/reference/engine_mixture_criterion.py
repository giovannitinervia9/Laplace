"""Reference Laplace marginal criterion of a two-component Poisson mixture regression with a random intercept.

The model of tests/engine/mixture_common.hpp (poisson): y_i ~ pi Poisson(mu_0i) + (1 - pi) Poisson(mu_1i),
log mu_ki = b_k0 + b_k1 x_i + r_g(i), pi = e^{a} / (1 + e^{a}), r_g ~ N(0, tau^2), tau = exp(u).
Coordinates x = (b00, b01, b10, b11, a, r_0, ..., r_{G-1}), N = 5 + G.

Data: G = 4 groups of 15 rows, written here with NumPy's default_rng(31) (x normal; the component drawn with
probability 0.35 for the first; log means 0.2 + 0.4 x and 1.8 - 0.3 x; group effects 0.3 N(0, 1)) to
tests/data/reference/engine_mixture_criterion_data.csv (header group,x,y; hex doubles).

Inner objective F(x; u) = -sum_i log(pi e^{l_0i} + (1 - pi) e^{l_1i}) + sum_g (r_g^2 / (2 tau^2) + log tau
+ log(2 pi) / 2), l_ki the Poisson log-mass. Its gradient and Hessian are SymPy's derivatives of F, from the
definition (not the log-sum-exp recursion of the library). Marginal criterion
V(u) = F(xhat; u) + (1/2) log det H - (N/2) log(2 pi), H the Hessian of F at the inner minimum xhat
(Newton from X_START at working precision dps + 20). V' and V'' by mpmath's numerical differentiation of V
(each evaluation an inner solve). Evaluated at u0 = log 0.5 at 40 and 60 digits; exits with status 1 if
Newton does not converge, H is not positive definite, or the two precisions differ by more than
1e-20 max(1, |value|).

Writes tests/data/reference/engine_mixture_criterion.csv (header kind,i,hi,lo; kind V, dV, d2V, xhat).
Run with python -I from the repository root; SymPy 1.14.0, mpmath 1.3.0, NumPy.
"""

import sys
import mpmath as mp
import numpy as np
import sympy as sp

G, PER = 4, 15
X_START = ("0.1", "0.3", "1.5", "-0.2", "-0.5") + ("0",) * G
U0 = "-0.6931471805599453094172321214581765680755001343602552541206800094933936219696947156058633269964186875"

rng = np.random.default_rng(31)
rows = []
r_true = 0.3 * rng.standard_normal(G)
for g in range(G):
    for _ in range(PER):
        x = float(rng.standard_normal())
        first = rng.uniform() < 0.35
        eta = (0.2 + 0.4 * x if first else 1.8 - 0.3 * x) + r_true[g]
        y = float(rng.poisson(np.exp(eta)))
        rows.append((g, x, y))
with open("tests/data/reference/engine_mixture_criterion_data.csv", "w", newline="\n") as f:
    f.write("group,x,y\n")
    for g, x, y in rows:
        f.write("%d,%s,%s\n" % (g, x.hex(), y.hex()))

N = 5 + G
xs = sp.symbols("x0:%d" % N, real=True)
u = sp.Symbol("u", real=True)
tau = sp.exp(u)
b00, b01, b10, b11, a = xs[:5]
F = 0
for g, x, y in rows:
    xr = sp.Float(x, 60)
    l0 = y * (b00 + b01 * xr + xs[5 + g]) - sp.exp(b00 + b01 * xr + xs[5 + g]) - sp.loggamma(y + 1)
    l1 = y * (b10 + b11 * xr + xs[5 + g]) - sp.exp(b10 + b11 * xr + xs[5 + g]) - sp.loggamma(y + 1)
    pi = sp.exp(a) / (1 + sp.exp(a))
    F -= sp.log(pi * sp.exp(l0) + (1 - pi) * sp.exp(l1))
for g in range(G):
    F += xs[5 + g] ** 2 / (2 * tau ** 2) + u + sp.log(2 * sp.pi) / 2
grad = [sp.diff(F, v) for v in xs]
hess = [[sp.diff(grad[i], xs[j]) for j in range(N)] for i in range(N)]
fF = sp.lambdify(xs + (u,), F, "mpmath")
fg = sp.lambdify(xs + (u,), grad, "mpmath")
fH = sp.lambdify(xs + (u,), hess, "mpmath")


def inner(uu):
    # Newton with backtracking on F, the Hessian shifted towards the identity while it is not positive
    # definite (only far from the mode); the last steps are plain Newton steps
    x = [mp.mpf(s) for s in X_START]
    f = fF(*x, uu)
    for it in range(400):
        g = mp.matrix(fg(*x, uu))
        H = mp.matrix(fH(*x, uu))
        shift = mp.mpf(0)
        while True:
            try:
                mp.cholesky(H + shift * mp.eye(N))
                break
            except (ZeroDivisionError, ValueError):
                shift = max(2 * shift, mp.mpf("1e-3"))
        step = mp.lu_solve(H + shift * mp.eye(N), g)
        t = mp.mpf(1)
        while True:
            xn = [x[j] - t * step[j] for j in range(N)]
            fn = fF(*xn, uu)
            if fn <= f + mp.mpf(10) ** (-(mp.mp.dps - 10)) or t < mp.mpf("1e-12"):
                break
            t /= 2
        x, f = xn, fn
        if shift == 0 and t == 1 and mp.norm(step) < mp.mpf(10) ** (-(mp.mp.dps - 5)):
            break
    else:
        print("no convergence")
        sys.exit(1)
    H = mp.matrix(fH(*x, uu))
    try:
        mp.cholesky(H)
    except (ZeroDivisionError, ValueError):
        print("H not positive definite")
        sys.exit(1)
    return x, H


def V(uu):
    x, H = inner(uu)
    return fF(*x, uu) + mp.log(mp.det(H)) / 2 - N * mp.log(2 * mp.pi) / 2


def at(dps):
    mp.mp.dps = dps + 20
    u0 = mp.mpf(U0)
    v = V(u0)
    d1 = mp.diff(V, u0, 1)
    d2 = mp.diff(V, u0, 2)
    xh, _ = inner(u0)
    mp.mp.dps = dps
    return [+v], [+d1], [+d2], [+t for t in xh]


lo_, hi_ = at(40), at(60)
for a_, b_ in zip(lo_, hi_):
    for p, q in zip(a_, b_):
        if abs(p - q) > mp.mpf("1e-20") * max(1, abs(q)):
            print("precisions differ", p, q)
            sys.exit(1)
mp.mp.dps = 60


def split(v):
    h = float(v)
    return h, float(v - mp.mpf(h))


with open("tests/data/reference/engine_mixture_criterion.csv", "w", newline="\n") as f:
    f.write("kind,i,hi,lo\n")
    for kind, vals in zip(("V", "dV", "d2V", "xhat"), hi_):
        for i, v in enumerate(vals):
            h, l = split(v)
            f.write("%s,%d,%s,%s\n" % (kind, i, h.hex(), l.hex()))
print("V", mp.nstr(hi_[0][0], 20), "dV", mp.nstr(hi_[1][0], 20), "d2V", mp.nstr(hi_[2][0], 20))
print("xhat", [mp.nstr(t, 8) for t in hi_[3]])
