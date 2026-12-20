"""Reference values of the finite mixture's log-density and its derivatives in the parameters.

finite_mixture_distrib<D, K> (include/laplace/distrib/finite_mixture.hpp): f(y) = sum_k pi_k f_D(y; theta_k),
pi_k = e^{u_k} / sum_j e^{u_j} with u_{K-1} = 0, parameters (theta_0, ..., theta_{K-1}, u_0, ..., u_{K-2}).

From the definition, independent of the header's log-sum-exp recursion: the log of the sum written in SymPy
(each component's log-density from its formula: gaussian1 N(mu, sigma); gamma1 shape 1/phi, scale mu phi;
poisson; student_t1 location mu, scale sigma, nu degrees of freedom), differentiated by SymPy, evaluated by
mpmath at 200 bits. Orders 0 to 4: every sorted tuple of parameter indices; orders 5 and 6: a fixed sample of
tuples (every tuple whose indices are all in one component, every tuple that holds a weight coordinate and
an index of every component, then every 7th tuple). For gaussian1 also log F and log(1 - F), orders 0 to 4.

Points: components overlapping, well separated (the posterior weight of one component 1 - 1e-12 or closer),
and weights near the simplex's edge (|u| = 8).

Writes tests/data/reference/distrib_finite_mixture_<law>.csv, one row per value: target (0 log f, 1 log F,
2 log(1 - F)), the point (y then the parameters) as hex doubles, the order, six indices (-1 past the order),
hi and lo (hi the double nearest the value, lo the double nearest the rest). Run with python -I from the
repository root; SymPy 1.14.0, mpmath 1.3.0.
"""

import itertools
import mpmath as mp
import sympy as sp

mp.mp.prec = 200


def log_gauss(y, mu, s):
    return -sp.log(s) - sp.log(sp.sqrt(2 * sp.pi)) - ((y - mu) / s) ** 2 / 2


def log_gamma1(y, mu, phi):
    a = 1 / phi
    return -sp.loggamma(a) - a * sp.log(mu * phi) + (a - 1) * sp.log(y) - y / (mu * phi)


def log_poisson(y, mu):
    return y * sp.log(mu) - mu - sp.loggamma(y + 1)


def log_student(y, mu, s, nu):
    z = (y - mu) / s
    return (sp.loggamma((nu + 1) / 2) - sp.loggamma(nu / 2) - sp.log(nu * sp.pi) / 2 - sp.log(s)
            - (nu + 1) / 2 * sp.log(1 + z ** 2 / nu))


def gauss_cdf(y, mu, s):
    return (1 + sp.erf((y - mu) / (s * sp.sqrt(2)))) / 2


LAWS = {
    # name: (Q, K, log-density, points [(y, theta...)])
    "gaussian": (2, 2, log_gauss, [
        (0.3, -0.5, 1.2, 1.4, 0.7, 0.4),
        (1.9, 0.0, 1.0, 2.5, 0.5, -1.3),
        (-3.0, -2.0, 0.6, 3.0, 0.8, 0.0),     # separated: the first component holds the point
        (4.0, -2.0, 0.6, 3.0, 0.8, 8.0),      # separated, the weight at the edge
        (0.5, 0.2, 1.0, 0.4, 1.5, -8.0),
    ]),
    "gamma": (2, 3, log_gamma1, [
        (1.3, 0.8, 0.5, 2.0, 0.3, 4.0, 0.2, 0.4, -0.6),
        (0.2, 0.5, 0.4, 3.0, 0.25, 6.0, 0.1, 1.2, 0.3),
        (9.0, 1.0, 0.05, 9.5, 0.02, 20.0, 0.01, -0.5, 0.9),
        (2.2, 1.5, 0.7, 2.5, 0.6, 1.8, 0.9, 8.0, -8.0),
    ]),
    "poisson": (1, 2, log_poisson, [
        (0.0, 0.5, 4.0, 0.3),
        (3.0, 1.2, 6.5, -0.8),
        (25.0, 2.0, 24.0, 1.0),               # separated: the second component holds the count
        (7.0, 3.0, 9.0, 8.0),
    ]),
    "student": (3, 2, log_student, [
        (0.4, -0.3, 1.1, 4.0, 1.2, 0.6, 9.0, 0.2),
        (-6.0, -5.0, 0.5, 2.5, 4.0, 1.0, 30.0, -1.1),  # separated
        (2.0, 0.0, 1.0, 1.5, 1.0, 2.0, 6.0, -8.0),
    ]),
}


def tuples_upto(P, n):
    out = []
    for k in range(1, n + 1):
        out += list(itertools.combinations_with_replacement(range(P), k))
    return out


def sample(P, Q, K, k):
    alls = list(itertools.combinations_with_replacement(range(P), k))
    keep = []
    for i, t in enumerate(alls):
        comps = {j // Q for j in t if j < K * Q}
        one_block = all(j < K * Q for j in t) and len(comps) == 1
        spans = any(j >= K * Q for j in t) and len(comps) == K
        if one_block or spans or i % 7 == 0:
            keep.append(t)
    return keep


def split(x):
    hi = float(x)
    lo = float(x - mp.mpf(hi))
    return hi, lo


def run(name):
    Q, K, logd, points = LAWS[name]
    P = K * Q + K - 1
    y = sp.Symbol("y", real=True)
    th = sp.symbols("t0:%d" % P, real=True)
    us = list(th[K * Q:]) + [sp.Integer(0)]
    norm = sp.log(sum(sp.exp(u) for u in us))
    comps = [th[k * Q:(k + 1) * Q] for k in range(K)]
    targets = [(0, sp.log(sum(sp.exp(us[k] + logd(y, *comps[k])) for k in range(K))) - norm)]
    if name == "gaussian":
        targets.append((1, sp.log(sum(sp.exp(us[k]) * gauss_cdf(y, *comps[k]) for k in range(K))) - norm))
        targets.append((2, sp.log(sum(sp.exp(us[k]) * (1 - gauss_cdf(y, *comps[k])) for k in range(K))) - norm))
    rows = []
    for tg, F in targets:
        top = 6 if tg == 0 else 4
        tups = [()] + tuples_upto(P, 4)
        if top == 6:
            tups += sample(P, Q, K, 5) + sample(P, Q, K, 6)
        exprs = {(): F}
        for t in tups:  # each derivative from the one of its prefix
            if t not in exprs:
                base = t[:-1] if t[:-1] in exprs else t[:4]
                exprs[t] = sp.diff(exprs[base], *[th[i] for i in t[len(base):]])
        fns = {t: sp.lambdify((y,) + th, exprs[t], "mpmath") for t in tups}
        for pt in points:
            pt = tuple(float(v) for v in pt)
            args = [mp.mpf(v) for v in pt]
            for t in tups:
                hi, lo = split(fns[t](*args))
                idx = list(t) + [-1] * (6 - len(t))
                rows.append([str(tg)] + [v.hex() for v in pt] + [str(len(t))] + [str(i) for i in idx] + [hi.hex(), lo.hex()])
    with open("tests/data/reference/distrib_finite_mixture_%s.csv" % name, "w", newline="\n") as out:
        out.write("target,y," + ",".join("p%d" % j for j in range(P)) + ",order,i0,i1,i2,i3,i4,i5,hi,lo\n")
        for r in rows:
            out.write(",".join(r) + "\n")
    print(name, len(rows), "values")


for name in LAWS:
    run(name)
