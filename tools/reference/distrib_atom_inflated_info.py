"""mpmath references for the closed expected information of atom_mixture with every atom inflated over
a discrete parent, and its derivatives to order 4, from the DEFINITION.

Usage (from the repository root):  python -I tools/reference/distrib_atom_inflated_info.py

With N atoms at points c_j and alr coordinates u_j, the cells' masses are pi_j = e^(u_j) / (1 + sum_m
e^(u_m)) and pi_N = 1 / (1 + sum_m e^(u_m)); with p the parent's mass,

    q(c_j) = pi_j + pi_N p(c_j),   q(y) = pi_N p(y)  (y not an atom point),

(an atom point outside the parent's support has q = pi_j: the cells at 2.5 and -1 over poisson, at 25
over betabinom (n = 20)),
and the expected information is I_ab = sum_y q(y) (-d_a d_b log q(y)) over the whole support (betabinom)
or until the terms fall below 2^-(PREC + 20) of the first one past the last atom point (negbin2,
poisson). Its derivatives come from exact truncated power series in the parameter offsets (the
parent's parameters, then u_0 .. u_(N-1)) to total order 6: each log mass is built as a series from its
definition (log-gamma through its Taylor coefficients, the polygammas; logarithms and exponentials of
series through their own expansions), d_a d_b log q is taken on the series (order 4 left), multiplied
by the series of q and summed over the support. No finite difference, no Bell polynomial and no
information of the parent is involved. The parents:

    betabinom (mu, sigma, n): a = mu / sigma, b = (1 - mu) / sigma,
        log p(y) = lgamma(n+1) - lgamma(y+1) - lgamma(n-y+1) + lgamma(y+a) + lgamma(n-y+b)
                   + lgamma(a+b) - lgamma(a) - lgamma(b) - lgamma(n+a+b);
    negbin2 (mu, theta):
        log p(y) = lgamma(y+theta) - lgamma(theta) - lgamma(y+1) + theta log theta + y log mu
                   - (theta + y) log(theta + mu);
    poisson (mu):
        log p(y) = y log mu - mu - lgamma(y+1).

Writes tests/data/reference/distrib_atom_inflated_info.csv, one row per component:
    parent (bb, nb2, po), p1, p2, n, c, u, k, pair, comp, value
with c and u the atom points and coordinates joined by ";", p1, p2, c, u and value hexadecimal doubles
(p2 = 0 and n = 0 where unused), k the derivative order 0 .. 4, pair the packed index of (a, b) with
a <= b over the law's parameters (the parent's, then u), comp the packed index of the sorted
multi-index of order k in lexicographic order (0 at k = 0).
"""
import itertools
from math import factorial
from pathlib import Path

import mpmath as mp

OUT = Path(__file__).resolve().parents[2] / "tests" / "data" / "reference" / "distrib_atom_inflated_info.csv"
PREC = 200
KMAX = 6
KINFO = 4
NV = 4

mp.mp.prec = PREC

# (parent, parameters, atom points, alr coordinates)
CELLS = [
    ("po", (3.0,), (0.0,), (-2.0,)),
    ("po", (3.0,), (0.0,), (0.0,)),
    ("po", (3.0,), (0.0,), (3.0,)),
    ("po", (3.0,), (0.0,), (10.0,)),
    ("po", (3.0,), (2.0,), (0.0,)),
    ("po", (3.0,), (0.0, 4.0), (0.0, 1.0)),
    ("po", (3.0,), (2.5,), (0.0,)),
    ("po", (3.0,), (-1.0,), (0.5,)),
    ("po", (3.0,), (0.0, 2.5), (0.0, -1.0)),
    ("nb2", (2.0, 1.5), (0.0,), (-1.0,)),
    ("nb2", (2.0, 1.5), (0.0,), (2.0,)),
    ("nb2", (2.0, 1.5), (0.0, 1.0), (0.5, -0.5)),
    ("bb", (0.3, 0.2, 20), (0.0,), (0.0,)),
    ("bb", (0.3, 0.2, 20), (20.0,), (1.0,)),
    ("bb", (0.3, 0.2, 20), (25.0,), (0.5,)),
    ("bb", (0.3, 0.2, 20), (0.0, 25.0), (0.0, -1.0)),
]

# ------------------------------------------------------------------ truncated series in NV variables
MONO = [e for d in range(KMAX + 1) for e in itertools.product(range(d + 1), repeat=NV) if sum(e) == d]
INDEX = {e: i for i, e in enumerate(MONO)}
NM = len(MONO)
PAIRS = [(i, j, INDEX[tuple(a + b for a, b in zip(MONO[i], MONO[j]))])
         for i in range(NM) for j in range(NM) if sum(MONO[i]) + sum(MONO[j]) <= KMAX]


def const(x):
    s = [mp.mpf(0)] * NM
    s[0] = mp.mpf(x)
    return s


def var(v, x0):
    s = const(x0)
    e = [0] * NV
    e[v] = 1
    s[INDEX[tuple(e)]] = mp.mpf(1)
    return s


def add(a, b):
    return [x + y for x, y in zip(a, b)]


def scale(a, c):
    return [x * c for x in a]


def mul(a, b):
    out = [mp.mpf(0)] * NM
    for i, j, k in PAIRS:
        if a[i] and b[j]:
            out[k] += a[i] * b[j]
    return out


def compose(a, coeffs):
    """sum_k coeffs[k] (a - a0)^k, the Taylor expansion of a function around a0 = a[0]"""
    n = list(a)
    n[0] = mp.mpf(0)
    out, p = const(coeffs[0]), const(1)
    for k in range(1, KMAX + 1):
        p = mul(p, n)
        out = add(out, scale(p, coeffs[k]))
    return out


def s_exp(a):
    e0 = mp.exp(a[0])
    return compose(a, [e0 / factorial(k) for k in range(KMAX + 1)])


def s_log(a):
    a0 = a[0]
    return compose(a, [mp.log(a0)] + [(-1) ** (k + 1) / (k * a0 ** k) for k in range(1, KMAX + 1)])


def s_inv(a):
    a0 = a[0]
    return compose(a, [(-1) ** k / a0 ** (k + 1) for k in range(KMAX + 1)])


def lgamma_coeffs(x):
    return [mp.loggamma(x)] + [mp.polygamma(k - 1, x) / factorial(k) for k in range(1, KMAX + 1)]


def s_lgamma(a):
    return compose(a, lgamma_coeffs(a[0]))


def s_deriv(s, v):
    """the derivative in variable v (the top order is lost)"""
    out = [mp.mpf(0)] * NM
    for i, e in enumerate(MONO):
        if sum(e) < KMAX:
            f = list(e)
            f[v] += 1
            out[i] = s[INDEX[tuple(f)]] * f[v]
    return out


def deriv_components(s, k, vars):
    out = []
    for c in itertools.combinations_with_replacement(vars, k):
        e = [c.count(v) for v in range(NV)]
        f = 1
        for x in e:
            f *= factorial(x)
        out.append(s[INDEX[tuple(e)]] * f)
    return out


# ------------------------------------------------------------------ the parents' log masses as series
def bb_log_masses(mu, sg, n):
    m, s = var(0, mu), var(1, sg)
    a = mul(m, s_inv(s))
    b = mul(add(const(1), scale(m, -1)), s_inv(s))
    base = add(add(s_lgamma(add(a, b)), scale(s_lgamma(a), -1)), scale(s_lgamma(b), -1))
    base = add(base, scale(s_lgamma(add(add(a, b), const(n))), -1))
    na, nb_ = list(a), list(b)
    na[0] = nb_[0] = mp.mpf(0)
    pa, pb = [const(1)], [const(1)]
    for _ in range(KMAX):
        pa.append(mul(pa[-1], na))
        pb.append(mul(pb[-1], nb_))
    out = []
    for y in range(n + 1):
        ca, cb = lgamma_coeffs(y + a[0]), lgamma_coeffs(n - y + b[0])
        s_y = add(base, const(mp.loggamma(n + 1) - mp.loggamma(y + 1) - mp.loggamma(n - y + 1)))
        for k in range(KMAX + 1):
            s_y = add(s_y, add(scale(pa[k], ca[k]), scale(pb[k], cb[k])))
        out.append(s_y)
    return out


def nb_log_masses(mu, th, ylast):
    m, t = var(0, mu), var(1, th)
    lm, lt, lmt = s_log(m), s_log(t), s_log(add(m, t))
    base = add(scale(s_lgamma(t), -1), mul(t, lt))
    tl = mul(t, lmt)
    nt = list(t)
    nt[0] = mp.mpf(0)
    pt = [const(1)]
    for _ in range(KMAX):
        pt.append(mul(pt[-1], nt))
    out, y, first = [], 0, None
    while True:
        c = lgamma_coeffs(y + t[0])
        s_y = add(base, add(scale(lm, y), scale(add(tl, scale(lmt, y)), -1)))
        s_y = add(s_y, const(-mp.loggamma(y + 1)))
        for k in range(KMAX + 1):
            s_y = add(s_y, scale(pt[k], c[k]))
        out.append(s_y)
        if y == ylast + 1:
            first = s_y[0]
        if first is not None and s_y[0] < first - (PREC + 20) * mp.log(2):
            return out
        y += 1


def po_log_masses(mu, ylast):
    m = var(0, mu)
    lm = s_log(m)
    out, y, first = [], 0, None
    while True:
        s_y = add(add(scale(lm, y), scale(m, -1)), const(-mp.loggamma(y + 1)))
        out.append(s_y)
        if y == ylast + 1:
            first = s_y[0]
        if first is not None and s_y[0] < first - (PREC + 20) * mp.log(2):
            return out
        y += 1


# ------------------------------------------------------------------ the information
def cell_rows(parent, par, points, us):
    pt = 1 if parent == "po" else 2
    na = len(points)
    ylast = max(0, int(max(points)))
    if parent == "po":
        logp = po_log_masses(par[0], ylast)
    elif parent == "nb2":
        logp = nb_log_masses(par[0], par[1], ylast)
    else:
        logp = bb_log_masses(par[0], par[1], par[2])
    e = [s_exp(var(pt + j, us[j])) for j in range(na)]
    tot = const(1)
    for x in e:
        tot = add(tot, x)
    inv = s_inv(tot)
    pis = [mul(x, inv) for x in e]
    lpin = scale(s_log(tot), -1)
    vars = tuple(range(pt + na))
    pairs = [(a, b) for a in vars for b in vars if a <= b]
    info = {ab: const(0) for ab in pairs}
    atom_of = {int(c): j for j, c in enumerate(points) if c == int(c) and 0 <= c < len(logp)}
    # an atom point where the parent has no mass (off the integers or outside the support): q = pi_j
    for j, c in enumerate(points):
        if int(c) not in atom_of or atom_of[int(c)] != j:
            logq = s_log(pis[j])
            q = s_exp(logq)
            for a, b in pairs:
                info[(a, b)] = add(info[(a, b)], scale(mul(q, s_deriv(s_deriv(logq, a), b)), -1))
    for y, lp in enumerate(logp):
        if y in atom_of:
            j = atom_of[y]
            logq = s_log(add(pis[j], mul(inv, s_exp(lp))))
        else:
            logq = add(lpin, lp)
        q = s_exp(logq)
        d1 = {v: s_deriv(logq, v) for v in vars}
        for a, b in pairs:
            info[(a, b)] = add(info[(a, b)], scale(mul(q, s_deriv(d1[a], b)), -1))
    p1 = float(par[0]).hex()
    p2 = float(par[1]).hex() if len(par) > 1 else (0.0).hex()
    n = str(par[2]) if len(par) > 2 else "0"
    cs = ";".join(float(c).hex() for c in points)
    uu = ";".join(float(u).hex() for u in us)
    rows = []
    for k in range(KINFO + 1):
        for pr, ab in enumerate(pairs):
            for comp, v in enumerate(deriv_components(info[ab], k, vars)):
                rows.append(f"{parent},{p1},{p2},{n},{cs},{uu},{k},{pr},{comp},{float(v).hex()}")
    return rows


def main():
    rows = ["parent,p1,p2,n,c,u,k,pair,comp,value"]
    for cell in CELLS:
        rows += cell_rows(*cell)
        print(cell, len(rows) - 1, flush=True)
    OUT.write_text("\n".join(rows) + "\n")
    print(f"{len(rows) - 1} rows -> {OUT}")


if __name__ == "__main__":
    main()
