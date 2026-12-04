"""mpmath references for the generic discrete cumulative routes over laws with an atom that a tail walk
may not reach: atom_mixture with one atom, adjusted or inflated, over a discrete parent, from the
DEFINITION.

Usage (from the repository root):  python -I tools/reference/distrib_generic_cdf_atoms.py

The atom at c has mass pi0 = e^u / (1 + e^u) and the parent's cell pi1 = 1 / (1 + e^u) (the alr
coordinate u); with p the parent's mass and R = 1 - p(c),

    adjusted:  q(c) = pi0,            q(y) = pi1 p(y) / R  (y != c),
    inflated:  q(c) = pi0 + pi1 p(c), q(y) = pi1 p(y)      (y != c),

and F(y) = sum_(x <= y) q(x), S(y) = sum_(x > y) q(x). Grouping the parent's terms, with
F_p(y) = sum_(x <= y) p(x) and S_p(y) = sum_(x > y) p(x),

    inflated:  F = [c <= y] pi0 + pi1 F_p,               S = [c > y] pi0 + pi1 S_p,
    adjusted:  F = [c <= y] pi0 + pi1 (F_p - [c <= y] p(c)) / R,
               S = [c > y] pi0 + pi1 (S_p - [c > y] p(c)) / R.

The derivatives in the parameters (the parent's two, then u) come from exact truncated power series
in the three parameter offsets, to total order 6: each log mass is built as a series from its
definition (log-gamma through its Taylor coefficients, the polygammas; logarithms and exponentials of
series through their own expansions), exponentiated, and summed over the support; F_p and S_p are
partial sums of these series, S_p summed from the far end, so that no tail is a difference. No finite
difference and no Bell polynomial is involved. The parents:

    betabinom (mu, sigma, n): a = mu / sigma, b = (1 - mu) / sigma,
        log p(y) = lgamma(n+1) - lgamma(y+1) - lgamma(n-y+1) + lgamma(y+a) + lgamma(n-y+b)
                   + lgamma(a+b) - lgamma(a) - lgamma(b) - lgamma(n+a+b);
    negbin2 (mu, theta):
        log p(y) = lgamma(y+theta) - lgamma(theta) - lgamma(y+1) + theta log theta + y log mu
                   - (theta + y) log(theta + mu),
        summed until the terms past max(Y_ASKED) fall below 2^-(PREC + 20) of the first of them.

Cells: betabinom (0.3, 0.01, 1000), whose mass sits near 300, with the atom at 0 (below the lower
walks' stop) and at 1000 (beyond the upper walks' stop); negbin2 (0.5, 1) with the atom at 0, which
the walks reach; both modes; u = -3, 0, 3.

Writes tests/data/reference/distrib_generic_cdf_atoms.csv, one row per quantity:
    parent (bb, nb2), mode (adj, infl), c, u, what, x, k, comp, value
with what = logF or logS (x = y, k = comp = 0), dF or dS (x = y, the derivative of order k of log F or
log(1 - F), component comp of the packed symmetric tensor over the parameters (p1, p2, u), multi-indices
sorted and in lexicographic order) or q (x = a probability level as a hexadecimal double, value = the
smallest y of the support with F(y) >= x); c and u and value as hexadecimal doubles, k and comp integers.
"""
import itertools
from math import factorial
from pathlib import Path

import mpmath as mp

OUT = Path(__file__).resolve().parents[2] / "tests" / "data" / "reference" / "distrib_generic_cdf_atoms.csv"
PREC = 200
KMAX = 6
NV = 3  # p1, p2, u

BB = (0.3, 0.01, 1000)
NB = (0.5, 1.0)
Y_BB = (0, 20, 100, 200, 250, 300, 400, 999)
Y_NB = (0, 100, 200, 250, 300, 400)
US = (-3.0, 0.0, 3.0)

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


def deriv_components(s, k):
    """the packed symmetric tensor of order k: sorted multi-indices in lexicographic order"""
    out = []
    for c in itertools.combinations_with_replacement(range(NV), k):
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


# ------------------------------------------------------------------ the wrapper's F and S
def cell_rows(parent, logp, ys, point):
    masses = [s_exp(l) for l in logp]
    N = len(masses)
    # prefix sums at the asked points and suffix sums from the far end
    pre, acc = {}, const(0)
    for y in range(N):
        acc = add(acc, masses[y])
        if y in ys:
            pre[y] = acc
    suf, acc = {}, const(0)
    for y in range(N - 1, -1, -1):
        if y in ys:
            suf[y] = acc
        acc = add(acc, masses[y])
    # scalar cumulative masses, for the quantiles
    p_sc = [m[0] for m in masses]
    rows = []
    for mode in ("adj", "infl"):
        for u in US:
            uu = var(2, u)
            eu = s_exp(uu)
            pi0 = mul(eu, s_inv(add(const(1), eu)))
            pi1 = s_inv(add(const(1), eu))
            pc = masses[point]
            Rinv = s_inv(add(const(1), scale(pc, -1)))
            head = f"{parent},{mode},{float(point).hex()},{float(u).hex()}"
            for y in ys:
                below = point <= y
                if mode == "infl":
                    gl, gh = pre[y], suf[y]
                else:
                    gl = mul(add(pre[y], scale(pc, -1)) if below else pre[y], Rinv)
                    gh = mul(add(suf[y], scale(pc, -1)) if not below else suf[y], Rinv)
                F = add(pi0 if below else const(0), mul(pi1, gl))
                S = add(pi0 if not below else const(0), mul(pi1, gh))
                lF, lS = s_log(F), s_log(S)
                rows.append(f"{head},logF,{y},0,0,{float(lF[0]).hex()}")
                rows.append(f"{head},logS,{y},0,0,{float(lS[0]).hex()}")
                for k in range(1, KMAX + 1):
                    for comp, v in enumerate(deriv_components(lF, k)):
                        rows.append(f"{head},dF,{y},{k},{comp},{float(v).hex()}")
                    for comp, v in enumerate(deriv_components(lS, k)):
                        rows.append(f"{head},dS,{y},{k},{comp},{float(v).hex()}")
            # the quantiles at levels on both sides of the atom's jump, F(c-) < level <= F(c)
            P0, P1 = pi0[0], pi1[0]
            R = 1 - p_sc[point]
            q = [P1 * x / R for x in p_sc] if mode == "adj" else [P1 * x for x in p_sc]
            q[point] = P0 if mode == "adj" else P0 + P1 * p_sc[point]
            F_sc, acc = [], mp.mpf(0)
            for x in q:
                acc += x
                F_sc.append(acc)
            Fc, Fcm = F_sc[point], (F_sc[point - 1] if point > 0 else mp.mpf(0))
            levels = [Fcm / 2 if Fcm > 0 else None, (Fcm + Fc) / 2, Fc + (1 - Fc) / 4 if Fc < 1 else None,
                      Fc + (1 - Fc) / 2 if Fc < 1 else None, Fc + 9 * (1 - Fc) / 10 if Fc < 1 else None,
                      mp.mpf(0.25), mp.mpf(0.5), mp.mpf(0.75)]
            for lv in levels:
                if lv is None:
                    continue
                p = mp.mpf(float(lv))
                y = next((i for i, f in enumerate(F_sc) if f >= p), None)
                if y is None:  # above the summed total, which is 1 to the working precision
                    continue
                # a level within 1e-10 of a jump is ill-posed in doubles (0.5 at u = 0 is F(0) exactly): skipped
                if not (abs(F_sc[y] - p) > mp.mpf(1e-10) * p and (y == 0 or abs(p - F_sc[y - 1]) > mp.mpf(1e-10) * p)):
                    continue
                rows.append(f"{head},q,{float(p).hex()},0,0,{float(y).hex()}")
    return rows


if __name__ == "__main__":
    mp.mp.prec = PREC
    rows = ["parent,mode,c,u,what,x,k,comp,value"]
    lb = bb_log_masses(*BB)
    print("betabinom masses", len(lb), flush=True)
    rows += cell_rows("bb", lb, Y_BB, 0)
    rows += cell_rows("bb", lb, Y_BB, BB[2])
    print("betabinom done", flush=True)
    ln = nb_log_masses(*NB, max(Y_NB))
    print("negbin2 masses", len(ln), flush=True)
    rows += cell_rows("nb2", ln, Y_NB, 0)
    with open(OUT, "w", newline="\n") as f:
        f.write("\n".join(rows) + "\n")
    print("wrote", OUT, len(rows) - 1, "rows")
