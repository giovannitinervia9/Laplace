"""mpmath references for the generic discrete cumulative routes over laws with an atom that a tail walk
may not reach: atom_mixture with one atom, adjusted or inflated, over a discrete parent, from the
DEFINITION.

Usage (from the repository root):  python -I tools/reference/distrib_generic_cdf_atoms.py [output path]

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
        summed until the terms past max(Y_ASKED) fall below 2^-(PREC + 20) of the first of them;
    poisson (mu):
        log p(y) = y log mu - mu - lgamma(y+1), summed the same way; it has one parameter, so its
        series leave p2 out and its components are those over (mu, u).

Cells: betabinom (0.3, 0.01, 1000), whose mass sits near 300, with the atom at 0 (below the lower
walks' stop) and at 1000 (beyond the upper walks' stop); negbin2 (0.5, 1) with the atom at 0, which
the walks reach; poisson (30) with the atom at 3, 70 and 75, which the walks visit in the parent's far
tail, so that a walk that stopped one point past the atom would drop the parent's mass beyond it; both
modes; u = -3, 0, 3.

Cells where the atom points on the side a route sums hold more than half of the mass, so that the side
asked for is summed directly instead of as 1 - S (rows of multi_rows): poisson (30) with the atom at 70
at u = 6, 10, 15 (at y = Y_PO), with the atom at 500 at u = 15 (y = 300, 450, 500: a start far below the
mode), and with two inflated atoms at 0 and 500, u = (0, 15) (parent po2: c and u are "c1;c2" and
"u1;u2", the components over (mu, u1, u2)); poisson (1000) with the atom at 0 at u = 3 and 15 (parent
pok, y = 5 and 200: the mirror, a heavy atom below a high bulk); and poisson (30) with the atom at 70 at
u = -0.01 (y = 31, 35, 40, 60), whose atom mass 0.4975 lies just below 1/2, so that the complement is
kept and its residual loss is in the test.

Writes tests/data/reference/distrib_generic_cdf_atoms.csv, one row per quantity:
    parent (bb, nb2, po, pok, po2), mode (adj, infl), c, u, what, x, k, comp, value
with what = logF or logS (x = y, k = comp = 0), dF or dS (x = y, the derivative of order k of log F or
log(1 - F), component comp of the packed symmetric tensor over the parameters ((p1, p2, u), or (mu, u) for
poisson), multi-indices
sorted and in lexicographic order) or logq and dq (x = c, the wrapper's log mass at its atom point and its derivatives over (mu, u),
poisson (30) with the atom at 70 at u = 6, 10, 15, both modes) or q (x = a probability level as a hexadecimal double, value = the
smallest y of the support with F(y) >= x); c and u and value as hexadecimal doubles, k and comp integers.
"""
import itertools
import sys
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
PO = 30.0
Y_PO = (2, 3, 8, 20, 40, 65, 69, 70, 74, 75, 80)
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


def deriv_components(s, k, vars=tuple(range(NV))):
    """the packed symmetric tensor of order k over the variables vars: sorted multi-indices in lexicographic
    order"""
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


# ------------------------------------------------------------------ the wrapper's F and S
def cell_rows(parent, logp, ys, point, vars=tuple(range(NV))):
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
                    for comp, v in enumerate(deriv_components(lF, k, vars)):
                        rows.append(f"{head},dF,{y},{k},{comp},{float(v).hex()}")
                    for comp, v in enumerate(deriv_components(lS, k, vars)):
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


def multi_rows(parent, logp, ys, points, us_list, uvars, vars, modes=("adj", "infl"), levels_at=None):
    """rows for atoms at points (several allowed), alr coordinates u (one tuple per cell) in the series
    variables uvars; the derivatives' components over vars. With pi_j = e^(u_j) / (1 + sum e^u) and
    pi_N = 1 / (1 + sum e^u):
        inflated: F = sum_(c_j <= y) pi_j + pi_N F_p,
        adjusted: F = sum_(c_j <= y) pi_j + pi_N (F_p - sum_(c_j <= y) p(c_j)) / R, R = 1 - sum_j p(c_j),
    and S the same with c_j > y and S_p."""
    masses = [s_exp(l) for l in logp]
    N = len(masses)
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
    p_sc = [m[0] for m in masses]
    rows = []
    for mode in modes:
        for us in us_list:
            eus = [s_exp(var(v, u)) for v, u in zip(uvars, us)]
            den = const(1)
            for e in eus:
                den = add(den, e)
            inv = s_inv(den)
            pis = [mul(e, inv) for e in eus]
            Rinv = const(1)
            if mode == "adj":
                R = const(1)
                for c in points:
                    R = add(R, scale(masses[c], -1))
                Rinv = s_inv(R)
            cs = ";".join(float(c).hex() for c in points)
            uu = ";".join(float(u).hex() for u in us)
            head = f"{parent},{mode},{cs},{uu}"
            for y in ys:
                gl, gh = pre[y], suf[y]
                aF, aS = const(0), const(0)
                for c, pj in zip(points, pis):
                    if c <= y:
                        aF = add(aF, pj)
                        if mode == "adj":
                            gl = add(gl, scale(masses[c], -1))
                    else:
                        aS = add(aS, pj)
                        if mode == "adj":
                            gh = add(gh, scale(masses[c], -1))
                F = add(aF, mul(inv, mul(gl, Rinv)))
                S = add(aS, mul(inv, mul(gh, Rinv)))
                lF, lS = s_log(F), s_log(S)
                rows.append(f"{head},logF,{y},0,0,{float(lF[0]).hex()}")
                rows.append(f"{head},logS,{y},0,0,{float(lS[0]).hex()}")
                for k in range(1, KMAX + 1):
                    for comp, v in enumerate(deriv_components(lF, k, vars)):
                        rows.append(f"{head},dF,{y},{k},{comp},{float(v).hex()}")
                    for comp, v in enumerate(deriv_components(lS, k, vars)):
                        rows.append(f"{head},dS,{y},{k},{comp},{float(v).hex()}")
            # quantiles on both sides of each atom's jump
            P = [pj[0] for pj in pis]
            PN = inv[0]
            R0 = 1 - sum(p_sc[c] for c in points)
            q = [PN * x / R0 for x in p_sc] if mode == "adj" else [PN * x for x in p_sc]
            for c, pj in zip(points, P):
                q[c] = pj if mode == "adj" else pj + PN * p_sc[c]
            F_sc, acc = [], mp.mpf(0)
            for x in q:
                acc += x
                F_sc.append(acc)
            levels = []
            for c in points:
                Fc, Fcm = F_sc[c], (F_sc[c - 1] if c > 0 else mp.mpf(0))
                levels += [Fcm / 2 if Fcm > 0 else None, Fcm * (1 + mp.mpf(1e-6)) if Fcm > 0 else None,
                           (Fcm + Fc) / 2, Fc + (1 - Fc) / 4 if Fc < 1 else None]
            levels += [mp.mpf(0.25), mp.mpf(0.5), mp.mpf(0.75)]
            for lv in levels:
                if lv is None:
                    continue
                p = mp.mpf(float(lv))
                y = next((i for i, f in enumerate(F_sc) if f >= p), None)
                if y is None:
                    continue
                if not (abs(F_sc[y] - p) > mp.mpf(1e-10) * p and (y == 0 or abs(p - F_sc[y - 1]) > mp.mpf(1e-10) * p)):
                    continue
                rows.append(f"{head},q,{float(p).hex()},0,0,{float(y).hex()}")
    return rows


def atom_rows(logp, point, us):
    """the log mass at the atom point itself and its derivatives of orders 1 to KMAX over (mu, u), poisson
    parent: adjusted log q(c) = log pi0, inflated log q(c) = log(pi0 + pi1 p(c))"""
    rows = []
    pc = s_exp(logp[point])
    for mode in ("adj", "infl"):
        for u in us:
            eu = s_exp(var(2, u))
            pi1 = s_inv(add(const(1), eu))
            pi0 = mul(eu, pi1)
            lq = s_log(pi0 if mode == "adj" else add(pi0, mul(pi1, pc)))
            head = f"po,{mode},{float(point).hex()},{float(u).hex()}"
            rows.append(f"{head},logq,{point},0,0,{float(lq[0]).hex()}")
            for k in range(1, KMAX + 1):
                for comp, v in enumerate(deriv_components(lq, k, (0, 2))):
                    rows.append(f"{head},dq,{point},{k},{comp},{float(v).hex()}")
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
    lp = po_log_masses(PO, max(Y_PO))
    print("poisson masses", len(lp), flush=True)
    for c in (3, 70, 75):
        rows += cell_rows("po", lp, Y_PO, c, (0, 2))
    # the side asked for summed directly
    rows += multi_rows("po", lp, Y_PO, (70,), [(6.0,), (10.0,), (15.0,)], (2,), (0, 2))
    rows += multi_rows("po", lp, (31, 35, 40, 60), (70,), [(-0.01,)], (2,), (0, 2))
    lp5 = po_log_masses(PO, 520)
    print("poisson masses to 500", len(lp5), flush=True)
    rows += multi_rows("po", lp5, (300, 450, 500), (500,), [(15.0,)], (2,), (0, 2))
    rows += multi_rows("po2", lp5, (20, 300, 450), (0, 500), [(0.0, 15.0)], (1, 2), (0, 1, 2), modes=("infl",))
    lk = po_log_masses(1000.0, 200)
    print("poisson (1000) masses", len(lk), flush=True)
    rows += multi_rows("pok", lk, (5, 200), (0,), [(3.0,), (15.0,)], (2,), (0, 2))
    # the wrapper's own log mass at an atom point, whose order-1 u component is 1 - pi0 (adjusted)
    rows += atom_rows(lp, 70, (6.0, 10.0, 15.0))
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT
    with open(out, "w", newline="\n") as f:
        f.write("\n".join(rows) + "\n")
    print("wrote", out, len(rows) - 1, "rows")
