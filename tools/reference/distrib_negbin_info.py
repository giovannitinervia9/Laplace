"""mpmath references of the expected information of negbin2 and negbin1 and of its derivatives in
(mu, theta) to order 4, from the DEFINITION.

Usage (from the repository root):  python -I tools/reference/distrib_negbin_info.py [workers] [--add]
(--add keeps the rows already in the file and computes only the cells of the grid not in it)

Both families are the negative binomial of a shape r > 0 and a mean m > 0,

    l(r, m; y) = loggamma(y + r) - loggamma(r) - loggamma(y + 1) + r log(r/(r+m)) + y log(m/(r+m)),

with (r, m) = (theta, mu) for negbin2 and (r, m) = (mu/theta, mu) for negbin1. The information
is I_ab = -E[l_ab] (the hessian form, equal to E[l_a l_b] for this regular family), and its
derivatives in (mu, theta) are the derivatives of that expectation.

Part 2 (this file's output; part 1, the SymPy checks of the forms the library transcribes, is in
distrib_negbin_info_forms.py) writes tests/data/reference/distrib_negbin_info.csv, one row per
component:
    fam (1 negbin1, 2 negbin2), mu, theta, K, pair (0 mu-mu, 1 mu-theta, 2 theta-theta), b, hi, lo, route
with b the number of the K derivatives taken in theta (K - b in mu), and mu, theta, hi, lo as
hexadecimal doubles (hi + lo is the reference). route says how the value was computed:

  sum  the definition: the sum over the support of d^K [p(y) (-l_ab(y))] / dmu^(K-b) dtheta^b, the
       summand differentiated by SymPy in closed form (loggamma and polygamma of y + r) and
       evaluated by mpmath, summed until the terms fall below 2^-(prec + 40) of the largest;
  pgf  where the support would need more than SUM_MAX terms: for the theta-theta block of negbin2
       (and through the Jacobian for negbin1), psi_1(r) - E psi_1(Y + r) written as the Laplace
       transform of the probability generating function,
           int_0^inf t e^(-rt) / (1 - e^(-t)) [1 - (1 + (m/r)(1 - e^(-t)))^(-r)] dt,
       differentiated under the integral by SymPy and integrated by mpmath.quad, with the closed
       term m/(r(r+m)) and the closed blocks I_mm = r/(m(m+r)), I_mr = 0 differentiated by SymPy.
       This is the plain integral, not either form the library uses (the series in m/r and the
       rearranged integral of the library are checked against the sums where both run, which is
       what the forms script does).

Each row is computed at 300 and at 360 bits and kept only when the two agree to 2^-90 relative to
the largest component of its (fam, mu, theta, K) group; on the grid below one row of 6435 is
dropped, at negbin1 (mu, theta) = (1e5, 1e-6), where the plain integral loses r^2/m = 1e17 to
cancellation (the script prints the count per cell).
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import mpmath as mp
import sympy as sp

OUT = Path(__file__).resolve().parents[2] / "tests" / "data" / "reference" / "distrib_negbin_info.csv"
KMAX = 4
SUM_MAX = 20000

y_s, m_s, r_s, t_s = sp.symbols("y m r t", positive=True)
mu_s, th_s = sp.symbols("mu theta", positive=True)

# grid on (theta, x = mu/theta) for negbin2 (r = theta) and on (mu, theta) for negbin1 (x = theta):
# the Poisson limits, both sides of the cut x = 1/2, the heavy-overdispersion corner and large means
NB2_THETA = [1e-4, 1e-2, 0.3, 1.0, 5.0, 40.0, 1e3, 1e5, 1e8]
NB2_X = [1e-6, 0.01, 0.2, 0.45, 0.5, 0.55, 0.8, 2.0, 30.0, 1e3, 1e6]
NB1_MU = [1e-3, 0.5, 4.0, 40.0, 2242.0, 1e5]
NB1_THETA = [1e-6, 1e-3, 0.028, 0.3, 0.45, 0.5, 0.55, 2.0, 50.0, 1e4]
# negbin2 far from the data, where an inner Newton from zeros goes (log theta down to -50): the
# information is finite and large there, I_theta_theta about (log(1/theta) - 1) / theta at mu = 1
NB2_FAR = [(1.0, 2.061153622438558e-09), (1.0, 4.248354255291589e-18), (1.0, 1.9287498479639178e-22),
           (148.4131591025766, 2.061153622438558e-09), (0.049787068367863944, 4.248354255291589e-18),
           (1e3, 1e-12), (1e-6, 1e-15)]


def grid():
    cells = []
    for th in NB2_THETA:
        for x in NB2_X:
            mu = float(x * th)
            if 1e-6 <= mu <= 1e7:
                cells.append((2, mu, th))
    for mu in NB1_MU:
        for th in NB1_THETA:
            cells.append((1, mu, th))
    for mu, th in NB2_FAR:
        cells.append((2, mu, th))
    return cells


def terms_needed(r, m):
    """the support the definition sums over: mean + 40 sd + the geometric tail to 2^-400"""
    import math
    sd = math.sqrt(m + m * m / r)
    tail = 280.0 / math.log1p(r / m)  # -log q, q = m / (r + m)
    return m + 40.0 * sd + tail


# ---- the summands in (m, r) and their derivatives, symbolic ----
L = (sp.loggamma(y_s + r_s) - sp.loggamma(r_s) - sp.loggamma(y_s + 1) + r_s * sp.log(r_s / (r_s + m_s))
     + y_s * sp.log(m_s / (r_s + m_s)))
NEG_H = [-sp.diff(L, m_s, 2), -sp.diff(L, m_s, r_s), -sp.diff(L, r_s, 2)]
P = sp.exp(L)


def summand_exprs(fam):
    """d^K [p (-l_ab)] / dmu^(K-b) dtheta^b for every (K, pair, b), as functions of (y, mu, theta).
    negbin2: (m, r) = (mu, theta) directly. negbin1: -l_ab in (mu, theta) is the Jacobian sandwich
    of the (m, r) hessian, and p is the same mass at r = mu/theta."""
    if fam == 2:
        sub = {m_s: mu_s, r_s: th_s}
        base = [sp.simplify((P * h).subs(sub)) for h in NEG_H]
    else:
        sub = {m_s: mu_s, r_s: mu_s / th_s}
        Lt = L.subs(sub)
        hm = -sp.diff(Lt, mu_s, 2)
        hmt = -sp.diff(Lt, mu_s, th_s)
        htt = -sp.diff(Lt, th_s, 2)
        Pt = P.subs(sub)
        base = [Pt * hm, Pt * hmt, Pt * htt]
    out = {}
    for pair in range(3):
        for K in range(KMAX + 1):
            for b in range(K + 1):
                e = base[pair]
                if K - b:
                    e = sp.diff(e, mu_s, K - b)
                if b:
                    e = sp.diff(e, th_s, b)
                out[(K, pair, b)] = e
    keys = sorted(out)
    f = sp.lambdify((y_s, mu_s, th_s), [out[k] for k in keys], modules="mpmath", cse=True)
    return keys, f


def pgf_exprs(fam):
    """the theta-theta block by the plain integral (negbin2), or the whole negbin1 block through
    the Jacobian of the shape-mean information, every derivative in (mu, theta)"""
    u = 1 - sp.exp(-t_s)
    G_int = t_s * sp.exp(-r_s * t_s) / u * (1 - (1 + (m_s / r_s) * u) ** (-r_s))
    closed = m_s / (r_s * (r_s + m_s))
    Imm = r_s / (m_s * (m_s + r_s))
    if fam == 2:
        sub = {m_s: mu_s, r_s: th_s}
        blocks_int = [sp.Integer(0), sp.Integer(0), G_int.subs(sub)]
        blocks_closed = [Imm.subs(sub), sp.Integer(0), -closed.subs(sub)]
    else:
        sub = {m_s: mu_s, r_s: mu_s / th_s}
        # I(mu, theta) = J^T I(m, r) J with J = [[1, 0], [1/theta, -mu/theta^2]]
        a, bb = 1 / th_s, -mu_s / th_s**2
        Gi, Cl, Im = G_int.subs(sub), -closed.subs(sub), Imm.subs(sub)
        blocks_int = [a * a * Gi, a * bb * Gi, bb * bb * Gi]
        blocks_closed = [Im + a * a * Cl, a * bb * Cl, bb * bb * Cl]
    ints, clos = {}, {}
    for pair in range(3):
        for K in range(KMAX + 1):
            for b in range(K + 1):
                ei, ec = blocks_int[pair], blocks_closed[pair]
                if K - b:
                    ei, ec = sp.diff(ei, mu_s, K - b), sp.diff(ec, mu_s, K - b)
                if b:
                    ei, ec = sp.diff(ei, th_s, b), sp.diff(ec, th_s, b)
                ints[(K, pair, b)] = sp.lambdify((t_s, mu_s, th_s), ei, modules="mpmath")
                clos[(K, pair, b)] = sp.lambdify((mu_s, th_s), ec, modules="mpmath")
    return ints, clos


def by_sum(fam, mu, th, keys, f):
    mu, th = mp.mpf(mu), mp.mpf(th)
    r = th if fam == 2 else mu / th
    tol = mp.mpf(2) ** -(mp.mp.prec + 40)
    acc = [mp.mpf(0)] * len(keys)
    big = mp.mpf(0)
    y = 0
    while True:
        v = f(mp.mpf(y), mu, th)
        size = mp.mpf(0)
        for i, vi in enumerate(v):
            acc[i] += vi
            size = max(size, abs(vi))
        big = max(big, size)
        if y > mu and size <= tol * big:
            break
        y += 1
    del r
    return dict(zip(keys, acc))


def by_pgf(fam, mu, th, ints, clos):
    mu, th = mp.mpf(mu), mp.mpf(th)
    r = th if fam == 2 else mu / th
    m = mu
    pts = sorted(set([mp.mpf(0)] + [s * mp.mpf(2) ** k for s in (1 / r, 1 / m) for k in range(-8, 12, 2)]))
    pts.append(mp.inf)
    out = {}
    for key, fi in ints.items():
        val = clos[key](mu, th)
        if not (key[1] != 2 and fam == 2):
            # below 2^-(prec/2) the nodes make 1 - e^(-t) round to zero, and there the integrand
            # (of the size of t m) contributes below the working precision
            cut = mp.mpf(2) ** -(mp.mp.prec // 2)
            val += mp.quad(lambda t: fi(t, mu, th) if t > cut else mp.mpf(0), pts)
        out[key] = val
    return out


_CACHE = {}


def exprs(fam, route):
    k = (fam, route)
    if k not in _CACHE:
        _CACHE[k] = summand_exprs(fam) if route == "sum" else pgf_exprs(fam)
    return _CACHE[k]


def cell(args):
    fam, mu, th = args
    r = th if fam == 2 else mu / th
    route = "sum" if terms_needed(r, mu) <= SUM_MAX else "pgf"
    res = []
    for prec in (300, 360):
        mp.mp.prec = prec
        if route == "sum":
            keys, f = exprs(fam, "sum")
            res.append(by_sum(fam, mu, th, keys, f))
        else:
            ints, clos = exprs(fam, "pgf")
            res.append(by_pgf(fam, mu, th, ints, clos))
    mp.mp.prec = 300
    rows, dropped = [], 0
    for K in range(KMAX + 1):
        big = max(abs(res[1][(K, p, b)]) for p in range(3) for b in range(K + 1))
        for pair in range(3):
            for b in range(K + 1):
                a, c = res[0][(K, pair, b)], res[1][(K, pair, b)]
                if abs(a - c) > mp.mpf(2) ** -90 * big:
                    dropped += 1
                    continue
                hi = float(c)
                lo = float(c - hi)
                rows.append(f"{fam},{float(mu).hex()},{float(th).hex()},{K},{pair},{b},{hi.hex()},{lo.hex()},{route}")
    return rows, dropped, (fam, mu, th, route)


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    cells = grid()
    rows, dropped = [], 0
    if "--add" in sys.argv:  # keep the rows already written, compute only the cells not in the file
        have = set()
        for line in open(OUT).read().splitlines()[1:]:
            w = line.split(",")
            have.add((int(w[0]), float.fromhex(w[1]), float.fromhex(w[2])))
            rows.append(line)
        cells = [c for c in cells if (c[0], float(c[1]), float(c[2])) not in have]
    with Pool(workers) as pool:
        for rw, dr, info in pool.imap_unordered(cell, cells):
            rows += rw
            dropped += dr
            print(info, len(rw), "rows", dr, "dropped", flush=True)
    rows.sort()
    with open(OUT, "w") as out:
        out.write("fam,mu,theta,K,pair,b,hi,lo,route\n")
        out.write("\n".join(rows) + "\n")
    print(f"{len(rows)} rows, {dropped} dropped, {len(cells)} cells -> {OUT}")


if __name__ == "__main__":
    main()
