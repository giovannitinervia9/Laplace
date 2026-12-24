"""mpmath references near |correlation| = 1 for the normal rectangle (include/laplace/math/mvnormal.hpp)
and the Gaussian-Laplace integral (include/laplace/math/gaussian_laplace.hpp).

Run with python -I from the repository root; arguments, if any, name the files to write. Writes, under tests/data/reference/,
  mvnormal_near_singular.csv          log P and the derivatives of log P in the shift, orders 1..10
  mvnormal_corner.csv                 log P and the cumulants of X given lo < X <= hi, orders 1..7
  gaussian_laplace_near_singular.csv  log I and the cumulants of N(beta; m, S) exp(-sum lam |beta|), orders 1..5

Both from the definition through one factor: a correlation matrix with r21 r31 r32 > 0 (any for k = 2) is that
of X_i = l_i z + sqrt(1 - l_i^2) e_i, with l computed from the doubles r in high precision, so the reference
belongs to the matrix that the library reads. Given z the coordinates are independent, hence
  d^e P(shift) = int phi(z) prod_i d^(e_i) U_i(z) dz,  U_i(z) = Pr(lo_i + shift_i < X_i <= hi_i + shift_i | z),
the derivatives of U_i being Hermite polynomials times the density, and
  E[beta^e] I = int phi(z) prod_i int beta^(e_i) N(beta; m_i + l_i z, 1 - l_i^2) exp(-lam_i |beta|) dbeta dz.
The outer integral is a trapezoidal sum (the integrand is analytic and decays like a normal density), at two
steps that must agree within 1e-22. Cumulants and derivatives of the logarithm follow from the set partitions.
90 digits; the sum stops where the integrand of order zero is below e^-200 of its maximum.

Columns: k, r21, r31, r32, lo[3], hi[3], hi and lo of log P, d[285] (sorted tuples of orders 1..10 over the k
coordinates, orders in turn, lexicographic); kap[119] in its place for the corners; and k, r21, r31, r32, m[3], lam[3], hi and lo of log I, kap[55]. Hex.
"""
import itertools
import math
import multiprocessing
import sys

import mpmath as mp

mp.mp.dps = 90
INF = float("inf")
OUT = "tests/data/reference/"


def tuples(k, n):
    return list(itertools.combinations_with_replacement(range(k), n))


def factor(k, r):
    """the loadings of the correlations r21, r31, r32 (doubles, taken exactly)"""
    r = [mp.mpf(x) for x in r]
    if k == 2:
        a = mp.sqrt(abs(r[0]))
        return [a, r[0] / a]
    assert r[0] * r[1] * r[2] > 0
    a = mp.sqrt(r[0] * r[1] / r[2])
    return [a, r[0] / a, r[1] / a]


def interval_derivatives(lo, hi, nu, tau, n):
    """d^j/dshift^j of Pr(lo + shift < N(nu, tau^2) <= hi + shift) at 0, j = 0..n"""
    def one(end):  # of Pr(X <= end + shift)
        if math.isinf(end):
            return [mp.mpf(end > 0)] + [mp.mpf(0)] * n
        x = (mp.mpf(end) - nu) / tau
        out, h0, h1, d = [mp.ncdf(x)], mp.mpf(1), x, mp.npdf(x) / tau
        for j in range(n):  # (-1)^j He_j(x) phi(x) / tau^(j + 1)
            out.append(h0 * d)
            h0, h1, d = h1, x * h1 - (j + 1) * h0, -d / tau
        return out
    a, b = one(lo), one(hi)
    if a[0] > 0.5:  # the difference of the upper tails
        b[0], a[0] = mp.ncdf(-(mp.mpf(lo) - nu) / tau), mp.mpf(0) if math.isinf(hi) else mp.ncdf(-(mp.mpf(hi) - nu) / tau)
    return [x - y for x, y in zip(b, a)]


def interval_moments(lo, hi, nu, tau, n):
    """int over (lo, hi] of x^j N(x; nu, tau^2) dx, j = 0..n, by parts"""
    P = interval_derivatives(lo, hi, nu, tau, 0)
    out = P[:]
    end = lambda e, j: mp.mpf(0) if math.isinf(e) else mp.mpf(e) ** j * mp.npdf((mp.mpf(e) - nu) / tau) / tau
    for j in range(1, n + 1):
        out.append(nu * out[j - 1] + (tau ** 2 * (j - 1) * out[j - 2] if j > 1 else 0) - tau ** 2 * (end(hi, j - 1) - end(lo, j - 1)))
    return out


def lasso_moments(m, lam, nu, tau, n):
    """int beta^j N(beta; nu, tau^2) exp(-lam |beta|) dbeta, j = 0..n, by completing the square on each side"""
    out = [mp.mpf(0)] * (n + 1)
    for s in (1, -1):
        mu = s * nu - lam * tau ** 2
        c = mp.exp(-lam * s * nu + (lam * tau) ** 2 / 2)
        J = [mp.ncdf(mu / tau)]
        J.append(mu * J[0] + tau * mp.npdf(mu / tau))
        for j in range(2, n + 1):
            J.append(mu * J[j - 1] + (j - 1) * tau ** 2 * J[j - 2])
        for j in range(n + 1):
            out[j] += s ** j * c * J[j]
    return out


def integrals(k, load, term, n, divide):
    """int phi(z) prod_i term_i(z)[e_i] dz for |e| <= n, step = the smallest conditional width / divide"""
    tau = [mp.sqrt(1 - x * x) for x in load]
    step = min([mp.mpf(1)] + [t / abs(x) for t, x in zip(tau, load)]) / divide
    # where the integrand of order zero is not negligible: a coarse scan, then its log-concavity
    size = lambda z: mp.log(mp.npdf(z) * mp.fprod(term(i, load[i] * z, tau[i], 0)[0] for i in range(k)) + mp.mpf(10) ** -30000)
    top, z0 = max((size(mp.mpf(q) / 8), mp.mpf(q) / 8) for q in range(-560, 561))
    for it in range(1, 12):
        top, z0 = max((size(z0 + q * mp.mpf(2) ** (-3 - it)), z0 + q * mp.mpf(2) ** (-3 - it)) for q in range(-2, 3))
    es = [e for e in itertools.product(range(n + 1), repeat=k) if sum(e) <= n]
    s = {e: mp.mpf(0) for e in es}
    for sign in (1, -1):
        q = 0 if sign == 1 else 1
        while True:
            z = z0 + sign * q * step
            q += 1
            T = [term(i, load[i] * z, tau[i], n) for i in range(k)]
            f = mp.npdf(z)
            if mp.log(f * mp.fprod(t[0] for t in T) + mp.mpf(10) ** -30000) < top - 200:
                break
            for e in es:
                v = f
                for i in range(k):
                    v *= T[i][e[i]]
                s[e] += v
    return {e: v * step for e, v in s.items()}


def log_derivatives(k, M, n):
    """cumulants from raw moments (or derivatives of log F from those of F over F), by set partitions"""
    F = M[(0,) * k]
    mom = lambda t: M[tuple(t.count(i) for i in range(k))] / F
    C = {}
    for o in range(1, n + 1):
        for t in tuples(k, o):
            v = mom(t)
            for s in range((1 << (o - 1)) - 1):
                inside = (t[0],) + tuple(t[q] for q in range(1, o) if s >> (q - 1) & 1)
                v -= C[inside] * mom(tuple(t[q] for q in range(1, o) if not s >> (q - 1) & 1))
            C[t] = v
    return mp.log(F), C


def row(case):
    kind, k, r, a, b = case
    load = factor(k, r)
    n = {"P": 10, "C": 7, "G": 5}[kind]
    if kind == "P":
        term = lambda i, nu, tau, o: interval_derivatives(a[i], b[i], nu, tau, o)
    elif kind == "C":
        term = lambda i, nu, tau, o: interval_moments(a[i], b[i], nu, tau, o)
    else:
        term = lambda i, nu, tau, o: lasso_moments(None, mp.mpf(b[i]), mp.mpf(a[i]) + nu, tau, o + 1)[:o + 1]
    res = [log_derivatives(k, integrals(k, load, term, n, d), n) for d in (5, 6.5)]
    (l0, c0), (l1, c1) = res
    assert abs(l0 - l1) < mp.mpf(10) ** -22 * max(1, abs(l1)), case
    out = []
    for o in range(1, n + 1):
        scale = max(abs(c1[t]) for t in tuples(k, o))
        for t in tuples(k, o):
            assert abs(c0[t] - c1[t]) < mp.mpf(10) ** -22 * scale, (case, t)
            out.append(c1[t])
    out += [mp.mpf(0)] * ({"P": 285, "C": 119, "G": 55}[kind] - len(out))
    pad = lambda x: list(x) + [0.0] * (3 - len(x))
    hi = float(l1)
    vals = [float(k)] + pad(r) + pad(a) + pad(b) + [hi, float(l1 - mp.mpf(hi))] + [float(x) for x in out]
    return ",".join(float(v).hex() for v in vals)


def rectangles():
    cases = []

    def add(k, r, box):
        if k == 2:
            r, box = r[:1], box[:2]
        cases.append(("P", k, r, [x[0] for x in box], [x[1] for x in box]))

    mirror = lambda x: (-x[1], -x[0])
    for r in (0.9, 0.95, 0.99, 0.999, 0.9999, 0.99999):
        s = math.sqrt(2 * (1 - r))
        few = r == 0.99999
        box = {
            "deep": [(-INF, -6.0), (-INF, -6.2), (-INF, -6.1)],
            "against": [(-INF, 0.3), (0.3 + 3 * s, INF), (-INF, 0.35)],
            "far": [(-INF, 0.3), (0.3 + 10 * s, INF), (-INF, 0.35)],
            "touch": [(-INF, 0.3), (0.3 - s, INF), (-INF, 0.35)],
            "moderate": [(-1.0, 0.5), (-0.5, INF), (-INF, 0.6)],
            "boxes": [(-1.0, 1.0), (-0.9, 0.2), (-0.8, 0.3)],
        }
        for name in ("deep", "against", "moderate") if few else box:
            add(2, [r], box[name])
        for name in () if few else ("against", "far", "moderate"):
            add(2, [-r], [box[name][0], mirror(box[name][1])])
        # three equal correlations; one strong pair and a third at half; a strong negative pair and a third at 0.7;
        # two strong and one weaker
        c = math.sqrt((1 + r) / 2)
        for name in ("deep", "against", "moderate") if few else ("deep", "against", "far", "touch", "moderate"):
            add(3, [r, r, r], box[name])
        if few:
            continue
        q = math.sqrt(r)
        for name in ("deep", "against", "moderate"):
            add(3, [r, 0.5 * q, 0.5 * q], box[name])
        for name in ("against", "far", "moderate"):
            b = box[name]
            add(3, [-r, 0.7 * q, -0.7 * q], [b[0], mirror(b[1]), b[2]])
        for name in ("far", "boxes"):
            add(3, [r, r, r * r / (c * c) if r * r / (c * c) < 1 else r], box[name])
    # limits on the same side of three equal correlations, the first and the third looser than the second by
    # g widths sqrt(1 - r^2): one coordinate, or two, hardly bind
    for r in (0.99, 0.999, 0.9999):
        w = math.sqrt(1 - r * r)
        for d, g in ((6.2, (2, 2)), (6.2, (10, 10)), (12.0, (0, 10)), (12.0, (5, 5))):
            add(3, [r, r, r], [(-INF, -d + g[0] * w), (-INF, -d), (-INF, -d + g[1] * w)])
    # limits on one side far in the tail, a width or less apart
    for r in (0.9999, 0.99999):
        w = math.sqrt(1 - r * r)
        for d in (10.0, 23.0, 60.0):
            for u in ((0.0, 0.3, -1.0), (0.0, -1.0, 0.3)):
                add(3, [r, r, r], [(-INF, -d + q * w) for q in u])
            add(2, [r], [(-INF, -d), (-INF, -d + 0.3 * w)])
            add(2, [r], [(-INF, -d), (-INF, -d - 0.5 * w)])
    return cases


def corners():
    """equal correlations, from the bulk to a corner far in the tail, through the depths at which the
    conditional interval changes over about a third of the spread of the truncated law (1 to 2.1 for r from 0.96
    to 0.99, 6.7 for 0.999): limits on one side, and on opposite sides at a distance of g widths"""
    cases = []
    for k in (2, 3):
        for r in (0.96, 0.98, 0.99, 0.999):
            w = math.sqrt(1 - r * r)
            for d in (0.0, 0.7, 1.2, 1.8, 2.4, 3.5, 5.5, 7.5, 10.0):
                box = [(-INF, -d + 0.3 * w), (-INF, -d), (-INF, -d + 0.6 * w)]
                cases.append(("C", k, [r] if k == 2 else [r] * 3, [x[0] for x in box[:k]], [x[1] for x in box[:k]]))
            for g in (-1.0, 0.5, 1.5, 3.0, 5.0, 8.0):
                box = [(-INF, 0.3), (0.3 + g * w, INF), (-INF, 0.3 + 0.5 * w)]
                cases.append(("C", k, [r] if k == 2 else [r] * 3, [x[0] for x in box[:k]], [x[1] for x in box[:k]]))
    return cases


def lassos():
    cases = []
    for r in (0.9, 0.99, 0.999, 0.9999):
        for m, lam in (([0.3, -0.2], [1.0, 1.0]), ([0.5, -0.6], [2.0, 2.0]), ([1.5, 1.2], [1.0, 1.0]), ([0.8, -0.8], [1.5, 1.5])):
            cases.append(("G", 2, [r], m, lam))
        cases.append(("G", 2, [-r], [0.5, 0.6], [2.0, 2.0]))
        for m, lam in (([0.5, -0.6, 0.1], [2.0, 2.0, 2.0]), ([0.8, 0.7, -0.5], [1.0, 1.0, 1.0])):
            cases.append(("G", 3, [r, r, r], m, lam))
        cases.append(("G", 3, [r, 0.5 * math.sqrt(r), 0.5 * math.sqrt(r)], [0.5, -0.6, 0.1], [2.0, 2.0, 2.0]))
    # means several deviations from zero and rates up to 20: the orthants lie far in the tail
    for r in (0.9999, 0.99999):
        w = math.sqrt(1 - r * r)
        for a, lam in ((3.0, 1.0), (3.0, 3.0), (6.0, 3.0), (3.0, 20.0), (12.0, 1.0)):
            m = [a, a + 0.3 * w, a - w]
            cases.append(("G", 2, [r], m[:2], [lam] * 2))
            cases.append(("G", 3, [r, r, r], m, [lam] * 3))
    return cases


if __name__ == "__main__":
    head = "k,r21,r31,r32,"
    with multiprocessing.Pool(2) as pool:
        for name, columns, cases in (
            ("gaussian_laplace_near_singular", "m[3],lam[3],hi,lo,kap[55]", lassos()),
            ("mvnormal_near_singular", "lo[3],hi[3],hi,lo,d[285]", rectangles()),
            ("mvnormal_corner", "lo[3],hi[3],hi,lo,kap[119]", corners()),
        ):
            if len(sys.argv) > 1 and name not in sys.argv[1:]:
                continue
            with open(OUT + name + ".csv", "w", newline="\n") as f:
                f.write(head + columns + "\n")
                for i, line in enumerate(pool.imap(row, cases)):
                    f.write(line + "\n")
                    print(name, i + 1, "of", len(cases), flush=True)
