"""mpmath references for log_mvn_trunc_cumulants (include/laplace/math/mvnormal.hpp) on rectangles cut
deep into the tail.

Run with python -I from the repository root. Writes tests/data/reference/mvnormal_trunc_deep_tail.csv.

T = X | lo < X <= hi, X ~ N(0, Sigma), Sigma one-factor: X_i = sd_i (l_i z + sqrt(1 - l_i^2) e_i).
Given z the coordinates are independent normals N(sd_i l_i z, tau_i^2) restricted to their
intervals; every expectation is the integral over z of phi(z) prod_i U_i(z), U_i from the
half-line moments P_j (incomplete gamma), so the reference is
from the definition and independent of the library's nodes. Mean first, then central moments
about it, then cumulants; each row at 60 and 90 digits (cuts 1.3 times wider), kept when both
agree within 1e-28 on log P and 1e-24 of each order's scale (prod of the truncated sd).

Columns: k, sd[3], l[3], lo[3], hi[3], hi, lo of log P, kap[120] (packing of
log_mvn_trunc_cumulants over all k coordinates, every coordinate constrained), hex.
"""
import multiprocessing
import sys

import itertools

import mpmath as mp
import numpy as np
from scipy import optimize
from scipy.special import log_ndtr

R = 7
INF = float("inf")


def tuples(k, r):
    return list(itertools.combinations_with_replacement(range(k), r))


def packed(k):
    """the sorted tuples of orders 1..R in the packing of log_mvn_trunc_cumulants, after position 0"""
    return [t for r in range(1, R + 1) for t in tuples(k, r)]


def P(j, a):
    """int_a^inf u^j phi(u) du"""
    if a >= 0:
        return mp.mpf(2) ** (mp.mpf(j) / 2 - 1) * mp.gammainc(mp.mpf(j + 1) / 2, a * a / 2) / mp.sqrt(mp.pi)
    full = mp.mpf(0) if j % 2 else mp.fac2(j - 1) if j > 0 else mp.mpf(1)
    return full - (-1) ** j * P(j, -a)


def half_line(nu, tau, c, rmax, positive):
    """[int (beta - c)^r N(beta; nu, tau^2) dbeta over beta > 0 (positive) or beta < 0], r = 0..rmax"""
    if not positive:  # beta -> -beta
        v = half_line(-nu, tau, -c, rmax, True)
        return [(-1) ** r * v[r] for r in range(rmax + 1)]
    a = -nu / tau
    p = [P(j, a) for j in range(rmax + 1)]
    out = []
    for r in range(rmax + 1):
        out.append(sum(mp.binomial(r, j) * (nu - c) ** (r - j) * tau ** j * p[j] for j in range(r + 1)))
    return out


def cumulants(mom, t):
    """the joint cumulant of the positions of t from the central moments mom (keyed by sorted tuples):
    kappa(S) = m(S) - sum over B containing the first position, B != S, |B| >= 2, |S minus B| >= 2,
    of kappa(B) m(S minus B)"""
    memo = {}

    def kap(S):
        if S in memo:
            return memo[S]
        v = mom[tuple(sorted(t[q] for q in S))]
        rest_all = S[1:]
        for n in range(len(rest_all) + 1):
            for c in itertools.combinations(rest_all, n):
                B = (S[0],) + c
                if B == S or len(B) < 2:
                    continue
                rest = tuple(q for q in S if q not in B)
                if len(rest) < 2:
                    continue
                v -= kap(B) * mom[tuple(sorted(t[q] for q in rest))]
        memo[S] = v
        return v

    return kap(tuple(range(len(t))))


def gauss_moments(nu, tau, c, rmax):
    out = []
    for r in range(rmax + 1):
        s = mp.mpf(0)
        for j in range(0, r + 1, 2):
            s += mp.binomial(r, j) * (nu - c) ** (r - j) * tau ** j * (mp.fac2(j - 1) if j > 0 else 1)
        out.append(s)
    return out


def piece(nu, tau, c, lo, hi, rmax):
    if lo == -INF and hi == INF:
        return gauss_moments(nu, tau, c, rmax)
    if hi == INF:
        return half_line(nu - lo, tau, c - lo, rmax, True)
    return half_line(nu - hi, tau, c - hi, rmax, False)


def log_piece(nu, tau, lo, hi):
    if lo == -INF and hi == INF:
        return 0.0
    return log_ndtr((nu - lo) / tau) if hi == INF else log_ndtr((hi - nu) / tau)


def expectations(sd, l, lo, hi, dps, wscale, centre, ts):
    k = len(sd)
    tau_d = [s * np.sqrt(1 - x * x) for s, x in zip(sd, l)]
    fd = lambda z: -0.5 * z * z + sum(log_piece(sd[i] * l[i] * z, tau_d[i], lo[i], hi[i]) for i in range(k))
    zs = np.linspace(-80, 80, 3201)
    z0 = zs[np.argmax([fd(z) for z in zs])]
    z0 = optimize.minimize_scalar(lambda z: -fd(z), bounds=(z0 - 0.1, z0 + 0.1), method="bounded",
                                  options={"xatol": 1e-12}).x
    h = 1e-4
    w = 1 / np.sqrt(max(-(fd(z0 + h) - 2 * fd(z0) + fd(z0 - h)) / h ** 2, 1e-6))
    with mp.workdps(dps):
        SD = [mp.mpf(x) for x in sd]
        L = [mp.mpf(x) for x in l]
        TAU = [SD[i] * mp.sqrt(1 - L[i] ** 2) for i in range(k)]
        LO = [x if x in (-INF, INF) else mp.mpf(x) for x in lo]
        HI = [x if x in (-INF, INF) else mp.mpf(x) for x in hi]
        C = [mp.mpf(x) for x in centre]
        F0 = mp.mpf(fd(z0))
        cache = {}

        def cond(z):
            if z not in cache:
                cache[z] = (mp.exp(-z * z / 2 - F0), [piece(SD[i] * L[i] * z, TAU[i], C[i], LO[i], HI[i], R)
                                                      for i in range(k)])
            return cache[z]

        def value(z, t):
            f, U = cond(z)
            v = f
            for i in range(k):
                v *= U[i][t.count(i)]
            return v

        W, Z0 = mp.mpf(w) * wscale, mp.mpf(z0)
        pts = [-mp.inf] + [Z0 + d * W for d in (-40, -12, -4, -1, 0, 1, 4, 12, 40)] + [mp.inf]
        integ = lambda t: mp.quad(lambda z: mp.mpf(0) if abs(z) > 1e6 else value(z, t), pts)
        I0 = integ(())
        return mp.log(I0 / mp.sqrt(2 * mp.pi)) + F0, {t: integ(t) / I0 for t in ts}


def law(sd, l, lo, hi, dps, wscale):
    k = len(sd)
    logP, E1 = expectations(sd, l, lo, hi, dps, wscale, [0.0] * k, [(i,) for i in range(k)])
    with mp.workdps(dps):
        mean = [E1[(i,)] for i in range(k)]
        ts = [t for r in range(2, R + 1) for t in tuples(k, r)]
        _, mom = expectations(sd, l, lo, hi, dps, wscale, mean, ts)
        out = {(i,): mean[i] for i in range(k)}
        for t in ts:
            out[t] = cumulants(mom, t)
        return logP, out


def row(r):
    sd, l, lo, hi = r
    k = len(sd)
    a = law(sd, l, lo, hi, 60, 1.0)
    b = law(sd, l, lo, hi, 90, 1.3)
    with mp.workdps(90):
        if abs(a[0] - b[0]) > mp.mpf(10) ** -28 * max(1, abs(b[0])):
            print("disagree logP", r, file=sys.stderr)
            return None
        var = [b[1][(i, i)] for i in range(k)]
        for t, v in b[1].items():
            scale = mp.mpf(1)
            for q in t:
                scale *= mp.sqrt(var[q])
            if abs(a[1][t] - v) > mp.mpf(10) ** -24 * scale:
                print("disagree", t, r, file=sys.stderr)
                return None
        h = float(b[0])
        kap = [0.0] + [float(b[1][t]) for t in packed(k)]
    pad = lambda v, n, x=0.0: list(v) + [x] * (n - len(v))
    cols = ([float(k)] + pad(sd, 3) + pad(l, 3) + pad(lo, 3, -INF) + pad(hi, 3, INF) + [h, float(b[0] - mp.mpf(h))]
            + pad(kap, 120))
    return ",".join(float.hex(float(x)) for x in cols)


def rows():
    out = []
    SD = [1.0, 1.5, 0.7]
    for a in (5.0, 10.0, 20.0, 35.0):
        out.append(([1.0], [0.0], [a], [INF]))
    for k in (2, 3):
        for c in (0.5, 0.9, 0.99):
            for sgn in ((1, 1, -0.7), (1, -1, 0.7)) if k == 2 else ((1, 1, -0.7),):
                l = [c * s for s in sgn[:k]]
                sd = SD[:k]
                for a in (5.0, 15.0, 35.0):
                    # every coordinate cut a sd into its upper tail
                    out.append((sd, l, [a * s for s in sd], [INF] * k))
                    # the first cut deep, the others below 0
                    out.append((sd, l, [a * sd[0]] + [-INF] * (k - 1), [INF] + [0.0] * (k - 1)))
                    # the first cut 4.5 sd up, the second a sd down (opposite tails), the third free-ish
                    lo3 = [4.5 * sd[0], -INF] + ([-INF] if k == 3 else [])
                    hi3 = [INF, -a * sd[1]] + ([0.0] if k == 3 else [])
                    out.append((sd, l, lo3, hi3))
    return out


def main():
    rr = rows()
    with multiprocessing.Pool(8) as pool:
        out = [o for o in pool.map(row, rr, chunksize=1) if o is not None]
    with open("tests/data/reference/mvnormal_trunc_deep_tail.csv", "w") as fh:
        fh.write("k,sd[3],l[3],lo[3],hi[3],hi,lo,kap[120]\n")
        fh.write("\n".join(out) + "\n")
    print("mvnormal_trunc_deep_tail", len(out), "of", len(rr), "rows")


if __name__ == "__main__":
    main()
