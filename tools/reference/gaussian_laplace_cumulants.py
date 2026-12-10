"""mpmath references for the cumulants to order 7 of the Gaussian-lasso law
(include/laplace/math/gaussian_laplace.hpp, gaussian_laplace_cumulants).

Run with python -I from the repository root. Writes
tests/data/reference/gaussian_laplace_cumulants.csv.

The law is proportional to N(beta; m, Sigma) exp(-sum_i lam_i |beta_i|). Sigma has one-factor
correlation, beta_i = m_i + sd_i (l_i z + sqrt(1 - l_i^2) e_i) with z, e_i independent standard
normals, so given z the coordinates are independent, beta_i ~ N(mu_i, tau_i^2) with
mu_i = m_i + sd_i l_i z and tau_i = sd_i sqrt(1 - l_i^2). Every expectation is the integral over z
of phi(z) prod_i U_i(z), where U_i(z) is the one-dimensional integral of (beta_i - c_i)^r against
N(beta_i; mu_i, tau_i^2) exp(-lam_i |beta_i|), c_i a centre. That integral is evaluated from its
definition on the two half-lines: on beta > 0 the integrand is exp(lam^2 tau^2 / 2 - lam mu) times
the density of N(mu - lam tau^2, tau^2), and with beta = nu + tau u,

    int_0^inf (beta - c)^r N(beta; nu, tau^2) dbeta = sum_j C(r, j) (nu - c)^(r - j) tau^j P_j(-nu / tau),
    P_j(a) = int_a^inf u^j phi(u) du = 2^(j/2 - 1) Gamma((j + 1)/2, a^2/2) / sqrt(pi)   (a >= 0),

and P_j(a) = E[u^j] - (-1)^j P_j(-a) for a < 0 (mpmath's gammainc); the negative half-line by
symmetry. The integral over z is mpmath's tanh-sinh on pieces cut around the mode of the
(log-concave) integrand. The mean is computed first; the central moments are then the integrals
with c = the mean, so the moments are never formed as raw moments minus powers of the mean; the
cumulants follow by kappa(S) = m(S) - sum_{B containing min S, B != S} kappa(B) m(S \\ B) (the
identity is checked against SymPy's log mgf in gaussian_laplace_cumulants_forms.py).

Each row is computed twice, at 60 digits and at 90 digits on cuts 1.3 times wider, and kept only
when the two agree within 1e-28 relative for log I and 1e-24 of each order's scale
prod_q sqrt(var_{t_q}) for the cumulants. For k = 1 the raw moments are also checked against
mpmath's quadrature of the definition itself (beta^r times the integrand, 1e-20 relative).

Cases (one-factor Sigma, the first loading l_0 = c, the others uniform in (-c, c)):
k = 1: lam sd in {0, 1e-3, 0.1, 0.5, 2, 8, 20}; the mode of a piece at the kink, at random,
or 4, 7.5 and 10 standard deviations off the kink.
k = 2, 3: c in {0, 0.5, 0.9, 0.99}; lam sd in {1e-3, 0.5, 2, 8, 20} (times a factor uniform in
(0.7, 1.3) per coordinate); the means at the kinks, random, off the kink by 4 sd on the even
coordinates, the first coordinate 7.5 sd off and the others at their kinks ("nearly pruned"),
the first 10 sd off.

With the argument k45 it writes gaussian_laplace_cumulants_k45.csv instead: k = 4 and 5,
c in {0.5, 0.9}, lam sd in {0.5, 2, 8}, means at the kinks or random, the same columns with KM = 5
and C(5 + 7, 7) = 792 cumulant slots (rows for a measurement, not for a test bound).

Columns (k <= KM = 3, unused slots 0): k, m[3], sd[3], l[3], lam[3], hi, lo of log I, then
kap[120]: the cumulants packed as log_mvn_trunc_cumulants packs them, in the row's own k (block
of order n at C(k + n - 1, n - 1), sorted tuples lexicographic, position 0 unused), padded with 0
to C(3 + 7, 7) = 120. All hexadecimal.
"""
import itertools
import multiprocessing
import random
import sys

import mpmath as mp
import numpy as np
from scipy import optimize
from scipy.special import log_ndtr

OUT = "tests/data/reference"
KM = 3
R = 7
NKAP = 120  # C(KM + R, R)


def tuples(k, r):
    return list(itertools.combinations_with_replacement(range(k), r))


def tuples_or_upto(k):
    """position 0 and the packed tuples of orders 1..R"""
    return [()] + packed(k)


def rows45(rng):
    """k = 4, 5 (measured, not bounded): c in {0.5, 0.9}, lam sd in {0.5, 2, 8}, means at the kinks or random"""
    out = []
    for k in (4, 5):
        for c in (0.5, 0.9):
            for t in (0.5, 2.0, 8.0):
                for mode in ("zero", "random"):
                    sd = [rng.uniform(0.5, 2.0) for _ in range(k)]
                    l = [rng.uniform(-c, c) for _ in range(k)]
                    l[0] = c
                    lam = [t / s * rng.uniform(0.7, 1.3) for s in sd]
                    m = [0.0] * k if mode == "zero" else [s * rng.uniform(-1.5, 1.5) for s in sd]
                    out.append((k, m, sd, l, lam))
    return out


def packed(k):
    """the sorted tuples of orders 1..R in the packing of log_mvn_trunc_cumulants, after position 0"""
    return [t for r in range(1, R + 1) for t in tuples(k, r)]


def log_J_double(mu, tau, lam):
    lt = lam * tau
    return 0.5 * lt * lt + np.logaddexp(-lam * mu + log_ndtr(mu / tau - lt), lam * mu + log_ndtr(-mu / tau - lt))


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


def one_dim(mu, tau, lam, c, rmax):
    """[int (beta - c)^r N(beta; mu, tau^2) exp(-lam |beta|) dbeta], r = 0..rmax"""
    e = lam * lam * tau * tau / 2
    up = half_line(mu - lam * tau * tau, tau, c, rmax, True)
    dn = half_line(mu + lam * tau * tau, tau, c, rmax, False)
    ep, en = mp.exp(e - lam * mu), mp.exp(e + lam * mu)
    return [ep * up[r] + en * dn[r] for r in range(rmax + 1)]


def expectations(m, sd, l, lam, dps, wscale, centre, ts):
    """log I and E[prod_q (beta_{t_q} - centre_{t_q})] for each tuple t in ts"""
    k = len(m)
    tau_d = [s * np.sqrt(1 - x * x) for s, x in zip(sd, l)]
    factor = any(x != 0 for x in l)
    fd = lambda z: -0.5 * z * z + sum(log_J_double(m[i] + sd[i] * l[i] * z, tau_d[i], lam[i]) for i in range(k))
    if factor:
        zs = np.linspace(-60, 60, 2401)
        z0 = zs[np.argmax([fd(z) for z in zs])]
        z0 = optimize.minimize_scalar(lambda z: -fd(z), bounds=(z0 - 0.1, z0 + 0.1), method="bounded",
                                      options={"xatol": 1e-12}).x
        h = 1e-4
        w = 1 / np.sqrt(max(-(fd(z0 + h) - 2 * fd(z0) + fd(z0 - h)) / h ** 2, 1e-6))
    else:
        z0, w = 0.0, 1.0
    with mp.workdps(dps):
        M = [mp.mpf(x) for x in m]
        SD = [mp.mpf(x) for x in sd]
        L = [mp.mpf(x) for x in l]
        LA = [mp.mpf(x) for x in lam]
        TAU = [SD[i] * mp.sqrt(1 - L[i] ** 2) for i in range(k)]
        C = [mp.mpf(x) for x in centre]
        F0 = mp.mpf(fd(z0))
        cache = {}

        def cond(z):
            """phi(z) exp(-F0) prod_i of the per-coordinate integrals, as a list per coordinate"""
            if z in cache:
                return cache[z]
            lf = -z * z / 2 - F0
            U = []
            for i in range(k):
                u = one_dim(M[i] + SD[i] * L[i] * z, TAU[i], LA[i], C[i], R)
                U.append(u)
            cache[z] = (mp.exp(lf), U)
            return cache[z]

        def value(z, t):
            f, U = cond(z)
            v = f
            for i in range(k):
                v *= U[i][t.count(i)]
            return v

        if factor:
            W = mp.mpf(w) * wscale
            Z0 = mp.mpf(z0)
            pts = [-mp.inf] + [Z0 + d * W for d in (-40, -12, -4, -1, 0, 1, 4, 12, 40)] + [mp.inf]
            integ = lambda t: mp.quad(lambda z: mp.mpf(0) if abs(z) > 1e6 else value(z, t), pts)
            norm = 1 / mp.sqrt(2 * mp.pi)
        else:
            integ = lambda t: value(mp.mpf(0), t)
            norm = mp.mpf(1)
        I0 = integ(())
        logI = mp.log(I0 * norm) + F0
        return logI, {t: integ(t) / I0 for t in ts}


def cumulants(mom, t):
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


def law(m, sd, l, lam, dps, wscale):
    k = len(m)
    logI, E1 = expectations(m, sd, l, lam, dps, wscale, [0.0] * k, [(i,) for i in range(k)])
    with mp.workdps(dps):
        mean = [E1[(i,)] for i in range(k)]
        ts = [t for r in range(2, R + 1) for t in tuples(k, r)]
        _, mom = expectations(m, sd, l, lam, dps, wscale, mean, ts)
        out = {(i,): mean[i] for i in range(k)}
        for t in ts:
            out[t] = cumulants(mom, t)
        return logI, out


def check_k1(m, sd, lam, logI, kap):
    """k = 1: log I and the cumulants from mpmath's quadrature of the definition, the integrand
    divided by the reference I (so that it is of order one) and cut at the kink and around the mode
    at fractions and multiples of the width"""
    with mp.workdps(40):
        m, sd, lam = mp.mpf(m), mp.mpf(sd), mp.mpf(lam)
        mode = m - lam * sd * sd if m > lam * sd * sd else (m + lam * sd * sd if m < -lam * sd * sd else mp.mpf(0))
        wd = min(sd, 1 / lam) if lam > 0 else sd
        f = lambda x: mp.exp(-(x - m) ** 2 / (2 * sd * sd) - lam * abs(x) - logI) / (sd * mp.sqrt(2 * mp.pi))
        pts = sorted(set([-mp.inf, mp.mpf(0), mp.inf] + [mode + d * wd for d in (-40, -12, -4, -1, 0, 1, 4, 12, 40)]))
        I0 = mp.quad(f, pts)
        E1 = mp.quad(lambda x: x * f(x), pts) / I0
        mom = {(): 1, (0,): 0}
        for r in range(2, R + 1):
            mom[(0,) * r] = mp.quad(lambda x: (x - E1) ** r * f(x), pts) / I0
        good = abs(mp.log(I0)) <= mp.mpf(10) ** -25 and abs(E1 - kap[(0,)]) <= mp.mpf(10) ** -25 * sd
        var = mom[(0, 0)]
        for r in range(2, R + 1):
            t = (0,) * r
            good = good and abs(cumulants(mom, t) - kap[t]) <= mp.mpf(10) ** -25 * var ** (mp.mpf(r) / 2)
        return good


def rows(rng):
    out = []
    for t in (0.0, 1e-3, 0.1, 0.5, 2.0, 8.0, 20.0):
        for mode in ("zero", "random", 4.0, 7.5, 10.0):
            s = rng.uniform(0.5, 2.0)
            lam = t / s
            if mode == "zero":
                m = 0.0
            elif mode == "random":
                m = s * rng.uniform(-1.5, 1.5)
            else:
                m = rng.choice((-1, 1)) * s * (t + mode)
            out.append((1, [m], [s], [0.0], [lam]))
    for k in (2, 3):
        for c in (0.0, 0.5, 0.9, 0.99):
            for t in (1e-3, 0.5, 2.0, 8.0, 20.0):
                for mode in ("zero", "random", "far", "pruned", "beyond"):
                    sd = [rng.uniform(0.5, 2.0) for _ in range(k)]
                    l = [rng.uniform(-c, c) for _ in range(k)]
                    l[0] = c
                    lam = [t / s * rng.uniform(0.7, 1.3) for s in sd]
                    sg = [rng.choice((-1, 1)) for _ in range(k)]
                    if mode == "zero":
                        m = [0.0] * k
                    elif mode == "random":
                        m = [s * rng.uniform(-1.5, 1.5) for s in sd]
                    elif mode == "far":
                        m = [sg[i] * s * (lam[i] * s + 4) if i % 2 == 0 else s * rng.uniform(-1, 1)
                             for i, s in enumerate(sd)]
                    else:
                        off = 7.5 if mode == "pruned" else 10.0
                        m = [sg[0] * sd[0] * (lam[0] * sd[0] + off)] + [0.0] * (k - 1)
                    out.append((k, m, sd, l, lam))
    return out


def row(r):
    k, m, sd, l, lam, km = r
    nkap = len(tuples_or_upto(km))
    a = law(m, sd, l, lam, 60, 1.0)
    b = law(m, sd, l, lam, 90, 1.3)
    with mp.workdps(90):
        if abs(a[0] - b[0]) > mp.mpf(10) ** -28 * max(1, abs(b[0])):
            print("disagree logI", r, file=sys.stderr)
            return None
        var = [b[1][(i, i)] for i in range(k)]
        for t, v in b[1].items():
            scale = mp.mpf(1)
            for q in t:
                scale *= mp.sqrt(var[q])
            if abs(a[1][t] - v) > mp.mpf(10) ** -24 * scale:
                print("disagree", t, r, file=sys.stderr)
                return None
        if k == 1 and not check_k1(m[0], sd[0], lam[0], b[0], b[1]):
            print("disagree with the definition's quadrature", r, file=sys.stderr)
            return None
        hi = float(b[0])
        lo = float(b[0] - mp.mpf(hi))
        kap = [0.0] + [float(b[1][t]) for t in packed(k)]
    pad = lambda v, n: list(v) + [0.0] * (n - len(v))
    cols = [float(k)] + pad(m, km) + pad(sd, km) + pad(l, km) + pad(lam, km) + [hi, lo] + pad(kap, nkap)
    return ",".join(float.hex(float(x)) for x in cols)


def main():
    rng = random.Random(20261209)
    k45 = len(sys.argv) > 1 and sys.argv[1] == "k45"
    km = 5 if k45 else KM
    nkap = len(tuples_or_upto(km))
    rr = [r + (km,) for r in (rows45(rng) if k45 else rows(rng))]
    if len(sys.argv) > 1 and not k45:  # a quick subset: every n-th row
        rr = rr[:: int(sys.argv[1])]
    name = "gaussian_laplace_cumulants_k45" if k45 else "gaussian_laplace_cumulants"
    with multiprocessing.Pool(8) as pool:
        out = [o for o in pool.map(row, rr, chunksize=1) if o is not None]
    with open(f"{OUT}/{name}.csv", "w") as fh:
        fh.write(f"k,m[{km}],sd[{km}],l[{km}],lam[{km}],hi,lo,kap[{nkap}]\n")
        fh.write("\n".join(out) + "\n")
    print(name, len(out), "of", len(rr), "rows")


if __name__ == "__main__":
    main()
