"""Reference values of the derivatives of log F and log(1 - F) in the parameters of negbin2,
negbin1 and binomial, orders 1 to 6, every component.

Usage (from the repository root):  python -I tools/reference/distrib_ibeta_cdf.py [law]

File tests/data/reference/distrib_ibeta_cdf.csv, one row per value:
    law (0 negbin2, 1 negbin1, 2 binomial), upper (0 log F, 1 log(1 - F)), k, K, s, hi, lo, mu, q
with k = floor(y), s the number of derivatives in theta (K - s in mu; s = 0 for the binomial),
q = theta for the negative binomials and the size n for the binomial; hi, lo, mu, q in hexadecimal.

Method: from the definition F(k) = sum_(j <= k) p(j). Each mass p(j) is carried as its Taylor
polynomial of degree 6 in (d mu, d theta) at the point, in mpmath: p(k) from its logarithm
(log-gamma composed with the shape, logarithms of the inner maps, then the exponential), the
others by the ratio p(j - 1) / p(j), a rational function of the parameters, walking down from k
until the masses are negligible below the mode (2^-(prec + 40) of the sum). log F is the logarithm
of the summed polynomial; the derivative of order (K - s, s) is its coefficient times (K - s)! s!.
1 - F is formed as 1 - F at a precision raised by the bits it loses, except for the binomial,
where 1 - F(k; n, mu) = F(n - k - 1; n, 1 - mu) is again a lower sum (1 - mu formed exactly).
The polynomial arithmetic is a reference device only. The library's route is the generic sum of
the mass (generic_cdf.hpp), which shares nothing with it; the closed forms of
tools/reference/distrib_ibeta_cdf_forms.py, measured against these values, are not used by the
library. The file is read by benchmarks/distrib_ibeta_cdf_generic.cpp, not by a test.

Each value is computed at 300 and at 400 bits and kept if the two agree to 2^-80 relative.
The order-0 value is checked against mpmath.betainc at every point (the cdf identities
F = I_p(theta, k + 1) for negbin2, I_p(mu / theta, k + 1) with p = 1 / (1 + theta) for negbin1,
1 - I_mu(k + 1, n - k) for the binomial) to 2^-150 relative, where betainc converges.

Points: where the functions are hard. Tails (k far below and above the mean), small and large
size (theta from 0.005 to 5000 for negbin2; for negbin1 theta from 1e-4, the Poisson limit, where
mu / theta is large, to 200), mu near 0, the binomial's mu near 0 and 1 and n from 1 to 1e5, and
counts near the mean (the incomplete beta's change of side and of method lies near x = a / (a + b)).
"""
import math
import sys
from pathlib import Path

import mpmath

OUT = Path(__file__).resolve().parents[2] / "tests" / "data" / "reference" / "distrib_ibeta_cdf.csv"
AGREE = mpmath.mpf(2) ** -80
N = 6  # degree of the Taylor polynomials
IDX = [(r, s) for r in range(N + 1) for s in range(N + 1 - r)]


# ---------------------------------------------------------------- truncated bivariate polynomials
class Ser:
    def __init__(self, c=None):
        self.c = c if c is not None else {i: mpmath.mpf(0) for i in IDX}

    @staticmethod
    def const(v):
        s = Ser()
        s.c[(0, 0)] = mpmath.mpf(v)
        return s

    @staticmethod
    def var(v, which):
        s = Ser.const(v)
        s.c[(1, 0) if which == 0 else (0, 1)] = mpmath.mpf(1)
        return s

    def __add__(self, o):
        o = o if isinstance(o, Ser) else Ser.const(o)
        return Ser({i: self.c[i] + o.c[i] for i in IDX})

    __radd__ = __add__

    def __neg__(self):
        return Ser({i: -self.c[i] for i in IDX})

    def __sub__(self, o):
        return self + (-(o if isinstance(o, Ser) else Ser.const(o)))

    def __rsub__(self, o):
        return Ser.const(o) - self

    def __mul__(self, o):
        if not isinstance(o, Ser):
            o = mpmath.mpf(o)
            return Ser({i: self.c[i] * o for i in IDX})
        out = {i: mpmath.mpf(0) for i in IDX}
        for (r1, s1), v1 in self.c.items():
            if v1 == 0:
                continue
            for (r2, s2), v2 in o.c.items():
                if r1 + r2 + s1 + s2 <= N and v2 != 0:
                    out[(r1 + r2, s1 + s2)] += v1 * v2
        return Ser(out)

    __rmul__ = __mul__

    def x0(self):
        return self.c[(0, 0)]


def powers(X):
    """the powers 0..N of X - X(0)"""
    d = X - X.x0()
    p = [Ser.const(1)]
    for _ in range(N):
        p.append(p[-1] * d)
    return p


def compose(coeffs, pw):
    """sum_n coeffs[n] (X - X0)^n with pw = powers(X)"""
    out = Ser()
    for n, f in enumerate(coeffs):
        if f != 0:
            for i in IDX:
                out.c[i] += f * pw[n].c[i]
    return out


def log_c(x0):
    return [mpmath.log(x0)] + [(-1) ** (n + 1) / (n * x0 ** n) for n in range(1, N + 1)]


def exp_c(x0):
    e = mpmath.exp(x0)
    return [e / mpmath.factorial(n) for n in range(N + 1)]


def inv_c(x0):
    return [(-1) ** n / x0 ** (n + 1) for n in range(N + 1)]


def lgamma_c(x0):
    return [mpmath.loggamma(x0)] + [mpmath.polygamma(n - 1, x0) / mpmath.factorial(n) for n in range(1, N + 1)]


def slog(X):
    return compose(log_c(X.x0()), powers(X))


# ---------------------------------------------------------------- the laws
def lower_sum(law, k, mu, q):
    """the polynomial of F(k) = sum_(j <= k) p(j) in (d mu, d theta); for the binomial q = n and
    mu may be the polynomial of 1 - mu"""
    if law == 2:
        n = mpmath.mpf(q)
        m = mu if isinstance(mu, Ser) else Ser.var(mu, 0)
        lp = slog(m) * k + slog(1 - m) * (n - k) + Ser.const(mpmath.log(mpmath.binomial(n, k)))
        inner, inner_pw = None, None
        fac = (1 - m) * compose(inv_c(m.x0()), powers(m))  # (1 - mu) / mu
        mode = n * m.x0()
    else:
        M, T = Ser.var(mu, 0), Ser.var(q, 1)
        if law == 0:
            shape = T
            lp = (compose(lgamma_c(k + T.x0()), powers(T + k)) - compose(lgamma_c(T.x0()), powers(T))
                  - Ser.const(mpmath.loggamma(k + 1)) + T * slog(T) + slog(M) * k - (T + k) * slog(T + M))
            fac = (T + M) * compose(inv_c(M.x0()), powers(M))  # 1 / (1 - p)
        else:
            shape = M * compose(inv_c(T.x0()), powers(T))
            lp = (compose(lgamma_c(k + shape.x0()), powers(shape + k)) - compose(lgamma_c(shape.x0()), powers(shape))
                  - Ser.const(mpmath.loggamma(k + 1)) - shape * slog(1 + T) + (slog(T) - slog(1 + T)) * k)
            fac = (1 + T) * compose(inv_c(T.x0()), powers(T))  # 1 / (1 - p)
        inner_pw = powers(shape)
        r0, p0 = shape.x0(), (T.x0() / (T.x0() + M.x0()) if law == 0 else 1 / (1 + T.x0()))
        mode = (r0 - 1) * (1 - p0) / p0
    term = compose(exp_c(lp.x0()), powers(lp))
    tot = term
    eps = mpmath.mpf(2) ** -(mpmath.mp.prec + 40)
    j = k
    while j > 0:
        # p(j - 1) = p(j) * j / (j - 1 + shape) / (1 - p)  (negative binomials), * j / (n - j + 1) * (1 - mu) / mu
        if law == 2:
            ratio = fac * (mpmath.mpf(j) / (n - j + 1))
        else:
            ratio = compose(inv_c(j - 1 + r0), inner_pw) * fac * j
        term = term * ratio
        tot = tot + term
        j -= 1
        if j < mode and abs(term.x0()) < eps * abs(tot.x0()):
            break
    return tot


def side_poly(law, upper, k, mu, q):
    if law == 2:
        if upper:
            return lower_sum(2, int(q) - k - 1, 1 - Ser.var(mu, 0), q)
        return lower_sum(2, k, mu, q)
    F = lower_sum(law, k, mu, q)
    if not upper:
        return F
    c = 1 - F.x0()
    lost = max(0, int(-mpmath.log(c, 2))) if c > 0 else 10 ** 6
    if lost > 20:
        with mpmath.workprec(mpmath.mp.prec + lost + 40):
            return 1 - lower_sum(law, k, mu, q)
    return 1 - F


def derivs(law, upper, k, mu, q, prec):
    """{(K, s): d^K log S / dmu^(K-s) dtheta^s}"""
    with mpmath.workprec(prec):
        S = side_poly(law, upper, k, mu, q)
        L = slog(S)
        return {(r + s, s): L.c[(r, s)] * mpmath.factorial(r) * mpmath.factorial(s)
                for (r, s) in IDX if 0 < r + s and (law < 2 or s == 0)}, L.x0()


def betainc_check(law, k, mu, q, logF):
    with mpmath.workprec(400):
        try:
            if law == 0:
                v = mpmath.betainc(q, k + 1, 0, mpmath.mpf(q) / (mpmath.mpf(q) + mu), regularized=True)
            elif law == 1:
                v = mpmath.betainc(mpmath.mpf(mu) / q, k + 1, 0, 1 / (1 + mpmath.mpf(q)), regularized=True)
            else:
                v = mpmath.betainc(q - k, k + 1, 0, 1 - mpmath.mpf(mu), regularized=True)
        except (ValueError, mpmath.libmp.NoConvergence):
            return False
        assert abs(mpmath.log(v) - logF) <= mpmath.mpf(2) ** -150 * max(1, abs(logF)), (law, k, mu, q, v, logF)
        return True


def points():
    pts = []
    for mu in (0.001, 0.05, 1.0, 20.0, 500.0):
        for th in (0.005, 0.2, 3.0, 60.0, 5000.0):
            m, sd = mu, math.sqrt(mu + mu * mu / th)
            ks = {0, 1, int(m / 5), int(m - sd), int(m), int(m + sd), int(m + 4 * sd) + 1}
            pts += [(0, k, mu, th) for k in sorted(ks) if 0 <= k <= 5000]
    for mu in (0.01, 0.5, 10.0, 300.0):
        for th in (1e-4, 0.02, 0.5, 10.0, 200.0):
            m, sd = mu, math.sqrt(mu * (1 + th))
            ks = {0, 1, int(m / 5), int(m - sd), int(m), int(m + sd), int(m + 4 * sd) + 1}
            pts += [(1, k, mu, th) for k in sorted(ks) if 0 <= k <= 5000]
    for n in (1, 5, 40, 1000, 100000):
        for mu in (1e-6, 1e-3, 0.1, 0.5, 0.9, 0.999, 1 - 1e-6):
            m, sd = n * mu, math.sqrt(n * mu * (1 - mu))
            ks = {0, int(m - 3 * sd), int(m), int(m + 3 * sd) + 1, n - 1}
            pts += [(2, k, mu, float(n)) for k in sorted(ks) if 0 <= k <= n - 1]
    return pts


def main():
    only = int(sys.argv[1]) if len(sys.argv) > 1 else None
    pts = [p for p in points() if only is None or p[0] == only]
    out = OUT if only is None else OUT.with_name(f"{OUT.stem}_law{only}.csv")
    n = dropped = checked = 0
    with open(out, "w", newline="\n") as f:
        f.write("law,upper,k,K,s,hi,lo,mu,q\n")
        for law, k, mu, q in pts:
            for upper in (0, 1):
                lo_, v0 = derivs(law, upper, k, mu, q, 300)
                hi_, v1 = derivs(law, upper, k, mu, q, 400)
                if upper == 0:
                    checked += betainc_check(law, k, mu, q, v1)
                for (K, s), c in sorted(hi_.items()):
                    if c == 0 or abs(lo_[(K, s)] - c) > AGREE * abs(c):
                        dropped += 1
                        continue
                    hv = float(c)
                    if not math.isfinite(hv) or abs(hv) < 2.2250738585072014e-308:
                        dropped += 1
                        continue
                    lv = float(c - mpmath.mpf(hv))
                    f.write(f"{law},{upper},{k},{K},{s},{hv.hex()},{lv.hex()},{float(mu).hex()},{float(q).hex()}\n")
                    n += 1
            f.flush()
    print(f"{out.name}: {len(pts)} points, {n} rows ({dropped} dropped), order 0 checked against betainc at {checked} points")


if __name__ == "__main__":
    main()
