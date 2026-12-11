"""Reference values of the derivatives of log F and log(1 - F) in the parameters of the Poisson
mixtures negbin2, negbin1 and pig, orders 1 to 6, every component, at counts at and above the mean.

Usage (from the repository root):  python -I tools/reference/distrib_poisson_mixture_cdf.py

File tests/data/reference/distrib_poisson_mixture_cdf.csv, one row per value:
    law (0 negbin2, 1 negbin1, 3 pig), upper (0 log F, 1 log(1 - F)), k, K, s, hi, lo, mu, q
with k = floor(y), s the number of derivatives in the second parameter (K - s in mu), q = theta for
the negative binomials and alpha for pig; hi, lo, mu, q in hexadecimal.

Method: from the definition F(k) = sum_(y <= k) p(y). Each mass is carried as its Taylor polynomial
of degree 6 in (d mu, d q) at the point, in mpmath, walking up from y = 0:
    negbin2 (shape r = theta):      p(0) = (1 + mu / theta)^-theta,
    negbin1 (shape r = mu / theta): p(0) = (1 + theta)^(-mu / theta),
    p(y + 1) = p(y) (y + r) / (y + 1) c, with c = mu / (theta + mu) (negbin2), theta / (1 + theta) (negbin1);
    pig, with s = sqrt(mu^2 + alpha^2) and c = mu alpha / (mu + s), from the Bessel recurrence
    K_(nu + 1) = K_(nu - 1) + (2 nu / alpha) K_nu at nu = y - 1/2:
    p(0) = e^(s - mu - alpha), p(1) = c p(0), p(y + 1) = c / (y + 1) (c p(y - 1) / y + (2 y - 1) / alpha p(y)).
log F is the logarithm of the summed polynomial; the derivative of order (K - s, s) is its coefficient
times (K - s)! s!. 1 - F is formed as 1 - F at a precision raised by the bits it loses. The polynomial
arithmetic is a reference device only; it shares nothing with the library's routes (no mixing
integral, no incomplete gamma or beta function).

Checks: each value at 300 and at 400 bits, kept if the two agree to 2^-80 relative; F(k) at order 0
against mpmath.betainc (F = I_p(r, k + 1), p = 1 - c) for the negative binomials, and the mass p(k)
of the recurrence against mpmath.besselk for pig, both to 2^-200 relative.

Points: the mixing law's rate sets the length w of the walk a summation of the upper tail would take,
w = (38.1 + ln(1 / (1 - q))) / (1 - q) with q = 1 / (1 + rate) (rate theta / mu for negbin2, 1 / theta
for negbin1, f(alpha / mu) / 2 for pig, f(rho) = sqrt(1 + rho^2) - 1). The second parameter is set
from w in 80, 100, 125, 150, 200, 240, 1000, 1e4, at mu = 4.5, 60 and 500, which places points on both
sides of any cut on w between 100 and 240; the counts are ceil(mu), mu + sd, mu + 4 sd and the far
upper tail where the geometric bound puts 1 - F near e^-90 (sd the standard deviation), at most 3000.
pig also at mu = 1 and 20 with alpha = 0.001, 0.02 and 0.5, the heavy-tailed end, at ceil(mu),
mu + sd and 3 mu + 50.
"""
import math
from pathlib import Path

import mpmath

OUT = Path(__file__).resolve().parents[2] / "tests" / "data" / "reference" / "distrib_poisson_mixture_cdf.csv"
AGREE = mpmath.mpf(2) ** -80
N = 6  # degree of the Taylor polynomials
IDX = [(r, s) for r in range(N + 1) for s in range(N + 1 - r)]
POS = {i: n for n, i in enumerate(IDX)}
PAIRS = [(POS[a], POS[b], POS[(a[0] + b[0], a[1] + b[1])]) for a in IDX for b in IDX if sum(a) + sum(b) <= N]
KMAX = 3000


# ---------------------------------------------------------------- truncated bivariate polynomials
class Ser:
    """A polynomial of degree N in (d mu, d q), coefficients in the order of IDX."""

    def __init__(self, c=None):
        self.c = c if c is not None else [mpmath.mpf(0)] * len(IDX)

    @staticmethod
    def const(v):
        s = Ser()
        s.c[0] = mpmath.mpf(v)
        return s

    @staticmethod
    def var(v, which):
        s = Ser.const(v)
        s.c[POS[(1, 0) if which == 0 else (0, 1)]] = mpmath.mpf(1)
        return s

    def __add__(self, o):
        o = o if isinstance(o, Ser) else Ser.const(o)
        return Ser([a + b for a, b in zip(self.c, o.c)])

    __radd__ = __add__

    def __neg__(self):
        return Ser([-a for a in self.c])

    def __sub__(self, o):
        return self + (-(o if isinstance(o, Ser) else Ser.const(o)))

    def __rsub__(self, o):
        return Ser.const(o) - self

    def __mul__(self, o):
        if not isinstance(o, Ser):
            o = mpmath.mpf(o)
            return Ser([a * o for a in self.c])
        out = [mpmath.mpf(0)] * len(IDX)
        x, y = self.c, o.c
        for i, j, k in PAIRS:
            out[k] += x[i] * y[j]
        return Ser(out)

    __rmul__ = __mul__

    def x0(self):
        return self.c[0]


def compose(coeffs, X):
    """f(X) from the Taylor coefficients f^(n)(x0) / n! of f at X's value"""
    d = X - X.x0()
    out, pw = Ser(), Ser.const(1)
    for n, f in enumerate(coeffs):
        if n > 0:
            pw = pw * d
        if f != 0:
            out = out + pw * f
    return out


def sqrt_s(X):
    x0 = X.x0()
    return compose([mpmath.binomial(mpmath.mpf(1) / 2, n) * x0 ** (mpmath.mpf(1) / 2 - n) for n in range(N + 1)], X)


def inv_s(X):
    x0 = X.x0()
    return compose([(-1) ** n / x0 ** (n + 1) for n in range(N + 1)], X)


def exp_s(X):
    e = mpmath.exp(X.x0())
    return compose([e / mpmath.factorial(n) for n in range(N + 1)], X)


def log_s(X):
    x0 = X.x0()
    return compose([mpmath.log(x0)] + [(-1) ** (n + 1) / (n * x0 ** n) for n in range(1, N + 1)], X)


# ---------------------------------------------------------------- the lower sums
def lower_sum(law, k, mu, q):
    """F(k) and p(k) as polynomials"""
    M, Q = Ser.var(mu, 0), Ser.var(q, 1)
    if law == 3:
        s = sqrt_s(M * M + Q * Q)
        # s - mu - alpha without cancellation: the larger of mu, alpha taken out
        base = (M * M * inv_s(s + Q) - M) if q >= mu else (Q * Q * inv_s(s + M) - Q)
        c = M * Q * inv_s(M + s)
        ia = inv_s(Q)
        p0 = exp_s(base)
        tot, prev, cur = p0, None, p0
        if k >= 1:
            prev, cur = p0, c * p0
            tot = tot + cur
            for y in range(1, k):
                nxt = c * (c * prev * (mpmath.mpf(1) / y) + ia * cur * (2 * y - 1)) * (mpmath.mpf(1) / (y + 1))
                prev, cur = cur, nxt
                tot = tot + cur
        return tot, cur
    if law == 0:
        R = Q
        c = M * inv_s(Q + M)
        p0 = exp_s(-(R * log_s(1 + M * inv_s(Q))))
    else:
        R = M * inv_s(Q)
        c = Q * inv_s(1 + Q)
        p0 = exp_s(-(R * log_s(1 + Q)))
    tot = cur = p0
    for y in range(k):
        cur = cur * ((R + y) * c * (mpmath.mpf(1) / (y + 1)))
        tot = tot + cur
    return tot, cur


def side_polys(law, k, mu, q, prec):
    """log F and log(1 - F) as polynomials, and p(k)'s value"""
    with mpmath.workprec(prec):
        F, pk = lower_sum(law, k, mu, q)
        LF = log_s(F)
        c = 1 - F.x0()
    lost = max(0, int(-mpmath.log(c, 2))) if c > 0 else 10 ** 6
    with mpmath.workprec(prec + lost + 40):
        F2, _ = lower_sum(law, k, mu, q) if lost > 20 else (F, pk)
        LS = log_s(1 - F2)
    return LF, LS, F.x0(), pk.x0()


def derivs_of(L):
    return {(r + s, s): L.c[POS[(r, s)]] * mpmath.factorial(r) * mpmath.factorial(s) for (r, s) in IDX if r + s > 0}


def check_order0(law, k, mu, q, F, pk):
    with mpmath.workprec(500):
        mu, q = mpmath.mpf(mu), mpmath.mpf(q)
        if law == 3:
            s = mpmath.sqrt(mu * mu + q * q)
            v = mpmath.sqrt(2 * q / mpmath.pi) * mpmath.exp(s - mu) * (mu * q / (mu + s)) ** k \
                * mpmath.besselk(k - mpmath.mpf(1) / 2, q) / mpmath.factorial(k)
            assert abs(v - pk) <= mpmath.mpf(2) ** -200 * abs(v), (law, k, mu, q, v, pk)
            return
        r, p = (q, q / (q + mu)) if law == 0 else (mu / q, 1 / (1 + q))
        v = mpmath.betainc(r, k + 1, 0, p, regularized=True)
        assert abs(v - F) <= mpmath.mpf(2) ** -200 * abs(v), (law, k, mu, q, v, F)


# ---------------------------------------------------------------- the points
def walk(rate):
    omq = rate / (1.0 + rate)
    return (38.1 + math.log(1.0 / omq)) / omq


def rate_for_walk(w):
    lo, hi = 1e-12, 1e6  # walk decreases in the rate
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        lo, hi = (mid, hi) if walk(mid) > w else (lo, mid)
    return math.sqrt(lo * hi)


def second_param(law, mu, rate):
    if law == 0:
        return rate * mu
    if law == 1:
        return 1.0 / rate
    f = 2.0 * rate  # f(rho) = 2 rate, rho = sqrt((1 + f)^2 - 1)
    return mu * math.sqrt(f * (2.0 + f))


def sd_of(law, mu, q):
    if law == 0:
        return math.sqrt(mu + mu * mu / q)
    if law == 1:
        return math.sqrt(mu * (1.0 + q))
    s = math.hypot(mu, q)
    return math.sqrt(mu + mu * mu * (s + mu) / (q * q))  # mu + mu^3 / nu, nu = mu (s - mu)


def counts(law, mu, q, rate):
    sd = sd_of(law, mu, q)
    k_far = mu + 4.0 * sd + 90.0 * (1.0 + rate) / rate  # e^-90 by the geometric bound from mu + 4 sd
    ks = {math.ceil(mu), math.ceil(mu + sd), math.ceil(mu + 4.0 * sd), math.ceil(k_far)}
    return sorted(k for k in ks if k <= KMAX)


def points():
    pts = []
    for law in (0, 1, 3):
        for mu in (4.5, 60.0, 500.0):
            for w in (80.0, 100.0, 125.0, 150.0, 200.0, 240.0, 1e3, 1e4):
                rate = rate_for_walk(w)
                q = float(second_param(law, mu, rate))
                pts += [(law, k, mu, q) for k in counts(law, mu, q, rate)]
    for mu in (1.0, 20.0):
        for al in (1e-3, 0.02, 0.5):
            sd = sd_of(3, mu, al)
            ks = {math.ceil(mu), math.ceil(mu + sd), math.ceil(3.0 * mu + 50.0)}
            pts += [(3, k, mu, al) for k in sorted(ks) if k <= KMAX]
    return pts


def main():
    pts = points()
    n = dropped = 0
    with open(OUT, "w", newline="\n") as f:
        f.write("law,upper,k,K,s,hi,lo,mu,q\n")
        for i, (law, k, mu, q) in enumerate(pts):
            LF3, LS3, _, _ = side_polys(law, k, mu, q, 300)
            LF4, LS4, F, pk = side_polys(law, k, mu, q, 400)
            check_order0(law, k, mu, q, F, pk)
            for upper, lo_, hi_ in ((0, derivs_of(LF3), derivs_of(LF4)), (1, derivs_of(LS3), derivs_of(LS4))):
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
            print(f"{i + 1}/{len(pts)} law {law} k {k} mu {mu} q {q:.6g} w {walk_of(law, mu, q):.4g}", flush=True)
    print(f"{OUT.name}: {len(pts)} points, {n} rows ({dropped} dropped)")


def walk_of(law, mu, q):
    if law == 0:
        return walk(q / mu)
    if law == 1:
        return walk(1.0 / q)
    rho = q / mu
    return walk(0.5 * rho * rho / (1.0 + math.sqrt(1.0 + rho * rho)))


if __name__ == "__main__":
    main()
