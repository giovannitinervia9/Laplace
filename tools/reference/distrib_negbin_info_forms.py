"""SymPy checks of the forms of the negative binomial's expected information that
include/laplace/distrib/negbin_info.hpp transcribes (part 1; the references are written by
distrib_negbin_info.py).

Usage (from the repository root):  python -I tools/reference/distrib_negbin_info_forms.py
Prints each check and its residual; exits with status 1 on any disagreement.

Shape r > 0, mean m > 0, x = m / r, l(r, m; y) the log-mass of distrib_negbin_info.py.
  1. I_mm = r/(m(m+r)) and I_mr = 0: -l_mm and -l_mr are affine in y, so E replaces y by m.
  2. I_rr = psi_1(r) - E psi_1(Y + r) - m/(r(r+m)): -l_rr = psi_1(r) - psi_1(y + r) - m^2/(r(m+r)^2)
     - y/(m+r)^2, and E of the last two terms is m/(r(r+m)).
  3. The series I_rr = sum_(j>=2) (-x)^j A_j / (j r), A_j = sum_(i<j) i/(r+i): its coefficients are
     those of Newton's forward series, E C(Y, j) Delta^j psi_1(r) = (-x)^j/j (psi(r+j) - psi(r))
     for the negative binomial, checked at j = 1..8 symbolically (the factorial moment
     (r)_j x^j / j! times Delta^j psi_1(r) = (-1)^j B(r, j) (psi(r+j) - psi(r)), the latter checked
     for every j by mpmath); the j = 1 term against m/(r(r+m)); and the whole series against the
     sum over the support by mpmath at 120 bits.
  4. The derivative of each series term: d^(p+q) [(-1)^j m^j r^(-j-1) A_j / j] / dm^p dr^q equals
     (-1)^q (-x)^j / (m^p r^(q+1)) (j-1)!/(j-p)! sum_s C(q,s) (j+1)_(q-s) s! A_(j,s),
     A_(j,s) = sum_(i<j) i/(r+i) (r/(r+i))^s, for j = 2..7, p + q <= 4.
  5. The integral: e^(-rt) B(t) equals the plain Laplace-transform integrand minus
     e^(-rt)(1 - e^(-mt)); P - e^(-mt) = e^(-mt) expm1(D) with D = m (t-u) + r (z - log1p z);
     e^(-rt) P = e^(-(r+m)t) e^D; dD/dr = -(log1p(z) - z/(1+z)).
  6. The derivatives of the integrand, as assembled in shape_info_integrand<K>, against SymPy's
     derivatives of e^(-rt) B, at random points (t, m, r) evaluated at 60 digits, p + q <= 4.
  7. The table of the partials of r psi1(m u / r), u^p r^(1-p-q) R_pq(z), p + q <= 4.
"""
import random
import sys

import mpmath as mp
import sympy as sp

y, m, r, t, j_s = sp.symbols("y m r t j", positive=True)
ok = True


def report(name, res, tol=None):
    global ok
    good = (res == 0) if tol is None else (abs(res) <= tol)
    ok &= bool(good)
    print(f"{'ok  ' if good else 'FAIL'} {name}: {res}")


L = sp.loggamma(y + r) - sp.loggamma(r) - sp.loggamma(y + 1) + r * sp.log(r / (r + m)) + y * sp.log(m / (r + m))

# 1, 2
report("1. I_mm", sp.simplify(-sp.diff(L, m, 2).subs(y, m) - r / (m * (m + r))))
report("1. I_mr", sp.simplify(-sp.diff(L, m, r).subs(y, m)))
lrr = sp.diff(L, r, 2)
form = -(sp.polygamma(1, r) - sp.polygamma(1, y + r) - m**2 / (r * (m + r) ** 2) - y / (m + r) ** 2)
report("2. l_rr", sp.simplify(lrr - form))
report("2. E of the rational part", sp.simplify((m**2 / (r * (m + r) ** 2) + y / (m + r) ** 2).subs(y, m) - m / (r * (r + m))))

# 3
mp.mp.prec = 400  # the alternating difference loses about j bits
worst = mp.mpf(0)
for jj in range(1, 30):
    for rr in (mp.mpf("0.37"), mp.mpf(3), mp.mpf(41)):
        # Delta^j psi_1(r) = sum_k C(j,k) (-1)^(j-k) psi_1(r + k)
        lhs = sum(mp.binomial(jj, k) * (-1) ** (jj - k) * mp.psi(1, rr + k) for k in range(jj + 1))
        rhs = (-1) ** jj * mp.beta(rr, jj) * (mp.digamma(rr + jj) - mp.digamma(rr))
        worst = max(worst, abs(lhs - rhs) / abs(rhs))
report("3. Delta^j psi_1(r) = (-1)^j B(r, j)(psi(r+j) - psi(r)), j < 30 (max rel)", float(worst), 1e-60)
mp.mp.prec = 120
for jj in range(1, 9):
    fact_moment = sp.rf(r, jj) * (m / r) ** jj / sp.factorial(jj)
    coef = fact_moment * (-1) ** jj * sp.gamma(r) * sp.gamma(jj) / sp.gamma(r + jj)
    target = (-m / r) ** jj / jj
    report(f"3. coefficient j = {jj}", sp.simplify(sp.gammasimp(coef - target)))
x = m / r
report("3. j = 1 term against m/(r(r+m)) at order x", sp.simplify(sp.series(m / (r * (r + m)) - x / r, m, 0, 2).removeO()))


def series_rr(rr, mm, J=600):
    xx = mm / rr
    s, A = mp.mpf(0), mp.mpf(0)
    for jj in range(2, J):
        A += mp.mpf(jj - 1) / (rr + jj - 1)
        s += (-xx) ** jj * A / (jj * rr)
    return s


def sum_rr(rr, mm):
    q = mm / (rr + mm)
    pk = (rr / (rr + mm)) ** rr
    cdf, s, k = pk, mp.mpf(0), 0
    while True:
        S = 1 - cdf
        s += S / (rr + k) ** 2
        if k > mm and S < mp.mpf(2) ** -100:
            break
        pk *= q * (rr + k) / (k + 1)
        cdf += pk
        k += 1
    return s - mm / (rr * (rr + mm))


worst = mp.mpf(0)
for rr, mm in [(2, 0.9), (0.4, 0.15), (50, 20), (1e3, 3.0)]:
    rr, mm = mp.mpf(rr), mp.mpf(mm)
    a, b = series_rr(rr, mm), sum_rr(rr, mm)
    worst = max(worst, abs(a - b) / abs(b))
report("3. series against the support sum (max rel)", float(worst), 1e-25)

# 4
for jj in range(2, 8):
    A = sum(sp.Integer(i) / (r + i) for i in range(1, jj))
    term = (-1) ** jj * m**jj * r ** (-jj - 1) * A / jj
    for p in range(0, 5):
        for q in range(0, 5 - p):
            if jj < p:
                continue
            fall = sp.factorial(jj - 1) / sp.factorial(jj - p) if p >= 1 else sp.Rational(1, jj)
            inner = sum(sp.binomial(q, s) * sp.rf(jj + 1, q - s) * sp.factorial(s)
                        * sum(sp.Integer(i) / (r + i) * (r / (r + i)) ** s for i in range(1, jj)) for s in range(q + 1))
            form = (-1) ** q * (-m / r) ** jj / (m**p * r ** (q + 1)) * fall * inner
            d = sp.diff(term, m, p, r, q) if p + q else term
            res = sp.simplify(d - form)
            if res != 0:
                report(f"4. series term j = {jj}, p = {p}, q = {q}", res)
report("4. series term derivatives, j = 2..7, p + q <= 4", 0)

# 5
u = 1 - sp.exp(-t)
z = x * u
P = (1 + z) ** (-r)
plain = t * sp.exp(-r * t) / u * (1 - P)
B = (t - u) / u * (1 - P) - (P - sp.exp(-m * t))
# SymPy does not reduce (a b)^r against a^r b^r here: the identity is checked at 40-digit points
res5 = sp.exp(-r * t) * B - (plain - sp.exp(-r * t) * (1 - sp.exp(-m * t)))
w5 = max(abs(sp.N(res5.subs({t: sp.Rational(tv), m: sp.Rational(mv), r: sp.Rational(rv)}), 40)) for tv in ("1/100", "7/10", "6") for mv in ("3/10", "4") for rv in ("1/5", "3", "50"))
report("5. e^-rt B = plain - e^-rt (1 - e^-mt) (max abs at 18 points)", float(w5), 1e-35)
D = m * (t - u) + r * (z - sp.log(1 + z))
report("5. P - e^-mt = e^-mt (e^D - 1)", sp.simplify(sp.expand_log(sp.log(P) - (D - m * t), force=True)))
report("5. dD/dr = -(log1p z - z/(1+z))", sp.simplify(sp.diff(D, r) + (sp.log(1 + z) - z / (1 + z))))

# 6: the assembly of shape_info_integrand<K>
mp.mp.dps = 60
f = sp.exp(-r * t) * B
Dsym = D


def assembled(p, q, tv, mv, rv):
    """the transcribed assembly: lead term joined by expm1, minus (t/u) e^(-rt) P S'_(p,q)"""
    sub = {t: tv, m: mv, r: rv}
    K = p + q
    uv = 1 - mp.exp(-tv)
    Bv = sp.N(B.subs(sub), 60)
    Pv = sp.N(P.subs(sub), 60)
    Dv = sp.N(D.subs(sub), 60)
    if p == 0:
        lead = (-tv) ** K * mp.exp(-rv * tv) * mp.mpf(Bv)
    else:
        E = mp.mpf(Dv) + mp.log(tv / uv)
        lead = -(-tv) ** K * mp.exp(-(rv + mv) * tv) * mp.expm1(E)
    # beta: the Bell polynomials of the partials of D, e^-D d^(a+b) e^D
    Sp = mp.mpf(0)
    for a in range(p + 1):
        for b in range(q + 1):
            if a + b == 0:
                continue
            beta = sp.N((sp.exp(-Dsym) * sp.diff(sp.exp(Dsym), m, a, r, b)).subs(sub), 60)
            Sp += sp.binomial(p, a) * sp.binomial(q, b) * (-tv) ** (K - a - b) * mp.mpf(beta)
    return lead - tv / uv * mp.exp(-rv * tv) * mp.mpf(Pv) * Sp


random.seed(7)
worst = 0.0
for _ in range(6):
    tv = mp.mpf(random.choice([0.03, 0.4, 2.5]))
    mv = mp.mpf(random.choice([0.7, 3.0, 25.0]))
    rv = mp.mpf(random.choice([0.2, 1.5, 9.0]))
    for p in range(0, 5):
        for q in range(0, 5 - p):
            exact = sp.N((sp.diff(f, m, p, r, q) if p + q else f).subs({t: tv, m: mv, r: rv}), 60)
            got = assembled(p, q, tv, mv, rv)
            rel = abs(got - mp.mpf(exact)) / max(abs(mp.mpf(exact)), mp.mpf(10) ** -50)
            worst = max(worst, float(rel))
report("6. integrand derivatives as assembled, p + q <= 4 (max rel)", worst, 1e-40)

# 7: the table R_pq of shape_info_rpsi1_partial: d^(p+q) [r psi1(m u / r)] / dm^p dr^q = u^p r^(1-p-q) R_pq(z)
zz, uu = sp.symbols("z u", positive=True)
F = r * (m * uu / r - sp.log(1 + m * uu / r))
gz = sp.log(1 + zz) - zz / (1 + zz)
w = 1 / (1 + zz)
table = {(1, 0): zz * w, (0, 1): -gz, (2, 0): w**2, (1, 1): -zz * w**2, (0, 2): zz**2 * w**2,
         (3, 0): -2 * w**3, (2, 1): (zz - 1) * w**3, (1, 2): 2 * zz * w**3, (0, 3): -zz**2 * (zz + 3) * w**3,
         (4, 0): 6 * w**4, (3, 1): -2 * (zz - 2) * w**4, (2, 2): -2 * (2 * zz - 1) * w**4,
         (1, 3): -6 * zz * w**4, (0, 4): 2 * zz**2 * (zz**2 + 4 * zz + 6) * w**4}
for (p_, q_), R in table.items():
    d = sp.diff(F, m, p_, r, q_)
    res = sp.simplify(d.subs(m, zz * r / uu) - uu**p_ * r ** (1 - p_ - q_) * R)
    report(f"7. R_{p_}{q_}", res)

sys.exit(0 if ok else 1)
