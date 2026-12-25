"""Reference values of the mean and the variance of the laws of one number (mean_and_variance()).

Usage (from the repository root):  python -I tools/reference/distrib_moments.py [law ...]

File tests/data/reference/distrib_moments.csv, one row per point:
    law, p1, ..., p8, mean_hi, mean_lo, variance_hi, variance_lo
with the parameters in the order of the law's descriptors, then the size of a binomial or a beta-binomial (hexadecimal, empty when unused), and hi and lo the
high and low parts of the value (inf for a variance above the range of double, and for an infinite one, where the density has a power tail
of index at most 2 and only the mean is integrated). With names of laws only those are computed and printed, and the file is not written.

Method. Only the density or the mass is used, written here from its definition; no formula for a mean
or a variance appears, except that some parametrizations are defined by the moments (the skew normal in
its mean and standard deviation, for example), where the classic parameters come from that definition.

Continuous laws, at 240 bits: the integrals of f, (y - c) f and (y - c)^2 f, with c a point near the
centre, by the trapezoidal rule over the whole line after a change of variable y(t) for which the
integrand is analytic and decays at both ends (y = c + s t, y = e^t, y = 1/(1 + e^-t), or, on each side of
a kink or for a power tail, y = mu +- s e^t and y = mu +- s e^(sinh t)). The step is halved until two
results agree to 1e-30 relative. The rule converges faster than any power of the step on such integrands.

Counts: the sum of the mass, y times it and y^2 times it over every y whose term is above 2^-110 of the
largest, walking both ways from a central y with the exact ratio of consecutive masses, in integers scaled
by 2^320. The mass at the central y comes from its definition through mpmath.loggamma. The Poisson-inverse
Gaussian has a Bessel function in its mass: K_(y+1/2) from K_(y-1/2) and K_(y-3/2) by the recurrence
that defines it, stable upwards.

Every point must also integrate or sum to 1 within 1e-28 (1e-25 for the counts), or the script stops: that checks the
density as it is written here.
"""
import sys
import time
from pathlib import Path

import mpmath as mp

REF = Path(__file__).resolve().parents[2] / "tests" / "data" / "reference"
mp.mp.prec = 240
mpf = mp.mpf
TINY = mpf(2) ** -170


# ---- integrals ---------------------------------------------------------------------------------

def line_moments(terms, h, t0=mpf(0)):
    """(M0, M1, M2) of the vector function terms(t) over the whole line, trapezoidal rule."""
    def one_side(start, step):
        tot, big, small, t = [mpf(0)] * 3, [mpf(0)] * 3, 0, start
        n = 0
        while small < 6:
            v = terms(t)
            tot = [a + b for a, b in zip(tot, v)]
            big = [max(a, abs(b)) for a, b in zip(big, v)]
            small = small + 1 if all(abs(b) <= TINY * a for a, b in zip(big, v)) and max(big) > 0 else 0
            t += step
            n += 1
            if n > 4000000:
                raise RuntimeError("the walk does not end")
        return tot

    def points(first, step):
        a = one_side(t0 + first, step)
        b = one_side(t0 + first - step, -step)
        return [x + y for x, y in zip(a, b)]

    total = points(mpf(0), h)
    value = [h * x for x in total]
    for _ in range(12):
        total = [x + y for x, y in zip(total, points(h / 2, h))]
        h /= 2
        new = [h * x for x in total]
        scale = [new[0], mp.sqrt(new[0] * new[2]), new[2]]
        if all(abs(a - b) <= mpf(10) ** -30 * s for a, b, s in zip(new, value, scale)):
            return new
        value = new
    raise RuntimeError("the trapezoidal rule does not converge")


def finish(m, c):
    if abs(m[0] - 1) > mpf(10) ** -28:
        raise RuntimeError(f"the density integrates to {mp.nstr(m[0], 25)}")
    mean = m[1] / m[0]
    return c + mean, m[2] / m[0] - mean ** 2


def on_line(f, c, s, h=mpf(1) / 2):
    """A smooth density on the line with light tails: y = c + s t."""
    def terms(t):
        w = s * f(c + s * t)
        d = s * t
        return [w, d * w, d * d * w]
    return finish(line_moments(terms, h), c)


def positive(f, t0, h=mpf(1) / 2):
    """A density on (0, inf): y = e^t, starting from t0."""
    def terms(t):
        y = mp.exp(t)
        w = y * f(y)
        return [w, y * w, y * y * w]
    return finish(line_moments(terms, h, t0), mpf(0))


def unit(f, t0, h):
    """A density f(y, 1 - y) on (0, 1): y = 1/(1 + e^-t)."""
    def terms(t):
        y, z = 1 / (1 + mp.exp(-t)), 1 / (1 + mp.exp(t))
        w = y * z * f(y, z)
        return [w, y * w, y * y * w]
    return finish(line_moments(terms, h, t0), mpf(0))


def two_sides(f, mu, s, power_tail=False, h=mpf(1) / 2):
    """A density with a kink at mu or with power tails: y = mu +- s e^t, or mu +- s e^(sinh t)."""
    total = [mpf(0)] * 3
    for sign in (1, -1):
        def terms(t):
            u = mp.exp(mp.sinh(t)) if power_tail else mp.exp(t)
            jac = u * mp.cosh(t) if power_tail else u
            w = s * jac * f(mu + sign * s * u)
            d = sign * s * u
            return [w, d * w, d * d * w]
        total = [a + b for a, b in zip(total, line_moments(terms, h))]
    return finish(total, mu)


def two_sides_mean(f, mu, s, h=mpf(1) / 4):
    """The mean alone, for power tails with an infinite variance: the first absolute moment of each side."""
    total = mass = mpf(0)
    for sign in (1, -1):
        def terms(t):
            u = mp.exp(mp.sinh(t))
            w = s * u * mp.cosh(t) * f(mu + sign * s * u)
            return [w, s * u * w, s * u * w]
        m = line_moments(terms, h)
        mass += m[0]
        total += sign * m[1]
    if abs(mass - 1) > mpf(10) ** -28:
        raise RuntimeError(f"the density integrates to {mp.nstr(mass, 25)}")
    return mu + total, None


# ---- densities, from their definitions -----------------------------------------------------------

def phi(z):
    return mp.exp(-z * z / 2) / mp.sqrt(2 * mp.pi)


def Phi(z):
    return mp.erfc(-z / mp.sqrt(2)) / 2


def gaussian(mu, sd):
    return on_line(lambda y: phi((y - mu) / sd) / sd, mu, sd)


def gamma_law(shape, rate):
    lc = shape * mp.log(rate) - mp.loggamma(shape)
    sd = 1 / mp.sqrt(shape)
    return positive(lambda y: mp.exp(lc + (shape - 1) * mp.log(y) - rate * y), mp.log(shape / rate), min(mpf(1) / 2, sd))


def beta_law(a, b):
    lc = mp.loggamma(a + b) - mp.loggamma(a) - mp.loggamma(b)
    h = min(mpf(1) / 2, mp.sqrt((a + b) / (a * b)))
    return unit(lambda y, z: mp.exp(lc + (a - 1) * mp.log(y) + (b - 1) * mp.log(z)), mp.log(a / b), h)


def invgauss(mu, ph):
    f = lambda y: mp.exp(-(y - mu) ** 2 / (2 * ph * mu ** 2 * y)) / mp.sqrt(2 * mp.pi * ph * y ** 3)
    return positive(f, mp.log(mu), min(mpf(1) / 4, mp.sqrt(ph * mu)))


def lognormal(m, v):
    sd = mp.sqrt(v)
    return positive(lambda y: phi((mp.log(y) - m) / sd) / (sd * y), m, min(mpf(1) / 2, sd / 2))


def weibull(m, k):
    b = m / mp.gamma(1 + 1 / k)
    f = lambda y: k / b * (y / b) ** (k - 1) * mp.exp(-(y / b) ** k)
    return positive(f, mp.log(b), 1 / (4 * k))


def student_density(z, nu):
    return mp.exp(mp.loggamma((nu + 1) / 2) - mp.loggamma(nu / 2)) / mp.sqrt(nu * mp.pi) * (1 + z * z / nu) ** (-(nu + 1) / 2)


def student(mu, s, nu):
    f = lambda y: student_density((y - mu) / s, nu) / s
    return two_sides(f, mu, s, True, mpf(1) / 4) if nu > 2 else two_sides_mean(f, mu, s)


def student_cdf(w, m):
    """T_m(w) by the incomplete beta function, the smaller tail first."""
    half = mp.betainc(m / 2, mpf(1) / 2, 0, m / (m + w * w), regularized=True) / 2
    return half if w <= 0 else 1 - half


def skewt(mu, s, al, nu):
    def f(y):
        z = (y - mu) / s
        w = al * z * mp.sqrt((nu + 1) / (nu + z * z))
        return 2 / s * student_density(z, nu) * student_cdf(w, nu + 1)
    return two_sides(f, mu, s, True, mpf(1) / 4) if nu > 2 else two_sides_mean(f, mu, s)


def skewnormal(mu, sd, g):
    # the classic parameters that give mean mu, standard deviation sd and skewness g
    c = mp.sign(g) * mp.cbrt(2 * abs(g) / (4 - mp.pi))
    xi, om = mu - sd * c, sd * mp.sqrt(1 + c * c)
    de = c / mp.sqrt(1 + c * c) / mp.sqrt(2 / mp.pi)
    al = de / mp.sqrt(1 - de * de)
    return on_line(lambda y: 2 / om * phi((y - xi) / om) * Phi(al * (y - xi) / om), mu, sd, mpf(1) / 4)


def powerexp(mu, sd, p):
    s = sd * mp.sqrt(mp.gamma(1 / p) / mp.gamma(3 / p))
    f = lambda y: p / (2 * s * mp.gamma(1 / p)) * mp.exp(-(abs(y - mu) / s) ** p)
    return two_sides(f, mu, s, False, min(mpf(1) / 2, 1 / p))


def pseudohuber(mu, sd, nu):
    x = mp.sqrt(nu)
    k1, k2 = mp.besselk(1, x), mp.besselk(2, x)
    R = x * k2 / k1
    f = lambda y: mp.sqrt(R) / (2 * sd * x * k1) * mp.exp(-mp.sqrt(nu + R * ((y - mu) / sd) ** 2))
    return two_sides(f, mu, sd, False, mpf(1) / 4)


def enet(mu, lam, al):
    a, c = lam * al, lam * (1 - al)
    # the integral of exp(-a|z| - c z^2/2) over the line
    x = a / mp.sqrt(c)
    log_z = mp.log(2) + x * x / 2 + mp.log(mp.sqrt(mp.pi / 2) * mp.erfc(x / mp.sqrt(2))) - mp.log(c) / 2
    s = 1 / (a + mp.sqrt(c))
    return two_sides(lambda y: mp.exp(-a * abs(y - mu) - c * (y - mu) ** 2 / 2 - log_z), mu, s)


# ---- counts --------------------------------------------------------------------------------------

BITS = 320
ONE = 1 << BITS


def count_moments(log_p, up, start, last=None):
    """Sums over y = 0, 1, ..., last. up(y) = (num, den), integers, with p(y + 1)/p(y) = num/den."""
    p0 = int(mp.floor(mp.exp(log_p(start)) * ONE))
    s0 = s1 = s2 = 0
    cut = 110
    p, y, big = p0, start, p0
    while True:
        d = y - start
        s0 += p
        s1 += d * p
        s2 += d * d * p
        big = max(big, p * (1 + d * d))
        if last is not None and y == last:
            break
        num, den = up(y)
        p = p * num // den
        y += 1
        if p * (1 + d * d) < (big >> cut) and num < den:
            break
    p, y = p0, start
    while y > 0:
        num, den = up(y - 1)
        q = p * den // num
        y -= 1
        d = y - start
        s0 += q
        s1 += d * q
        s2 += d * d * q
        big = max(big, q * (1 + d * d))
        if q * (1 + d * d) < (big >> cut) and q < p:
            break
        p = q
    m = [mpf(s) / ONE for s in (s0, s1, s2)]
    if abs(m[0] - 1) > mpf(10) ** -25:
        raise RuntimeError(f"the mass sums to {mp.nstr(m[0], 25)}")
    mean = m[1] / m[0]
    return start + mean, m[2] / m[0] - mean ** 2


def rational(x):
    """A double (or an mpf that holds one) as integers num/den."""
    return float(x).as_integer_ratio()


def poisson(mu):
    n, d = rational(mu)
    return count_moments(lambda y: y * mp.log(mu) - mu - mp.loggamma(y + 1), lambda y: (n, d * (y + 1)), int(mu))


def negbin(r, q, start):
    """Mass Gamma(y + r)/(Gamma(r) y!) (1 - q)^r q^y, with r and q as fractions of integers."""
    (rn, rd), (qn, qd) = r, q
    rr, qq = mpf(rn) / rd, mpf(qn) / qd
    lc = rr * mp.log(mpf(qd - qn) / qd) - mp.loggamma(rr)
    return count_moments(lambda y: lc + mp.loggamma(y + rr) - mp.loggamma(y + 1) + y * mp.log(qq),
                         lambda y: ((rn + y * rd) * qn, rd * (y + 1) * qd), start)


def negbin1(mu, th):  # r = mu/theta, q = theta/(1 + theta)
    (a, b), (c, d) = rational(mu), rational(th)
    return negbin((a * d, b * c), (c, c + d), int(mu))


def negbin2(mu, th):  # r = theta, q = mu/(theta + mu)
    (a, b), (c, d) = rational(mu), rational(th)
    return negbin((c, d), (a * d, a * d + c * b), int(mu))


def geometric(mu):
    a, b = rational(mu)
    return negbin((1, 1), (a, a + b), int(mu))


def binomial(mu, n):
    a, b = rational(mu)
    n = int(n)
    lp = lambda y: mp.loggamma(n + 1) - mp.loggamma(y + 1) - mp.loggamma(n - y + 1) + y * mp.log(mu) + (n - y) * mp.log(1 - mu)
    return count_moments(lp, lambda y: ((n - y) * a, (y + 1) * (b - a)), int(n * mu), n)


def betabinom(mu, sg, n):
    # shapes a = mu/sigma, b = (1 - mu)/sigma
    (m, md), (s, sd) = rational(mu), rational(sg)
    an, bn, den = m * sd, (md - m) * sd, md * s
    n = int(n)
    a, b = mpf(an) / den, mpf(bn) / den
    lb = lambda u, v: mp.loggamma(u) + mp.loggamma(v) - mp.loggamma(u + v)
    lp = lambda y: mp.loggamma(n + 1) - mp.loggamma(y + 1) - mp.loggamma(n - y + 1) + lb(y + a, n - y + b) - lb(a, b)
    if a < 1 or b < 1:  # masses that rise at the ends: every term is summed
        return full_sum(lp, lambda y: ((n - y) * (y * den + an), (y + 1) * ((n - y - 1) * den + bn)), n)
    return count_moments(lp, lambda y: ((n - y) * (y * den + an), (y + 1) * ((n - y - 1) * den + bn)), int(n * mu), n)


def full_sum(log_p, up, n):
    p = int(mp.floor(mp.exp(log_p(0)) * ONE))
    s0 = s1 = s2 = 0
    for y in range(n + 1):
        s0 += p
        s1 += y * p
        s2 += y * y * p
        if y < n:
            num, den = up(y)
            p = p * num // den
    m = [mpf(s) / ONE for s in (s0, s1, s2)]
    if abs(m[0] - 1) > mpf(10) ** -25:
        raise RuntimeError(f"the mass sums to {mp.nstr(m[0], 25)}")
    return m[1], m[2] - m[1] ** 2


def pig(mu, al):
    """p(y) = sqrt(2 al/pi) e^(s - mu) (mu al/(mu + s))^y K_(y-1/2)(al)/y!, s = sqrt(mu^2 + al^2)."""
    s = mp.sqrt(mu * mu + al * al)
    r = mu * al / (mu + s)
    # q(y) = r^y K_(y-1/2)/y! up to the common factor; K_(-1/2) = K_(1/2) = sqrt(pi/(2 al)) e^-al
    prev = mp.exp(s - mu - al)
    cur = prev * r
    m = [prev + cur, cur, cur]
    big, y = max(prev, cur), 1
    with mp.workprec(160):
        r2, ra = r * r, r / al
        while True:
            # K_(y+1/2) = K_(y-3/2) + ((2y - 1)/al) K_(y-1/2)
            nxt = (r2 * prev / y + (2 * y - 1) * ra * cur) / (y + 1)
            prev, cur, y = cur, nxt, y + 1
            t2 = y * y * cur
            m[0] += cur
            m[1] += y * cur
            m[2] += t2
            if t2 > big:
                big = t2
            elif y > mu and t2 < big * mpf(2) ** -120:
                break
    if abs(m[0] - 1) > mpf(10) ** -25:
        raise RuntimeError(f"the mass sums to {mp.nstr(m[0], 25)}")
    return m[1], m[2] - m[1] ** 2


# ---- wrappers, from the masses and densities of the whole law --------------------------------------

def weights(u):
    e = [mp.exp(x) for x in u] + [mpf(1)]
    t = mp.fsum(e)
    return [x / t for x in e]


def mix_gaussian(m1, s1, m2, s2, u):
    w = weights([u])
    a, b = min(s1, s2), max(s1, s2)
    f = lambda y: w[0] * phi((y - m1) / s1) / s1 + w[1] * phi((y - m2) / s2) / s2
    # one grid over both components: the walk starts midway and the finest spread sets the step
    c = (m1 + m2) / 2
    def terms(t):
        v = a * f(c + a * t)
        d = a * t
        return [v, d * v, d * d * v]
    return finish(interval_moments(terms, (min(m1, m2) - 30 * b - c) / a, (max(m1, m2) + 30 * b - c) / a), c)


def interval_moments(terms, lo, hi):
    """The trapezoidal rule between two points beyond which the integrand is negligible."""
    n = int(mp.ceil((hi - lo) * 2))
    value = None
    for _ in range(8):
        h = (hi - lo) / n
        tot = [mpf(0)] * 3
        for i in range(n + 1):
            tot = [x + y for x, y in zip(tot, terms(lo + i * h))]
        new = [h * x for x in tot]
        if value and all(abs(x - y) <= mpf(10) ** -30 * new[2] for x, y in zip(new, value)):
            return new
        value, n = new, 2 * n
    raise RuntimeError("the trapezoidal rule does not converge")


def whole_sum(p, last):
    q = [p(y) for y in range(last + 1)]
    s0 = mp.fsum(q)
    if abs(s0 - 1) > mpf(10) ** -25:
        raise RuntimeError(f"the mass sums to {mp.nstr(s0, 25)}")
    m = mp.fsum(y * v for y, v in enumerate(q))
    return m, mp.fsum((y - m) ** 2 * v for y, v in enumerate(q))


def poisson_mass(y, mu):
    return mp.exp(y * mp.log(mu) - mu - mp.loggamma(y + 1))


def negbin2_mass(y, mu, th):
    return mp.exp(mp.loggamma(y + th) - mp.loggamma(th) - mp.loggamma(y + 1) + th * mp.log(th / (th + mu)) + y * mp.log(mu / (th + mu)))


def betabinom_mass(y, mu, sg, n):
    a, b = mu / sg, (1 - mu) / sg
    lb = lambda u, v: mp.loggamma(u) + mp.loggamma(v) - mp.loggamma(u + v)
    return mp.binomial(n, y) * mp.exp(lb(y + a, n - y + b) - lb(a, b))


def mix_poisson3(m1, m2, m3, u1, u2):
    w = weights([u1, u2])
    top = int(max(m1, m2, m3) * 4 + 200)
    return whole_sum(lambda y: sum(a * poisson_mass(y, m) for a, m in zip(w, (m1, m2, m3))), top)


def atoms(mass, points, removed, u, last):
    """The atoms at points with log-ratios u to the parent's cell; removed: the parent has no mass left there."""
    w = weights(u)
    R = 1 - mp.fsum(mass(c) for c in points) if removed else mpf(1)
    def p(y):
        v = mpf(0)
        if y in points:
            v = w[points.index(y)]
        if y not in points or not removed:
            v += w[-1] * mass(y) / R
        return v
    return whole_sum(p, last)


def adj_poisson(mu, u):
    return atoms(lambda y: poisson_mass(y, mu), [0], True, [u], int(4 * mu + 200))


def inf_poisson(mu, u):
    return atoms(lambda y: poisson_mass(y, mu), [0], False, [u], int(4 * mu + 200))


def adj_negbin2(mu, th, u):
    # over many terms: the sums of the parent, less its mass at 0, then the atom
    p0 = negbin2_mass(0, mu, th)
    w = weights([u])
    if mu > mpf(10) ** 154:
        # too many terms to sum: mu is the parent's mean by the definition of the law, and the variance, above mu^2, exceeds the doubles
        return w[1] * mu / (1 - p0), None
    mean, var = negbin2(mu, th)
    e1, e2 = w[1] * mean / (1 - p0), w[1] * (var + mean ** 2) / (1 - p0)
    return e1, e2 - e1 ** 2


def adj01_betabinom(mu, sg, u0, u1, n):
    return atoms(lambda y: betabinom_mass(y, mu, sg, int(n)), [0, 1], True, [u0, u1], int(n))


def adj_gamma1(mu, ph, u):
    # over the density of the positive part and the mass at 0
    mean, var = gamma_law(1 / ph, 1 / (mu * ph))
    w = weights([u])
    e1 = w[1] * mean
    return e1, w[1] * (var + mean ** 2) - e1 ** 2


NEAR1, NEAR2 = 1.0 + 2.0 ** -20, 2.0 + 2.0 ** -20

POINTS = {
    "gaussian1": (gaussian, [(0.0, 1.0), (1e6, 1e-3), (-3.7, 250.0)]),
    "gaussian2": (lambda m, v: gaussian(m, mp.sqrt(v)), [(0.3, 2.0), (-1e4, 1e-6)]),
    "gaussian3": (lambda m, t: gaussian(m, 1 / mp.sqrt(t)), [(0.3, 2.0), (12.0, 3e5)]),
    "laplace1": (lambda m, s: two_sides(lambda y: mp.exp(-abs(y - m) / s) / (2 * s), m, s), [(0.3, 1.7), (-1e3, 1e-3)]),
    "laplace2": (lambda m, l: two_sides(lambda y: l * mp.exp(-abs(y - m) * l) / 2, m, 1 / l), [(0.3, 1.7), (5.0, 1e-4)]),
    "logistic": (lambda m, s: on_line(lambda y: 1 / (4 * s * mp.cosh((y - m) / (2 * s)) ** 2), m, s), [(0.3, 1.7), (-50.0, 0.01)]),
    "gumbel": (lambda m, s: on_line(lambda y: mp.exp(-(y - m) / s - mp.exp(-(y - m) / s)) / s, m, s), [(0.3, 1.7), (-1.0, 1.7), (1e3, 0.01)]),
    "skewnormal": (skewnormal, [(0.3, 1.7, 0.5), (0.3, 1.7, -0.95), (2.0, 0.1, 1e-6)]),
    "powerexp": (powerexp, [(0.3, 1.7, 0.4), (0.3, 1.7, 1.0), (0.3, 1.7, 1.5), (0.3, 1.7, 2.0), (-2.0, 0.1, 12.0)]),
    "pseudohuber": (pseudohuber, [(0.3, 1.7, 1e-4), (0.3, 1.7, 2.0), (0.3, 1.7, 1e4)]),
    "enet": (enet, [(0.3, l, a) for l in (1e-4, 0.1, 1.0, 2.5, 20.0, 1e5) for a in (1e-6, 0.05, 0.5, 0.9, 0.999999)]),
    "student_t1": (student, [(0.3, 1.7, nu) for nu in (NEAR1, 1.05, 1.5, 2.0, NEAR2, 2.05, 2.5, 5.0, 30.0, 1e6)]),
    "student_t2": (lambda m, s, nu: student(m, s * mp.sqrt((nu - 2) / nu), nu), [(0.3, 1.7, nu) for nu in (2.05, 5.0, 1e4)]),
    "skewt": (skewt, [(0.3, 1.7, a, nu) for nu in (NEAR1, 1.05, 1.5, 2.0, NEAR2, 2.05, 3.0, 8.0, 100.0) for a in (-1.5, 0.01, 40.0)]),
    "gamma1": (lambda m, p: gamma_law(1 / p, 1 / (m * p)), [(2.0, 0.5), (1e-3, 30.0), (1e6, 1e-6)]),
    "gamma2": (lambda m, v: gamma_law(m * m / v, m / v), [(2.0, 0.5), (1e-3, 1e-5), (1e4, 3.0)]),
    "chisq": (lambda m: gamma_law(m / 2, mpf(1) / 2), [(0.1,), (1.0,), (7.5,), (1e5,)]),
    "exponential": (lambda m: positive(lambda y: mp.exp(-y / m) / m, mp.log(m)), [(1e-5,), (1.0,), (7e4,)]),
    "invgauss": (invgauss, [(1.0, 1.0), (3.0, 0.01), (0.2, 40.0), (1e3, 1e-3)]),
    "beta": (lambda m, p: beta_law(m * p, (1 - m) * p), [(0.3, 5.0), (0.01, 0.5), (0.999, 1e3), (0.5, 1e6)]),
    "lognormal1": (lognormal, [(0.0, 1.0), (-3.0, 1e-6), (5.0, 0.3), (1.0, 20.0)]),
    "lognormal2": (lambda m, v: lognormal(mp.log(m) - mp.log1p(v / m ** 2) / 2, mp.log1p(v / m ** 2)), [(2.0, 3.0), (1e3, 1e-2), (0.1, 50.0)]),
    "weibull": (weibull, [(2.0, s) for s in (0.05, 0.3, 0.8, 1.0, 1.5, 2.2, 3.4, 3.999, 4.0, 4.5, 8.0, 40.0, 1e3, 1e6)]),
    "bernoulli": (lambda m: (m, (0 - m) ** 2 * (1 - m) + (1 - m) ** 2 * m), [(1e-9,), (0.3,), (0.999,)]),
    "binomial": (binomial, [(0.3, 1.0), (0.3, 25.0), (1e-3, 4e4), (0.9, 1.5e6), (0.25, 8e6)]),
    "betabinom": (betabinom, [(0.3, 0.4, 1.0), (0.3, 0.4, 25.0), (0.2, 30.0, 50.0), (0.5, 1e-9, 1000.0), (0.6, 1e-3, 2e6), (0.7, 0.01, 1.5e6)]),
    "poisson": (poisson, [(1e-3,), (0.7,), (40.0,), (1e6,), (5e6,)]),
    "geometric": (geometric, [(1e-3,), (0.7,), (40.0,), (3e4,), (1e6,)]),
    "negbin1": (negbin1, [(0.7, 0.5), (40.0, 3.0), (1e6, 1e-6), (1e6, 100.0), (3e6, 1e4)]),
    "negbin2": (negbin2, [(0.7, 0.5), (40.0, 3.0), (1e-3, 0.01), (1e6, 1e8), (1e6, 1e3), (2e6, 40.0)]),
    "pig": (pig, [(0.7, 0.5), (40.0, 3.0), (5.0, 1e4), (1e3, 40.0), (1e6, 1e6), (1.5e6, 3e4)]),
    "mix_gaussian2": (mix_gaussian, [(0.0, 1.0, 3.0, 0.5, 0.4), (-40.0, 2.0, 5.0, 1.0, -8.0), (2.0, 1.0, 2.0, 3.0, 0.0)]),
    "mix_poisson3": (mix_poisson3, [(0.5, 4.0, 30.0, 0.3, -1.0), (2.0, 2.5, 3.0, 6.0, -2.0)]),
    "adj_poisson": (adj_poisson, [(3.0, 0.2), (0.05, -3.0), (0.01, 0.0), (60.0, 1.0)]),
    "inf_poisson": (inf_poisson, [(3.0, 0.2), (0.05, -3.0), (60.0, 1.0)]),
    "adj_negbin2": (adj_negbin2, [(3.0, 0.7, -1.0), (1e6, 1e3, -2.0), (2e6, 40.0, 1.0), (1e200, 1e-3, 0.0)]),
    "adj01_betabinom": (adj01_betabinom, [(0.3, 0.4, -0.5, 0.7, 12.0), (0.6, 0.05, -2.0, -3.0, 200.0)]),
    "adj_gamma1": (adj_gamma1, [(2.0, 0.5, -0.3), (1e3, 0.01, 2.0)]),
}


def split(x):
    if x is None:
        return "inf", "0x0.0p+0"
    hi = float(x)
    return hi.hex(), float(x - mpf(hi)).hex()


def main():
    only = sys.argv[1:]
    lines = []
    for law, (fn, points) in POINTS.items():
        if only and law not in only:
            continue
        t = time.time()
        for p in points:
            try:
                mean, var = fn(*[mpf(x) for x in p])
            except Exception as e:
                raise RuntimeError(f"{law}{p}: {e}") from e
            if only:
                print(law, p, mp.nstr(mean, 20), "infinite" if var is None else mp.nstr(var, 20), flush=True)
            cells = [float(x).hex() for x in p] + [""] * (8 - len(p))
            lines.append(",".join([law, *cells, *split(mean), *split(var)]) + "\n")
        print(f"{law}: {len(points)} points, {time.time() - t:.1f} s", flush=True)
    if not only:
        with open(REF / "distrib_moments.csv", "w", newline="\n") as f:
            f.write("law," + ",".join(f"p{i}" for i in range(1, 9)) + ",mean_hi,mean_lo,variance_hi,variance_lo\n")
            f.writelines(lines)
        print(f"distrib_moments.csv: {len(lines)} rows", flush=True)


if __name__ == "__main__":
    main()
