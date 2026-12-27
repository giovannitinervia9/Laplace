"""mpmath references for the quantities of the law of a unit (laplace::engine::unit_law_operations), from the
definition of each law: its density or its masses, integrated or summed.

Usage (from the repository root):  python -I tools/reference/engine_unit_law.py

One row per law, window and value y:
    law, p0 .. p6 (the parameters, 0 where the law has fewer), size, after, up_to, y,
    log F(y-), log F(y), log(1 - F(y-)), log(1 - F(y)), mean, variance
numbers as hexadecimal doubles, or -inf, inf, nan. The window is (after, up_to]; F, the mean and the variance are those of
the law given that the response is in it. An infinite moment is inf or -inf, and one that
does not exist is nan; the variance is inf when the mean is infinite.

Laws, with z = (y - mu) / sigma:
    gaussian1(mu, sigma), cauchy(mu, sigma), student_t1(mu, sigma, nu)
    gamma1(mu, phi): shape 1/phi, mean mu
    skewt(mu, sigma, alpha, nu): density 2/sigma t_nu(z) T_(nu+1)(alpha z sqrt((nu + 1)/(nu + z^2)))
    pseudohuber(mu, sigma, nu): density proportional to exp(-sqrt(nu + R z^2)), x = sqrt(nu), R = x K_2(x)/K_1(x)
    poisson(mu); negbin2(mu, theta): variance mu + mu^2/theta; binomial(mu, size)
    betabinom(mu, sigma, size): a = mu/sigma, b = (1 - mu)/sigma
    gamma1_adjusted(mu, phi, u): a point of mass e^u/(1 + e^u) at 0, gamma1 elsewhere
    poisson_inflated(mu, u): the same mass added at 0 to the Poisson, whose weight is 1/(1 + e^u)
    gaussian1_mixture2(mu1, sigma1, mu2, sigma2, u): first weight e^u/(1 + e^u)
    student_t1_mixture2(mu1, sigma1, nu1, mu2, sigma2, nu2, u): the same weight

Continuous laws are integrated with y = mu + sigma sinh(t), under which algebraic tails decay exponentially, or with
y = s e^t where the density starts at 0. The integral of the density over the window is compared with the difference of the
distribution function. The
distribution function comes from the closed form where mpmath has one (ncdf, gammainc, betainc, atan). The infinite
moments of the Student laws are known from nu; where they are finite the integral is compared with the closed form.
"""
from pathlib import Path

import mpmath as mp

mp.mp.dps = 40
INF = mp.inf
OUT = Path(__file__).resolve().parents[2] / "tests" / "data" / "reference" / "engine_unit_law.csv"


def quad(f, a, b, c, s):
    """The integral of f from a to b, for a function of location c and scale s."""
    t = lambda y: y if mp.isinf(y) else mp.asinh((y - c) / s)
    lo, hi = t(a), t(b)
    cuts = [lo] + [mp.mpf(k) for k in (-40, -20, -10, -5, -3, -2, -1, 0, 1, 2, 3, 5, 10, 20, 40) if lo < k < hi] + [hi]
    # beyond |t| = 700 / (tail index) nothing is left at 40 digits: the infinite ends are closed there
    cuts = [mp.mpf(-2500) if x == -INF else mp.mpf(2500) if x == INF else x for x in cuts]
    return mp.quad(lambda u: f(c + s * mp.sinh(u)) * s * mp.cosh(u), cuts)


def quad_positive(f, a, b, s):
    """The integral of f from a >= 0 to b, for a density on the positive numbers that may be infinite at 0: y = s e^t."""
    lo, hi = (mp.mpf(-600) if a == 0 else mp.log(a / s)), (mp.mpf(12) if b == INF else mp.log(b / s))
    cuts = [lo] + [mp.mpf(k) for k in (-300, -100, -30, -10, -4, -2, -1, 0, 1, 2, 3, 4, 6) if lo < k < hi] + [hi]
    return mp.quad(lambda u: f(s * mp.exp(u)) * s * mp.exp(u), cuts)


def student_cdf(z, nu):
    if z == 0:
        return mp.mpf(1) / 2
    tail = mp.betainc(nu / 2, mp.mpf(1) / 2, 0, nu / (nu + z * z), regularized=True) / 2
    return tail if z < 0 else 1 - tail


class Continuous:
    atoms = ()  # (point, mass)
    index = INF  # moments of order below it are finite

    def tails(self, y):  # P(Y <= y), P(Y > y), the point of mass at y included in the first
        return self.lower(y), self.upper(y)

    def before(self, y):
        a, b = self.tails(y)
        m = sum(m for p, m in self.atoms if p == y)
        return a - m, b + m

    def lower(self, y):
        return mp.mpf(0) if y == -INF else mp.mpf(1) if y == INF else self.cdf(y)

    def upper(self, y):
        return mp.mpf(1) if y == -INF else mp.mpf(0) if y == INF else self.ccdf(y)

    def ccdf(self, y):
        return 1 - self.cdf(y)

    def moment(self, k, about, a, b):
        if (a == -INF or b == INF) and k >= self.index:
            return INF if k == 2 or a != -INF else None if b == INF else -INF
        f = lambda y: (y - about) ** k * self.pdf(y)
        v = quad(f, a, b, self.c, self.s) if self.support == -INF else quad_positive(f, max(a, self.support), b, self.s)
        return v + sum(m * (p - about) ** k for p, m in self.atoms if a < p <= b)

    support = -INF


class Gaussian(Continuous):
    def __init__(self, mu, sigma):
        self.c, self.s = mu, sigma

    def pdf(self, y):
        return mp.npdf(y, self.c, self.s)

    def cdf(self, y):
        return mp.ncdf((y - self.c) / self.s)

    def ccdf(self, y):
        return mp.ncdf(-(y - self.c) / self.s)


class Gamma(Continuous):
    support = mp.mpf(0)

    def __init__(self, mu, phi):
        self.c, self.s, self.a, self.r = mu, mu * mp.sqrt(phi), 1 / phi, 1 / (mu * phi)

    def pdf(self, y):
        if y <= 0:
            return mp.mpf(0)
        return mp.exp(self.a * mp.log(self.r * y) - self.r * y - mp.loggamma(self.a)) / y

    def cdf(self, y):
        return mp.mpf(0) if y <= 0 else mp.gammainc(self.a, 0, self.r * y, regularized=True)

    def ccdf(self, y):
        return mp.mpf(1) if y <= 0 else mp.gammainc(self.a, self.r * y, INF, regularized=True)


class Student(Continuous):
    def __init__(self, mu, sigma, nu):
        self.c, self.s, self.index = mu, sigma, nu

    def density(self, z):
        n = self.index
        return mp.exp(mp.loggamma((n + 1) / 2) - mp.loggamma(n / 2) - mp.log(n * mp.pi) / 2 - (n + 1) / 2 * mp.log1p(z * z / n))

    def pdf(self, y):
        return self.density((y - self.c) / self.s) / self.s

    def cdf(self, y):
        return student_cdf((y - self.c) / self.s, self.index)

    def ccdf(self, y):
        return student_cdf(-(y - self.c) / self.s, self.index)

    def closed(self):
        return self.c, self.s ** 2 * self.index / (self.index - 2)


class SkewT(Student):
    def __init__(self, mu, sigma, alpha, nu):
        super().__init__(mu, sigma, nu)
        self.alpha = alpha

    def pdf(self, y):
        z, n = (y - self.c) / self.s, self.index
        return 2 / self.s * self.density(z) * student_cdf(self.alpha * z * mp.sqrt((n + 1) / (n + z * z)), n + 1)

    def cdf(self, y):
        return quad(self.pdf, -INF, y, self.c, self.s)

    def ccdf(self, y):
        return quad(self.pdf, y, INF, self.c, self.s)

    def closed(self):
        n, delta = self.index, self.alpha / mp.sqrt(1 + self.alpha ** 2)
        m = delta * mp.sqrt(n / mp.pi) * mp.gamma((n - 1) / 2) / mp.gamma(n / 2)
        return self.c + self.s * m, self.s ** 2 * (n / (n - 2) - m * m)


class PseudoHuber(Continuous):
    def __init__(self, mu, sigma, nu):
        self.c, self.s, self.nu = mu, sigma, nu
        x = mp.sqrt(nu)
        self.R = x * mp.besselk(2, x) / mp.besselk(1, x)
        self.norm = mp.sqrt(self.R) / (2 * sigma * x * mp.besselk(1, x))

    def pdf(self, y):
        return self.norm * mp.exp(-mp.sqrt(self.nu + self.R * ((y - self.c) / self.s) ** 2))

    cdf, ccdf = SkewT.cdf, SkewT.ccdf


class Adjusted(Continuous):
    support = mp.mpf(0)

    def __init__(self, parent, u):
        self.p, self.c, self.s = parent, parent.c, parent.s
        self.w = 1 / (1 + mp.exp(u))
        self.atoms = ((0, 1 - self.w),)

    def pdf(self, y):
        return self.w * self.p.pdf(y)

    def cdf(self, y):
        return mp.mpf(0) if y < 0 else 1 - self.w + self.w * self.p.cdf(y)

    def ccdf(self, y):
        return mp.mpf(1) if y < 0 else self.w * self.p.ccdf(y)


class Mixture(Continuous):
    def __init__(self, a, b, u):
        self.w, self.l = (mp.exp(u) / (1 + mp.exp(u)), 1 / (1 + mp.exp(u))), (a, b)
        self.c, self.s = (a.c + b.c) / 2, max(a.s, b.s)
        self.index = min(a.index, b.index)  # the weights are positive

    def pdf(self, y):
        return sum(w * l.pdf(y) for w, l in zip(self.w, self.l))

    def cdf(self, y):
        return sum(w * l.cdf(y) for w, l in zip(self.w, self.l))

    def ccdf(self, y):
        return sum(w * l.ccdf(y) for w, l in zip(self.w, self.l))


class Counts:
    """Masses at 0, 1, ..., summed until they no longer matter at 45 digits."""

    def __init__(self, mass, last=None):
        self.m, total, k = [], mp.mpf(0), 0
        while last is None or k <= last:
            p = mass(k)
            self.m.append(p)
            total += p
            if last is None and total > 1 - mp.mpf(10) ** -20 and p * (k + 10) ** 3 < mp.mpf(10) ** -60:
                break
            k += 1
        assert abs(total - 1) < mp.mpf(10) ** -35, total

    def tails(self, y):
        if mp.isinf(y):
            return (mp.mpf(0), mp.mpf(1)) if y < 0 else (mp.mpf(1), mp.mpf(0))
        k = max(int(mp.floor(y)) + 1, 0)
        return mp.fsum(self.m[:k]), mp.fsum(self.m[k:])

    def before(self, y):
        return self.tails(mp.ceil(y) - 1)

    def moment(self, k, about, a, b):
        return mp.fsum(m * (mp.mpf(j) - about) ** k for j, m in enumerate(self.m) if a < j <= b)


def poisson(mu):
    return lambda k: mp.exp(k * mp.log(mu) - mu - mp.loggamma(k + 1))


def negbin2(mu, theta):
    return lambda k: mp.exp(mp.loggamma(k + theta) - mp.loggamma(theta) - mp.loggamma(k + 1)
                            + theta * mp.log(theta / (theta + mu)) + k * mp.log(mu / (theta + mu)))


def binomial(mu, n):
    return lambda k: mp.binomial(n, k) * mu ** k * (1 - mu) ** (n - k)


def betabinom(mu, sigma, n):
    a, b = mu / sigma, (1 - mu) / sigma
    return lambda k: mp.binomial(n, k) * mp.beta(k + a, n - k + b) / mp.beta(a, b)


def inflated(mu, u):
    p, w = poisson(mu), 1 / (1 + mp.exp(u))
    return lambda k: w * p(k) + (1 - w if k == 0 else 0)


LAWS = {
    "gaussian1": lambda p, n: Gaussian(*p[:2]),
    "gamma1": lambda p, n: Gamma(*p[:2]),
    "cauchy": lambda p, n: Student(p[0], p[1], mp.mpf(1)),
    "student_t1": lambda p, n: Student(*p[:3]),
    "skewt": lambda p, n: SkewT(*p[:4]),
    "pseudohuber": lambda p, n: PseudoHuber(*p[:3]),
    "poisson": lambda p, n: Counts(poisson(p[0])),
    "negbin2": lambda p, n: Counts(negbin2(p[0], p[1])),
    "binomial": lambda p, n: Counts(binomial(p[0], n), n),
    "betabinom": lambda p, n: Counts(betabinom(p[0], p[1], n), n),
    "gamma1_adjusted": lambda p, n: Adjusted(Gamma(*p[:2]), p[2]),
    "poisson_inflated": lambda p, n: Counts(inflated(p[0], p[1])),
    "gaussian1_mixture2": lambda p, n: Mixture(Gaussian(p[0], p[1]), Gaussian(p[2], p[3]), p[4]),
    "student_t1_mixture2": lambda p, n: Mixture(Student(*p[:3]), Student(*p[3:6]), p[6]),
}

NONE = (-INF, INF)
CELLS = [  # law, parameters, size, window, values
    ("gaussian1", (0.4, 1.3), 0, NONE, (-30.0, -1.0, 0.4, 2.5, 12.0)),
    ("gaussian1", (0.4, 1.3), 0, (0.0, INF), (0.25, 3.0)),
    ("gaussian1", (0.4, 1.3), 0, (-1.0, 2.0), (-0.5, 0.4, 1.9)),
    ("gaussian1", (0.0, 1.0), 0, (6.0, 6.5), (6.1, 6.4)),
    ("gamma1", (2.0, 0.3), 0, NONE, (0.01, 1.7, 9.0)),
    ("gamma1", (2.0, 4.0), 0, NONE, (1e-6, 1.7, 40.0)),
    ("gamma1", (2.0, 0.3), 0, (1.0, 3.0), (1.5, 2.75)),
    ("cauchy", (0.5, 2.0), 0, NONE, (-1e6, 0.0, 30.0)),
    ("cauchy", (0.5, 2.0), 0, (-4.0, 10.0), (-1.0, 9.0)),
    ("cauchy", (0.5, 2.0), 0, (0.0, INF), (1.0, 50.0)),
    ("student_t1", (3.0, 2.0, 1.5), 0, NONE, (-20.0, 3.5)),
    ("student_t1", (3.0, 2.0, 2.0), 0, NONE, (-20.0, 3.5)),
    ("student_t1", (3.0, 2.0, 2.05), 0, NONE, (-20.0, 3.5)),
    ("student_t1", (3.0, 2.0, 2.5), 0, NONE, (-20.0, 3.5)),
    ("student_t1", (3.0, 2.0, 5.0), 0, NONE, (-20.0, 3.5)),
    ("student_t1", (3.0, 2.0, 1.5), 0, (0.0, 20.0), (1.0, 15.0)),
    ("student_t1", (3.0, 2.0, 0.7), 0, NONE, (3.5,)),
    ("student_t1", (3.0, 2.0, 1.0), 0, NONE, (3.5,)),
    ("student_t1", (3.0, 2.0, 0.7), 0, (-INF, 5.0), (3.5,)),
    ("student_t1", (3.0, 2.0, 1.0), 0, (0.0, INF), (3.5,)),
    ("student_t1", (3.0, 2.0, 1.5), 0, (0.0, INF), (3.5,)),
    ("student_t1", (3.0, 2.0, 2.0), 0, (-INF, 5.0), (3.5,)),
    ("student_t1", (3.0, 2.0, 4.0), 0, (0.0, INF), (3.5,)),
    ("skewt", (1.0, 0.7, 2.0, 1.0), 0, NONE, (0.5,)),
    ("skewt", (1.0, 0.7, 2.0, 1.5), 0, (0.0, INF), (0.5,)),
    ("skewt", (1.0, 0.7, 2.0, 1.5), 0, NONE, (0.5, 6.0)),
    ("skewt", (1.0, 0.7, 2.0, 2.05), 0, NONE, (0.5, 6.0)),
    ("skewt", (1.0, 0.7, 2.0, 2.5), 0, NONE, (0.5, 6.0)),
    ("skewt", (1.0, 0.7, -3.0, 6.0), 0, NONE, (0.5, 1.5)),
    ("pseudohuber", (1.0, 0.7, 2.0), 0, NONE, (-3.0, 0.5, 4.0)),
    ("pseudohuber", (1.0, 0.7, 30.0), 0, (0.0, 2.0), (0.5, 1.5)),
    ("poisson", (3.5,), 0, NONE, (0.0, 3.0, 3.5, 20.0)),
    ("poisson", (3.5,), 0, (0.0, INF), (1.0, 6.0)),
    ("poisson", (40.0,), 0, (30.0, 45.0), (31.0, 45.0)),
    ("negbin2", (6.0, 0.8), 0, NONE, (0.0, 4.0, 60.0)),
    ("negbin2", (6.0, 0.8), 0, (0.0, 25.0), (1.0, 25.0)),
    ("binomial", (0.3,), 12, NONE, (0.0, 4.0, 12.0)),
    ("binomial", (0.3,), 40, (0.0, 20.0), (4.0, 13.0)),
    ("betabinom", (0.3, 0.2), 12, NONE, (0.0, 4.0, 12.0)),
    ("betabinom", (0.6, 0.05), 40, NONE, (10.0, 26.0)),
    ("gamma1_adjusted", (2.0, 0.3, -1.0), 0, NONE, (-1.0, 0.0, 1.7, 9.0)),
    ("poisson_inflated", (3.5, -0.5), 0, NONE, (0.0, 1.0, 9.0)),
    ("poisson_inflated", (300.0, 0.5), 0, NONE, (0.0, 290.0)),
    ("poisson_inflated", (300.0, 0.5), 0, (-1.0, 310.0), (0.0, 290.0)),
    ("gaussian1_mixture2", (-1.0, 0.5, 2.0, 1.2, 0.3), 0, NONE, (-2.0, 0.5, 5.0)),
    ("gaussian1_mixture2", (-1.0, 0.5, 2.0, 1.2, 0.3), 0, (0.0, INF), (0.5, 5.0)),
    ("student_t1_mixture2", (-1.0, 0.5, 3.0, 2.0, 1.2, 3.1, 0.3), 0, NONE, (-2.0, 5.0)),
    ("student_t1_mixture2", (-1.0, 0.5, 3.0, 2.0, 1.2, 3.1, 0.3), 0, (0.0, INF), (0.5, 5.0)),
    ("student_t1_mixture2", (-1.0, 0.5, 2.0, 2.0, 1.2, 2.05, 0.3), 0, NONE, (0.5,)),
    ("student_t1_mixture2", (-1.0, 0.5, 2.0, 2.0, 1.2, 2.05, 0.3), 0, (0.0, INF), (0.5,)),
    ("student_t1_mixture2", (-1.0, 0.5, 1.0, 2.0, 1.2, 1.05, 0.3), 0, (0.0, INF), (0.5,)),
    ("student_t1_mixture2", (-1.0, 0.5, 1.0, 2.0, 1.2, 1.05, 0.3), 0, (-INF, 4.0), (0.5,)),
    ("student_t1_mixture2", (-1.0, 0.5, 1.0, 2.0, 1.2, 1.05, 0.3), 0, (-3.0, 4.0), (0.5,)),
]


def text(v):
    if v is None:
        return "nan"
    if mp.isinf(v):
        return "-inf" if v < 0 else "inf"
    return float(v).hex()


def log(p):
    return -INF if p <= 0 else mp.log1p(p - 1) if abs(p - 1) < mp.mpf(1) / 1000 else mp.log(p)


def rows(cell):
    name, par, size, (a, b), values = cell
    p = [mp.mpf(x) for x in par]
    law = LAWS[name](p, size)
    a, b = mp.mpf(a), mp.mpf(b)
    (la, ua), (lb, ub) = law.tails(a), law.tails(b)
    z = lb - la if la <= ua else ua - ub
    if isinstance(law, Continuous):
        total = law.moment(0, mp.mpf(0), a, b)
        assert abs(total / z - 1) < 1e-25, (name, par, total / z - 1)
    mean = law.moment(1, mp.mpf(0), a, b)
    variance = None
    if mean is not None:
        mean /= z
        variance = law.moment(2, mean, a, b) / z
    if hasattr(law, "closed") and variance is not None and mp.isfinite(variance) and (a, b) == NONE:
        m, v = law.closed()
        assert abs(mean - m) < 1e-25 and abs(variance / v - 1) < 1e-25, (name, par, mean - m, variance / v - 1)
    head = [name] + [text(x) for x in p + [mp.mpf(0)] * (7 - len(p))] + [str(size), text(a), text(b)]
    for y in values:
        y = mp.mpf(y)
        out = []
        for lo, up in (law.before(y), law.tails(y)):
            lower, upper = (lo - la) / z, (up - ub) / z
            out.append((log(min(max(lower, 0), 1)), log(min(max(upper, 0), 1))))
        (l0, u0), (l1, u1) = out
        yield head + [text(x) for x in (y, l0, l1, u0, u1, mean, variance)]


if __name__ == "__main__":
    lines = ["law,p0,p1,p2,p3,p4,p5,p6,size,after,up_to,y,log_f_before,log_f,log_s_before,log_s,mean,variance"]
    for cell in CELLS:
        for r in rows(cell):
            lines.append(",".join(r))
        print(cell[:4], "mean", lines[-1].split(",")[-2:], flush=True)
    OUT.write_text("\n".join(lines) + "\n", encoding="ascii", newline="\n")
