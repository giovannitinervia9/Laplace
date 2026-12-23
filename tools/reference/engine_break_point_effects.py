"""Reference values for the log-density of one subject with break-points whose effects are not all Gaussian,
computed from the definition:
densities, scores and nodes with mpmath at 30 digits, sums in double precision or mpmath.

In the first four cases the rows are Poisson with log link and predictor offset + sum_k (change at the break-point k).
In the last two they are Gaussian with two predictors, the mean and the logarithm of the standard deviation: a level
of the subject in the mean and a change of slope in the second; a jump in the mean and a change of slope in the
second, each with its own break-point, in any order. `offset` is that of every predictor. The effects have
gamma or normal margins; with one break-point they are joined by a Gaussian copula with an AR(1) correlation.
One break-point: product Gauss-Legendre rule, the range of psi cut at the explanatory variable. Two jump-points,
independent effects: the integral over the positions is a sum of probabilities of cells, that over the jumps a
product rule. The last case, independent effects: cells for the position of the jump, product rule for the rest.

Usage (from the repository root):  python -I tools/reference/engine_break_point_effects.py

Writes tests/data/reference/engine_break_point_effects.csv (LF line endings, hexadecimal doubles):
    name,kind,K,n,theta count,z...,y...,offset,theta...,log-density
kind: 0 change of slope, 1 jump, 2 both.
"""

import math
from multiprocessing import Pool
from pathlib import Path

import mpmath as mp
import numpy as np

OUT = Path(__file__).resolve().parents[2] / "tests" / "data" / "reference" / "engine_break_point_effects.csv"
mp.mp.dps = 30


def legendre(m):
    """Nodes and weights of the m-point Gauss-Legendre rule on [-1, 1]."""
    out = []
    for i in range(m):
        t = mp.cos(mp.pi * (i + mp.mpf(3) / 4) / (m + mp.mpf(1) / 2))
        for _ in range(60):
            p0, p1 = mp.mpf(1), t
            for k in range(2, m + 1):
                p0, p1 = p1, ((2 * k - 1) * t * p1 - (k - 1) * p0) / k
            d = m * (t * p1 - p0) / (t * t - 1)
            s = p1 / d
            t -= s
            if abs(s) < mp.mpf(10) ** -28:
                break
        out.append((t, 2 / ((1 - t * t) * d * d)))
    return out


def panels(cuts, rule):
    out = []
    for a, b in zip(cuts, cuts[1:]):
        out += [((a + b) / 2 + (b - a) / 2 * t, (b - a) / 2 * w) for t, w in rule]
    return out


class Gamma:
    """Mean mu, variance phi mu^2."""

    def __init__(self, mu, phi):
        self.a, self.s = 1 / mp.mpf(phi), mp.mpf(mu) * mp.mpf(phi)
        self.lo, self.hi = mp.mpf(0), mp.mpf(mu) + 14 * mp.mpf(mu) * mp.sqrt(mp.mpf(phi)) + 40 * self.s

    def log_pdf(self, x):
        return (self.a - 1) * mp.log(x) - x / self.s - self.a * mp.log(self.s) - mp.loggamma(self.a)

    def cdf(self, x):
        return mp.gammainc(self.a, 0, x / self.s, regularized=True)

    def score(self, x):
        p = self.cdf(x)
        if p < mp.mpf(1) / 2:
            return normal_quantile(p)
        return -normal_quantile(mp.gammainc(self.a, x / self.s, mp.inf, regularized=True))


class Normal:
    def __init__(self, m, s):
        self.m, self.s = mp.mpf(m), mp.mpf(s)
        self.lo, self.hi = self.m - 11 * self.s, self.m + 11 * self.s

    def score(self, x):
        return (x - self.m) / self.s

    def log_pdf(self, x):
        return -self.score(x) ** 2 / 2 - mp.log(self.s) - mp.log(2 * mp.pi) / 2


def normal_quantile(p):
    """Lower tail p <= 1/2, by Newton steps on the logarithm of the distribution function."""
    if p == 0:
        return mp.mpf(-40)
    x = -mp.sqrt(-2 * mp.log(p)) if p < mp.mpf("0.1") else mp.mpf(-1) / 2
    for _ in range(100):
        c = mp.erfc(-x / mp.sqrt(2)) / 2
        d = mp.exp(-x * x / 2) / mp.sqrt(2 * mp.pi)
        h = mp.log(c / p) * c / d
        x -= h
        if abs(h) < mp.mpf(10) ** -26:
            break
    return x


def columns(rows):
    return [np.array([float(r[i]) for r in rows]) for i in range(3)]


def change_axis(law, rule):
    """Nodes, weights times density, scores. The mass sits in the lower part of the range: panels grow with the
    distance from its low end or centre."""
    mid = law.m if isinstance(law, Normal) else law.a * law.s
    sd = law.s if isinstance(law, Normal) else mp.sqrt(law.a) * law.s
    c = sorted({law.lo, law.hi} | {mid + t * sd for t in (-6, -3, -1, 0, 1, 3, 6) if law.lo < mid + t * sd < law.hi})
    return columns([(x, w * mp.exp(law.log_pdf(x)), law.score(x)) for x, w in panels(c, rule)])


def position_axis(position, cuts, rule):
    fine = []
    for a, b in zip(cuts, cuts[1:]):
        k = int(mp.ceil((b - a) / 2))
        fine += [a + (b - a) * i / k for i in range(k)]
    return columns([(x, w * mp.exp(position.log_pdf(x)), position.score(x)) for x, w in panels(fine + [position.hi], rule)])


def two_predictors(name, z, y, offset, margins, rho, m):
    """Gaussian rows, predictors mean and log standard deviation."""
    rule = legendre(m)
    first, second, slope, position = margins if name == "jump_and_scale_slope" else (None, *margins)
    cuts = [position.lo] + [q for q in z if position.lo < q < position.hi] + [position.hi]
    px, pw, ps = position_axis(position, cuts, rule)
    d, wd, sd = change_axis(slope, rule)
    zf, yf = np.array([float(q) for q in z]), np.array(y, dtype=float)
    if first is None:  # level in the mean, joined to the slope and the slope to the position
        b, wb, sb = change_axis(second, rule)
        mean = offset + np.outer(b, np.ones(len(z)))
    else:  # jump in the mean: one mean for each value of the jump and each cell of its position
        g, wg, _ = change_axis(first, rule)
        ends = [mp.mpf(0)] + list(z) + [mp.inf]
        cdf = [mp.mpf(1) if c == mp.inf else second.cdf(c) for c in ends]
        mean = np.concatenate([offset + np.outer(g, np.arange(len(z)) >= i) for i in range(len(z) + 1)])
        wb = np.concatenate([wg * float(cdf[i + 1] - cdf[i]) for i in range(len(z) + 1)])
    r = float(mp.mpf(rho))
    r2 = 1 - r * r
    bridge = lambda a, b: np.exp(-(r * r * (a * a + b * b) - 2 * r * a * b) / (2 * r2)) / math.sqrt(r2)
    square = (yf - mean) ** 2
    terms = []
    for psi, wp, sp in zip(px, pw, ps):
        log_sd = offset + np.outer(d, np.maximum(zf - psi, 0.0))
        value = np.exp(-0.5 * square @ np.exp(-2.0 * log_sd).T - log_sd.sum(axis=1))
        weight = wb[:, None] * wd * (bridge(sb[:, None], sd) * bridge(sd, sp) if first is None else 1.0)
        terms.append(wp * np.sum(weight * value))
    return mp.log(math.fsum(terms)) - len(z) * mp.log(2 * mp.pi) / 2


def one_break_point(kind, z, y, offset, margins, rho, m):
    rule = legendre(m)
    *changes, position = margins
    cuts = [position.lo] + [q for q in z if position.lo < q < position.hi] + [position.hi]
    axis = [change_axis(law, rule) for law in changes]
    pos = position_axis(position, cuts, rule)
    # The densities, scores and nodes come from mpmath; the sum of positive terms is taken in double precision.
    px, pw, ps = pos
    rho = float(mp.mpf(rho))
    r2 = 1 - rho * rho
    bridge = lambda a, b: np.exp(-(rho * rho * (a * a + b * b) - 2 * rho * a * b) / (2 * r2)) / math.sqrt(r2)
    zf, yf = np.array([float(q) for q in z]), np.array(y, dtype=float)
    d, wd, sd = axis[0]
    terms = []
    for psi, wp, sp in zip(px, pw, ps):
        on = (zf > psi).astype(float)
        h = np.maximum(zf - psi, 0.0) if kind != 1 else on
        rise = np.outer(d, h)
        if kind == 2:
            g, wg, sg = axis[1]
            eta = offset + rise[:, None, :] + g[None, :, None] * on
            weight = wd[:, None] * wg * bridge(sd[:, None], sg) * bridge(sg, sp)
        else:
            eta = offset + rise
            weight = wd * bridge(sd, sp)
        terms.append(wp * np.sum(weight * np.exp(np.sum(yf * eta - np.exp(eta), axis=-1))))
    return mp.log(math.fsum(terms)) - mp.fsum(mp.loggamma(q + 1) for q in y)


def two_jumps(z, y, offset, margins, m):
    rule = legendre(m)
    g1, p1, g2, p2 = margins
    cuts = [mp.mpf(0)] + list(z) + [mp.inf]
    c1 = [mp.mpf(1) if c == mp.inf else p1.cdf(c) for c in cuts]
    c2 = [mp.mpf(1) if c == mp.inf else p2.cdf(c) for c in cuts]
    ax = []
    for law in (g1, g2):
        mid, sd = law.a * law.s, mp.sqrt(law.a) * law.s
        c = sorted({law.lo, law.hi} | {mid + t * sd for t in (-3, -1, 0, 1, 3, 6) if law.lo < mid + t * sd < law.hi})
        ax.append([(x, w * mp.exp(law.log_pdf(x)), mp.exp(x)) for x, w in panels(c, rule)])
    n = len(z)
    eo = mp.exp(mp.mpf(offset))
    total = mp.mpf(0)
    for i in range(n + 1):
        for j in range(i, n + 1):
            if i == j:
                hi = max(p1.hi, p2.hi) if cuts[i + 1] == mp.inf else cuts[i + 1]
                q = mp.quad(lambda t: mp.exp(p1.log_pdf(t)) * (c2[j + 1] - p2.cdf(t)), mp.linspace(cuts[i], hi, 9))
            else:
                q = (c1[i + 1] - c1[i]) * (c2[j + 1] - c2[j])
            # Rows 0..i-1 precede both, i..j-1 follow the first only, j.. follow both.
            na, nb = j - i, n - j
            ya, yb = sum(y[i:]), sum(y[j:])
            inner = mp.mpf(0)
            right = [(w * mp.exp(b * yb), eb) for b, w, eb in ax[1]]
            for a, w, ea in ax[0]:
                inner += w * mp.exp(a * ya - eo * na * ea) * mp.fsum(c * mp.exp(-eo * nb * ea * eb) for c, eb in right)
            total += q * mp.exp(-eo * i) * inner
    return mp.fsum(q * offset - mp.loggamma(q + 1) for q in y) + mp.log(total)


def main():
    z = [mp.mpf(q) for q in (0.75, 1.5, 2.25, 3.125, 4.0, 5.5)]
    zz = [mp.mpf(q) for q in (0.75, 1.75, 2.5, 3.5, 4.5, 5.25, 6.5, 8.0)]
    # Coupling parameter t: correlation tanh(t) between neighbours.
    t = 0.5
    rho = mp.tanh(mp.mpf(t))
    cases = [
        ("slope_K1", 0, z, [1, 2, 1, 2, 4, 9], 0.25, [("g", 0.75, 0.25), ("g", 2.5, 0.125)], t),
        ("jump_K1", 1, z, [1, 2, 0, 4, 5, 3], 0.25, [("g", 1.25, 0.25), ("g", 2.5, 0.125)], t),
        ("both_K1", 2, z, [1, 2, 1, 4, 6, 12], 0.25, [("g", 0.5, 0.25), ("n", 0.5, 0.5), ("g", 2.5, 0.125)], t),
        ("jump_K2", 1, zz, [1, 2, 3, 2, 5, 9, 14, 11], 0.25,
         [("g", 1.0, 0.25), ("g", 2.0, 0.125), ("g", 1.0, 0.25), ("g", 5.0, 0.0625)], 0.0),
        ("level_and_scale_slope", 0, z, [0.5, -1.0, 2.5, 1.0, -3.0, 6.0], 0.25,
         [("n", 0.5, 0.75), ("g", 0.5, 0.25), ("g", 2.5, 0.125)], t),
        ("jump_and_scale_slope", 1, z, [0.5, -1.0, 2.5, 4.0, 1.0, 7.0], 0.25,
         [("g", 2.0, 0.25), ("g", 2.0, 0.125), ("g", 0.5, 0.25), ("g", 2.5, 0.125)], 0.0),
    ]
    with Pool(4) as pool:
        lines = ["name,kind,K,n,n_theta,values..."] + pool.map(solve, [c + (rho,) for c in cases], chunksize=1)
    OUT.write_text("\n".join(lines) + "\n", newline="\n")


def solve(case):
    name, kind, zs, y, offset, laws, t, rho = case
    margins = [Gamma(*l[1:]) if l[0] == "g" else Normal(*l[1:]) for l in laws]
    values = []
    for m in (10, 14):
        if name == "jump_K2":
            values.append(two_jumps(zs, y, offset, margins, m))
        elif name.endswith("_scale_slope"):
            values.append(two_predictors(name, zs, y, offset, margins, rho, m))
        else:
            values.append(one_break_point(kind, zs, y, offset, margins, rho, m))
    print(name, mp.nstr(values[1], 17), "change with the rule", mp.nstr(values[1] - values[0], 3), flush=True)
    theta = [q for l in laws for q in l[1:]] + [t]
    nums = [float(q) for q in zs] + [float(q) for q in y] + [offset] + theta + [float(values[1])]
    K = 2 if name == "jump_K2" else 1
    return ",".join([name, str(kind), str(K), str(len(zs)), str(len(theta))] + [float(q).hex() for q in nums])


if __name__ == "__main__":
    main()
