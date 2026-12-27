"""Reference values for a fit with break-points at places common to all the rows, with mpmath at 60 digits.

The predictor is b0 + b1 z + sum_k d_k (z - psi_k)_+, with d_k a constant or, in the case `varying`, l0 + l1 w, or
b0 + g 1(z > psi) for a jump. For a slope, minus the log-likelihood is minimized over the coefficients on a grid of
places inside every cell between two values of z and at every value of z; from the best of them Newton's method with all
the parameters together, the places among them, ends at a zero of the gradient, which must be below the whole grid. The
derivatives are central differences of the log-density at 60 digits, so that no formula of the library enters. The
standard errors are those of the inverse of the matrix of second derivatives (observed), and of the matrix with the
squared first derivatives of the predictor alone (expected). A jump is tried at every cell. A place leaves 3 different
values of z before it, between two and after it.

Usage (from the repository root):  python -I tools/reference/model_common_break_points.py

Writes tests/data/reference/model_common_break_points.csv (LF line endings, hexadecimal doubles):
    data,<z | w | y of a case>,<40 values>
    <case>,loss,<minus the log-likelihood at the minimum>
    <case>,estimate,<b0, b1, the changes, the places>          for a jump: b0, g
    <case>,sigma,<standard deviation>                           Gaussian cases
    <case>,observed,<standard errors, in the order of estimate>
    <case>,expected,<standard errors, in the order of estimate>
    <case>,cell,<the two values of z around the place>          for a jump
    restricted,<sigma | criterion | log_sigma_error | expected>,<values>
restricted: the case `slope` with its five numbers but sigma integrated over a flat measure, the place through the
derivative of the predictor in it.
"""

import itertools
import math
import random
from pathlib import Path

import mpmath as mp

OUT = Path(__file__).resolve().parents[2] / "tests" / "data" / "reference" / "model_common_break_points.csv"
mp.mp.dps = 60
N, LEAST = 40, 3
STEP = mp.mpf(10) ** -15


def make_data():
    r = random.Random(20261227)
    z = [round((i + r.random()) / 4, 3) for i in range(N)]  # increasing, no two equal
    assert len(set(z)) == N and z == sorted(z)
    w = [round(r.random(), 3) for _ in range(N)]
    e = [[r.gauss(0, 1) for _ in range(N)] for _ in range(4)]

    other = random.Random(1)  # errors for which both places are inside a cell

    def hinge(v, p):
        return max(v - p, 0.0)

    def poisson(mean):
        k, p = 0, math.exp(-mean)
        u = r.random() - p
        while u > 0:
            k += 1
            p *= mean / k
            u -= p
        return k

    y = {
        "slope": [round(1 + 0.6 * v - 1.3 * hinge(v, 4.1) + 0.4 * e[0][i], 3) for i, v in enumerate(z)],
        "two": [round(1 + 0.9 * v - 1.9 * hinge(v, 3.2) + 2.2 * hinge(v, 6.7) + 0.4 * other.gauss(0, 1), 3) for i, v in enumerate(z)],
        "varying": [round(1 + 0.5 * v + (0.5 + 1.2 * w[i]) * hinge(v, 5.3) + 0.4 * e[2][i], 3) for i, v in enumerate(z)],
        "poisson": [poisson(math.exp(0.4 + 0.45 * v - 0.8 * hinge(v, 4.6))) for v in z],
        "jump": [round(0.8 + (1.3 if v > 5.6 else 0) + 0.5 * e[3][i], 3) for i, v in enumerate(z)],
        "poisson_jump": [poisson(6.5 if v > 3.4 else 2.2) for v in z],
    }
    return z, w, y


def solve(a, b, lib):
    """Gaussian elimination with row exchanges, in floats or in mpmath numbers."""
    n = len(b)
    m = [list(a[i]) + [b[i]] for i in range(n)]
    for k in range(n):
        p = max(range(k, n), key=lambda i: abs(m[i][k]))
        m[k], m[p] = m[p], m[k]
        for i in range(k + 1, n):
            f = m[i][k] / m[k][k]
            for j in range(k, n + 1):
                m[i][j] -= f * m[k][j]
    x = [lib.mpf(0)] * n
    for i in reversed(range(n)):
        x[i] = (m[i][n] - sum(m[i][j] * x[j] for j in range(i + 1, n))) / m[i][i]
    return x


def loss_at(eta, y, law, lib):
    """Minus the log-likelihood, with sigma at its maximum for a Gaussian law."""
    if law == "gaussian":
        rss = sum((a - b) ** 2 for a, b in zip(eta, y))
        return len(y) * (lib.log(2 * lib.pi * rss / len(y)) + 1) / 2
    return sum(lib.exp(a) - b * a + lib.loggamma(b + 1) for a, b in zip(eta, y))


def linear_fit(rows, y, law, lib):
    """The coefficients of a linear predictor."""
    p = len(rows[0])
    if law == "gaussian":
        a = [[sum(r[i] * r[j] for r in rows) for j in range(p)] for i in range(p)]
        return solve(a, [sum(r[i] * v for r, v in zip(rows, y)) for i in range(p)], lib)
    b = linear_fit(rows, [lib.log(v + lib.mpf(0.5)) for v in y], "gaussian", lib)
    for _ in range(200):
        eta = [sum(c * v for c, v in zip(b, r)) for r in rows]
        mu = [lib.exp(min(v, lib.mpf(30))) for v in eta]
        a = [[sum(m * r[i] * r[j] for m, r in zip(mu, rows)) for j in range(p)] for i in range(p)]
        s = solve(a, [sum(r[i] * (v - m) for r, v, m in zip(rows, y, mu)) for i in range(p)], lib)
        scale = min(1, 2 / (1e-300 + float(max(abs(v) for v in s))))
        b = [v + scale * t for v, t in zip(b, s)]
        if max(abs(v) for v in s) < lib.mpf(10) ** (-10 if lib is mp.fp else -50):
            return b
    raise RuntimeError("Newton's method did not converge")


def predictor(theta, z, q, k):
    m = len(q[0])
    eta = []
    for v, r in zip(z, q):
        one = theta[0] + theta[1] * v
        for j in range(k):
            change = sum(theta[2 + j * m + i] * r[i] for i in range(m))
            place = theta[2 + k * m + j]
            one += change * (v - place) if v > place else 0
        eta.append(one)
    return eta


def admissible(places, z):
    cuts = [0] + [sum(v <= p for v in z) for p in places] + [N]
    return all(b - a >= LEAST for a, b in zip(cuts, cuts[1:]))


def slope_case(z, q, y, law, k):
    fp = mp.fp
    m = len(q[0])
    inside = (0.0, 0.2, 0.4, 0.6, 0.8) if k == 1 else (0.0, 0.5)
    grid = [a + t * (b - a) for a, b in zip(z, z[1:]) for t in inside]
    tried = []
    for places in itertools.combinations(grid, k):
        if not admissible(places, z):
            continue
        rows = [[1.0, v] + [c * max(v - p, 0.0) for p in places for c in r] for v, r in zip(z, q)]
        b = linear_fit(rows, [float(v) for v in y], law, fp)
        eta = [sum(c * v for c, v in zip(b, r)) for r in rows]
        tried.append((loss_at(eta, y, law, fp), b + list(places)))
    tried.sort(key=lambda t: t[0])

    zm, qm, ym = [mp.mpf(v) for v in z], [[mp.mpf(v) for v in r] for r in q], [mp.mpf(v) for v in y]
    f = lambda t: loss_at(predictor(t, zm, qm, k), ym, law, mp)
    p = 2 + k * m + k
    ends = []
    for _, start in tried[:12]:
        t = [mp.mpf(v) for v in start]
        ok = False
        for _ in range(60):
            g, h = derivatives(f, t)
            try:
                s = solve(h, [-v for v in g], mp)
            except ZeroDivisionError:
                break
            cut = min(mp.mpf(1), mp.mpf("0.3") / max(abs(v) for v in s))
            t = [a + cut * b for a, b in zip(t, s)]
            if not admissible(t[2 + k * m:], z):
                break
            if max(abs(v) for v in s) < mp.mpf(10) ** -25:
                ok = True
                break
        if ok:
            ends.append((f(t), t))
    value, t = min(ends, key=lambda e: e[0])
    assert value <= tried[0][0] + 1e-12, "the minimum is at a value of z"
    assert all(min(abs(v - x) for x in zm) > mp.mpf("1e-3") for v in t[2 + k * m:])
    # the expected information: first derivatives of the predictor alone
    eta = predictor(t, zm, qm, k)
    up = [predictor([v + (STEP if i == j else 0) for i, v in enumerate(t)], zm, qm, k) for j in range(p)]
    d = [[(u - e) / STEP for u, e in zip(c, eta)] for c in up]
    sigma2 = sum((a - b) ** 2 for a, b in zip(eta, ym)) / N
    weight = [1 / sigma2] * N if law == "gaussian" else [mp.exp(v) for v in eta]
    expected = mp.matrix(p, p)
    for i in range(p):
        for j in range(p):
            expected[i, j] = sum(a * b * c for a, b, c in zip(d[i], d[j], weight))
    # the observed one: sigma, when there is one, is at its maximum for every value of the others, which gives the block
    # of the inverse of the whole matrix
    observed = mp.matrix(derivatives(f, t)[1])
    out = {"loss": [value], "estimate": t, "observed": errors(observed), "expected": errors(expected)}
    if law == "gaussian":
        out["sigma"] = [mp.sqrt(sigma2)]
    return out, expected * sigma2 if law == "gaussian" else None


def errors(a):
    inverse = a ** -1
    return [mp.sqrt(inverse[i, i]) for i in range(a.rows)]


def derivatives(f, t):
    n = len(t)

    def at(*moves):
        v = list(t)
        for i, s in moves:
            v[i] += s * STEP
        return f(v)

    g = [(at((i, 1)) - at((i, -1))) / (2 * STEP) for i in range(n)]
    h = [[0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            h[i][j] = h[j][i] = (at((i, 1), (j, 1)) - at((i, 1), (j, -1)) - at((i, -1), (j, 1)) + at((i, -1), (j, -1))) / (4 * STEP ** 2)
    return g, h


def jump_case(z, y, law):
    best = None
    ym = [mp.mpf(v) for v in y]
    for c in range(LEAST, N - LEAST + 1):  # c values before the jump
        a, b = mp.fsum(ym[:c]) / c, mp.fsum(ym[c:]) / (N - c)
        eta = [a] * c + [b] * (N - c)
        if law == "poisson":
            a, b, eta = mp.log(a), mp.log(b), [mp.log(v) for v in eta]
        value = loss_at(eta, ym, law, mp)
        if best is None or value < best["loss"][0]:
            best = {"loss": [value], "estimate": [a, b - a], "cell": [z[c - 1], z[c]]}
            if law == "gaussian":
                rss = sum((u - v) ** 2 for u, v in zip(eta, ym))
                best["sigma"] = [mp.sqrt(rss / N)]
                variance = [rss / N / c, rss / N / (N - c)]
            else:
                variance = [1 / mp.fsum(ym[:c]), 1 / mp.fsum(ym[c:])]
            best["observed"] = best["expected"] = [mp.sqrt(variance[0]), mp.sqrt(sum(variance))]
    return best


def main():
    z, w, y = make_data()
    ones, both = [[1.0]] * N, [[1.0, v] for v in w]
    cases = {}
    cases["slope"], products = slope_case(z, ones, y["slope"], "gaussian", 1)
    cases["two"], _ = slope_case(z, ones, y["two"], "gaussian", 2)
    cases["varying"], _ = slope_case(z, both, y["varying"], "gaussian", 1)
    cases["poisson"], _ = slope_case(z, ones, y["poisson"], "poisson", 1)
    cases["jump"] = jump_case(z, y["jump"], "gaussian")
    cases["poisson_jump"] = jump_case(z, y["poisson_jump"], "poisson")

    p, rss = 4, cases["slope"]["sigma"][0] ** 2 * N
    s2 = rss / (N - p)
    cases["restricted"] = {
        "sigma": [mp.sqrt(s2)],
        "criterion": [(N - p) * mp.log(2 * mp.pi * s2) / 2 + rss / s2 / 2 + mp.log(mp.det(products)) / 2],
        "log_sigma_error": [1 / mp.sqrt(2 * mp.mpf(N - p))],
        "expected": errors(products / s2),
    }
    lines = [",".join(["data", n] + [float(v).hex() for v in c]) for n, c in [("z", z), ("w", w), *y.items()]]
    for name, case in cases.items():
        for what, values in case.items():
            lines.append(",".join([name, what] + [float(v).hex() for v in values]))
            print(name, what, [mp.nstr(mp.mpf(v), 8) for v in values])
    OUT.write_text("\n".join(lines) + "\n", encoding="ascii", newline="\n")


if __name__ == "__main__":
    main()
