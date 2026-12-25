"""Reference values for the candidate values of the strength of a penalty with kinks, computed with mpmath.

Usage (from the repository root):  python -I tools/reference/model_selection.py

Files written to tests/data/reference/ (LF line endings, hexadecimal doubles, lists separated by ';'):
    model_strongest_value.csv   case,law,copies,natural,weights,gradient,strongest
    selection_path_data.csv     problem,row,part,y,x
    selection_path_values.csv   problem,law,value,quantity,position,reference

model_strongest_value: the weakest penalty at which a block of coefficients is zero.
  - `gradient` is that of the log-likelihood in the coefficients of the block, at the maximum over the other
    parameters with the block at zero. Both come from the log-likelihood itself: the maximum by a root of its numerical
    gradient, the derivatives by numerical differentiation at 60 digits.
  - The block at zero is a minimum of the penalized fit if, in every direction d, the slope of the penalty at zero is not
    below that of the log-likelihood. The slope is the difference quotient of minus the log of the density of the law at
    a step of 1e-40; `strongest` solves the equality in the strength by bisection. No formula for the answer is used.
  - `natural` holds the other hyperparameters of the law, with nan in the place of the strength.

selection_path: the coefficients of a penalized fit at each value of the strength, each made from nothing.
  - orthogonal_3, orthogonal_10: Gaussian response, columns with X'X = n I and mean zero. The penalized fit is a problem in
    one variable for each coefficient, and so is the integral of the marginal criterion. log(sigma) minimizes the
    criterion; the integrals have a closed form in the normal distribution function, compared here with quadrature.
  - orthogonal_known: the same columns, sigma = 1, for the lasso, MCP and SCAD: the minimum in one variable is searched
    among the stationary points of each piece of the penalty and the ends of the pieces.
  - poisson: a Poisson response with a logarithmic link and correlated columns. Newton's method on the coefficients that are
    not zero, their set found by coordinate descent and checked by the conditions of the minimum in every coefficient.
    `score` is minus twice the log-density of the rows of a part at the fit without them.
"""

import csv
from pathlib import Path
import random

import mpmath as mp

OUT = Path(__file__).resolve().parents[2] / "tests" / "data" / "reference"
mp.mp.dps = 60
STEP = mp.mpf(10) ** -40


def text(values):
    return ";".join("nan" if v is None else float(v).hex() for v in values)


def write(name, header, rows):
    with open(OUT / name, "w", newline="\n") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


# ---------------------------------------------------------------- the weakest penalty that gives zero

def minus_log_density(law, natural, b):
    """Minus the log of the density of the law at the coefficients b, up to a constant in b."""
    if law == "laplace1":  # scale
        return sum(abs(v) for v in b) / natural[0]
    if law in ("lasso", "laplace2"):  # rate
        return natural[0] * sum(abs(v) for v in b)
    if law == "elastic_net":
        rate, alpha = natural
        return sum(rate * alpha * abs(v) + rate * (1 - alpha) * v**2 / 2 for v in b)
    if law == "scad":  # Fan and Li (2001), by the integral of its derivative, constant on the step used here
        rate, a = natural
        return sum(abs(v) * (rate if abs(v) <= rate else max(a * rate - abs(v), 0) / (a - 1)) for v in b)
    if law == "mcp":  # Zhang (2010), the integral of (rate - x / gamma)+
        rate, gamma = natural
        return sum(rate * abs(v) - v**2 / (2 * gamma) if abs(v) <= gamma * rate else gamma * rate**2 / 2 for v in b)
    if law == "group_lasso":  # a multivariate power exponential of exponent 1/2 over sigma^2 I
        return mp.sqrt(sum(v**2 for v in b) / natural[0] ** 2) / 2
    raise ValueError(law)


def bisect(f, lo, hi):
    """The zero of an increasing f, in the logarithm."""
    assert f(lo) < 0 < f(hi)
    for _ in range(160):
        mid = mp.sqrt(lo * hi)
        if f(mid) < 0:
            lo = mid
        else:
            hi = mid
    return mp.sqrt(lo * hi)


def strongest(law, natural, weights, gradient, copies):
    size = len(gradient) // copies
    scale = law in ("laplace1", "group_lasso")
    found = []
    for c in range(copies):
        g = gradient[c * size:(c + 1) * size]
        if law == "group_lasso":  # the slope is the same in every direction of length one: the steepest is that of g
            norm = mp.sqrt(sum(v**2 for v in g))
            directions = [[v / norm for v in g], [mp.mpf(1)] + [mp.mpf(0)] * (size - 1), [1 / mp.sqrt(size)] * size]
        else:  # the penalty is a sum over the coefficients
            directions = [[mp.sign(g[j]) if i == j else mp.mpf(0) for i in range(size)] for j in range(size)]
        for d in directions:
            rise = sum(a * b for a, b in zip(g, d))
            if rise <= 0:
                continue

            def excess(s):
                n = [s if v is None else mp.mpf(v) for v in natural]
                slope = minus_log_density(law, n, [w * v * STEP for w, v in zip(weights or [1] * size, d)]) / STEP
                return rise - slope if scale else slope - rise

            found.append(bisect(excess, mp.mpf(10) ** -8, mp.mpf(10) ** 8))
    return min(found) if scale else max(found)


def null_gradients():
    """Case, gradient in the four coefficients of the block at the maximum with the block at zero."""
    rng = random.Random(20261225)
    n = 12
    X = [[mp.mpf(rng.randint(-16, 16)) / 8 for _ in range(4)] for _ in range(n)]
    y = [mp.mpf(rng.randint(-24, 40)) / 8 + X[i][1] for i in range(n)]
    counts = [rng.randint(0, 6) for _ in range(n)]

    def dot(x, b):
        return sum(u * v for u, v in zip(x, b))

    def gaussian(mean, spread):
        return sum(-mp.log(2 * mp.pi) / 2 - s - ((v - m) / mp.exp(s)) ** 2 / 2 for v, m, s in zip(y, mean, spread))

    def in_mean(b, a, s):
        return gaussian([a + dot(x, b) for x in X], [s] * n)

    def in_scale(b, a, s):
        return gaussian([a] * n, [s + dot(x, b) for x in X])

    def poisson(b, a):
        return sum(k * (a + dot(x, b)) - mp.exp(a + dot(x, b)) - mp.loggamma(k + 1) for k, x in zip(counts, X))

    zero = [mp.mpf(0)] * 4
    for case, f, start in (("gaussian_mean", in_mean, (1, 0.5)), ("gaussian_scale", in_scale, (1, 0.5)), ("poisson", poisson, (1,))):
        def slope(*u):
            return [mp.diff(lambda v: f(zero, *u[:k], v, *u[k + 1:]), u[k]) for k in range(len(u))]
        with mp.workdps(90):
            u = mp.findroot(slope, start, tol=mp.mpf(10) ** -70)
            u = [u] if not hasattr(u, "__len__") else list(u)
            g = [mp.diff(lambda v: f([v if i == j else mp.mpf(0) for i in range(4)], *u), 0) for j in range(4)]
        yield case, [mp.mpf(float(v)) for v in g]  # the test reads the gradient as doubles


def strongest_rows():
    weighted = [mp.mpf(1) / 2, mp.mpf(2), mp.mpf(1), mp.mpf(3) / 2]
    for case, g in null_gradients():
        for law, natural in (("lasso", [None]), ("laplace2", [None]), ("laplace1", [None]), ("elastic_net", [None, 0.25]),
                             ("scad", [None, 3.7]), ("mcp", [None, 3.0])):
            for w in ([], weighted):
                yield [case, law, 1, text(natural), text(w), text(g), float(strongest(law, natural, w, g, 1)).hex()]
        yield [case, "group_lasso", 1, text([None]), "", text(g), float(strongest("group_lasso", [None], [], g, 1)).hex()]
        yield [case, "group_lasso", 2, text([None]), "", text(g), float(strongest("group_lasso", [None], [], g, 2)).hex()]


# ---------------------------------------------------------------- fits at each value

def centred_orthogonal(n, p, rng):
    """Columns of mean zero with X'X = n I, as doubles."""
    basis = [[mp.mpf(1)] * n]
    while len(basis) <= p:
        v = [mp.mpf(rng.gauss(0, 1)) for _ in range(n)]
        for _ in range(2):
            for q in basis:
                c = sum(a * b for a, b in zip(v, q)) / n
                v = [a - c * b for a, b in zip(v, q)]
        r = mp.sqrt(sum(a * a for a in v) / n)
        basis.append([a / r for a in v])
    return [[mp.mpf(float(basis[j + 1][i])) for j in range(p)] for i in range(n)]


def log_ndtr(x):
    return mp.log(mp.erfc(-x / mp.sqrt(2)) / 2)


def log_factor(z, rate, v):
    """Log of the integral of exp(-(b - z)^2 / (2 v)) (rate / 2) exp(-rate |b|) db."""
    r = mp.sqrt(v)
    up = -rate * z + log_ndtr((z - rate * v) / r)
    down = rate * z + log_ndtr((-z - rate * v) / r)
    return mp.log(rate / 2) + rate**2 * v / 2 + mp.log(mp.exp(up) + mp.exp(down)) + mp.log(2 * mp.pi * v) / 2


def check_log_factor():
    z, rate, v = mp.mpf("0.3"), mp.mpf(4), mp.mpf("0.05")
    f = lambda b: mp.exp(-(b - z) ** 2 / (2 * v)) * rate / 2 * mp.exp(-rate * abs(b))
    value = mp.quad(f, [-6, -2, -1, -0.5, 0, z, 1, 2, 6])
    assert abs(mp.log(value) - log_factor(z, rate, v)) < mp.mpf(10) ** -30


def soft(z, t):
    return mp.sign(z) * max(abs(z) - t, 0)


def least_squares(X, y):
    n = len(y)
    a = sum(y) / n
    z = [sum(X[i][j] * (y[i] - a) for i in range(n)) / n for j in range(len(X[0]))]
    return a, z, sum((v - a) ** 2 for v in y) - n * sum(v * v for v in z)  # the residual sum of squares


def orthogonal_rows(problem, X, y, rates):
    n, p = len(y), len(X[0])
    a, z, rss = least_squares(X, y)
    for rate in rates:
        rate = mp.mpf(float(rate))

        def criterion(s):  # the constant is integrated over the line
            v = mp.exp(2 * s) / n
            return (mp.mpf(n) / 2 * mp.log(2 * mp.pi) + n * s + rss / (2 * n * v) - mp.log(2 * mp.pi * v) / 2
                    - sum(log_factor(t, rate, v) for t in z))

        start = mp.log(sum((v - a) ** 2 for v in y) / n) / 2
        s = mp.findroot(lambda t: mp.diff(criterion, t), start)
        assert mp.diff(criterion, s, 2) > 0
        b = [soft(t, rate * mp.exp(2 * s) / n) for t in z]
        yield from rows_of(problem, "lasso", rate, a, b, gaussian_log_likelihood(z, rss, b, s, n))
        yield [problem, "lasso", float(rate).hex(), "log_sigma", 0, float(s).hex()]
        yield [problem, "lasso", float(rate).hex(), "criterion", 0, float(criterion(s)).hex()]


def gaussian_log_likelihood(z, rss, b, s, n):
    squares = rss + n * sum((u - v) ** 2 for u, v in zip(z, b))
    return -mp.mpf(n) / 2 * mp.log(2 * mp.pi) - n * s - squares * mp.exp(-2 * s) / 2


def rows_of(problem, law, rate, a, b, log_likelihood):
    head = [problem, law, float(rate).hex()]
    yield head + ["intercept", 0, float(a).hex()]
    for j, v in enumerate(b):
        yield head + ["coefficient", j, float(v).hex()]
    yield head + ["nonzero", 0, float(sum(v != 0 for v in b)).hex()]
    yield head + ["log_likelihood", 0, float(log_likelihood).hex()]


SHAPE = {"mcp": mp.mpf(3), "scad": mp.mpf(3.7)}


def penalty(law, rate, u):
    if law == "lasso":
        return rate * u
    shape = SHAPE[law]
    if law == "mcp":
        return rate * u - u**2 / (2 * shape) if u <= shape * rate else shape * rate**2 / 2
    if u <= rate:
        return rate * u
    return (2 * shape * rate * u - u**2 - rate**2) / (2 * (shape - 1)) if u <= shape * rate else rate**2 * (shape + 1) / 2


def scalar_minimum(law, rate, z, n):
    """The minimum of n (b - z)^2 / 2 + penalty(|b|): the objective is compared at every stationary point."""
    t = abs(z)
    points = [mp.mpf(0), max(t - rate / n, mp.mpf(0)), t]
    if law == "mcp":
        points += [max((n * t - rate) / (n - 1 / SHAPE[law]), mp.mpf(0)), SHAPE[law] * rate]
    if law == "scad":
        a = SHAPE[law]
        points += [max((n * t - a * rate / (a - 1)) / (n - 1 / (a - 1)), mp.mpf(0)), rate, a * rate]
    best = min(points, key=lambda u: n * (u - t) ** 2 / 2 + penalty(law, rate, u))
    return mp.sign(z) * best


def known_rows(X, y, rates):
    n = len(y)
    a, z, rss = least_squares(X, y)
    for law in ("lasso", "mcp", "scad"):
        for rate in rates:
            rate = mp.mpf(float(rate))
            b = [scalar_minimum(law, rate, t, n) for t in z]
            if law == "lasso":
                assert all(abs(u - soft(t, rate / n)) < mp.mpf(10) ** -50 for u, t in zip(b, z))
            yield from rows_of("orthogonal_known", law, rate, a, b, gaussian_log_likelihood(z, rss, b, mp.mpf(0), n))


def poisson_fit(X, y, rate):
    """Intercept first. The set of coefficients that are not zero by coordinate descent in double precision."""
    n, p = len(y), len(X[0])
    Xf = [[1.0] + [float(v) for v in x] for x in X]
    b = [float(mp.log(mp.mpf(sum(y)) / n))] + [0.0] * p
    r = float(rate)
    for _ in range(5000):
        change = 0.0
        for j in range(p + 1):
            m = [float(mp.exp(sum(u * v for u, v in zip(x, b)))) for x in Xf]
            g = sum(x[j] * (k - v) for x, k, v in zip(Xf, y, m))
            h = sum(x[j] ** 2 * v for x, v in zip(Xf, m))
            t = b[j] + g / h
            new = t if j == 0 else float(soft(t, r / h))
            change = max(change, abs(new - b[j]))
            b[j] = new
        if change < 1e-12:
            break
    active = [j for j in range(p + 1) if j == 0 or b[j] != 0.0]
    b = [mp.mpf(v) for v in b]
    sign = [mp.sign(v) if j else mp.mpf(0) for j, v in enumerate(b)]
    Xm = [[mp.mpf(1)] + x for x in X]
    for _ in range(8):
        m = [mp.exp(sum(u * v for u, v in zip(x, b))) for x in Xm]
        g = mp.matrix([sum(x[j] * (k - v) for x, k, v in zip(Xm, y, m)) - rate * sign[j] for j in active])
        H = mp.matrix(len(active), len(active))
        for i, ji in enumerate(active):
            for q, jq in enumerate(active):
                H[i, q] = sum(x[ji] * x[jq] * v for x, v in zip(Xm, m))
        d = mp.lu_solve(H, g)
        for i, j in enumerate(active):
            b[j] += d[i]
    m = [mp.exp(sum(u * v for u, v in zip(x, b))) for x in Xm]
    for j in range(p + 1):  # the conditions of the minimum of a convex function
        g = sum(x[j] * (k - v) for x, k, v in zip(Xm, y, m))
        if j in active:
            assert abs(g - rate * sign[j]) < mp.mpf(10) ** -40 and (j == 0 or mp.sign(b[j]) == sign[j])
        else:
            assert abs(g) < rate
    return b


def poisson_log_likelihood(X, y, b):
    eta = [b[0] + sum(u * v for u, v in zip(x, b[1:])) for x in X]
    return sum(k * e - mp.exp(e) - mp.loggamma(k + 1) for k, e in zip(y, eta))


def poisson_rows(X, y, part, rates):
    for rate in rates:
        rate = mp.mpf(float(rate))
        b = poisson_fit(X, y, rate)
        yield from rows_of("poisson", "lasso", rate, b[0], b[1:], poisson_log_likelihood(X, y, b))
        for k in sorted(set(part)):
            kept = [i for i in range(len(y)) if part[i] != k]
            left = [i for i in range(len(y)) if part[i] == k]
            c = poisson_fit([X[i] for i in kept], [y[i] for i in kept], rate)
            score = -2 * poisson_log_likelihood([X[i] for i in left], [y[i] for i in left], c)
            yield ["poisson", "lasso", float(rate).hex(), "score", k, float(score).hex()]


def geometric(top, ratio, count):
    return [mp.mpf(top) * mp.mpf(ratio) ** (mp.mpf(i) / (count - 1)) for i in range(count)]


def path_problems():
    rng = random.Random(7122026)
    data, values = [], []

    def add_data(problem, X, y, part):
        for i, (x, v) in enumerate(zip(X, y)):
            data.append([problem, i, part[i], float(v).hex(), text(x)])

    truth = [0.8, 0.45, -0.3] + [0.0] * 7
    for p, n in ((3, 24), (10, 50)):
        X = centred_orthogonal(n, p, rng)
        y = [mp.mpf(float(1 + sum(b * v for b, v in zip(truth, x)) + mp.mpf(rng.gauss(0, 1)))) for x in X]
        problem = f"orthogonal_{p}"
        add_data(problem, X, y, [0] * n)
        values += orthogonal_rows(problem, X, y, geometric(40, 0.02, 8))
        if p == 10:
            add_data("orthogonal_known", X, y, [0] * n)
            values += known_rows(X, y, geometric(40, 0.02, 8))
    n, p = 30, 5
    X = []
    for _ in range(n):
        common = rng.gauss(0, 1)
        X.append([mp.mpf(round(64 * (0.6 * common + 0.8 * rng.gauss(0, 1))) / 64) for _ in range(p)])
    y = []
    for x in X:  # counts by inversion
        mean, u, k = float(mp.exp(0.5 + 0.6 * x[0] - 0.3 * x[2])), rng.random(), 0
        q = total = float(mp.exp(-mean))
        while u > total:
            k += 1
            q *= mean / k
            total += q
        y.append(k)
    part = [i % 3 for i in range(n)]
    add_data("poisson", X, y, part)
    values += poisson_rows(X, y, part, geometric(40, 0.01, 8))
    return data, values


def main():
    check_log_factor()
    rows = list(strongest_rows())
    write("model_strongest_value.csv", ["case", "law", "copies", "natural", "weights", "gradient", "strongest"], rows)
    data, values = path_problems()
    write("selection_path_data.csv", ["problem", "row", "part", "y", "x"], data)
    write("selection_path_values.csv", ["problem", "law", "value", "quantity", "position", "reference"], values)
    print(len(rows), len(data), len(values), "rows")


if __name__ == "__main__":
    main()
