"""Mean and covariance matrix of the effects of one subject with break-points given its response, from the definition,
with mpmath at 30 digits.

The rows are Gaussian with mean level + sum_k (change at the break-point k) and one standard deviation; the effects
u = (level, change_1, psi_1, ..., change_K, psi_K) are Gaussian with mean m and covariance S, and the positions are in
order. Given the positions, the level and the changes are Gaussian given the rows, with moments in closed form; these
are averaged over the positions, with the density of the rows and of the positions as weight, by Gauss-Legendre panels
cut at the explanatory variable. The probability of the order divides the density and its integral alike.

Usage (from the repository root):  python -I tools/reference/engine_break_point_moments.py

Writes tests/data/reference/engine_break_point_moments.csv (LF line endings, hexadecimal doubles):
    name,kind,K,n,sd of the rows,m...,S (lower triangle by rows)...,z...,y...,log-density,log-probability of the order,
    mean...,covariance (lower triangle by rows)...
The log-density is that of the rows with the law of the effects restricted to the order. kind: 0 change of slope, 1 jump.
"""

import random
from pathlib import Path

import mpmath as mp

OUT = Path(__file__).resolve().parents[2] / "tests" / "data" / "reference" / "engine_break_point_moments.csv"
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


def nodes(z, lo, hi, width, rule):
    cuts = [lo] + sorted({q for q in z if lo < q < hi}) + [hi]
    for a, b in zip(cuts, cuts[1:]):
        k = int(mp.ceil((b - a) / width))
        for i in range(k):
            for t, w in rule:
                yield a + (b - a) * (i + (1 + t) / 2) / k, w * (b - a) / (2 * k)


def moments(c, points):
    K, D, n, kind = c["K"], 1 + 2 * c["K"], len(c["z"]), c["kind"]
    rule = legendre(points)
    m = mp.matrix(c["m"])
    S = mp.matrix(D, D)
    for i in range(D):
        for j in range(i + 1):
            S[i, j] = S[j, i] = mp.mpf(c["S"][i * (i + 1) // 2 + j])
    z, y = [mp.mpf(q) for q in c["z"]], mp.matrix(c["y"])
    at = [0] + [1 + 2 * k for k in range(K)]
    ps = [2 + 2 * k for k in range(K)]
    pick = lambda A, a, b: mp.matrix([[A[i, j] for j in b] for i in a])
    P = pick(S, ps, ps) ** -1
    gain = pick(S, at, ps) * P
    C = pick(S, at, at) - gain * pick(S, ps, at)
    norm = 1 / mp.sqrt((2 * mp.pi) ** K * mp.det(pick(S, ps, ps)))
    noise = mp.mpf(c["sd"]) ** 2
    total, first, second, order = mp.mpf(0), mp.matrix(D, 1), mp.matrix(D, D), mp.mpf(0)

    def add(psi, w):
        nonlocal total, first, second, order
        e = mp.matrix([psi[k] - m[ps[k]] for k in range(K)])
        prior = w * norm * mp.exp(-(e.T * P * e)[0] / 2)
        order += prior
        E = mp.matrix([m[i] for i in at]) + gain * e
        X = mp.matrix(n, K + 1)
        for j in range(n):
            X[j, 0] = 1
            for k in range(K):
                if z[j] > psi[k]:
                    X[j, k + 1] = z[j] - psi[k] if kind == 0 else 1
        XC = X * C
        V = XC * X.T + noise * mp.eye(n)
        L = mp.cholesky(V)
        r = y - X * E
        a = mp.lu_solve(V, r)
        weight = prior * mp.exp(-(r.T * a)[0] / 2 - mp.fsum(mp.log(L[i, i]) for i in range(n))) / (2 * mp.pi) ** (mp.mpf(n) / 2)
        given = E + XC.T * a
        spread = C - XC.T * (V ** -1) * XC
        u = mp.matrix(D, 1)
        for i, q in enumerate(at):
            u[q] = given[i]
        for i, q in enumerate(ps):
            u[q] = psi[i]
        total += weight
        first += weight * u
        second += weight * u * u.T
        for i, a1 in enumerate(at):
            for j, b1 in enumerate(at):
                second[a1, b1] += weight * spread[i, j]

    lo = min(m[q] - 10 * mp.sqrt(S[q, q]) for q in ps)
    hi = max(m[q] + 10 * mp.sqrt(S[q, q]) for q in ps)
    for p1, w1 in nodes(z, lo, hi, c["width"], rule):
        if K == 1:
            add([p1], w1)
        else:
            for p2, w2 in nodes(z, p1, hi, c["width"], rule):
                add([p1, p2], w1 * w2)
    mean = first / total
    cov = second / total - mean * mean.T
    return [mp.log(total / order), mp.log(order)] + list(mean) + [cov[i, j] for i in range(D) for j in range(i + 1)]


def cases():
    rng = random.Random(20261225)
    out = []

    def case(name, kind, K, n, sd, m, sds, rho, width):
        D = 1 + 2 * K
        S = [sds[i] * sds[j] * (1.0 if i == j else rho * (1 if (i + j) % 2 else -1)) for i in range(D) for j in range(i + 1)]
        z = sorted(round(10 * (j + rng.random()) / n, 3) for j in range(n))
        u = [q + 0.6 * s * rng.gauss(0, 1) for q, s in zip(m, sds)]
        y = []
        for q in z:
            v = u[0] + rng.gauss(0, sd)
            for k in range(K):
                if q > u[2 + 2 * k]:
                    v += u[1 + 2 * k] * (q - u[2 + 2 * k] if kind == 0 else 1)
            y.append(round(v, 4))
        out.append(dict(name=name, kind=kind, K=K, sd=sd, m=m, S=S, z=z, y=y, width=mp.mpf(width)))

    case("slope", 0, 1, 7, 0.5, [1.0, -0.8, 5.0], [0.7, 0.4, 0.9], 0.3, 1)
    case("jump", 1, 1, 7, 0.5, [1.0, 1.5, 5.0], [0.7, 0.5, 0.9], 0.3, 1)
    case("slope_precise", 0, 1, 10, 0.03, [1.0, -0.8, 5.0], [0.7, 0.4, 0.9], 0.3, 0.1)
    case("jump_precise", 1, 1, 10, 0.03, [1.0, 1.5, 5.0], [0.7, 0.5, 0.9], 0.3, 0.1)
    case("slope_two", 0, 2, 6, 0.5, [1.0, -0.8, 4.8, 0.9, 5.4], [0.7, 0.4, 1.2, 0.4, 1.2], 0.15, 1.5)
    case("jump_two", 1, 2, 6, 0.5, [1.0, 1.5, 5.4, -1.2, 5.0], [0.7, 0.5, 1.2, 0.5, 1.2], 0.15, 1.5)
    return out


def main():
    rows = []
    for c in cases():
        v = moments(c, 10)
        err = max(abs(a - b) for a, b in zip(v, moments(c, 14))) if c["K"] == 1 else None
        print(c["name"], "change with 14 nodes", err if err is None else mp.nstr(err, 3), "P(order)", mp.nstr(mp.exp(v[1]), 6), flush=True)
        vals = [c["sd"], *c["m"], *c["S"], *c["z"], *c["y"], *v]
        rows.append(",".join([c["name"], str(c["kind"]), str(c["K"]), str(len(c["z"]))] + [float(q).hex() for q in vals]))
    OUT.write_text("name,kind,K,n,values...\n" + "\n".join(rows) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
