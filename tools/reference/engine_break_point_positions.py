"""Reference values for the log-density of one subject with Gaussian rows and up to two random break-points as a sum
over given nodes, its order probability and their gradients, with mpmath at 50 digits.

Usage (from the repository root):  python -I tools/reference/engine_break_point_positions.py

Every term of the sum comes from the definition: the rows are multivariate normal given the positions, with the matrix
of the columns written row by row, and the weight of a node in a panel that the other position cuts is the integral of
the Lagrange polynomial of that node. The derivatives are central differences with a step of 1e-12.

Writes tests/data/reference/engine_break_point_positions.csv (LF, hexadecimal doubles): name,field,values...
"""

from multiprocessing import Pool
from pathlib import Path
import random
import time

import mpmath as mp

OUT = Path(__file__).resolve().parents[2] / "tests" / "data" / "reference" / "engine_break_point_positions.csv"
POINTS = 3
SLOPE, JUMP, BOTH = 0, 1, 2


def gauss_legendre(m):
    roots = mp.polyroots(mp.taylor(lambda t: mp.legendre(m, t), 0, m)[::-1], maxsteps=200, extraprec=100)
    roots = sorted(mp.re(r) for r in roots)
    return roots, [2 / ((1 - r * r) * mp.diff(lambda t: mp.legendre(m, t), r) ** 2) for r in roots]


def node_set(z, lo, hi, width):
    """Nodes and logarithms of the weights as doubles, with the rows below each node."""
    gx, gw = gauss_legendre(POINTS)
    cuts = [lo] + [v for v in sorted(set(z)) if lo < v < hi] + [hi]
    x, lw, at = [], [], []
    for a, b in zip(cuts[:-1], cuts[1:]):
        a, b = mp.mpf(a), mp.mpf(b)
        panels = int(mp.ceil((b - a) / mp.mpf(width)))
        h = (b - a) / panels
        for p in range(panels):
            for s, w in zip(gx, gw):
                x.append(float(a + (p + mp.mpf(1) / 2) * h + h / 2 * s))
                lw.append(float(mp.log(w * h / 2)))
                at.append(sum(1 for v in z if v <= a))
    return x, lw, at


def pairs(sets, K, var):
    """Every choice of the nodes with its weight."""
    if K == 0:
        return [((), mp.mpf(1))]
    X = [[mp.mpf(v) for v in s[0]] for s in sets]
    W = [[mp.exp(mp.mpf(v)) for v in s[1]] for s in sets]
    if K == 1:
        return [((x,), w) for x, w in zip(X[0], W[0])]
    outer = 0 if var[0] < var[1] else 1
    inner = 1 - outer
    out, m = [], POINTS
    for xo, wo in zip(X[outer], W[outer]):
        for f in range(0, len(X[inner]), m):
            px, pw = X[inner][f:f + m], W[inner][f:f + m]
            half = mp.fsum(pw) / 2
            lo, hi = (px[0] + px[-1]) / 2 - half, (px[0] + px[-1]) / 2 + half
            a, b = (lo, min(hi, xo)) if inner == 0 else (max(lo, xo), hi)
            if not a < b:
                continue
            for i in range(m):
                if a == lo and b == hi:
                    w = pw[i]
                else:  # integral of the polynomial that is 1 at node i and 0 at the others
                    others = [px[j] for j in range(m) if j != i]
                    scale = mp.fprod(px[i] - o for o in others)
                    c = [1 / scale, -(others[0] + others[1]) / scale, others[0] * others[1] / scale]
                    F = [c[0] / 3, c[1] / 2, c[2], mp.mpf(0)]
                    w = mp.polyval(F, b) - mp.polyval(F, a)
                x = (px[i], xo) if inner == 0 else (xo, px[i])
                out.append((x, wo * w))
    return out


def log_sum(case, choices, mean, cov, y, variance, rows):
    kind, K, z, z0 = case["kind"], case["K"], case["z"], mp.mpf(case["z0"])
    nd = 2 if kind == BOTH else 1
    effects, positions = [0, 1], []
    for k in range(K):
        effects += [2 + k * (nd + 1) + d for d in range(nd)]
        positions.append(2 + k * (nd + 1) + nd)
    q, n = len(effects), len(z)
    V = mp.matrix(q, q)
    for a in range(q):
        for b in range(q):
            V[a, b] = cov[effects[a]][effects[b]]
    T = mp.matrix(max(K, 1), max(K, 1))
    T[0, 0] = 1
    C = mp.matrix(q, max(K, 1))
    for k in range(K):
        for h in range(K):
            T[k, h] = cov[positions[k]][positions[h]]
        for a in range(q):
            C[a, k] = cov[effects[a]][positions[k]]
    Ti = T ** -1
    kappa = C * Ti
    Omega = V - kappa * C.T
    total = mp.mpf(0)
    for x, weight in choices:
        h = mp.matrix(max(K, 1), 1)
        for k in range(K):
            h[k] = x[k] - mean[positions[k]]
        d = mp.exp(-(h.T * Ti * h)[0] / 2) / mp.sqrt((2 * mp.pi) ** K * mp.det(T))
        if rows and n:
            X = mp.matrix(n, q)
            for j in range(n):
                X[j, 0], X[j, 1] = 1, z[j] - z0
                for k in range(K):
                    # Past a break-point where its panel is: a node beyond the order lies between the same values of z.
                    past = z[j] > x[k]
                    if kind != JUMP:
                        X[j, 2 + k * nd] = z[j] - x[k] if past else 0
                    if kind != SLOPE:
                        X[j, 2 + k * nd + nd - 1] = 1 if past else 0
            m = mp.matrix([mean[e] for e in effects]) + kappa * h
            S = X * Omega * X.T
            for j in range(n):
                S[j, j] += variance[j]
            r = mp.matrix(y) - X * m
            d *= mp.exp(-(r.T * mp.lu_solve(S, r))[0] / 2) / mp.sqrt((2 * mp.pi) ** n * mp.det(S))
        total += weight * d
    return mp.log(total)


def solve(case):
    mp.mp.dps = 50
    K, z = case["K"], [mp.mpf(v) for v in case["z"]]
    p0 = len(case["mean"])
    zd = case["z"]
    sets = [node_set(zd, *g) for g in case["grid"]]
    full = lambda packed: [[packed[max(i, j) * (max(i, j) + 1) // 2 + min(i, j)] for j in range(p0)] for i in range(p0)]
    base = {k: [mp.mpf(v) for v in case[k]] for k in ("mean", "covariance", "y", "variance")}
    nd = 2 if case["kind"] == BOTH else 1
    var = [full(base["covariance"])[2 + k * (nd + 1) + nd][2 + k * (nd + 1) + nd] for k in range(K)]
    choices = pairs(sets, K, var)
    case = dict(case, z=z)

    def f(rows, field=None, i=0, h=0):
        v = {k: list(a) for k, a in base.items()}
        if field:
            v[field][i] += h
        return log_sum(case, choices, v["mean"], full(v["covariance"]), v["y"], v["variance"], rows)

    step = mp.mpf(10) ** -12
    diff = lambda rows, field: [(f(rows, field, i, step) - f(rows, field, i, -step)) / (2 * step) for i in range(len(base[field]))]
    out = [("head", [case["kind"], K, len(z), POINTS]), ("z0", [case["z0"]]), ("z", zd)]
    out += [(k, case[k]) for k in ("y", "variance", "mean", "covariance")]
    for k, s in enumerate(sets):
        out += [(f"x{k}", s[0]), (f"log_weight{k}", s[1]), (f"interval{k}", s[2])]
    out.append(("value", [f(True)]))
    out += [("d_" + k, diff(True, k)) for k in ("mean", "covariance", "y", "variance")]
    if K == 2:
        out.append(("order", [f(False)]))
        out += [("order_d_" + k, diff(False, k)) for k in ("mean", "covariance")]
    return [case["name"] + "," + name + "," + ",".join(str(v) if isinstance(v, int) else float(v).hex() for v in values)
            for name, values in out]


def cases():
    rnd = random.Random(20261227)
    out = []

    def add(name, kind, K, sds, still=False, precise=False, shift=0.0, tie=False):
        nd = 2 if kind == BOTH else 1
        p0 = 2 + (nd + 1) * K
        z = sorted(rnd.uniform(0, 10) for _ in range(9))
        if tie:
            z[4] = z[3]
        z = [v + shift for v in z]
        places = [4.0, 6.0] if K == 2 else [5.0]
        mean = [1.0, 0.2]
        scale = [0.5, 0.2]
        for k in range(K):
            mean += [0.8 - 0.3 * k, 0.5][:nd] + [places[k] + shift]
            scale += [0.4, 0.6][:nd] + [sds[k]]
        # A correlation matrix from random loadings, so that effects and positions depend on each other.
        L = [[rnd.uniform(-0.6, 0.6) for _ in range(2)] for _ in range(p0)]
        R = [[sum(a * b for a, b in zip(L[i], L[j])) + (1.0 - sum(a * a for a in L[i]) if i == j else 0.0) for j in range(p0)] for i in range(p0)]
        if still:
            scale[2] = 0.0
        covariance = [R[i][j] * scale[i] * scale[j] for i in range(p0) for j in range(i + 1)]
        variance = [1e-6 if precise else rnd.uniform(0.1, 0.6) for _ in z]
        psi = [places[k] + shift + 0.5 * sds[k] for k in range(K)]
        y = [1.0 + 0.2 * (v - 5.0 - shift) + sum((0.8 * (v - s) if kind != JUMP else 0.0) + (0.7 if kind != SLOPE else 0.0) for s in psi if v > s)
             + (1e-3 if precise else 0.4) * rnd.gauss(0, 1) for v in z]
        grid = [(max(shift, places[k] + shift - 5 * sds[k]), min(shift + 10.0, places[k] + shift + 5 * sds[k]), 2 * sds[k]) for k in range(K)]
        out.append(dict(name=name, kind=kind, K=K, z=z, z0=5.0 + shift, y=y, variance=variance, mean=mean, covariance=covariance, grid=grid))

    add("slope1", SLOPE, 1, [0.7], tie=True)
    add("jump1", JUMP, 1, [0.7])
    add("both1", BOTH, 1, [0.7])
    add("slope2", SLOPE, 2, [0.7, 0.7], tie=True)
    add("jump2", JUMP, 2, [0.2, 1.0])
    add("both2", BOTH, 2, [1.0, 0.2])
    add("still_change", SLOPE, 2, [0.8, 0.6], still=True)
    add("precise_rows", SLOPE, 1, [0.7], precise=True)
    add("far_origin", SLOPE, 1, [0.7], shift=2000.0)
    add("no_break_point", SLOPE, 0, [])
    return out


if __name__ == "__main__":
    start = time.time()
    with Pool(4) as pool:
        lines = [line for part in pool.map(solve, cases(), chunksize=1) for line in part]
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(lines)} lines, {time.time() - start:.0f} s")
