"""Second derivatives along given directions of the log-density of one subject with Gaussian rows and up to two random
break-points, and of its order probability, with mpmath at 60 digits; and a check of the closed form with SymPy.

Usage (from the repository root):  python -I tools/reference/engine_break_point_positions_second.py

The sum over the nodes is that of engine_break_point_positions.py, each term from the definition of the multivariate
normal. The derivatives are central differences with a step of 1e-15. Four directions: the prior; the responses and the
prior mean; the variances and the prior covariance; everything.

check_closed_form() takes one row law with symbols along two directions, differentiates its logarithm with SymPy, and
compares with the closed form that break_point_positions_second.hpp computes.

Writes tests/data/reference/engine_break_point_positions_second.csv (LF, hexadecimal doubles): name,field,values...
"""

import importlib.util
from multiprocessing import Pool
from pathlib import Path
import random
import time

import mpmath as mp
import sympy as sp

HERE = Path(__file__).resolve()
OUT = HERE.parents[2] / "tests" / "data" / "reference" / "engine_break_point_positions_second.csv"
spec = importlib.util.spec_from_file_location("positions", HERE.with_name("engine_break_point_positions.py"))
positions = importlib.util.module_from_spec(spec)
spec.loader.exec_module(positions)


def directions(case):
    rnd = random.Random("directions " + case["name"])
    p0, n = len(case["mean"]), len(case["z"])
    diagonal = [case["covariance"][i * (i + 1) // 2 + i] for i in range(p0)]
    mean = lambda: [rnd.uniform(-1, 1) * 0.5 * d ** 0.5 for d in diagonal]
    covariance = lambda: [rnd.uniform(-1, 1) * 0.5 * (diagonal[i] * diagonal[j]) ** 0.5 for i in range(p0) for j in range(i + 1)]
    y = lambda: [rnd.uniform(-1, 1) * v ** 0.5 for v in case["variance"]]
    variance = lambda: [rnd.uniform(-0.5, 0.5) * v for v in case["variance"]]
    zero = lambda v: [0.0] * len(v)
    empty = zero(case["z"])
    packed = zero(case["covariance"])
    return [(mean(), covariance(), empty, empty), (mean(), packed, y(), empty), (zero(case["mean"]), covariance(), empty, variance()),
            (mean(), covariance(), y(), variance())]


def solve(case):
    mp.mp.dps = 60
    K, zd = case["K"], case["z"]
    p0, z = len(case["mean"]), [mp.mpf(v) for v in zd]
    sets = [positions.node_set(zd, *g) for g in case["grid"]]
    full = lambda packed: [[packed[max(i, j) * (max(i, j) + 1) // 2 + min(i, j)] for j in range(p0)] for i in range(p0)]
    fields = ("mean", "covariance", "y", "variance")
    base = [[mp.mpf(v) for v in case[k]] for k in fields]
    nd = 2 if case["kind"] == positions.BOTH else 1
    var = [full(base[1])[2 + k * (nd + 1) + nd][2 + k * (nd + 1) + nd] for k in range(K)]
    choices = positions.pairs(sets, K, var)
    along = directions(case)
    moved = [[[mp.mpf(v) for v in part] for part in d] for d in along]
    known = {}

    def f(rows, *steps):
        key = (rows, tuple(sorted((i, s) for i, s in steps if s)))
        if key not in known:
            v = [list(a) for a in base]
            for i, s in steps:
                for a, b in zip(v, moved[i]):
                    for k, change in enumerate(b):
                        a[k] += s * change
            known[key] = positions.log_sum(dict(case, z=z), choices, v[0], full(v[1]), v[2], v[3], rows)
        return known[key]

    h = mp.mpf(10) ** -15

    def second(rows, i, j):
        if i == j:
            return (f(rows, (i, h)) - 2 * f(rows) + f(rows, (i, -h))) / h ** 2
        return (f(rows, (i, h), (j, h)) - f(rows, (i, h), (j, -h)) - f(rows, (i, -h), (j, h)) + f(rows, (i, -h), (j, -h))) / (4 * h ** 2)

    m = len(along)
    out = [("along_" + k, [v for d in along for v in d[a]]) for a, k in enumerate(fields)]
    out.append(("second", [second(True, i, j) for i in range(m) for j in range(i + 1)]))
    if K == 2:
        out.append(("order_second", [second(False, i, j) for i in range(m) for j in range(i + 1)]))
    return [case["name"] + "," + name + "," + ",".join(float(v).hex() for v in values) for name, values in out]


def check_closed_form():
    """One choice of the positions, three rows, three effects: the terms of the pair of directions."""
    rnd = random.Random(7)
    number = lambda: sp.Rational(rnd.randint(-40, 40), 50)
    s, t = sp.symbols("s t")
    q, n = 3, 3
    X = sp.Matrix(n, q, lambda i, j: [1, i - 1, max(i - sp.Rational(1, 2), 0)][j])
    symmetric = lambda: (lambda B: B + B.T)(sp.Matrix(q, q, lambda i, j: number() / 4))
    B = sp.Matrix(q, q, lambda i, j: number())
    omega, mu, y = B * B.T, sp.Matrix([number() for _ in range(q)]), sp.Matrix([number() for _ in range(n)])
    w = [sp.Rational(3 + i, 2) for i in range(n)]
    d = [dict(mu=sp.Matrix([number() for _ in range(q)]), omega=symmetric(), y=sp.Matrix([number() for _ in range(n)]), w=[number() for _ in range(n)])
         for _ in range(2)]
    # The precisions and the products with the responses move in a straight line: the rest is the curvature of the rows.
    W = sp.diag(*[w[i] + s * d[0]["w"][i] + t * d[1]["w"][i] for i in range(n)])
    wy = sp.Matrix([w[i] * y[i] + s * (d[0]["w"][i] * y[i] + w[i] * d[0]["y"][i]) + t * (d[1]["w"][i] * y[i] + w[i] * d[1]["y"][i]) for i in range(n)])
    Lambda, xi = X.T * W * X, X.T * wy
    m, O = mu + s * d[0]["mu"] + t * d[1]["mu"], omega + s * d[0]["omega"] + t * d[1]["omega"]
    c = xi - Lambda * m
    F = sp.eye(q) + Lambda * O
    det = sp.expand(F.det(method="berkowitz"))
    value = (m.T * xi)[0] - (m.T * Lambda * m)[0] / 2 - sp.log(det) / 2 + (c.T * O * F.adjugate() * c)[0] / det / 2
    exact = sp.diff(value, s, t).subs({s: 0, t: 0})

    at = {s: 0, t: 0}
    Lambda0, P = Lambda.subs(at), F.subs(at).inv()
    G, A, v = P * Lambda0, omega * P, P * c.subs(at)
    e = mu + omega * v
    lam = [X.T * sp.diag(*k["w"]) * X for k in d]
    dxi = [X.T * sp.Matrix([k["w"][i] * y[i] + w[i] * k["y"][i] for i in range(n)]) for k in d]
    alpha = [k["mu"] + k["omega"] * v for k in d]
    beta = [x - L * e for x, L in zip(dxi, lam)]
    pair = (alpha[0].T * P * beta[1] + alpha[1].T * P * beta[0] - alpha[0].T * G * alpha[1] + beta[0].T * A * beta[1])[0]
    pair += ((G * d[0]["omega"] * G * d[1]["omega"]).trace() + (A * lam[0] * A * lam[1]).trace()) / 2
    pair -= ((P * lam[0] * P.T * d[1]["omega"]).trace() + (P * lam[1] * P.T * d[0]["omega"]).trace()) / 2
    difference = sp.N(exact - pair, 40)
    print("closed form less the derivative by SymPy:", sp.nsimplify(exact - pair) if difference == 0 else difference)
    assert abs(difference) < 1e-30


if __name__ == "__main__":
    start = time.time()
    check_closed_form()
    with Pool(4) as pool:
        lines = [line for part in pool.map(solve, positions.cases(), chunksize=1) for line in part]
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(lines)} lines, {time.time() - start:.0f} s")
