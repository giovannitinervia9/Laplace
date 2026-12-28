"""Third and fourth derivatives, at least one of them along a repeated direction, of the log-density of one subject with
Gaussian rows and up to two random break-points, and of its order probability, with mpmath at 100 digits.

Usage (from the repository root):  python -I tools/reference/engine_break_point_positions_fourth.py

The sum over the nodes is that of engine_break_point_positions.py. The free directions c are the last three of
engine_break_point_positions_second.py: along them the prior, the inverse w of the variances and the products w y move
linearly. The two repeated directions r_k move the prior mean, and the second one also the responses. Central differences
with a step of 1e-15.

Writes tests/data/reference/engine_break_point_positions_fourth.csv (LF, hexadecimal doubles): name,field,values...
with third = l[c, r_k, r_l], star = l[c, d, s] and fourth = the sum over k of l[c, d, r_k, r_k], s = 0.7 r_1 - 1.3 r_2.
"""

import importlib.util
import itertools
from multiprocessing import Pool
from pathlib import Path
import random
import time

import mpmath as mp

HERE = Path(__file__).resolve()
OUT = HERE.parents[2] / "tests" / "data" / "reference" / "engine_break_point_positions_fourth.csv"
spec = importlib.util.spec_from_file_location("second", HERE.with_name("engine_break_point_positions_second.py"))
second = importlib.util.module_from_spec(spec)
spec.loader.exec_module(second)
positions = second.positions
STAR = (0.7, -1.3)


def solve(case):
    mp.mp.dps = 100
    K, zd = case["K"], case["z"]
    p0, z = len(case["mean"]), [mp.mpf(v) for v in zd]
    sets = [positions.node_set(zd, *g) for g in case["grid"]]
    full = lambda packed: [[packed[max(i, j) * (max(i, j) + 1) // 2 + min(i, j)] for j in range(p0)] for i in range(p0)]
    mean, cov, y, variance = [[mp.mpf(v) for v in case[k]] for k in ("mean", "covariance", "y", "variance")]
    nd = 2 if case["kind"] == positions.BOTH else 1
    var = [full(cov)[2 + k * (nd + 1) + nd][2 + k * (nd + 1) + nd] for k in range(K)]
    choices = positions.pairs(sets, K, var)
    rnd = random.Random("fourth " + case["name"])
    sd = [case["covariance"][i * (i + 1) // 2 + i] ** 0.5 for i in range(p0)]
    move = lambda: [rnd.uniform(-1, 1) * 0.5 * s for s in sd]
    twice = [(move(), [0.0] * len(zd)), (move(), [rnd.uniform(-1, 1) * v ** 0.5 for v in case["variance"]])]
    free = second.directions(case)[1:]
    h = mp.mpf(10) ** -15

    def f(rows, moves, tau):  # moves: (size, free direction); tau: sizes along r_1 and r_2
        total = lambda old, field: [a + mp.fsum(e * mp.mpf(c[field][i]) for e, c in moves) for i, a in enumerate(old)]
        m = [a + mp.fsum(t * mp.mpf(r[0][i]) for t, r in zip(tau, twice)) for i, a in enumerate(total(mean, 0))]
        w = [1 / v - mp.fsum(e * mp.mpf(c[3][i]) for e, c in moves) / v ** 2 for i, v in enumerate(variance)]
        wy = [a / v + mp.fsum(e * (mp.mpf(c[2][i]) / v - mp.mpf(c[3][i]) * a / v ** 2) for e, c in moves)
              for i, (a, v) in enumerate(zip(y, variance))]
        responses = [a / b + mp.fsum(t * mp.mpf(r[1][i]) for t, r in zip(tau, twice)) for i, (a, b) in enumerate(zip(wy, w))]
        return positions.log_sum(dict(case, z=z), choices, m, full(total(cov, 1)), responses, [1 / v for v in w], rows)

    unit = ((1, 0), (0, 1))
    signs = (1, -1)

    def third(rows, c, k, l):
        s = mp.fsum(a * b * e * f(rows, [(a * h, c)], [b * h * i + e * h * j for i, j in zip(unit[k], unit[l])])
                    for a, b, e in itertools.product(signs, repeat=3))
        return s / (2 * h) ** 3

    def pairs(rows, c, d):
        star = four = mp.mpf(0)
        for a, b in itertools.product(signs, repeat=2):
            moves = [(a * h, c), (b * h, d)]
            star += a * b * mp.fsum(e * f(rows, moves, [e * h * mp.mpf(t) for t in STAR]) for e in signs)
            four += a * b * mp.fsum(f(rows, moves, [e * h * i for i in unit[k]]) for e in signs for k in range(2))
            four -= a * b * 4 * f(rows, moves, (0, 0))
        return star / (2 * h) ** 3, four / (4 * h ** 4)

    out = [("along_" + k, [v for c in free for v in c[a]]) for a, k in enumerate(("mean", "covariance", "y", "variance"))]
    out += [("twice_mean", twice[0][0] + twice[1][0]), ("twice_y", twice[0][1] + twice[1][1])]
    for rows in (True, False)[: 2 if K == 2 else 1]:
        two = [pairs(rows, free[i], free[j]) for i in range(3) for j in range(i + 1)]
        prefix = "" if rows else "order_"
        out.append((prefix + "third", [third(rows, c, k, l) for c in free for k in range(2) for l in range(k + 1)]))
        out.append((prefix + "star", [v[0] for v in two]))
        out.append((prefix + "fourth", [v[1] for v in two]))
    return [case["name"] + "," + name + "," + ",".join(float(v).hex() for v in values) for name, values in out]


if __name__ == "__main__":
    start = time.time()
    with Pool(3) as pool:
        lines = []
        for part in pool.imap(solve, positions.cases(), chunksize=1):
            lines += part
            print(part[0].split(",")[0], f"{time.time() - start:.0f} s", flush=True)
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(lines)} lines, {time.time() - start:.0f} s")
