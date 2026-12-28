"""Third derivatives, twice along the same direction and summed over two of them, of the log-density of one subject with
Gaussian rows and up to two random break-points, and of its order probability, with mpmath at 80 digits.

Usage (from the repository root):  python -I tools/reference/engine_break_point_positions_third.py

The sum over the nodes is that of engine_break_point_positions.py. The two directions r_k move the prior mean, and the
second one also the responses. For each direction c of engine_break_point_positions_second.py the value is the sum over k
of the third derivative along c, r_k and r_k, by central differences with a step of 1e-15.

Writes tests/data/reference/engine_break_point_positions_third.csv (LF, hexadecimal doubles): name,field,values...
"""

import importlib.util
from multiprocessing import Pool
from pathlib import Path
import random
import time

import mpmath as mp

HERE = Path(__file__).resolve()
OUT = HERE.parents[2] / "tests" / "data" / "reference" / "engine_break_point_positions_third.csv"
spec = importlib.util.spec_from_file_location("second", HERE.with_name("engine_break_point_positions_second.py"))
second = importlib.util.module_from_spec(spec)
spec.loader.exec_module(second)
positions = second.positions


def solve(case):
    mp.mp.dps = 80
    K, zd = case["K"], case["z"]
    p0, z = len(case["mean"]), [mp.mpf(v) for v in zd]
    sets = [positions.node_set(zd, *g) for g in case["grid"]]
    full = lambda packed: [[packed[max(i, j) * (max(i, j) + 1) // 2 + min(i, j)] for j in range(p0)] for i in range(p0)]
    fields = ("mean", "covariance", "y", "variance")
    base = [[mp.mpf(v) for v in case[k]] for k in fields]
    nd = 2 if case["kind"] == positions.BOTH else 1
    var = [full(base[1])[2 + k * (nd + 1) + nd][2 + k * (nd + 1) + nd] for k in range(K)]
    choices = positions.pairs(sets, K, var)
    rnd = random.Random("third " + case["name"])
    sd = [case["covariance"][i * (i + 1) // 2 + i] ** 0.5 for i in range(p0)]
    mean = lambda: [rnd.uniform(-1, 1) * 0.5 * s for s in sd]
    twice = [(mean(), [0.0] * len(zd)), (mean(), [rnd.uniform(-1, 1) * v ** 0.5 for v in case["variance"]])]
    along = second.directions(case)
    h = mp.mpf(10) ** -15

    def f(rows, c, i, k, j):
        v = [[a + i * h * mp.mpf(b) for a, b in zip(old, change)] for old, change in zip(base, c)]
        v[0] = [a + j * h * mp.mpf(b) for a, b in zip(v[0], twice[k][0])]
        v[2] = [a + j * h * mp.mpf(b) for a, b in zip(v[2], twice[k][1])]
        return positions.log_sum(dict(case, z=z), choices, v[0], full(v[1]), v[2], v[3], rows)

    def third(rows, c):
        total = mp.mpf(0)
        for i in (1, -1):
            middle = f(rows, c, i, 0, 0)
            total += i * sum(f(rows, c, i, k, 1) - 2 * middle + f(rows, c, i, k, -1) for k in range(2))
        return total / (2 * h ** 3)

    out = [("along_" + k, [v for c in along for v in c[a]]) for a, k in enumerate(fields)]
    out += [("twice_mean", twice[0][0] + twice[1][0]), ("twice_y", twice[0][1] + twice[1][1])]
    out.append(("third", [third(True, c) for c in along]))
    if K == 2:
        out.append(("order_third", [third(False, c) for c in along]))
    return [case["name"] + "," + name + "," + ",".join(float(v).hex() for v in values) for name, values in out]


if __name__ == "__main__":
    start = time.time()
    with Pool(3) as pool:
        lines = [line for part in pool.map(solve, positions.cases(), chunksize=1) for line in part]
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(lines)} lines, {time.time() - start:.0f} s")
