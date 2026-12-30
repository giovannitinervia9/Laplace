"""Second, third and fourth derivatives, along straight directions, of the log-density of one subject with random break-points from points
held fixed, with mpmath at 80 digits.

Usage (from the repository root):  python -I tools/reference/engine_break_point_points_second.py

From the definition: the logarithm of the mean, over the points u_r, of the density of the rows at u_r times that of
the effects, divided by the density g(u_r) that the points are said to have. The effects are independent normal with
mean 0 about their constant part, whose parameters are the logarithms of the standard deviations; the rows are Poisson
with the logarithm of the mean as predictor, or Gaussian with the mean and the logarithm of the standard deviation.
Central differences with a step of 1e-15.

Writes tests/data/reference/engine_break_point_points_second.csv (LF, hexadecimal doubles): name,field,values...
Integers are written as doubles. `kinds` and `counts` have the kind and the number of break-points of every set.
"""

import itertools
import random
from pathlib import Path

import mpmath as mp

OUT = Path(__file__).resolve().parents[2] / "tests" / "data" / "reference" / "engine_break_point_points_second.csv"
SLOPE, JUMP, BOTH = 0, 1, 2
H = mp.mpf(10) ** -15


def layout(sets):  # for each effect of a set: the set, the break-point, and 0, 1 for a change, -1 for the position
    return [(m, k, e) for m, (kind, K) in enumerate(sets) for k in range(K) for e in ([0, 1, -1] if kind == BOTH else [0, -1])]


def case(name, R, sets, fixed, n=6, N=7, m=4):
    rnd = random.Random(name)
    places = layout(sets)
    D = 1 + len(places)
    z = sorted(rnd.uniform(0, 10) for _ in range(n))
    centre = [0.4]
    for s, k, e in places:
        centre.append(10.0 * (k + 1) / (sets[s][1] + 1) if e < 0 else 0.5)
    shift = [c + rnd.uniform(-0.1, 0.1) for c in centre]
    log_sd = [rnd.uniform(-1.2, -0.2) for _ in range(D)]
    points = [[c + rnd.gauss(0, 0.5) for c in centre] for _ in range(N)]
    log_g = [rnd.uniform(-1, 1) for _ in range(N)]
    offset = [rnd.uniform(-0.3, 0.3) for _ in range(n * R)]
    x = [rnd.uniform(0.5, 1.5) for _ in range(n)]
    y = [float(rnd.randint(0, 4)) if R == 1 else rnd.uniform(-1, 3) for _ in range(n)]
    law = [i for i in range(D) if i not in fixed]
    uniform = lambda size, scale: [scale * rnd.uniform(-1, 1) for _ in range(size)]
    along = [(uniform(n * R, 1.0), uniform(D, 1.0), uniform(len(law), 0.3)) for _ in range(m)]

    def value(moves):
        plus = lambda old, f: [mp.mpf(a) + mp.fsum(t * mp.mpf(d[f][i]) for t, d in moves) for i, a in enumerate(old)]
        o, s, log_sigma = plus(offset, 0), plus(shift, 1), plus([log_sd[i] for i in law], 2)
        total = mp.mpf(0)
        for u, g in zip(points, log_g):
            effect = [s[i] if i in fixed else mp.mpf(u[i]) for i in range(D)]
            l = -mp.mpf(g)
            for i, t in zip(law, log_sigma):
                l -= (mp.mpf(u[i]) - s[i]) ** 2 * mp.exp(-2 * t) / 2 + t + mp.log(2 * mp.pi) / 2
            for j in range(n):
                eta = [o[j * R + r] for r in range(R)]
                eta[0] += mp.mpf(x[j]) * effect[0]
                for i, (t, k, e) in enumerate(places):
                    if e < 0:
                        continue
                    position = mp.mpf(u[1 + next(q for q, p in enumerate(places) if p == (t, k, -1))])
                    h = mp.mpf(z[j]) - position
                    if h > 0:
                        eta[t % R] += effect[1 + i] * (h if e == 0 and sets[t][0] != JUMP else 1)
                yj = mp.mpf(y[j])
                if R == 1:
                    l += yj * eta[0] - mp.exp(eta[0]) - mp.loggamma(yj + 1)
                else:
                    l -= (yj - eta[0]) ** 2 * mp.exp(-2 * eta[1]) / 2 + eta[1] + mp.log(2 * mp.pi) / 2
            total += mp.exp(l)
        return mp.log(total / N)

    second = []
    for a in range(m):
        for b in range(a + 1):
            s = mp.fsum(p * q * value([(p * H, along[a]), (q * H, along[b])]) for p in (1, -1) for q in (1, -1))
            second.append(s / (4 * H * H))
    # sum over two directions r_k without theta of the third derivative along r_k twice and along each of the others
    twice = [(uniform(n * R, 1.0), uniform(D, 1.0), [0.0] * len(law)) for _ in range(2)]
    third = [mp.fsum(p * weight * value([(p * H, d), (q * H, r)]) for r in twice for p in (1, -1) for q, weight in ((1, 1), (0, -2), (-1, 1)))
             / (2 * H**3) for d in along]
    star = uniform(2, 1.0)
    signs = lambda moves: mp.fsum(mp.fprod(t) * value([(e * H, d) for e, d in zip(t, moves)])
                                  for t in itertools.product((1, -1), repeat=len(moves))) / (2 * H) ** len(moves)
    third_pairs = [signs([d, twice[k], twice[l]]) for d in along for k in range(2) for l in range(k + 1)]
    second_along = [signs([d, r]) for d in along for r in twice]
    fourth = [mp.fsum(signs([along[a], along[b], r, r]) - t * signs([along[a], along[b], r]) for r, t in zip(twice, star))
              for a in range(m) for b in range(a + 1)]
    fields = {"kinds": [k for k, _ in sets], "counts": [c for _, c in sets], "fixed": [float(i in fixed) for i in range(D)], "z": z, "x": x,
              "y": y, "offset": offset, "shift": shift, "log_sd": [log_sd[i] for i in law], "points": sum(points, []), "log_g": log_g,
              "along_offset": sum((d[0] for d in along), []), "along_shift": sum((d[1] for d in along), []),
              "along_theta": sum((d[2] for d in along), []), "value": [value([])], "second": second,
              "twice_offset": sum((d[0] for d in twice), []), "twice_shift": sum((d[1] for d in twice), []), "third": third,
              "star": star, "second_along": second_along, "third_pairs": third_pairs, "fourth": fourth}
    return [name + "," + f + "," + ",".join(float(v).hex() for v in values) for f, values in fields.items()]


if __name__ == "__main__":
    mp.mp.dps = 80
    lines = case("slope", 1, [(SLOPE, 1)], []) + case("jump_scale", 2, [(JUMP, 1)], []) + case("both", 1, [(BOTH, 1)], [2])
    lines += case("two_slopes_fixed", 2, [(SLOPE, 2)], [1, 3]) + case("two_sets", 2, [(SLOPE, 2), (JUMP, 1)], [0, 5])
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(len(lines), "lines")
