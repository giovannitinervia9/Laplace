"""Reference values for alr_bijector::inverse_log, the logarithm of the inverse map.

Writes tests/data/reference/bijector_alr_log.csv with one row per entry:
  dim,c,u_0,...,u_4,ref
dim the number of categories K (2 to 6), c the entry (0 to K - 1, K - 1 the reference category),
u_0..u_(K-2) the free vector (hexadecimal doubles, the unused trailing ones 0), ref the double
nearest to log pi_c (hexadecimal).

From the definition, with mpmath at 200 bits:
  log pi_c = log(e^(u_c) / (1 + sum_b e^(u_b))), u_(K-1) = 0.

Cells: where one entry holds nearly all the mass (u up to 30 above the others, where log pi_c is
-1e-13 and a difference u_c + l loses every digit), the mirror where the reference category holds it,
and 60 cells per K with u uniform in (-4, 4).

Run with: python -I tools/reference/bijector_alr_log.py
"""
import random
from pathlib import Path

import mpmath as mp

mp.mp.prec = 200
OUT = Path(__file__).resolve().parents[2] / "tests" / "data" / "reference" / "bijector_alr_log.csv"

NEAR = [
    (2, [6.0]), (2, [10.0]), (2, [15.0]), (2, [20.0]), (2, [30.0]),
    (2, [-6.0]), (2, [-10.0]), (2, [-15.0]), (2, [-30.0]),
    (3, [6.0, 0.0]), (3, [10.0, -2.0]), (3, [15.0, 3.0]), (3, [15.0, 14.9]), (3, [20.0, -20.0]),
    (3, [-15.0, -20.0]), (3, [6.0, 5.5]),
    (4, [15.0, 0.0, -5.0]), (4, [10.0, 9.0, 8.0]), (4, [6.0, 1.0, 1.0]), (4, [30.0, 1.0, 2.0]),
    (4, [-10.0, -12.0, -15.0]),
    (6, [15.0, 1.0, 2.0, 3.0, 4.0]), (6, [10.0, -3.0, 0.0, 2.0, -1.0]),
]


def main():
    rng = random.Random(20261204)
    cells = list(NEAR)
    for dim in (2, 3, 4, 6):
        for _ in range(60):
            cells.append((dim, [rng.uniform(-4.0, 4.0) for _ in range(dim - 1)]))
    rows = ["dim,c,u_0,u_1,u_2,u_3,u_4,ref"]
    for dim, u in cells:
        e = [mp.exp(mp.mpf(x)) for x in u] + [mp.mpf(1)]
        tot = mp.fsum(e)
        pad = [float(x).hex() for x in u] + [(0.0).hex()] * (6 - dim)
        for c in range(dim):
            ref = float(mp.log(e[c] / tot))
            rows.append(",".join([str(dim), str(c)] + pad + [ref.hex()]))
    OUT.write_text("\n".join(rows) + "\n")
    print(f"{len(rows) - 1} rows -> {OUT}")


if __name__ == "__main__":
    main()
