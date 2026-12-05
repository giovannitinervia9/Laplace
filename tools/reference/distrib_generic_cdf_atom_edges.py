"""Reference values for the generic discrete cumulative routes at the edges of an adjusted atom.

Writes tests/data/reference/distrib_generic_cdf_atom_edges.csv. Run with python -I.

The law is atom_mixture<poisson (mu), adjusted> with one atom at c and alr coordinate u:
pi_a = e^u / (1 + e^u), pi_N = 1 / (1 + e^u), q(c) = pi_a and q(i) = pi_N p(i) / (1 - p(c)) for i != c,
p the poisson mass. For each cell, log F(y) = log sum_(i <= y) q(i) and log(1 - F(y)) = log sum_(i > y) q(i),
and their derivatives of orders 1 to 4 in (mu, u), are computed by mpmath at 200 bits from this
definition: the sums are taken over every i from 0 (lower) or up to 600 (upper, where the terms are
below 2^-600 of the sum), and the derivatives by mpmath's diff on the sums.

Cells: poisson (30) with the atom at 35 (u = -800, -60; y = 32, the upper walk meets the atom), at 25
(u = -800; y = 28, the lower walk meets it), at 33 (u = -800, -300; y = 32, the upper walk starts on it)
and at 70 (u = -800; y = 32). At u = -800 the atom's mass e^-800 underflows to zero in double precision
against every other term, which is where a walk that stops on a zero term drops the parent's mass past
the atom; u = -60 and -300 are the same cells with the atom's mass representable.

Columns: c, u, y, side (1 = log(1 - F), 0 = log F), k (order), comp (packed index over (mu, u): order 1
mu, u; order 2 mu mu, mu u, u u; and so on), value (hex double).
"""
from pathlib import Path

import mpmath as mp

mp.mp.prec = 200
OUT = Path(__file__).resolve().parents[2] / "tests" / "data" / "reference" / "distrib_generic_cdf_atom_edges.csv"
MU = 30
CELLS = [(35, -800, 32), (35, -60, 32), (25, -800, 28), (33, -800, 32), (33, -300, 32), (70, -800, 32)]
KMAX = 4


def log_q(mu, c, u, i):
    if i == c:
        return u - mp.log1p(mp.exp(u))
    lp = -mu + i * mp.log(mu) - mp.loggamma(i + 1)
    pc = mp.exp(-mu + c * mp.log(mu) - mp.loggamma(c + 1))
    return -mp.log1p(mp.exp(u)) + lp - mp.log1p(-pc)


def log_side(mu, c, u, y, upper):
    rng = range(y + 1, 601) if upper else range(0, y + 1)
    return mp.log(mp.fsum(mp.exp(log_q(mu, c, u, i)) for i in rng))


def main():
    rows = ["c,u,y,side,k,comp,value"]
    for c, u, y in CELLS:
        for upper in (1, 0):
            f = lambda a, b: log_side(a, c, b, y, upper)
            x = (mp.mpf(MU), mp.mpf(u))
            rows.append(f"{c},{u},{y},{upper},0,0,{float(f(*x)).hex()}")
            for k in range(1, KMAX + 1):
                for comp in range(k + 1):  # mu^(k - comp) u^comp
                    v = mp.diff(f, x, (k - comp, comp))
                    rows.append(f"{c},{u},{y},{upper},{k},{comp},{float(v).hex()}")
    OUT.write_text("\n".join(rows) + "\n")
    print(f"{len(rows) - 1} rows -> {OUT}")


if __name__ == "__main__":
    main()
