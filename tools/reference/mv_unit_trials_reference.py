"""High-precision mpmath reference values for units of the multinomial distribution
whose numbers of trials differ (1, 3, 50 and 0): the unit-level derivatives to
order 4 and the fourth and fifth derivatives along weighted triples of directions,
by central differences of the log-mass written from its definition.

Usage:
    python -I tools/reference/mv_unit_trials_reference.py
"""

from pathlib import Path
import random
import sys

import mpmath as mp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mv_unit_simplex_reference as unit  # noqa: E402
import mv_unit_triples_reference as triples  # noqa: E402

TRIALS = (1, 3, 50, 0)
A = 2
T = 2


def draw(c, n_trials, rng):
    eta = [rng.gauss(0.0, 1.0) for _ in range(c - 1)]
    return eta, unit.draw_multinomial_counts(unit.softmax_float(eta), n_trials, rng)


def main():
    mp.mp.dps = 200
    h = mp.mpf("1e-30")
    rng = random.Random(20261224)
    data = HERE.parents[1] / "tests" / "data" / "reference"

    with open(data / "mv_unit_trials.csv", "w", encoding="utf-8", newline="\n") as fout:
        fout.write("# law,form,d,A,y,par,M,xi,value,d1,d2,c3,C,n\n")
        for c in (2, 3, 4):
            for n_trials in TRIALS:
                eta, y = draw(c, n_trials, rng)
                M, xi = unit.make_M_xi(c - 1, A, "indefinite", None, rng)
                fout.write(unit.evaluate_case("multinomial", "mean", c, A, y, eta, M, xi, h) + "\n")

    # the column `size` is 0: the law reads the number of trials from the counts
    with open(data / "mv_unit_trials_triples.csv", "w", encoding="utf-8", newline="\n") as fout:
        fout.write("# law,form,d,P,size,y,eta,link,c,U,V,W,xi,d4,d5\n")
        for c in (2, 3):
            for first_cube in (False, True):
                for n_trials in TRIALS:
                    theta, y = draw(c, n_trials, rng)
                    links = [triples.LINK_IDENTITY] * (c - 1)
                    if first_cube:
                        links[0] = triples.LINK_CUBE
                    c_w, U, V, W, xi = triples.make_triples_and_dirs(c - 1, T, A, links, None, rng)
                    fout.write(
                        triples.evaluate_case("multinomial", "mean", c, 0, y, theta, links, c_w, U, V, W, xi, h) + "\n"
                    )


if __name__ == "__main__":
    main()
