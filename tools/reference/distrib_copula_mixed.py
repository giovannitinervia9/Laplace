"""Reference values for the unit kernel of the Gaussian copula with components whose law is
continuous with points of mass (an adjusted gamma with a mass at 0, or at 0 and 3, and an
adjusted Gaussian with a mass at 1), alongside continuous, count, censored and missing
components: value, d1, d2, c3, C and n in the parameters of the complete law.

Usage (from the repository root):
    python -I tools/reference/distrib_copula_mixed.py
    python -I tools/reference/distrib_copula_mixed.py --quick

Output: tests/data/reference/distrib_copula_mixed.csv, in the columns of
distrib_copula_interval.csv: y holds the d lower ends and then the d upper ones.

Method: the one of distrib_copula_interval.py, with the distribution function from its
definition. With masses p_j = exp(u_j) / (1 + sum exp(u)) at the points c_j, the rest
q = 1 - sum p_j, and the continuous law with distribution function F_0 and density f_0,
    F(y)   = sum_{c_j <= y} p_j + q F_0(y),     F(y^-) = sum_{c_j < y} p_j + q F_0(y),
    density = q f_0(y) away from the points.
A component at the point c_j has its score between Phi^-1(F(c_j^-)) and Phi^-1(F(c_j)).
The points are integers, and a component at one of them goes through the route of the counts,
which reads the distribution function at c_j and at c_j - 1: here F(c_j) and F(c_j^-).
"""
import sys
from pathlib import Path

import mpmath as mp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import distrib_copula_interval as ci  # noqa: E402
import distrib_elliptical_copula as gc  # noqa: E402

MIXED = {"gamma1_at0": ("gamma1", (0,)), "gamma1_at0_3": ("gamma1", (0, 3)), "gaussian1_at1": ("gaussian1", (1,))}

# "c" is a component at a point of mass or a count, "o" a value away from the points
CASES = [
    ("mixed_two", "cov", "corr", ("gaussian1", "gamma1_at0"), [
        ("oc", {"params": {1: [2.0, 0.5, -1.0]}, "counts": {1: 0}}),
        ("oo", {"params": {1: [1.3, 0.9, 0.6]}}),
        ("mc", {"params": {1: [3.1, 0.4, 0.3]}, "counts": {1: 0}}),
        ("oc", {"params": {1: [0.9, 1.1, -5.0]}, "counts": {1: 0}}),
        ("oo", {"params": {1: [2.4, 0.3, -2.0]}, "scores": {1: 3.0}}),
    ]),
    ("mixed_points", "cov", "corr", ("gamma1_at0_3", "gaussian1_at1", "poisson"), [
        ("ccc", {"params": {0: [2.5, 0.6, -0.7, -1.2], 1: [0.4, 1.3, -0.5], 2: [2.0]}, "counts": {0: 3, 1: 1, 2: 2}}),
        ("occ", {"params": {0: [1.8, 0.8, 0.2, -2.0], 1: [1.9, 0.7, 0.8], 2: [1.1]}, "counts": {1: 1, 2: 0}}),
        ("ooc", {"params": {0: [4.0, 0.3, -1.0, 0.5], 1: [-0.6, 1.1, -1.5], 2: [3.5]}, "counts": {2: 3}}),
        ("cmc", {"params": {0: [1.2, 0.5, 0.4, -0.3], 1: [0.0, 1.0, 0.0], 2: [5.0]}, "counts": {0: 0, 2: 4}}),
        ("coc", {"params": {0: [6.0, 0.2, -3.0, -4.0], 1: [0.7, 2.0, -0.2], 2: [0.6]}, "counts": {0: 3, 2: 1}}),
    ]),
    ("mixed_censored", "cov", "corr", ("gamma1_at0", "gaussian1", "gamma1_at0"), [
        ("roi", {"params": {0: [2.0, 0.5, -1.0], 2: [1.4, 0.7, 0.2]}, "widths": {2: 1.0}}),
        ("lrc", {"params": {0: [1.5, 0.8, 0.5], 2: [2.2, 0.4, -0.6]}, "counts": {2: 0}}),
        ("cio", {"params": {0: [3.0, 0.3, -1.5], 2: [0.8, 1.0, -0.4]}, "counts": {0: 0}, "widths": {1: 0.6}}),
    ]),
]


def mixed_cdf(law, theta, y, before=False):
    parent, points = MIXED[law]
    n = len(points)
    th, u = theta[:-n], theta[-n:]
    total = 1 + sum(mp.exp(v) for v in u)
    F = sum((mp.exp(v) / total for v, c in zip(u, points) if (c < y or (c == y and not before))), mp.mpf(0))
    y = mp.mpf(y)
    if parent == "gaussian1":
        F0 = mp.ncdf((y - th[0]) / th[1])
    else:
        F0 = mp.exp(gc.log_tail_gamma1(th[0], th[1], y, False)) if y > 0 else mp.mpf(0)
    return F + F0 / total


def eval_margin_z_and_logf(law, theta, y, upper, of_law=gc.eval_margin_z_and_logf):
    if law not in MIXED:
        return of_law(law, theta, y, upper)
    parent, points = MIXED[law]
    th, u = theta[:-len(points)], theta[-len(points):]
    F = mixed_cdf(law, theta, y)
    z = gc.solve_normal_score_from_log_tail(mp.log1p(-F) if upper else mp.log(F), upper)
    side = gc.choose_upper_side(parent, th, y)
    return z, of_law(parent, th, y, side)[1] - mp.log(1 + sum(mp.exp(v) for v in u))


def choose_upper_side(law, theta, y, of_law=gc.choose_upper_side):
    return mixed_cdf(law, theta, y) > mp.mpf("0.5") if law in MIXED else of_law(law, theta, y)


def quantile_for_score(law, theta, z, of_law=gc.quantile_for_score):
    """Of a law with points: of its continuous law, which is enough to choose where to evaluate."""
    return of_law(MIXED[law][0], theta[:-len(MIXED[law][1])], z) if law in MIXED else of_law(law, theta, z)


def discrete_cdf(law, theta, y_int, of_law=ci.discrete_cdf):
    if law not in MIXED:
        return of_law(law, theta, y_int)
    return mixed_cdf(law, theta, y_int) if y_int in MIXED[law][1] else mixed_cdf(law, theta, y_int + 1, before=True)


# at import, so that the processes of the pool have them too
gc.eval_margin_z_and_logf = eval_margin_z_and_logf
gc.choose_upper_side = choose_upper_side
gc.quantile_for_score = quantile_for_score
ci.discrete_cdf = discrete_cdf
ci.MARGIN_NPARAMS = {**ci.MARGIN_NPARAMS, **{k: gc.MARGIN_NPARAMS[p] + len(c) for k, (p, c) in MIXED.items()}}
ci.CASES = CASES
ci.OUT = ci.OUT.with_name("distrib_copula_mixed.csv")

if __name__ == "__main__":
    ci.main()
