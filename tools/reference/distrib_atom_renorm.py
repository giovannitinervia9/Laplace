"""mpmath references for atom_mixture with a Poisson parent whose mass is concentrated on the
adjusted points, from the DEFINITION.

Usage (from the repository root):  python -I tools/reference/distrib_atom_renorm.py

Let N be Poisson(mu) with p(y) = e^-mu mu^y / y! and A the set of adjusted points: A = {0} in the
case `one` and A = {0, 1} in the case `two`. With R(mu) = 1 - sum_{a in A} p(a) and every free
alr coordinate equal to 0, the parent's cell has mass pi_N = 1 / (|A| + 1), and the mass of the
mixture at y outside A is pi_N p(y) / R(mu).

At 1200-bit precision, the script evaluates log R(mu) and log(pi_N p(y) / R(mu)) and their
derivatives in mu of orders 1 to 6 by numerical differentiation (mp.diff) at two step sizes
h = mu * 2^-120 and h = mu * 2^-140, checking agreement to a relative 1e-25.

Writes tests/data/reference/distrib_atom_renorm.csv, one row per value:
    case,what,mu,y,order,hi,lo
with case in {one, two}, what in {renorm, mass} (y = 0 for renorm), order in 0..6, and
mu, hi, lo as hexadecimal doubles where hi = float(value) and lo = float(value - mpf(hi)).
"""
from pathlib import Path

import mpmath as mp

OUT = Path(__file__).resolve().parents[2] / "tests" / "data" / "reference" / "distrib_atom_renorm.csv"
PREC = 1200

MUS = (5.0, 0.5, 1e-2, 1e-4, 1e-6, 1e-8, 1e-10)
CASES = [
    ("one", (0,), (1, 2, 5)),
    ("two", (0, 1), (2, 3, 5)),
]


def log_renorm(points, mu):
    s = mp.mpf(0)
    for a in points:
        s += mp.exp(-mu) * (mu ** a) / mp.factorial(a)
    return mp.log(1 - s)


def log_mass(points, y, mu):
    pi_n = mp.mpf(1) / (len(points) + 1)
    return mp.log(pi_n) + mp.log(mp.exp(-mu) * (mu ** y) / mp.factorial(y)) - log_renorm(points, mu)


def deriv(f, mu, order):
    if order == 0:
        return f(mu)
    v1 = mp.diff(f, mu, order, h=mu * mp.mpf(2) ** -120)
    v2 = mp.diff(f, mu, order, h=mu * mp.mpf(2) ** -140)
    scale = max(abs(v1), abs(v2))
    if scale == 0:
        if v1 != v2:
            raise RuntimeError(f"derivative order {order} at mu={mu} did not agree: {v1} vs {v2}")
    elif abs(v1 - v2) > mp.mpf("1e-25") * scale:
        raise RuntimeError(
            f"derivative order {order} at mu={mu} did not agree: rel={abs(v1 - v2) / scale}"
        )
    return v1


def split_hex(value):
    hi = float(value)
    lo = float(value - mp.mpf(hi))
    return hi.hex(), lo.hex()


if __name__ == "__main__":
    mp.mp.prec = PREC
    rows = ["case,what,mu,y,order,hi,lo"]
    for name, points, ys in CASES:
        for mu_f in MUS:
            mu = mp.mpf(mu_f)
            mu_hex = mu_f.hex()
            f_renorm = lambda m, pts=points: log_renorm(pts, m)
            for order in range(7):
                hi, lo = split_hex(deriv(f_renorm, mu, order))
                rows.append(f"{name},renorm,{mu_hex},0,{order},{hi},{lo}")
            for y in ys:
                f_mass = lambda m, pts=points, yy=y: log_mass(pts, yy, m)
                for order in range(7):
                    hi, lo = split_hex(deriv(f_mass, mu, order))
                    rows.append(f"{name},mass,{mu_hex},{y},{order},{hi},{lo}")
    with open(OUT, "w", newline="\n") as f:
        f.write("\n".join(rows) + "\n")
    print(len(rows) - 1)
