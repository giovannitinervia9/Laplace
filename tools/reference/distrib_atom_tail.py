"""mpmath references for the mass a discrete parent keeps off adjusted points, from the DEFINITION.

Usage (from the repository root):  python -I tools/reference/distrib_atom_tail.py

Let N be a count law of parameters (a, b) (and known size n for betabinom) and A the set of
adjusted points: A = {0} in the case `one` and A = {0, 1} in the case `two`. With
R(a, b) = 1 - sum_{y in A} p(y) = P(N > max A), the script evaluates log R(a, b) and its
derivatives in (a, b) of orders 1 to 6 at 300-bit precision by numerical differentiation (mp.diff)
of g(u, v) = log R(a (1 + u), b (1 + v)) at two step sizes H = 2^-110 and H = 2^-130, checking
agreement to a relative 1e-22 and writing the value from H = 2^-130.

Writes tests/data/reference/distrib_atom_tail.csv, one row per value:
    law,case,a,b,size,order,component,hi,lo
with law in {negbin2, betabinom, pig}, case in {one, two}, order in 0..6, component in 0..order
(order - component derivatives in a and component derivatives in b), and a, b, size, hi, lo as
hexadecimal doubles where hi = float(value) and lo = float(value - mpf(hi)).
"""
from multiprocessing import Pool
from pathlib import Path

import mpmath as mp

OUT = Path(__file__).resolve().parents[2] / "tests" / "data" / "reference" / "distrib_atom_tail.csv"
PREC = 300  # mp.diff multiplies it by the order plus one
REL_TOL = mp.mpf("1e-22")

CASES = [
    ("one", (0,)),
    ("two", (0, 1)),
]

NEGBIN2_AND_PIG_POINTS = (
    (5.0, 2.0, 0.0),
    (0.5, 2.0, 0.0),
    (1e-2, 2.0, 0.0),
    (1e-6, 2.0, 0.0),
    (1e-10, 2.0, 0.0),
    (1e-6, 1e4, 0.0),
    (1e-6, 1e-3, 0.0),
    (5.0, 1e-2, 0.0),
    (5.0, 1e-5, 0.0),
    (1000.0, 1e-3, 0.0),
    (0.5, 1e-4, 0.0),
    (0.5, 1e-8, 0.0),
)

BETABINOM_POINTS = (
    (0.3, 0.4, 10.0),
    (1e-2, 0.4, 10.0),
    (1e-6, 0.4, 10.0),
    (1e-10, 0.4, 10.0),
    (1e-6, 1e-4, 1000.0),
    (1e-6, 10.0, 1000.0),
    (0.1, 1e3, 1000.0),
    (1e-3, 1e3, 1e5),
)

LAWS = [
    ("negbin2", NEGBIN2_AND_PIG_POINTS),
    ("betabinom", BETABINOM_POINTS),
    ("pig", NEGBIN2_AND_PIG_POINTS),
]


def log_beta(u, v):
    return mp.loggamma(u) + mp.loggamma(v) - mp.loggamma(u + v)


def mass(law, size, y, a, b):
    if law == "negbin2":
        q = b / (b + a)
        p0 = q ** b
        if y == 0:
            return p0
        return b * p0 * a / (b + a)
    if law == "betabinom":
        A = a / b
        B = (mp.mpf(1) - a) / b
        if size <= 1000:  # the ratio of beta functions as a product, faster than the log-gammas
            p = mp.binomial(size, y) * (A if y == 1 else 1)
            for i in range(size - y):
                p *= (B + i) / (A + B + i)
            return p / (A + B + size - 1) if y == 1 else p
        return mp.binomial(size, y) * mp.exp(log_beta(y + A, size - y + B) - log_beta(A, B))
    if law == "pig":
        s = mp.sqrt(a * a + b * b)
        p0 = mp.exp(s - a - b)
        if y == 0:
            return p0
        return p0 * a * b / (a + s)
    raise ValueError(f"unknown law: {law}")


def log_kept(law, size, points, a, b):
    s = mp.mpf(0)
    for y in points:
        s += mass(law, size, y, a, b)
    return mp.log(mp.mpf(1) - s)


def deriv(law, case_name, size, points, a, b, order, component):
    if order == 0:
        return log_kept(law, size, points, a, b)
    g = lambda u, v: log_kept(law, size, points, a * (mp.mpf(1) + u), b * (mp.mpf(1) + v))
    da = order - component
    db = component
    denom = (a ** da) * (b ** db)
    h1 = mp.mpf(2) ** -110
    h2 = mp.mpf(2) ** -130
    zero = (mp.mpf(0), mp.mpf(0))
    v1 = mp.diff(g, zero, (da, db), h=h1) / denom
    v2 = mp.diff(g, zero, (da, db), h=h2) / denom
    if v1 == 0 and v2 == 0:
        return mp.mpf(0)
    scale = max(abs(v1), abs(v2))
    if abs(v1 - v2) > REL_TOL * scale:
        raise RuntimeError(
            f"{law} {case_name} at a={float(a)}, b={float(b)}, size={size}, "
            f"order={order}, component={component} did not agree: rel={abs(v1 - v2) / scale}"
        )
    return v2


def split_hex(value):
    hi = float(value)
    lo = float(value - mp.mpf(hi))
    return hi.hex(), lo.hex()


def rows_of_point(job):
    law, case_name, points, a_f, b_f, size_f = job
    mp.mp.prec = PREC
    head = f"{law},{case_name},{a_f.hex()},{b_f.hex()},{size_f.hex()}"
    rows = []
    for order in range(7):
        for component in range(order + 1):
            value = deriv(law, case_name, int(size_f), points, mp.mpf(a_f), mp.mpf(b_f), order, component)
            hi, lo = split_hex(value)
            rows.append(f"{head},{order},{component},{hi},{lo}")
    return rows


if __name__ == "__main__":
    jobs = [(law, name, points, *p) for law, ps in LAWS for name, points in CASES for p in ps]
    rows = ["law,case,a,b,size,order,component,hi,lo"]
    with Pool(4) as pool:
        for job, new in zip(jobs, pool.imap(rows_of_point, jobs)):
            rows += new
            print(job[0], job[1], *job[3:], flush=True)
    with open(OUT, "w", newline="\n") as f:
        f.write("\n".join(rows) + "\n")
    print(len(rows) - 1)
