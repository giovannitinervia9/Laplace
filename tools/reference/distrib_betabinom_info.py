"""mpmath references of the expected information of betabinom and of its derivatives in
(mu, sigma) to order 4, from the DEFINITION.

Usage (from the repository root):
    python -I tools/reference/distrib_betabinom_info.py [workers] [--add]
    python -I tools/reference/distrib_betabinom_info.py [workers] --check
(--add keeps the cells already in the file and computes the others; --check recomputes the cells of
CHECK_CELLS at CHECK_PREC bits and prints, per cell, the largest difference from the file in units
of 2^-60 of the largest component of each (cell, K) group)

With a = mu/s, b = (1 - mu)/s (s = sigma) the log-mass is the definition by log-gammas,

    l = log C(n, y) + loggamma(y + a) + loggamma(n - y + b) - loggamma(n + 1/s)
        - loggamma(a) - loggamma(b) + loggamma(1/s),

and the information in the score form is I_ab = sum_y p(y) l_a(y) l_b(y), with derivatives

    d_C I_ab = sum_y e^l [e^-l d_C (e^l l_a l_b)].

SymPy differentiates l in (mu, s) to order 5 (polygammas of y + a, n - y + b, a, b, 1/s and
n + 1/s) and expands e^-l d_C (e^l l_a l_b) with l an undefined function, so that the bracket is a
polynomial in the derivatives of l; mpmath evaluates the mass e^l by log-gammas and the
polygammas at every y of the support and sums them, at PREC bits. Nothing in it is the walk of
betabinom_info.hpp: no ratio of masses, no running sum of the shift terms.

Writes tests/data/reference/distrib_betabinom_info.csv, one row per component:
    mu, sigma, n, K, pair (0 mu-mu, 1 mu-sigma, 2 sigma-sigma), b, hi, lo
with b the number of the K derivatives taken in sigma, mu, sigma, hi, lo as hexadecimal doubles
(hi + lo is the reference) and n an integer.
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import mpmath as mp
import sympy as sp

OUT = Path(__file__).resolve().parents[2] / "tests" / "data" / "reference" / "distrib_betabinom_info.csv"
KMAX = 4
PREC = 400
CHECK_PREC = 480

# the grid: mu in {0.001, 0.3, 0.5} with sigma in {1e-6, 1e-2, 1, 100} at five sizes (sigma >= 1:
# U- and J-shaped masses; mu = 1/2: the odd derivatives in mu vanish); the band just above the cut
# of the bounded-cost form of the log-mass, sigma = f min(mu, 1 - mu) / 10; sigma = 1e-4; and the
# inside of that region, sigma from 1e-6 to the cut, at mu = 0.02, 0.3, 0.5
GRID = [(m, s, n) for n in (1, 10, 1000, 10000, 100000) for m in (1e-3, 0.3, 0.5) for s in (1e-6, 1e-2, 1.0, 1e2)]
GRID += [(m, f * min(m, 1 - m) / 10, n) for n in (1000, 10000, 100000) for m in (0.02, 0.3, 0.5, 0.97)
         for f in (1.05, 2.0, 5.0)]
GRID += [(0.3, 1e-4, n) for n in (10, 1000, 10000, 100000)]
for _n in (1000, 10000, 100000):
    for _m in (0.02, 0.3, 0.5):
        _cut = min(_m, 1 - _m) / 10
        for _s in (1e-6, 1e-4, 1e-3, 1e-2, _cut):
            if _s <= _cut and (_m, _s, _n) not in GRID:
                GRID.append((_m, _s, _n))

# the cells recomputed by --check: the smallest sigma, the band, U-shaped masses, mu = 1/2
CHECK_CELLS = [(0.3, 1e-6, 1000), (0.5, 1e-6, 10000), (0.001, 100.0, 1000), (0.5, 100.0, 10),
               (0.3, 2.0 * min(0.3, 0.7) / 10, 10000), (0.02, 1.05 * min(0.02, 0.98) / 10, 10000), (0.3, 1e-4, 10000)]


def build():
    mu, s, n, y = sp.symbols("mu s n y", positive=True)
    a, b = mu / s, (1 - mu) / s
    args = {"ya": y + a, "yb": n - y + b, "a": a, "b": b, "c": 1 / s, "nc": n + 1 / s}
    sign = {"ya": 1, "yb": 1, "a": -1, "b": -1, "c": 1, "nc": -1}
    l = sum(sg * sp.loggamma(args[k]) for k, sg in sign.items())
    psym = {(k, j): sp.Symbol(f"P_{k}_{j}") for k in args for j in range(5)}
    lder = {}
    for p in range(6):
        for q in range(6 - p):
            if p + q == 0:
                continue
            e = l
            if p:
                e = sp.diff(e, mu, p)
            if q:
                e = sp.diff(e, s, q)
            sub = {}
            for at in e.atoms(sp.polygamma):
                j, ar = at.args
                ks = [k for k, ex in args.items() if sp.simplify(ar - ex) == 0]
                assert len(ks) == 1, at
                sub[at] = psym[(ks[0], int(j))]
            e = e.xreplace(sub)
            assert not e.has(sp.polygamma) and not e.has(sp.loggamma), (p, q)
            lder[(p, q)] = e
    U, V = sp.symbols("U V")
    L = sp.Function("L")(U, V)
    lsym = {pq: sp.Symbol(f"l_{pq[0]}_{pq[1]}") for pq in lder}

    def dsym(d):
        cu = sum(c for v, c in d.variable_count if v == U)
        cv = sum(c for v, c in d.variable_count if v == V)
        return lsym[(cu, cv)]

    first = [L.diff(U), L.diff(V)]
    integ = {}
    for K in range(KMAX + 1):
        for pair, (i, j) in enumerate([(0, 0), (0, 1), (1, 1)]):
            for bq in range(K + 1):
                e = sp.exp(L) * first[i] * first[j]
                if K - bq:
                    e = sp.diff(e, U, K - bq)
                if bq:
                    e = sp.diff(e, V, bq)
                e = sp.expand(sp.simplify(e * sp.exp(-L)))
                e = e.xreplace({d: dsym(d) for d in e.atoms(sp.Derivative)})
                assert not e.has(L)
                integ[(K, pair, bq)] = e
    keys = sorted(lder)
    pkeys = sorted(psym)
    lvec = sp.lambdify([mu, s, n, y] + [psym[k] for k in pkeys], [lder[k] for k in keys], modules="mpmath",
                       cse=True)
    ikeys = sorted(integ)
    ivec = sp.lambdify([lsym[k] for k in keys], [integ[k] for k in ikeys], modules="mpmath", cse=True)
    return pkeys, lvec, ikeys, ivec


_B = None


def cell(job):
    global _B
    p, prec = job
    if _B is None:
        _B = build()
    pkeys, lvec, ikeys, ivec = _B
    mp.mp.prec = prec
    mu, s = mp.mpf(p[0]), mp.mpf(p[1])
    n = int(p[2])
    a, b, c = mu / s, (1 - mu) / s, 1 / s
    const = {}
    for key, x in (("a", a), ("b", b), ("c", c), ("nc", n + c)):
        for j in range(5):
            const[(key, j)] = mp.polygamma(j, x)
    l0 = -mp.loggamma(n + c) - mp.loggamma(a) - mp.loggamma(b) + mp.loggamma(c) + mp.loggamma(n + 1)
    acc = [mp.mpf(0)] * len(ikeys)
    for y in range(n + 1):
        ya, yb = y + a, n - y + b
        w = mp.exp(l0 + mp.loggamma(ya) + mp.loggamma(yb) - mp.loggamma(y + 1) - mp.loggamma(n - y + 1))
        pv = dict(const)
        for j in range(5):
            pv[("ya", j)] = mp.polygamma(j, ya)
            pv[("yb", j)] = mp.polygamma(j, yb)
        iv = ivec(*lvec(mu, s, n, y, *[pv[k] for k in pkeys]))
        for k in range(len(acc)):
            acc[k] += w * iv[k]
    rows = []
    for k, (K, pair, bq) in enumerate(ikeys):
        hi = float(acc[k])
        lo = float(acc[k] - hi)
        rows.append(f"{float(p[0]).hex()},{float(p[1]).hex()},{n},{K},{pair},{bq},{hi.hex()},{lo.hex()}")
    return p, rows


def key_of(p):
    return (float(p[0]).hex(), float(p[1]).hex(), str(int(p[2])))


def read_file():
    got = {}
    if OUT.exists():
        for line in OUT.read_text().splitlines()[1:]:
            w = line.split(",")
            got.setdefault((w[0], w[1], w[2]), []).append(w)
    return got


if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 8
    if "--check" in sys.argv:
        have = read_file()
        with Pool(workers) as pool:
            for p, rows in pool.imap_unordered(cell, [(c, CHECK_PREC) for c in CHECK_CELLS]):
                old = {tuple(w[3:6]): mp.mpf(float.fromhex(w[6])) + mp.mpf(float.fromhex(w[7])) for w in have[key_of(p)]}
                worst = 0.0
                for K in range(KMAX + 1):
                    new = {}
                    for r in rows:
                        w = r.split(",")
                        if int(w[3]) == K:
                            new[tuple(w[3:6])] = mp.mpf(float.fromhex(w[6])) + mp.mpf(float.fromhex(w[7]))
                    big = max(abs(v) for v in new.values())
                    for k, v in new.items():
                        worst = max(worst, float(abs(v - old[k]) / big / mp.mpf(2) ** -60))
                print(f"check {p}: {worst:.3g} x 2^-60 of the largest of the order", flush=True)
        sys.exit(0)
    have = read_file() if "--add" in sys.argv else {}
    jobs = [(p, PREC) for p in GRID if key_of(p) not in have]
    jobs.sort(key=lambda j: j[0][2])
    print(len(GRID), "cells,", len(jobs), "to compute", flush=True)
    results = {}
    with Pool(workers) as pool:
        for p, rows in pool.imap_unordered(cell, jobs):
            results[key_of(p)] = rows
            print("done", p, flush=True)
    with open(OUT, "w", newline="\n") as f:
        f.write("mu,sigma,n,K,pair,b,hi,lo\n")
        for p in GRID:
            k = key_of(p)
            if k in results:
                f.write("\n".join(results[k]) + "\n")
            else:
                f.write("\n".join(",".join(w) for w in have[k]) + "\n")
    print("wrote", OUT, flush=True)
