"""Reference values for factor_analytic_pdmat at vanishing specific variances
(psi_i = e^(2 t_i) down to e^-690), where Woodbury's identity loses digits.
Same method, CSV format and header as pdmat_factor_analytic.py (mpmath from the
definition of M, mixed central differences with h = 2^-60 checked against
h = 2^-70), at 7000 bits of precision, writing only M^-1 (1) and log det M (2).

Usage (from the repository root):
    python -I tools/reference/pdmat_factor_analytic_vanishing.py
File: tests/data/reference/pdmat_factor_analytic_vanishing.csv
"""
import random
import sys
import time
from pathlib import Path

import mpmath as mp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pdmat_factor_analytic as base  # noqa: E402

OUT = base.OUT.with_name("pdmat_factor_analytic_vanishing.csv")
PREC = 7000
SHAPES = [(3, 1), (4, 2), (5, 2), (4, 3), (3, 3)]


def points():
    out = []
    for p, d in SHAPES:
        nl = len(base.layout(p, d)) - p
        rng = random.Random(20261226 + 10 * p + d)
        loadings = [rng.gauss(0.0, 0.5) for _ in range(nl)]
        counts = [d, d + 1] if p > d else [d]
        for k in counts:
            for T in (-9.0, -20.0, -345.0):
                ts = [T if i >= p - k else 0.2 * i - 0.3 for i in range(p)]
                out.append((p, d, loadings + ts))
    return out


def selected_tuples(p, d, rng):
    all_tups = base.tuples(p, d, rng)
    last_t = len(base.layout(p, d)) - 1
    out = [t for t in all_tups if len(t) <= 1]
    for K in range(2, base.KMAX + 1):
        pure = (last_t,) * K
        others = [t for t in all_tups if len(t) == K and t != pure]
        out.append(pure)
        out.extend(sorted(rng.sample(others, min(4, len(others)))))
    return out


def run(pts):
    rows = []
    worst = mp.mpf(0)
    for n, (p, d, tf) in enumerate(pts):
        t0 = time.time()
        theta = [mp.mpf(x) for x in tf]
        tstr = ";".join(float.hex(x) for x in tf)
        c1, c2 = {}, {}
        rng = random.Random(7 + 1000 * n)
        for tup in selected_tuples(p, d, rng):
            d1 = base.derivative(p, d, theta, tup, base.H, c1)
            d2 = base.derivative(p, d, theta, tup, base.H_CHECK, c2)
            for q in (1, 2):
                scale = 1 + max(abs(x) for x in d1[q].values())
                for key in sorted(d1[q]):
                    r = abs(d1[q][key] - d2[q][key]) / scale
                    if r > base.TOL:
                        raise SystemExit("h-check failed: point %r tuple %r q %d key %r: %s"
                                         % (tf, tup, q, key, mp.nstr(r, 5)))
                    worst = max(worst, r)
                    hi, lo = base.hex_pair(d1[q][key])
                    rows.append("%d,%d,%s,%d,%d,%s,%d,%d,%s,%s" % (
                        p, d, tstr, q, len(tup), ";".join(map(str, tup)) if tup else "-",
                        key[0], key[1], hi, lo))
        print("point %d (p %d d %d): %d rows, %.1f s" % (n, p, d, len(rows), time.time() - t0))
        sys.stdout.flush()
    return rows, worst


def main():
    mp.mp.prec = PREC
    rows, worst = run(points())
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write(base.HEADER + "\n")
        for r in rows:
            f.write(r + "\n")
    print("rows written: %d, worst h disagreement %s, output %s" % (len(rows), mp.nstr(worst, 5), OUT))


if __name__ == "__main__":
    main()
