"""mpmath references for detail_mvnormal::tail_offset (include/laplace/math/mvnormal.hpp).

Run with python -I from the repository root. Writes tests/data/reference/mvnormal_tail_offset.csv.

The offset d >= 0 into (e, f) of the standard normal at which the share of the mass of (e, f) below
e + d is t: [Q(e) - Q(e + d)] / [Q(e) - Q(f)] = t, Q(x) = Phi(-x) = erfc(x / sqrt 2) / 2, from that
definition. tc = 1 - t; the one of t, tc at most 1/2 is exact and defines the point (t when t <= 1/2,
tc otherwise). Points are concentrated where the inverse is hard: d tiny against e (t near 0 deep in
the tail), e deep (to 1e4), t near 1 (tc down to 1e-60, the far side of a one-sided interval), finite
and infinite upper ends, narrow intervals (widths down to 1e-6 / max(1, |e|)). The root of
Q(e + d) = V by Newton on g(d) = log Q(e + d) - log V (concave and decreasing), from
d0 = T Q(e) / phi(e), T = log Q(e) - log V, which lies above the root because the hazard phi / Q
increases, with a bisection guard inside the bracket. Every row is computed at 1000 and 1300 bits
and kept only when the two agree to 1e-40 relative (a root near 1e-60 keeps fewer relative bits than
the working precision, hence 0.6 prec as the Newton tolerance).

Columns, hexadecimal: e, f, t, tc, then hi, lo of d.
"""
import math
import sys
from multiprocessing import Pool

from mpmath import erfc, exp, log, mp, mpf, sqrt


def Q(x):
    return erfc(x / sqrt(2)) / 2


def offset(e, f, t, tc, prec):
    with mp.workprec(prec):
        E = mpf(e)
        F = mp.inf if f == math.inf else mpf(f)
        Qe = Q(E)
        Qf = mpf(0) if F == mp.inf else Q(F)
        P = Qe - Qf
        V = Qe - mpf(t) * P if t <= 0.5 else Qf + mpf(tc) * P
        lV = log(V)
        T = log(Qe) - lV
        phi = lambda x: exp(-x * x / 2) / sqrt(2 * mp.pi)
        a, b = mpf(0), T * Qe / phi(E)
        if F != mp.inf:
            b = min(b, F - E)
        d = b
        for _ in range(5000):
            x = E + d
            gd = log(Q(x)) - lV
            if gd > 0:
                a = d
            else:
                b = d
            dn = d + gd * Q(x) / phi(x)
            if not (a <= dn <= b):
                dn = (a + b) / 2
            if abs(dn - d) <= abs(dn) * mpf(2) ** (-int(0.6 * prec)):
                return dn
            d = dn
        raise RuntimeError("no convergence %r %r %r" % (e, f, t))


def rows_for(e):
    ts = [1e-60, 1e-30, 1e-17, 1e-10, 1e-5, 1e-2, 0.25, 0.5]
    s = max(1.0, abs(e))
    out = []
    for f in [math.inf] + [e + w for w in (1e-6 / s, 1e-2 / s, 1.0 / s, 1.0, 10.0)]:
        if not (e + f >= 0) or not (f > e):
            continue
        for t, tc in [(t, 1.0 - t) for t in ts] + [(1.0 - tc, tc) for tc in ts[:-1]]:
            d1 = offset(e, f, t, tc, 1000)
            d2 = offset(e, f, t, tc, 1300)
            if abs(d1 - d2) > mpf(10) ** -40 * abs(d2) or not (d2 > 0):
                out.append("drop %r %r %r %r" % (e, f, t, tc))
                continue
            with mp.workprec(1300):
                hi = float(d2)
                lo = float(d2 - mpf(hi))
            out.append(",".join(float.hex(float(v)) for v in (e, f, t, tc, hi, lo)))
    return out


def main():
    es = [-5.0, -2.0, -1.0, -0.3, 0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 15.0, 35.0, 100.0, 300.0, 1000.0, 1e4]
    lines, dropped = [], 0
    with Pool(4) as pool:
        for out in pool.map(rows_for, es, chunksize=1):
            for line in out:
                if line.startswith("drop"):
                    print(line, file=sys.stderr)
                    dropped += 1
                else:
                    lines.append(line)
    with open("tests/data/reference/mvnormal_tail_offset.csv", "w") as fh:
        fh.write("e,f,t,tc,hi,lo\n")
        fh.write("\n".join(lines) + "\n")
    print("mvnormal_tail_offset", len(lines), "rows,", dropped, "dropped")


if __name__ == "__main__":
    main()
