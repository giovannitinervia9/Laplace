"""Reference values of the Yeo-Johnson transform and its derivatives in lambda of orders 0 to 5.

With L = log(1 + |y|) and e = lambda (y >= 0) or 2 - lambda (y < 0), the derivative of order k
is I_k = integral from 0 to L of t^k exp(e t) dt for y >= 0 and (-1)^(k + 1) I_k for y < 0,
evaluated with mpmath at 60 decimal digits via mp.quad, as L^(k + 1) times the integral of u^k exp(e L u)
over [0, 1] split into 8 subintervals: the error of mp.quad is absolute, and I_k can be as small as 1e-55.
Each grid point (lambda, y) is rounded to IEEE 754 double before mpmath converts it exactly.

Writes tests/data/reference/engine_yeo_johnson_node.csv: lambda and y as hex doubles, then for
each order k = 0..5 its hi and lo parts (hi = the double nearest the value, lo = the double
nearest the rest). Run with python -I from the repository root.
"""

import mpmath as mp

mp.mp.dps = 60

lambdas = [
    -1.3, -1e-3, -1e-9, 0.0, 1e-9, 1e-3, 0.5, 1.0, 1.5,
    2.0 - 1e-3, 2.0 - 1e-9, 2.0, 2.0 + 1e-9, 2.0 + 1e-3, 3.1,
]
ys = [
    -1e4, -30.0, -1.7, -0.5, -0.02, -1e-9, 0.0,
    1e-9, 0.02, 0.5, 1.7, 30.0, 1e4,
]


def split(x):
    hi = float(x)
    lo = float(x - mp.mpf(hi))
    return hi, lo


points = [(float(lam_), float(y_)) for y_ in ys for lam_ in lambdas]

with open("tests/data/reference/engine_yeo_johnson_node.csv", "w", newline="\n") as out:
    out.write("lambda,y," + ",".join("hi%d,lo%d" % (k, k) for k in range(6)) + "\n")
    for lam_f, y_f in points:
        lam_m = mp.mpf(lam_f)
        y_m = mp.mpf(y_f)
        L = mp.log1p(abs(y_m))
        row = [lam_f.hex(), y_f.hex()]
        if L == 0:
            for _ in range(6):
                hi, lo = split(mp.mpf(0))
                row += [hi.hex(), lo.hex()]
            out.write(",".join(row) + "\n")
            continue

        e = lam_m if y_f >= 0.0 else mp.mpf(2) - lam_m
        nodes = [mp.mpf(j) / 8 for j in range(9)]
        vals = []
        for k in range(6):
            if k == 0:
                ik = L * mp.quad(lambda u: mp.exp(e * L * u), nodes)
            else:
                ik = L ** (k + 1) * mp.quad(lambda u, k=k: (u ** k) * mp.exp(e * L * u), nodes)
            val = ik if y_f >= 0.0 else ((-1) ** (k + 1)) * ik
            vals.append(val)

        if abs(e) >= mp.mpf("1e-3"):
            direct = (mp.power(1 + abs(y_m), e) - 1) / e
            if y_f < 0.0:
                direct = -direct
            rel = abs(vals[0] - direct) / abs(direct)
            if rel > mp.mpf("1e-40"):
                raise RuntimeError(
                    f"order 0 mismatch at lambda={lam_f!r}, y={y_f!r}: rel={mp.nstr(rel, 6)}"
                )

        for val in vals:
            hi, lo = split(val)
            row += [hi.hex(), lo.hex()]
        out.write(",".join(row) + "\n")

print(len(points), "points")
