"""Reference values of the Box-Cox transform and its derivatives in lambda of orders 0 to 5.

h(lambda; y) = (y^lambda - 1) / lambda (extended at lambda = 0 by log(y)), evaluated directly from the
definition with mpmath at 80 decimal digits via mp.diff(h, lambda, k) for k = 0..5. Each grid point
(lambda, y) is rounded to IEEE 754 double before mpmath sees it; for every y != 1, four points
+-2.45/|log y| and +-2.55/|log y| are added just inside and just outside the series threshold, and +-1/|log y|.

Writes tests/data/reference/engine_box_cox_node.csv: lambda and y as hex doubles, then for each
order k = 0..5 its hi and lo parts (hi = the double nearest the value, lo = the double nearest the
rest). Run with python -I from the repository root.
"""

import math
import mpmath as mp

mp.mp.dps = 80

base_lambdas = [
    -2.0, -1.3, -0.7, -0.25, -0.05, -1e-3, -1e-5, -1e-8,
    0.0,
    1e-8, 1e-5, 1e-3, 0.05, 0.25, 0.7, 1.3, 2.0,
]
ys = [0.01, 0.5, 1.0, 1.7, 30.0]


def split(x):
    hi = float(x)
    lo = float(x - mp.mpf(hi))
    return hi, lo


points = []
for y_ in ys:
    y_f = float(y_)
    L_f = math.log(y_f)
    lams = list(base_lambdas)
    if L_f != 0.0:
        aL = abs(L_f)
        lams += [-2.55 / aL, -2.45 / aL, -1.0 / aL, 1.0 / aL, 2.45 / aL, 2.55 / aL]
    for lam_ in lams:
        points.append((float(lam_), y_f))

with open("tests/data/reference/engine_box_cox_node.csv", "w", newline="\n") as out:
    out.write("lambda,y," + ",".join("hi%d,lo%d" % (k, k) for k in range(6)) + "\n")
    for lam_f, y_f in points:
        lam_m = mp.mpf(lam_f)
        y_m = mp.mpf(y_f)
        L_m = mp.log(y_m)

        def h_fn(t):
            return L_m if t == 0 else mp.expm1(t * L_m) / t

        row = [lam_f.hex(), y_f.hex()]
        for k in range(6):
            val = h_fn(lam_m) if k == 0 else mp.diff(h_fn, lam_m, k)
            hi, lo = split(val)
            row += [hi.hex(), lo.hex()]
        out.write(",".join(row) + "\n")

print(len(points), "points")


# Model BC references: n = 30 units, R = 3 predictors (mu = b0 + b1 x, log sigma = s0, lambda = l0),
# Gaussian log-density on z = (y^lambda - 1) / lambda plus (lambda - 1) log y.
def make_bc_data(n=30):
    xs = [-1.0 + 2.0 * i / (n - 1) for i in range(n)]
    ys = [math.exp(0.4 + 0.3 * xs[i] + 0.25 * math.sin(3 * i + 1)) for i in range(n)]
    return xs, ys


def evaluate_bc(xs_f, ys_f, pt_f, dps):
    mp.mp.dps = dps
    xs = [mp.mpf(v) for v in xs_f]
    ys = [mp.mpf(v) for v in ys_f]
    log_ys = [mp.log(y) for y in ys]
    pt = [mp.mpf(v) for v in pt_f]
    n = len(xs)
    N = len(pt)
    half_log_2pi = mp.log(2 * mp.pi) / 2

    def unit_neg_logf(i, coords):
        mu = coords[0] + coords[1] * xs[i]
        sigma = mp.exp(coords[2])
        lam = coords[3]
        L = log_ys[i]
        z = L if lam == 0 else mp.expm1(lam * L) / lam
        r = (z - mu) / sigma
        return half_log_2pi + mp.log(sigma) + r * r / 2 - (lam - 1) * L

    def F_vec(coords):
        return mp.fsum(unit_neg_logf(i, coords) for i in range(n))

    def F_one(a, val):
        c = list(pt)
        c[a] = val
        return F_vec(c)

    def F_two(a, va, b, vb):
        c = list(pt)
        c[a] = va
        c[b] = vb
        return F_vec(c)

    F_val = F_vec(pt)
    g = [mp.diff(lambda v, a=a: F_one(a, v), pt[a]) for a in range(N)]
    H = {}
    for a in range(N):
        for b in range(a + 1):
            if a == b:
                H[a, b] = mp.diff(lambda v, a=a: F_one(a, v), pt[a], 2)
            else:
                H[a, b] = mp.diff(lambda va, vb, a=a, b=b: F_two(a, va, b, vb), (pt[a], pt[b]), (1, 1))
    return F_val, g, H


def check_and_run_bc(name, xs, ys, pt):
    F40, g40, H40 = evaluate_bc(xs, ys, pt, 40)
    F60, g60, H60 = evaluate_bc(xs, ys, pt, 60)

    mp.mp.dps = 60
    tol = mp.mpf("1e-25")
    worst = mp.mpf(0)

    def check_val(v40, v60, label):
        nonlocal worst
        err = abs(v40 - v60) / max(mp.mpf(1), abs(v60))
        if err > worst:
            worst = err
        if err > tol:
            raise RuntimeError(f"{name} {label}: 40 vs 60 digits disagree by {mp.nstr(err, 6)}")

    N = len(pt)
    check_val(F40, F60, "F")
    for a in range(N):
        check_val(g40[a], g60[a], f"g[{a}]")
    for a in range(N):
        for b in range(a + 1):
            check_val(H40[a, b], H60[a, b], f"H[{a},{b}]")
    return F60, g60, H60, worst


def generate_bc_model():
    xs, ys = make_bc_data(30)
    bc_points = (
        ("A", [0.6, 0.35, -0.9, 0.3]),
        ("B", [0.6, 0.35, -0.9, 1e-7]),
    )
    rows = []
    for name, pt in bc_points:
        F60, g60, H60, worst = check_and_run_bc(name, xs, ys, pt)
        print(f"BC {name}: max 40-vs-60 relative disagreement = {mp.nstr(worst, 6)}")
        mp.mp.dps = 60
        N = len(g60)
        rows.append(f"{name},F,-1,-1,{mp.nstr(F60, 25)}")
        for a in range(N):
            rows.append(f"{name},g,{a},-1,{mp.nstr(g60[a], 25)}")
        for a in range(N):
            for b in range(a + 1):
                rows.append(f"{name},H,{a},{b},{mp.nstr(H60[a, b], 25)}")

    drows = [f"BC,{i},{xi.hex()},{yi.hex()}" for i, (xi, yi) in enumerate(zip(xs, ys))]

    with open("tests/data/reference/engine_box_cox_model.csv", "w", newline="\n") as fh:
        fh.write("# tools/reference/engine_box_cox.py: model,quantity,a,b,value\n")
        fh.write("\n".join(rows) + "\n")
    with open("tests/data/reference/engine_box_cox_model_data.csv", "w", newline="\n") as fh:
        fh.write("# tools/reference/engine_box_cox.py: model,i,x,y\n")
        fh.write("\n".join(drows) + "\n")
    print("BC model references ok")


generate_bc_model()
