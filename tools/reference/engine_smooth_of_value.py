"""mpmath references for the smooth_of_value pointwise node of
include/laplace/engine/pointwise_node.hpp and include/laplace/engine/row_kernels.hpp.

Run with python -I from the repository root. Writes
tests/data/reference/engine_smooth_of_value.csv (F, gradient, observed Hessian and
expected information for each model) and
tests/data/reference/engine_smooth_of_value_data.csv (x and y in float.hex()).

Three models on n = 24 units with x_i = -1 + 2 i / 23 and one linear predictor
eta_i = beta_0 + beta_1 x_i:
  - SG: Gaussian (mu = eta, sigma = exp(s(eta; c))), cubic B-spline on [-1.5, 2.5], J = 8.
  - SL: Gaussian (mu = eta, sigma = exp(s(eta; c))), Legendre basis on [-1.5, 2.5], J = 6.
  - GB: gamma1 (mu = exp(eta), phi = exp(s(mu; c))), cubic B-spline on [0.2, 4.0], J = 7.

F(x) = -sum_i log f(y_i | theta_i(x)). Gradient and observed Hessian are computed with
mpmath.diff; the expected information sum_i J_i' I(theta_i) J_i uses mpmath.diff for
J_i = d theta_i / d x and closed forms for I(theta_i). Each model is evaluated at 40
and 60 digits; all entries must agree within 1e-25 relative to max(1, |value|).
"""

import math
import mpmath as mp

ROOT = "tests/data/reference/"


def make_data_and_point(name):
    n = 24
    xs = [-1.0 + 2.0 * i / 23.0 for i in range(n)]
    if name in ("SG", "SL"):
        ys = [0.4 + 0.9 * xs[i] + 0.6 * math.sin(2.3 * i + 1.1) for i in range(n)]
        J = 8 if name == "SG" else 6
        pt = [0.35, 0.8] + [-0.5 + 0.2 * math.sin(j + 1) for j in range(J)]
    elif name == "GB":
        ys = [math.exp(0.3 + 0.5 * xs[i]) * (1.0 + 0.4 * math.sin(1.7 * i + 0.5)) for i in range(n)]
        J = 7
        pt = [0.3, 0.5] + [-1.0 + 0.15 * math.cos(j + 1) for j in range(J)]
    else:
        raise ValueError("unknown model: " + name)
    return xs, ys, pt


def bspline_knots(lower, upper, dim, degree=3):
    lo = mp.mpf(lower)
    hi = mp.mpf(upper)
    nint = dim - degree
    h = (hi - lo) / nint
    return [lo] * (degree + 1) + [lo + q * h for q in range(1, nint)] + [hi] * (degree + 1)


def bspline_row(u, knots, dim, degree=3):
    m = dim + degree
    b = [mp.mpf(1) if knots[j] <= u < knots[j + 1] else mp.mpf(0) for j in range(m)]
    for p in range(1, degree + 1):
        nb = []
        for j in range(m - p):
            val = mp.mpf(0)
            d1 = knots[j + p] - knots[j]
            if d1 != 0:
                val += (u - knots[j]) / d1 * b[j]
            d2 = knots[j + p + 1] - knots[j + 1]
            if d2 != 0:
                val += (knots[j + p + 1] - u) / d2 * b[j + 1]
            nb.append(val)
        b = nb
    return b


def legendre_row(u, lower, upper, dim):
    lo = mp.mpf(lower)
    hi = mp.mpf(upper)
    w = hi - lo
    t = 2 * (u - lo) / w - 1
    return [mp.sqrt((2 * m + 1) / w) * mp.legendre(m, t) for m in range(dim)]


def model_params(name):
    if name == "SG":
        return "gauss", "bspline", -1.5, 2.5, 8
    if name == "SL":
        return "gauss", "legendre", -1.5, 2.5, 6
    if name == "GB":
        return "gamma", "bspline", 0.2, 4.0, 7
    raise ValueError("unknown model: " + name)


def evaluate_model(name, xs_f, ys_f, pt_f, dps):
    mp.mp.dps = dps
    family, basis_kind, lower_f, upper_f, J = model_params(name)
    xs = [mp.mpf(v) for v in xs_f]
    ys = [mp.mpf(v) for v in ys_f]
    pt = [mp.mpf(v) for v in pt_f]
    N = len(pt)
    n = len(xs)
    lo = mp.mpf(lower_f)
    hi = mp.mpf(upper_f)
    knots = bspline_knots(lower_f, upper_f, J, 3) if basis_kind == "bspline" else None

    def basis_eval(u):
        if basis_kind == "bspline":
            return bspline_row(u, knots, J, 3)
        return legendre_row(u, lower_f, upper_f, J)

    def unit_theta(i, coords):
        eta = coords[0] + coords[1] * xs[i]
        if family == "gauss":
            u = eta
            b = basis_eval(u)
            zeta = mp.fsum(coords[2 + j] * b[j] for j in range(J))
            return eta, mp.exp(zeta), u
        mu = mp.exp(eta)
        u = mu
        b = basis_eval(u)
        zeta = mp.fsum(coords[2 + j] * b[j] for j in range(J))
        return mu, mp.exp(zeta), u

    for i in range(n):
        _, _, u = unit_theta(i, pt)
        assert lo < u < hi, f"{name}: unit {i} has u = {u} outside ({lo}, {hi})"

    half_log_2pi = mp.log(2 * mp.pi) / 2

    def unit_neg_logf(i, coords):
        t0, t1, _ = unit_theta(i, coords)
        y = ys[i]
        if family == "gauss":
            z = (y - t0) / t1
            return mp.log(t1) + half_log_2pi + z * z / 2
        k = 1 / t1
        scale = t0 * t1
        return -((k - 1) * mp.log(y) - y / scale - k * mp.log(scale) - mp.loggamma(k))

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

    I_mat = {(a, b): mp.mpf(0) for a in range(N) for b in range(a + 1)}
    for i in range(n):
        t0, t1, _ = unit_theta(i, pt)
        if family == "gauss":
            i00 = 1 / (t1 * t1)
            i11 = 2 / (t1 * t1)
        else:
            k = 1 / t1
            i00 = k / (t0 * t0)
            i11 = (k ** 4) * (mp.psi(1, k) - 1 / k)

        def th_one(p, a, val, i=i):
            c = list(pt)
            c[a] = val
            return unit_theta(i, c)[p]

        j0 = [mp.diff(lambda v, a=a: th_one(0, a, v), pt[a]) for a in range(N)]
        j1 = [mp.diff(lambda v, a=a: th_one(1, a, v), pt[a]) for a in range(N)]
        for a in range(N):
            for b in range(a + 1):
                I_mat[a, b] += i00 * j0[a] * j0[b] + i11 * j1[a] * j1[b]

    return F_val, g, H, I_mat


def check_and_run(name):
    xs, ys, pt = make_data_and_point(name)
    r40 = evaluate_model(name, xs, ys, pt, 40)
    r60 = evaluate_model(name, xs, ys, pt, 60)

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

    F40, g40, H40, I40 = r40
    F60, g60, H60, I60 = r60
    N = len(pt)
    check_val(F40, F60, "F")
    for a in range(N):
        check_val(g40[a], g60[a], f"g[{a}]")
    for a in range(N):
        for b in range(a + 1):
            check_val(H40[a, b], H60[a, b], f"H[{a},{b}]")
            check_val(I40[a, b], I60[a, b], f"I[{a},{b}]")

    return xs, ys, F60, g60, H60, I60, worst


def main():
    models = ("SG", "SL", "GB")
    rows = []
    drows = []
    for name in models:
        xs, ys, F60, g60, H60, I60, worst = check_and_run(name)
        print(f"{name}: max 40-vs-60 relative disagreement = {mp.nstr(worst, 6)}")
        mp.mp.dps = 60
        N = len(g60)
        rows.append(f"{name},F,-1,-1,{mp.nstr(F60, 25)}")
        for a in range(N):
            rows.append(f"{name},g,{a},-1,{mp.nstr(g60[a], 25)}")
        for a in range(N):
            for b in range(a + 1):
                rows.append(f"{name},H,{a},{b},{mp.nstr(H60[a, b], 25)}")
        for a in range(N):
            for b in range(a + 1):
                rows.append(f"{name},I,{a},{b},{mp.nstr(I60[a, b], 25)}")
        for i, (xi, yi) in enumerate(zip(xs, ys)):
            drows.append(f"{name},{i},{xi.hex()},{yi.hex()}")

    with open(ROOT + "engine_smooth_of_value.csv", "w", newline="\n") as fh:
        fh.write("# tools/reference/engine_smooth_of_value.py: model,quantity,a,b,value\n")
        fh.write("\n".join(rows) + "\n")
    with open(ROOT + "engine_smooth_of_value_data.csv", "w", newline="\n") as fh:
        fh.write("# tools/reference/engine_smooth_of_value.py: model,i,x,y\n")
        fh.write("\n".join(drows) + "\n")
    print("ok")


if __name__ == "__main__":
    main()
