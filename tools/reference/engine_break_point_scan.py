"""Reference values for the scan of the places of a break-point, with mpmath at 50 digits.

Evaluates the penalized negative log-likelihood F(b, delta) and its expected-information counterpart E(b, delta) on
n = 24 units for nine cases covering Gaussian and Poisson laws, observed and expected second derivatives, slope, jump
and slope-and-jump candidates, random effects (one and two crossed groupings), observation weights, a held
coefficient, a change in log sigma, and a two-column design with the explanatory variable x. All first and second
partial derivatives are computed with mpmath.diff directly from F and E.

Usage (from the repository root):  python -I tools/reference/engine_break_point_scan.py

Writes two files in tests/data/reference/ (LF line endings, hexadecimal doubles):
    engine_break_point_scan_data.csv: z,x,g,h,w,y_gauss,y_count (g and h as integers)
    engine_break_point_scan.csv:      case,quantity,i,j,value
        quantity 0: score U_i (j = 0)
        quantity 1: covariance J_ij (i >= j)
        quantity 2: fall of place i (j = 0)
        quantity 3: fall of pair i < j
        quantity 4: curve bound (i = j = 0; cases 0, 3, 4, 7, 8)
"""

from pathlib import Path

import mpmath as mp

OUT_DIR = Path(__file__).resolve().parents[2] / "tests" / "data" / "reference"
OUT_DATA = OUT_DIR / "engine_break_point_scan_data.csv"
OUT_SCAN = OUT_DIR / "engine_break_point_scan.csv"

mp.mp.dps = 50

N = 24
PLACES = (mp.mpf("1.5"), mp.mpf("3.0"), mp.mpf("4.125"), mp.mpf("5.0"), mp.mpf("6.75"))
TAU = mp.mpf(3) / 4
KAPPA = mp.mpf(1) / 2

POINT_GAUSS = {
    "b0": mp.mpf(1) / 2,
    "b1": mp.mpf(1) / 4,
    "b2": mp.mpf(3) / 8,
    "c0": mp.mpf(1) / 4,
    "u": (mp.mpf(1) / 2, -mp.mpf(1) / 4, mp.mpf(1) / 8, -mp.mpf(3) / 8),
}

POINT_POISSON = {
    "b0": mp.mpf(3) / 4,
    "b1": mp.mpf(1) / 8,
    "b2": -mp.mpf(1) / 4,
    "u": (mp.mpf(1) / 4, -mp.mpf(1) / 8, mp.mpf(1) / 16, -mp.mpf(1) / 4),
    "v": (mp.mpf(1) / 4, -mp.mpf(1) / 8, mp.mpf(1) / 16),
}

# near the optimum, where the observed second derivatives of the coefficients are positive definite
POINT_GAUSS_OBSERVED = {
    "b0": mp.mpf(9) / 16,
    "b1": mp.mpf(11) / 32,
    "b2": mp.mpf(15) / 32,
    "c0": -mp.mpf(3) / 4,
    "u": (mp.mpf(0), mp.mpf(1) / 32, -mp.mpf(1) / 8, mp.mpf(1) / 16),
}

CASES = (
    # case, law, M, kind, has_u, has_v, weighted, held, change_in, design
    (0, "gaussian", "expected", "slope", True, False, False, (), "mean", "1"),
    (1, "gaussian", "expected", "jump", True, False, False, (), "mean", "1"),
    (2, "gaussian", "expected", "slope_and_jump", True, False, False, (), "mean", "1"),
    (3, "gaussian", "observed", "slope", True, False, False, (), "mean", "1"),
    (4, "gaussian", "expected", "slope", True, False, False, (), "log_sigma", "1"),
    (5, "gaussian", "expected", "slope", True, False, False, (), "mean", "1_and_x"),
    (6, "poisson", "observed", "jump", True, True, True, (), "mean", "1"),
    (7, "poisson", "expected", "slope", True, False, True, ("b2",), "mean", "1"),
    (8, "poisson", "expected", "slope", False, False, False, (), "mean", "1"),
)


def make_data():
    rows = []
    for i in range(N):
        z = mp.mpf(((7 * i) % 24) // 2) * mp.mpf(3) / 4
        x = mp.mpf((5 * i + 3) % 24) / 8 - mp.mpf(3) / 2
        g = i % 4
        h = (i // 4) % 3
        w = 1 + mp.mpf(i % 3) / 2
        y_gauss = 1 + z / 4 + x / 2 + mp.mpf((11 * i) % 7) / 4 - mp.mpf(3) / 4
        y_count = mp.mpf((5 * i) % 7 + (2 if z > 4 else 0))
        rows.append({"z": z, "x": x, "g": g, "h": h, "w": w, "y_gauss": y_gauss, "y_count": y_count})
    return rows


def write_data(data):
    lines = ["z,x,g,h,w,y_gauss,y_count"]
    for r in data:
        lines.append(
            ",".join(
                (
                    float(r["z"]).hex(),
                    float(r["x"]).hex(),
                    str(r["g"]),
                    str(r["h"]),
                    float(r["w"]).hex(),
                    float(r["y_gauss"]).hex(),
                    float(r["y_count"]).hex(),
                )
            )
        )
    OUT_DATA.write_text("\n".join(lines) + "\n", newline="\n")


def candidate_matrix(data, kind, design):
    design_cols = [[mp.mpf(1) for _ in range(N)]]
    if design == "1_and_x":
        design_cols.append([r["x"] for r in data])
    cols = []
    for c in PLACES:
        base = []
        if kind in ("slope", "slope_and_jump"):
            base.append([max(mp.mpf(0), r["z"] - c) for r in data])
        if kind in ("jump", "slope_and_jump"):
            base.append([mp.mpf(1) if r["z"] > c else mp.mpf(0) for r in data])
        for bcol in base:
            for dcol in design_cols:
                cols.append([bcol[i] * dcol[i] for i in range(N)])
    p = len(cols) // len(PLACES)
    X = [[cols[k][i] for k in range(len(cols))] for i in range(N)]
    return X, p


def gradient(func, x0):
    n = len(x0)
    g = mp.matrix(n, 1)
    for i in range(n):
        def f1(s, i=i):
            v = list(x0)
            v[i] = s
            return func(v)

        g[i, 0] = mp.diff(f1, x0[i])
    return g


def hessian(func, x0):
    n = len(x0)
    H = mp.matrix(n, n)
    for i in range(n):
        def f1(s, i=i):
            v = list(x0)
            v[i] = s
            return func(v)

        H[i, i] = mp.diff(f1, x0[i], 2)
        for j in range(i + 1, n):
            def f2(s, t, i=i, j=j):
                v = list(x0)
                v[i] = s
                v[j] = t
                return func(v)

            val = mp.diff(lambda s: mp.diff(lambda t: f2(s, t), x0[j]), x0[i])
            H[i, j] = val
            H[j, i] = val
    return H


def block_fall(U, J, indices):
    u_sub = mp.matrix([U[r, 0] for r in indices])
    j_sub = mp.matrix([[J[r, s] for s in indices] for r in indices])
    sol = mp.lu_solve(j_sub, u_sub)
    return sum(u_sub[k, 0] * sol[k, 0] for k in range(len(indices))) / 2


def run_case(data, spec):
    case_id, law, m_kind, kind, has_u, has_v, weighted, held, change_in, design = spec
    pt = POINT_POISSON
    if law == "gaussian":
        pt = POINT_GAUSS if m_kind == "expected" else POINT_GAUSS_OBSERVED
    X, p = candidate_matrix(data, kind, design)
    n_d = len(PLACES) * p

    all_b = [("b0", pt["b0"]), ("b1", pt["b1"]), ("b2", pt["b2"])]
    if law == "gaussian":
        all_b.append(("c0", pt["c0"]))
    if has_u:
        for k in range(4):
            all_b.append((f"u{k}", pt["u"][k]))
    if has_v:
        for k in range(3):
            all_b.append((f"v{k}", pt["v"][k]))

    held_set = set(held)
    free_names = [name for name, _ in all_b if name not in held_set]
    b_free_0 = [val for name, val in all_b if name not in held_set]
    b_fixed = {name: val for name, val in all_b if name in held_set}
    n_b = len(free_names)
    theta0 = b_free_0 + [mp.mpf(0)] * n_d

    z_col = [r["z"] for r in data]
    x_col = [r["x"] for r in data]
    g_col = [r["g"] for r in data]
    h_col = [r["h"] for r in data]
    w_col = [r["w"] if weighted else mp.mpf(1) for r in data]
    y_col = [r["y_gauss"] if law == "gaussian" else r["y_count"] for r in data]

    def unpack(theta):
        vals = dict(b_fixed)
        for idx, name in enumerate(free_names):
            vals[name] = theta[idx]
        b0, b1, b2 = vals["b0"], vals["b1"], vals["b2"]
        c0 = vals["c0"] if law == "gaussian" else None
        u = [vals[f"u{k}"] for k in range(4)] if has_u else None
        v = [vals[f"v{k}"] for k in range(3)] if has_v else None
        return b0, b1, b2, c0, u, v, theta[n_b:]

    b0_0, b1_0, b2_0, c0_0, u_0, v_0, _ = unpack(theta0)
    eta0 = []
    for i in range(N):
        e = b0_0 + b1_0 * z_col[i] + b2_0 * x_col[i]
        if has_u:
            e += u_0[g_col[i]]
        if has_v:
            e += v_0[h_col[i]]
        eta0.append(e)
    exp_2lsig0 = mp.exp(2 * c0_0) if law == "gaussian" else None
    exp_eta0 = [mp.exp(e) for e in eta0] if law == "poisson" else None

    inv_2tau2 = 1 / (2 * TAU * TAU)
    inv_2kappa2 = 1 / (2 * KAPPA * KAPPA)

    def objective(theta, expected):
        b0, b1, b2, c0, u, v, delta = unpack(theta)
        total = mp.mpf(0)
        for i in range(N):
            shift = sum(delta[k] * X[i][k] for k in range(n_d))
            eta = b0 + b1 * z_col[i] + b2 * x_col[i]
            if has_u:
                eta += u[g_col[i]]
            if has_v:
                eta += v[h_col[i]]
            if change_in == "mean":
                eta += shift
            if law == "gaussian":
                lsig = c0 + (shift if change_in == "log_sigma" else mp.mpf(0))
                denom = 2 * mp.exp(2 * lsig)
                if expected:
                    nll = lsig + ((eta0[i] - eta) ** 2 + exp_2lsig0) / denom
                else:
                    nll = lsig + (y_col[i] - eta) ** 2 / denom
            else:
                if expected:
                    nll = mp.exp(eta) - exp_eta0[i] * eta
                else:
                    nll = mp.exp(eta) - y_col[i] * eta
            total += w_col[i] * nll
        if has_u:
            total += sum(uk * uk for uk in u) * inv_2tau2
        if has_v:
            total += sum(vk * vk for vk in v) * inv_2kappa2
        return total

    G = gradient(lambda th: objective(th, False), theta0)
    M = hessian(lambda th: objective(th, m_kind == "expected"), theta0)

    G_b = mp.matrix([G[i, 0] for i in range(n_b)])
    G_d = mp.matrix([G[n_b + i, 0] for i in range(n_d)])
    M_bb = mp.matrix([[M[i, j] for j in range(n_b)] for i in range(n_b)])
    M_bd = mp.matrix([[M[i, n_b + j] for j in range(n_d)] for i in range(n_b)])
    M_db = mp.matrix([[M[n_b + i, j] for j in range(n_b)] for i in range(n_d)])
    M_dd = mp.matrix([[M[n_b + i, n_b + j] for j in range(n_d)] for i in range(n_d)])

    assert min(mp.eigsy((M_bb + M_bb.T) / 2, eigvals_only=True)) > 0, f"case {case_id}: M_bb is not positive definite"
    M_bb_inv = M_bb ** -1
    U = -G_d + M_db * (M_bb_inv * G_b)
    J = M_dd - M_db * (M_bb_inv * M_bd)

    for i in range(n_d):
        for j in range(i + 1, n_d):
            scale = max(abs(J[i, j]), abs(J[j, i]), mp.sqrt(abs(J[i, i] * J[j, j])))
            assert abs(J[i, j] - J[j, i]) <= mp.mpf("1e-20") * scale, (
                f"case {case_id}: J not symmetric at ({i}, {j})"
            )

    n_places = len(PLACES)
    place_falls = []
    for c in range(n_places):
        idx = [c * p + k for k in range(p)]
        if m_kind == "expected":
            j_cc = mp.matrix([[J[r, s] for s in idx] for r in idx])
            assert mp.det(j_cc) > 0, f"case {case_id}: non-positive det(J_cc) at place {c}"
        place_falls.append(block_fall(U, J, idx))

    pair_falls = []
    for c1 in range(n_places):
        for c2 in range(c1 + 1, n_places):
            idx = [c1 * p + k for k in range(p)] + [c2 * p + k for k in range(p)]
            pair_falls.append((c1, c2, block_fall(U, J, idx)))

    bound = None
    max_t = None
    if kind == "slope" and p == 1:
        t_vals = [U[c, 0] / mp.sqrt(J[c, c]) for c in range(n_places)]
        max_t = max(abs(t) for t in t_vals)
        length = mp.mpf(0)
        for c in range(n_places - 1):
            r = J[c, c + 1] / mp.sqrt(J[c, c] * J[c + 1, c + 1])
            length += mp.acos(min(r, mp.mpf(1)))  # above 1 when the observed J is not positive definite
        bound = min(mp.mpf(1), mp.erfc(max_t / mp.sqrt(2)) + (length / mp.pi) * mp.exp(-(max_t ** 2) / 2))

    min_eig = min(mp.eigsy((J + J.T) / 2, eigvals_only=True))

    rows = []
    for i in range(n_d):
        rows.append((case_id, 0, i, 0, U[i, 0]))
    for i in range(n_d):
        for j in range(i + 1):
            rows.append((case_id, 1, i, j, J[i, j]))
    for c, val in enumerate(place_falls):
        rows.append((case_id, 2, c, 0, val))
    for c1, c2, val in pair_falls:
        rows.append((case_id, 3, c1, c2, val))
    if bound is not None:
        rows.append((case_id, 4, 0, 0, bound))

    stat = max_t if max_t is not None else max(place_falls)
    bound_str = mp.nstr(bound, 10) if bound is not None else "-"
    print(case_id, mp.nstr(stat, 10), bound_str, mp.nstr(min_eig, 10))
    return rows


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = make_data()
    write_data(data)
    lines = ["case,quantity,i,j,value"]
    for spec in CASES:
        for case_id, quantity, i, j, val in run_case(data, spec):
            lines.append(f"{case_id},{quantity},{i},{j},{float(val).hex()}")
    OUT_SCAN.write_text("\n".join(lines) + "\n", newline="\n")


main()
