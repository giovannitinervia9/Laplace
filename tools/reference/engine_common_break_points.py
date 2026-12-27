"""Reference values for the search of common break-points, with mpmath at 40 digits.

Enumerates all admissible break-point combinations on n = 24 units for nine cases covering Gaussian and Poisson laws,
slope, jump and slope-and-jump kinds, K = 1 and K = 2 break-points, and a grouped Gaussian case whose log standard
deviations are fixed by the marginal criterion. Each case is solved in its own worker process (at most 8 processes).

Usage (from the repository root):  python -I tools/reference/engine_common_break_points.py

Writes two files in tests/data/reference/ (LF line endings, hexadecimal doubles):
    engine_common_break_points_data.csv: z,g,y0,y1,y2,y3,y4,c0,c1,y5 (g as an integer)
    engine_common_break_points.csv:      case,quantity,i,j,value
        place:     break-point position psi_k (i = k, j = 0)
        share:     boundary share a_k at the minimum (i = k, j = 0)
        on_value:  1 if psi_k lies on a value of the explanatory variable z, else 0 (i = k, j = 0)
        objective: negative log-likelihood F (with group penalty when grouped) at the minimum (i = 0, j = 0)
        effect:    delta_1..delta_K, gamma_1..gamma_K, or (delta, gamma) for slope_and_jump (i = index, j = 0)
        log_sd:    log standard deviation l for Gaussian cases (i = 0, j = 0)
        log_tau:   log group standard deviation log(tau) for case 7 (i = 0, j = 0)
        criterion: marginal criterion V at the fixed point for case 7 (i = 0, j = 0)
"""

import itertools
import multiprocessing
from pathlib import Path

import mpmath as mp

OUT_DIR = Path(__file__).resolve().parents[2] / "tests" / "data" / "reference"
OUT_DATA = OUT_DIR / "engine_common_break_points_data.csv"
OUT_REF = OUT_DIR / "engine_common_break_points.csv"

mp.mp.dps = 40

N = 24
N_GROUPS = 4
MIN_SIDE = 3
MAX_WORKERS = 8

CASES = (
    # case, law, y_col, kind, K, has_groups
    (0, "gaussian", "y0", "slope", 1, False),
    (1, "gaussian", "y1", "slope", 2, False),
    (2, "poisson", "c0", "slope", 1, False),
    (3, "gaussian", "y2", "jump", 1, False),
    (4, "gaussian", "y3", "jump", 2, False),
    (5, "poisson", "c1", "jump", 1, False),
    (6, "gaussian", "y2", "slope_and_jump", 1, False),
    (7, "gaussian", "y4", "slope", 1, True),
    (8, "gaussian", "y5", "slope", 1, False),
)


def make_data(case8_shifts=None):
    mp.mp.dps = 40
    if case8_shifts is None:
        case8_shifts = {
            mp.mpf("5.5"): mp.mpf("0.35"),
            mp.mpf("5.0"): mp.mpf("0.5"),
        }
    rows = []
    for i in range(N):
        z = mp.mpf((7 * i) % 24) / 2
        g = i % N_GROUPS
        e = mp.mpf(((11 * i + 5) % 23) - 11) / 16
        y0 = 1 + z / 4 + max(mp.mpf(0), z - mp.mpf("5.25")) + e
        y1 = (
            1
            + z / 4
            + max(mp.mpf(0), z - mp.mpf("3.25"))
            - mp.mpf("1.5") * max(mp.mpf(0), z - mp.mpf("7.75"))
            + e / 2
        )
        y2 = 1 + z / 4 + (mp.mpf(2) if z > mp.mpf("6.25") else mp.mpf(0)) + e
        y3 = (
            1
            + z / 4
            + (mp.mpf(2) if z > mp.mpf("3.25") else mp.mpf(0))
            - (mp.mpf("2.5") if z > mp.mpf("7.75") else mp.mpf(0))
            + e
        )
        y4 = y0 + (mp.mpf(g) - mp.mpf("1.5")) / 2
        c0 = max(
            mp.mpf(0),
            mp.floor(
                mp.exp(mp.mpf("0.5") + z / 16 + max(mp.mpf(0), z - mp.mpf("5.25")) / 4)
                + 2 * e
                + mp.mpf("0.5")
            ),
        )
        c1 = max(
            mp.mpf(0),
            mp.floor(
                mp.exp(mp.mpf("0.75") + (mp.mpf("1.25") if z > mp.mpf("6.25") else mp.mpf(0)))
                + 2 * e
                + mp.mpf("0.5")
            ),
        )
        y5 = mp.mpf(float(y0 + case8_shifts.get(z, mp.mpf(0))))
        rows.append(
            {
                "z": z,
                "g": g,
                "y0": y0,
                "y1": y1,
                "y2": y2,
                "y3": y3,
                "y4": y4,
                "c0": c0,
                "c1": c1,
                "y5": y5,
            }
        )
    return rows


def write_data(data):
    lines = ["z,g,y0,y1,y2,y3,y4,c0,c1,y5"]
    for r in data:
        lines.append(
            ",".join(
                (
                    float(r["z"]).hex(),
                    str(r["g"]),
                    float(r["y0"]).hex(),
                    float(r["y1"]).hex(),
                    float(r["y2"]).hex(),
                    float(r["y3"]).hex(),
                    float(r["y4"]).hex(),
                    float(r["c0"]).hex(),
                    float(r["c1"]).hex(),
                    float(r["y5"]).hex(),
                )
            )
        )
    OUT_DATA.write_text("\n".join(lines) + "\n", newline="\n")


def solve_spd(A, b):
    try:
        return mp.cholesky_solve(A, b)
    except ValueError:
        return mp.lu_solve(A, b)


def normal_equations(X, y):
    n = len(X)
    p = len(X[0])
    XtX = mp.matrix(p, p)
    Xty = mp.matrix(p, 1)
    for j in range(p):
        sy = mp.mpf(0)
        for i in range(n):
            sy += X[i][j] * y[i]
        Xty[j, 0] = sy
        for k in range(j, p):
            s = mp.mpf(0)
            for i in range(n):
                s += X[i][j] * X[i][k]
            XtX[j, k] = s
            XtX[k, j] = s
    return XtX, Xty


def fit_gaussian_ls(X, y):
    n = len(X)
    p = len(X[0])
    XtX, Xty = normal_equations(X, y)
    beta = solve_spd(XtX, Xty)
    eta = [sum(X[i][j] * beta[j, 0] for j in range(p)) for i in range(n)]
    rss = sum((y[i] - eta[i]) ** 2 for i in range(n))
    sigma2 = rss / n
    log_sd = mp.log(sigma2) / 2
    obj = (n / mp.mpf(2)) * (mp.log(sigma2) + 1 + mp.log(2 * mp.pi))
    scores = [(y[i] - eta[i]) / sigma2 for i in range(n)]
    return obj, beta, log_sd, scores


def fit_gaussian_groups(X, y, log_sd, log_tau):
    n = len(X)
    p = len(X[0])
    inv_sigma2 = mp.exp(-2 * log_sd)
    inv_tau2 = mp.exp(-2 * log_tau)
    XtX, Xty = normal_equations(X, y)
    H = XtX * inv_sigma2
    for g in range(N_GROUPS):
        H[p - N_GROUPS + g, p - N_GROUPS + g] += inv_tau2
    beta = solve_spd(H, Xty * inv_sigma2)
    eta = [sum(X[i][j] * beta[j, 0] for j in range(p)) for i in range(n)]
    rss = sum((y[i] - eta[i]) ** 2 for i in range(n))
    u_sq = sum(beta[p - N_GROUPS + g, 0] ** 2 for g in range(N_GROUPS))
    log_2pi = mp.log(2 * mp.pi)
    obj = (
        n * log_sd
        + rss * inv_sigma2 / 2
        + n * log_2pi / 2
        + u_sq * inv_tau2 / 2
        + N_GROUPS * log_tau
        + N_GROUPS * log_2pi / 2
    )
    scores = [(y[i] - eta[i]) * inv_sigma2 for i in range(n)]
    return obj, beta, log_sd, scores


def fit_poisson(X, y, log_fact_y):
    n = len(X)
    p = len(X[0])
    beta = [mp.mpf(0)] * p
    beta[0] = mp.log(sum(y) / n)

    def eval_obj(b):
        eta = [sum(X[i][j] * b[j] for j in range(p)) for i in range(n)]
        if any(e > 500 for e in eta):
            return mp.inf, eta, None
        mu = [mp.exp(e) for e in eta]
        val = sum(mu[i] - y[i] * eta[i] + log_fact_y[i] for i in range(n))
        return val, eta, mu

    obj, eta, mu = eval_obj(beta)
    for _ in range(200):
        grad = mp.matrix(p, 1)
        H = mp.matrix(p, p)
        for j in range(p):
            sg = mp.mpf(0)
            for i in range(n):
                sg += X[i][j] * (mu[i] - y[i])
            grad[j, 0] = sg
            for k in range(j, p):
                sh = mp.mpf(0)
                for i in range(n):
                    sh += X[i][j] * X[i][k] * mu[i]
                H[j, k] = sh
                H[k, j] = sh
        step_vec = solve_spd(H, -grad)
        alpha = mp.mpf(1)
        while True:
            beta_new = [beta[j] + alpha * step_vec[j, 0] for j in range(p)]
            obj_new, eta_new, mu_new = eval_obj(beta_new)
            if obj_new <= obj + mp.mpf("1e-33") or alpha < mp.mpf("1e-35"):
                break
            alpha /= 2
        max_change = max(abs(beta_new[j] - beta[j]) for j in range(p))
        beta, obj, eta, mu = beta_new, obj_new, eta_new, mu_new
        if max_change < mp.mpf("1e-30"):
            break
    else:
        raise RuntimeError("Poisson Newton did not converge")

    grad_max = max(abs(sum(X[i][j] * (mu[i] - y[i]) for i in range(n))) for j in range(p))
    assert grad_max < mp.mpf("1e-20"), f"Poisson gradient too large: {grad_max}"
    scores = [y[i] - mu[i] for i in range(n)]
    return obj, mp.matrix(beta), None, scores


def admissible_counts(K):
    if K == 1:
        return [(n1,) for n1 in range(MIN_SIDE, N - MIN_SIDE + 1)]
    if K == 2:
        return [
            (n1, n2)
            for n1 in range(MIN_SIDE, N - 2 * MIN_SIDE + 1)
            for n2 in range(n1 + MIN_SIDE, N - MIN_SIDE + 1)
        ]
    raise ValueError(f"Unsupported K: {K}")


def evaluate_combination(z_col, g_col, z_sorted, y_col, log_fact_y, law, kind, has_groups, combo, theta=None):
    n_tuple, mode_tuple = combo
    K = len(n_tuple)
    X = [[mp.mpf(1), z_col[i]] for i in range(N)]
    col_info = []

    if kind == "slope":
        for k in range(K):
            cut = z_sorted[n_tuple[k] - 1]
            mode = mode_tuple[k]
            col_idx = len(X[0])
            if mode == "on":
                for i in range(N):
                    X[i].append(max(mp.mpf(0), z_col[i] - cut))
                col_info.append(("on", col_idx, cut, None))
            else:
                z_next = z_sorted[n_tuple[k]]
                for i in range(N):
                    right = mp.mpf(1) if z_col[i] > cut else mp.mpf(0)
                    X[i].append(right)
                    X[i].append(z_col[i] * right)
                col_info.append(("inside", col_idx, cut, z_next))
    else:
        for k in range(K):
            z_lo = z_sorted[n_tuple[k] - 1]
            z_hi = z_sorted[n_tuple[k]]
            psi_mid = (z_lo + z_hi) / 2
            col_idx = len(X[0])
            if kind == "jump":
                for i in range(N):
                    X[i].append(mp.mpf(1) if z_col[i] > psi_mid else mp.mpf(0))
                col_info.append(("jump", col_idx, psi_mid, None))
            elif kind == "slope_and_jump":
                for i in range(N):
                    X[i].append(max(mp.mpf(0), z_col[i] - psi_mid))
                    X[i].append(mp.mpf(1) if z_col[i] > psi_mid else mp.mpf(0))
                col_info.append(("slope_and_jump", col_idx, psi_mid, None))
            else:
                raise ValueError(f"Unknown kind: {kind}")

    if has_groups:
        for i in range(N):
            for grp in range(N_GROUPS):
                X[i].append(mp.mpf(1) if g_col[i] == grp else mp.mpf(0))

    if law == "gaussian":
        if has_groups:
            obj, beta, log_sd, scores = fit_gaussian_groups(X, y_col, theta[0], theta[1])
        else:
            obj, beta, log_sd, scores = fit_gaussian_ls(X, y_col)
    else:
        obj, beta, log_sd, scores = fit_poisson(X, y_col, log_fact_y)

    places = []
    effects = []
    on_values = []

    if kind == "slope":
        for mode, col_idx, cut, z_next in col_info:
            if mode == "on":
                places.append(cut)
                effects.append(beta[col_idx, 0])
                on_values.append(1)
            else:
                alpha_k = beta[col_idx, 0]
                delta_k = beta[col_idx + 1, 0]
                if delta_k == 0:
                    return None
                psi_k = -alpha_k / delta_k
                if not (cut < psi_k < z_next):
                    return None
                places.append(psi_k)
                effects.append(delta_k)
                on_values.append(0)
    else:
        for mode, col_idx, psi_mid, _ in col_info:
            places.append(psi_mid)
            on_values.append(0)
            if mode == "jump":
                effects.append(beta[col_idx, 0])
            else:
                effects.append(beta[col_idx, 0])
                effects.append(beta[col_idx + 1, 0])

    shares = []
    for k in range(K):
        if on_values[k] == 1:
            v = places[k]
            s_right = sum(scores[i] for i in range(N) if z_col[i] > v)
            s_at = sum(scores[i] for i in range(N) if z_col[i] == v)
            shares.append(-s_right / s_at if s_at != 0 else mp.nan)
        else:
            shares.append(mp.mpf(0))

    return {
        "combo": combo,
        "objective": obj,
        "places": places,
        "shares": shares,
        "on_values": on_values,
        "effects": effects,
        "log_sd": log_sd,
    }


def search_all(z_col, g_col, z_sorted, y_col, log_fact_y, law, kind, K, has_groups, theta=None):
    counts = admissible_counts(K)
    if kind == "slope":
        modes = list(itertools.product(("on", "inside"), repeat=K))
        combos = [(nt, mt) for nt in counts for mt in modes]
    else:
        combos = [(nt, None) for nt in counts]

    results = []
    for combo in combos:
        res = evaluate_combination(
            z_col, g_col, z_sorted, y_col, log_fact_y, law, kind, has_groups, combo, theta
        )
        if res is not None:
            results.append(res)

    results.sort(key=lambda item: item["objective"])
    assert len(results) >= 2, "Fewer than two admissible combinations counted"
    gap = results[1]["objective"] - results[0]["objective"]
    return results[0], gap


def build_v_design(z_col, g_col, psi, delta, share):
    X = []
    for i in range(N):
        z = z_col[i]
        h_val = max(mp.mpf(0), z - psi)
        w_val = -delta * ((mp.mpf(1) if z > psi else mp.mpf(0)) + (share if z == psi else mp.mpf(0)))
        row = [mp.mpf(1), z, h_val, w_val]
        for grp in range(N_GROUPS):
            row.append(mp.mpf(1) if g_col[i] == grp else mp.mpf(0))
        X.append(row)
    return X


def eval_V(log_sd, log_tau, X, XtX, Xty, y_col):
    n = len(X)
    p = len(X[0])
    inv_sigma2 = mp.exp(-2 * log_sd)
    inv_tau2 = mp.exp(-2 * log_tau)
    H = XtX * inv_sigma2
    for g in range(N_GROUPS):
        H[p - N_GROUPS + g, p - N_GROUPS + g] += inv_tau2
    L = mp.cholesky(H)
    log_det_H = 2 * sum(mp.log(L[j, j]) for j in range(p))
    x_hat = solve_spd(H, Xty * inv_sigma2)
    eta = [sum(X[i][j] * x_hat[j, 0] for j in range(p)) for i in range(n)]
    rss = sum((y_col[i] - eta[i]) ** 2 for i in range(n))
    u_sq = sum(x_hat[p - N_GROUPS + g, 0] ** 2 for g in range(N_GROUPS))
    log_2pi = mp.log(2 * mp.pi)
    f_min = (
        n * log_sd
        + rss * inv_sigma2 / 2
        + n * log_2pi / 2
        + u_sq * inv_tau2 / 2
        + N_GROUPS * log_tau
        + N_GROUPS * log_2pi / 2
    )
    v_val = f_min + log_det_H / 2 - (p / mp.mpf(2)) * log_2pi
    return v_val, x_hat


def minimize_V(theta_init, X, y_col):
    XtX, Xty = normal_equations(X, y_col)
    h = mp.mpf("1e-12")
    t0, t1 = theta_init

    def v_only(a0, a1):
        val, _ = eval_V(a0, a1, X, XtX, Xty, y_col)
        return val

    v_cur = v_only(t0, t1)
    for _ in range(100):
        vp0 = v_only(t0 + h, t1)
        vm0 = v_only(t0 - h, t1)
        v0p = v_only(t0, t1 + h)
        v0m = v_only(t0, t1 - h)
        vpp = v_only(t0 + h, t1 + h)
        vpm = v_only(t0 + h, t1 - h)
        vmp = v_only(t0 - h, t1 + h)
        vmm = v_only(t0 - h, t1 - h)

        g0 = (vp0 - vm0) / (2 * h)
        g1 = (v0p - v0m) / (2 * h)
        if max(abs(g0), abs(g1)) < mp.mpf("1e-20"):
            break

        h00 = (vp0 - 2 * v_cur + vm0) / (h * h)
        h11 = (v0p - 2 * v_cur + v0m) / (h * h)
        h01 = (vpp - vpm - vmp + vmm) / (4 * h * h)

        det = h00 * h11 - h01 * h01
        if h00 > 0 and det > 0:
            d0 = -(h11 * g0 - h01 * g1) / det
            d1 = -(-h01 * g0 + h00 * g1) / det
        else:
            lam = abs(min(h00, h11)) + abs(h01) + mp.mpf("1e-2")
            h00_s = h00 + lam
            h11_s = h11 + lam
            det_s = h00_s * h11_s - h01 * h01
            d0 = -(h11_s * g0 - h01 * g1) / det_s
            d1 = -(-h01 * g0 + h00_s * g1) / det_s

        alpha = mp.mpf(1)
        while True:
            nt0 = t0 + alpha * d0
            nt1 = t1 + alpha * d1
            v_new = v_only(nt0, nt1)
            if v_new <= v_cur or alpha < mp.mpf("1e-35"):
                break
            alpha /= 2

        t0, t1, v_cur = nt0, nt1, v_new
    else:
        raise RuntimeError("Newton on V did not converge")

    return (t0, t1), v_cur


def solve_case(args):
    mp.mp.dps = 40
    spec, data = args
    case_id, law, y_name, kind, K, has_groups = spec
    z_col = [r["z"] for r in data]
    g_col = [r["g"] for r in data]
    y_col = [r[y_name] for r in data]
    z_sorted = sorted(z_col)
    log_fact_y = [mp.loggamma(y + 1) for y in y_col] if law == "poisson" else None

    if not has_groups:
        best, gap = search_all(z_col, g_col, z_sorted, y_col, log_fact_y, law, kind, K, False)
        assert gap >= mp.mpf("1e-6"), f"case {case_id}: gap {gap} < 1e-6"
        for k in range(K):
            if best["on_values"][k] == 1:
                assert 0 <= best["shares"][k] <= 1, f"case {case_id}: share {best['shares'][k]} out of [0, 1]"
        best["case_id"] = case_id
        best["kind"] = kind
        best["gap"] = gap
        best["log_tau"] = None
        best["criterion"] = None
        return best

    theta = (mp.log(mp.mpf("0.5")), mp.log(mp.mpf("0.5")))
    best_combo = None
    for rnd in range(100):
        if rnd < 3:
            best, _ = search_all(z_col, g_col, z_sorted, y_col, log_fact_y, law, kind, K, True, theta)
            best_combo = best["combo"]
        else:
            best = evaluate_combination(
                z_col, g_col, z_sorted, y_col, log_fact_y, law, kind, True, best_combo, theta
            )
            if best is None:
                best, _ = search_all(z_col, g_col, z_sorted, y_col, log_fact_y, law, kind, K, True, theta)
                best_combo = best["combo"]
        X_v = build_v_design(z_col, g_col, best["places"][0], best["effects"][0], best["shares"][0])
        theta_new, _ = minimize_V(theta, X_v, y_col)
        diff = max(abs(theta_new[0] - theta[0]), abs(theta_new[1] - theta[1]))
        theta = theta_new
        if diff < mp.mpf("1e-18"):
            break
    else:
        raise RuntimeError(f"case {case_id}: fixed-point iteration did not converge")

    best, gap = search_all(z_col, g_col, z_sorted, y_col, log_fact_y, law, kind, K, True, theta)
    assert gap >= mp.mpf("1e-6"), f"case {case_id}: gap {gap} < 1e-6"
    if best["on_values"][0] == 1:
        assert 0 <= best["shares"][0] <= 1, f"case {case_id}: share {best['shares'][0]} out of [0, 1]"
    X_v = build_v_design(z_col, g_col, best["places"][0], best["effects"][0], best["shares"][0])
    XtX_v, Xty_v = normal_equations(X_v, y_col)
    v_val, x_hat = eval_V(theta[0], theta[1], X_v, XtX_v, Xty_v, y_col)
    g1_val = x_hat[3, 0]
    assert abs(g1_val) < mp.mpf("1e-15"), f"case {case_id}: |g_1| = {abs(g1_val)} >= 1e-15"

    best["case_id"] = case_id
    best["kind"] = kind
    best["gap"] = gap
    best["log_sd"] = theta[0]
    best["log_tau"] = theta[1]
    best["criterion"] = v_val
    return best


def find_case8_adjustment(want_on):
    z_candidates = [mp.mpf(k) / 2 for k in range(8, 15)]  # 4.0 .. 7.0
    step_multiples = [mp.mpf(m) / 16 for m in (2, -2, 4, -4, 6, -6, 8, -8, 10, -10, 12, -12, 16, -16)]
    spec8 = CASES[8]

    for z_val in z_candidates:
        for dy in step_multiples:
            shifts = {z_val: dy}
            cand_data = make_data(shifts)
            try:
                res = solve_case((spec8, cand_data))
            except AssertionError:
                continue
            if (res["on_values"][0] == 1) == want_on:
                return cand_data, res

    for idx_a, z_a in enumerate(z_candidates):
        for z_b in z_candidates[idx_a + 1 :]:
            for dy_a in step_multiples[:8]:
                for dy_b in step_multiples[:8]:
                    shifts = {z_a: dy_a, z_b: dy_b}
                    cand_data = make_data(shifts)
                    try:
                        res = solve_case((spec8, cand_data))
                    except AssertionError:
                        continue
                    if (res["on_values"][0] == 1) == want_on:
                        return cand_data, res

    raise RuntimeError("Could not find a case 8 adjustment producing both on-value and inside slope cases")


def format_result_rows(res):
    cid = res["case_id"]
    rows = []
    for k, val in enumerate(res["places"]):
        rows.append((cid, 0, k, 0, val))
    for k, val in enumerate(res["shares"]):
        rows.append((cid, 1, k, 0, val))
    for k, val in enumerate(res["on_values"]):
        rows.append((cid, 2, k, 0, mp.mpf(val)))
    rows.append((cid, 3, 0, 0, res["objective"]))
    for k, val in enumerate(res["effects"]):
        rows.append((cid, 4, k, 0, val))
    if res["log_sd"] is not None:
        rows.append((cid, 5, 0, 0, res["log_sd"]))
    if res["log_tau"] is not None:
        rows.append((cid, 6, 0, 0, res["log_tau"]))
    if res["criterion"] is not None:
        rows.append((cid, 7, 0, 0, res["criterion"]))
    return rows


def print_case_summary(res):
    places_s = "[" + ", ".join(mp.nstr(v, 10) for v in res["places"]) + "]"
    shares_s = "[" + ", ".join(mp.nstr(v, 10) for v in res["shares"]) + "]"
    on_s = "[" + ", ".join(str(v) for v in res["on_values"]) + "]"
    eff_s = "[" + ", ".join(mp.nstr(v, 10) for v in res["effects"]) + "]"
    log_sd_s = mp.nstr(res["log_sd"], 10) if res["log_sd"] is not None else "-"
    log_tau_s = mp.nstr(res["log_tau"], 10) if res["log_tau"] is not None else "-"
    crit_s = mp.nstr(res["criterion"], 10) if res["criterion"] is not None else "-"
    print(
        f"case {res['case_id']}: place={places_s} share={shares_s} on={on_s} "
        f"objective={mp.nstr(res['objective'], 10)} effect={eff_s} "
        f"log_sd={log_sd_s} log_tau={log_tau_s} criterion={crit_s} "
        f"gap={mp.nstr(res['gap'], 10)}"
    )


def main():
    mp.mp.dps = 40
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = make_data()

    with multiprocessing.Pool(processes=min(MAX_WORKERS, len(CASES))) as pool:
        results = pool.map(solve_case, [(spec, data) for spec in CASES])

    slope_results = [r for r in results if r["kind"] == "slope"]
    on_cases = [r["case_id"] for r in slope_results if any(v == 1 for v in r["on_values"])]
    inside_cases = [r["case_id"] for r in slope_results if any(v == 0 for v in r["on_values"])]

    if not on_cases or not inside_cases:
        want_on = len(on_cases) == 0
        data, res8 = find_case8_adjustment(want_on)
        results[8] = res8
        slope_results = [r for r in results if r["kind"] == "slope"]
        on_cases = [r["case_id"] for r in slope_results if any(v == 1 for v in r["on_values"])]
        inside_cases = [r["case_id"] for r in slope_results if any(v == 0 for v in r["on_values"])]

    assert on_cases and inside_cases, "Slope cases must include both on-value and inside positions"

    write_data(data)

    lines = ["case,quantity,i,j,value"]
    for res in results:
        print_case_summary(res)
        for cid, quantity, i, j, val in format_result_rows(res):
            lines.append(f"{cid},{quantity},{i},{j},{float(val).hex()}")

    print(f"slope positions on a value of z: cases {on_cases}; inside an interval: cases {inside_cases}")
    OUT_REF.write_text("\n".join(lines) + "\n", newline="\n")


if __name__ == "__main__":
    main()
