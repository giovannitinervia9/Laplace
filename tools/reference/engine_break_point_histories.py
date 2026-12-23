"""Reference values for the marginal log-density and log order probability of one subject
with random break-points and Gaussian rows, computed directly from the definition with
mpmath at 40 decimal digits.

Usage (from the repository root):  python -I tools/reference/engine_break_point_histories.py

Writes tests/data/reference/engine_break_point_histories.csv (LF line endings, hexadecimal doubles):
    name,kind,K,n,values...
"""

import math
from pathlib import Path
import random

import mpmath as mp

OUT = Path(__file__).resolve().parents[2] / "tests" / "data" / "reference" / "engine_break_point_histories.csv"
SEED = 20261223
DPS = 40


def split_dd(v):
    """Split an mpmath value into (hi, lo) doubles."""
    if v == 0:
        return 0.0, 0.0
    hi = float(v)
    if not math.isfinite(hi):
        return hi, 0.0
    lo = float(v - mp.mpf(hi))
    return hi, lo


def gauss_legendre_rule(m):
    """Compute the m-point Gauss-Legendre rule on [-1, 1] at current mp.mp.dps."""
    x = [mp.mpf(0)] * m
    w = [mp.mpf(0)] * m
    half = m // 2
    tol = mp.mpf("1e-38")

    for i in range(half):
        t = mp.cos(mp.pi * (i + mp.mpf("0.75")) / (m + mp.mpf("0.5")))
        dp = mp.mpf(0)
        for _ in range(40):
            p0 = mp.mpf(1)
            p1 = t
            for k in range(2, m + 1):
                pk = ((2 * k - 1) * t * p1 - (k - 1) * p0) / k
                p0, p1 = p1, pk
            dp = m * (t * p1 - p0) / (t * t - 1)
            step = p1 / dp
            t -= step
            if abs(step) <= tol:
                break
        weight = 2 / ((1 - t * t) * dp * dp)
        x[i] = -t
        x[m - 1 - i] = t
        w[i] = weight
        w[m - 1 - i] = weight

    if m % 2 == 1:
        p0 = mp.mpf(1)
        p1 = mp.mpf(0)
        for k in range(2, m + 1):
            pk = -(k - 1) * p0 / k
            p0, p1 = p1, pk
        dp = m * p0
        x[half] = mp.mpf(0)
        w[half] = 2 / (dp * dp)

    return x, w


def panel_nodes(z_mp, lo, hi, gl_x, gl_w):
    """Build Gauss-Legendre nodes and weights on [lo, hi] cut at distinct z inside (lo, hi)."""
    inner = []
    for zv in z_mp:
        if lo < zv < hi and (not inner or zv != inner[-1]):
            inner.append(zv)
    cuts = [lo] + inner + [hi]
    nodes = []
    weights = []
    for idx in range(len(cuts) - 1):
        a = cuts[idx]
        b = cuts[idx + 1]
        length = b - a
        panels = max(1, int(mp.ceil(length)))
        h = length / panels
        half = h / 2
        for p in range(panels):
            mid = a + (p + mp.mpf("0.5")) * h
            for xs, ws in zip(gl_x, gl_w):
                nodes.append(mid + half * xs)
                weights.append(ws * half)
    return nodes, weights


def chol_logdet_quad(mat_rows, r):
    """Compute log det(A) and r' A^{-1} r using mp.cholesky."""
    n = len(r)
    L = mp.cholesky(mp.matrix(mat_rows))
    logdet = 2 * mp.fsum(mp.log(L[i, i]) for i in range(n))
    w = [mp.mpf(0)] * n
    for i in range(n):
        s = r[i] - mp.fsum(L[i, j] * w[j] for j in range(i))
        w[i] = s / L[i, i]
    quad = mp.fsum(wi * wi for wi in w)
    return logdet, quad


def unpack_sym(packed, p0):
    """Unpack lower-triangular packed covariance into a p0 x p0 list of mp.mpf."""
    mat = [[mp.mpf(0)] * p0 for _ in range(p0)]
    pos = 0
    for i in range(p0):
        for j in range(i + 1):
            val = mp.mpf(packed[pos])
            mat[i][j] = val
            mat[j][i] = val
            pos += 1
    return mat


def prepare_partition(kind, K, mean_d, packed_cov_d):
    """Partition prior into non-psi effects theta and break-points psi, and compute Schur complement."""
    nd = 2 if kind == 2 else 1
    p0 = 2 + (nd + 1) * K
    mu = [mp.mpf(v) for v in mean_d]
    cov = unpack_sym(packed_cov_d, p0)

    theta_idx = [0, 1]
    psi_idx = []
    for k in range(K):
        base = 2 + k * (nd + 1)
        for d in range(nd):
            theta_idx.append(base + d)
        psi_idx.append(base + nd)

    pt = len(theta_idx)
    mu_t = [mu[i] for i in theta_idx]
    mu_p = [mu[i] for i in psi_idx]
    S_tt = [[cov[i][j] for j in theta_idx] for i in theta_idx]
    S_tp = [[cov[i][j] for j in psi_idx] for i in theta_idx]
    S_pp = [[cov[i][j] for j in psi_idx] for i in psi_idx]

    L_pp = mp.cholesky(mp.matrix(S_pp))
    logdet_pp = 2 * mp.fsum(mp.log(L_pp[i, i]) for i in range(K))
    S_pp_inv = mp.matrix(S_pp) ** -1

    # K_gain = S_tp * S_pp^{-1}, shape pt x K
    K_gain = [[mp.fsum(S_tp[i][a] * S_pp_inv[a, b] for a in range(K)) for b in range(K)] for i in range(pt)]
    # C = S_tt - K_gain * S_tp^T, shape pt x pt
    C = [
        [S_tt[i][j] - mp.fsum(K_gain[i][a] * S_tp[j][a] for a in range(K)) for j in range(pt)]
        for i in range(pt)
    ]

    return mu_t, mu_p, S_pp, L_pp, logdet_pp, K_gain, C


def log_integrand(psi_vals, kind, K, z0, z_mp, y_mp, var_mp, mu_t, mu_p, L_pp, logdet_pp, K_gain, C, log_2pi):
    """Evaluate log(N(y | psi) * N(psi)) from the model definition."""
    n = len(z_mp)
    pt = len(mu_t)

    dpsi = [psi_vals[k] - mu_p[k] for k in range(K)]
    u = [mp.mpf(0)] * K
    for i in range(K):
        s = dpsi[i] - mp.fsum(L_pp[i, j] * u[j] for j in range(i))
        u[i] = s / L_pp[i, i]
    quad_p = mp.fsum(ui * ui for ui in u)
    log_p_psi = -mp.mpf("0.5") * (K * log_2pi + logdet_pp + quad_p)

    # Conditional mean E = mu_t + K_gain * dpsi
    E = [mu_t[i] + mp.fsum(K_gain[i][k] * dpsi[k] for k in range(K)) for i in range(pt)]

    # Design matrix X, shape n x pt
    X = []
    for j in range(n):
        row = [mp.mpf(1), z_mp[j] - z0]
        for k in range(K):
            if z_mp[j] > psi_vals[k]:
                if kind == 0:
                    row.append(z_mp[j] - psi_vals[k])
                elif kind == 1:
                    row.append(mp.mpf(1))
                else:
                    row.append(z_mp[j] - psi_vals[k])
                    row.append(mp.mpf(1))
            else:
                if kind == 2:
                    row.append(mp.mpf(0))
                    row.append(mp.mpf(0))
                else:
                    row.append(mp.mpf(0))
        X.append(row)

    # Residual r = y - X E
    r = [y_mp[j] - mp.fsum(X[j][c] * E[c] for c in range(pt)) for j in range(n)]

    # XC = X * C, shape n x pt
    XC = [[mp.fsum(X[j][a] * C[a][b] for a in range(pt)) for b in range(pt)] for j in range(n)]

    # Cov_y = XC * X^T + diag(variance), shape n x n
    Cov_y = [[mp.mpf(0)] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            val = mp.fsum(XC[i][b] * X[j][b] for b in range(pt))
            if i == j:
                val += var_mp[i]
            Cov_y[i][j] = val
            Cov_y[j][i] = val

    logdet_y, quad_y = chol_logdet_quad(Cov_y, r)
    log_p_y = -mp.mpf("0.5") * (n * log_2pi + logdet_y + quad_y)
    return log_p_y + log_p_psi


def integrate_log_density(case, gl_x, gl_w):
    """Integrate the joint density over lo < psi_1 < ... < psi_K < hi by panel Gauss-Legendre."""
    kind = case["kind"]
    K = case["K"]
    z0 = mp.mpf(case["z0"])
    lo = mp.mpf(case["lo"])
    hi = mp.mpf(case["hi"])
    z_mp = [mp.mpf(v) for v in case["z"]]
    y_mp = [mp.mpf(v) for v in case["y"]]
    var_mp = [mp.mpf(v) for v in case["variance"]]
    log_2pi = mp.log(2 * mp.pi)

    mu_t, mu_p, _S_pp, L_pp, logdet_pp, K_gain, C = prepare_partition(
        kind, K, case["mean"], case["covariance"]
    )

    outer_x, outer_w = panel_nodes(z_mp, lo, hi, gl_x, gl_w)
    total = mp.mpf(0)
    if K == 1:
        for x1, w1 in zip(outer_x, outer_w):
            lv = log_integrand(
                [x1], kind, K, z0, z_mp, y_mp, var_mp, mu_t, mu_p, L_pp, logdet_pp, K_gain, C, log_2pi
            )
            total += w1 * mp.exp(lv)
    else:
        for x1, w1 in zip(outer_x, outer_w):
            inner_x, inner_w = panel_nodes(z_mp, x1, hi, gl_x, gl_w)
            inner_sum = mp.mpf(0)
            for x2, w2 in zip(inner_x, inner_w):
                lv = log_integrand(
                    [x1, x2], kind, K, z0, z_mp, y_mp, var_mp, mu_t, mu_p, L_pp, logdet_pp, K_gain, C, log_2pi
                )
                inner_sum += w2 * mp.exp(lv)
            total += w1 * inner_sum
    return mp.log(total)


def log_order_probability(case):
    """Compute log P(lo < psi_1 < ... < psi_K < hi) in closed form at 40 digits."""
    kind = case["kind"]
    K = case["K"]
    lo = mp.mpf(case["lo"])
    hi = mp.mpf(case["hi"])
    _mu_t, mu_p, S_pp, _L_pp, _logdet_pp, _K_gain, _C = prepare_partition(
        kind, K, case["mean"], case["covariance"]
    )
    sqrt2 = mp.sqrt(2)
    if K == 1:
        s = mp.sqrt(S_pp[0][0])
        a = (lo - mu_p[0]) / s
        b = (hi - mu_p[0]) / s
        if a < 0 < b:
            return mp.log1p(-mp.mpf("0.5") * mp.erfc(b / sqrt2) - mp.mpf("0.5") * mp.erfc(-a / sqrt2))
        phi_b = mp.mpf("0.5") * mp.erfc(-b / sqrt2)
        phi_a = mp.mpf("0.5") * mp.erfc(-a / sqrt2)
        return mp.log(phi_b - phi_a)
    u = (mu_p[1] - mu_p[0]) / mp.sqrt(S_pp[0][0] + S_pp[1][1] - 2 * S_pp[0][1])
    if u > 0:
        return mp.log1p(-mp.mpf("0.5") * mp.erfc(u / sqrt2))
    return mp.log(mp.mpf("0.5") * mp.erfc(-u / sqrt2))


def generate_cases():
    """Generate the 9 benchmark cases (3 kinds x 3 configurations) in double precision."""
    rng = random.Random(SEED)
    kinds = [("slope", 0), ("jump", 1), ("slope_and_jump", 2)]
    configs = [("K1_ind", 1, 8, False), ("K1_cor", 1, 8, True), ("K2_cor", 2, 5, True)]

    d_means = [-1.0, 0.9]
    g_means = [1.5, -1.2]
    cases = []

    for kind_name, kind in kinds:
        nd = 2 if kind == 2 else 1
        for cfg_name, K, n, correlated in configs:
            name = f"{kind_name}_{cfg_name}"
            z = sorted(round(rng.uniform(0.0, 10.0), 3) for _ in range(n))
            if cfg_name == "K1_cor":
                z[3] = z[2]
            z0 = round(sum(z) / n, 2)

            psi_means = [5.0] if K == 1 else [3.4, 6.6]
            s_mean = 0.0 if kind == 1 else 0.3
            mean = [1.0, s_mean]
            sd = [0.8, 0.2 if correlated else 0.0]
            for k in range(K):
                if kind == 0:
                    mean.extend([d_means[k], psi_means[k]])
                    sd.extend([0.4, 0.9])
                elif kind == 1:
                    mean.extend([g_means[k], psi_means[k]])
                    sd.extend([0.5, 0.9])
                else:
                    mean.extend([d_means[k], g_means[k], psi_means[k]])
                    sd.extend([0.4, 0.5, 0.9])

            p0 = 2 + (nd + 1) * K
            if correlated:
                A = [[rng.gauss(0.0, 0.7), rng.gauss(0.0, 0.7)] for _ in range(p0)]
                B = [
                    [(1.0 if i == j else 0.0) + A[i][0] * A[j][0] + A[i][1] * A[j][1] for j in range(p0)]
                    for i in range(p0)
                ]
                corr = [
                    [B[i][j] / math.sqrt(B[i][i] * B[j][j]) for j in range(p0)]
                    for i in range(p0)
                ]
            else:
                corr = [[1.0 if i == j else 0.0 for j in range(p0)] for i in range(p0)]

            packed_cov = []
            for i in range(p0):
                for j in range(i + 1):
                    packed_cov.append(sd[i] * corr[i][j] * sd[j])

            variance = [0.25 * (1.0 + 0.5 * (j % 3)) for j in range(n)]
            y = []
            for j in range(n):
                eta = mean[0] + mean[1] * (z[j] - z0)
                for k in range(K):
                    if z[j] > psi_means[k]:
                        if kind == 0:
                            eta += d_means[k] * (z[j] - psi_means[k])
                        elif kind == 1:
                            eta += g_means[k]
                        else:
                            eta += d_means[k] * (z[j] - psi_means[k]) + g_means[k]
                y.append(round(eta + rng.gauss(0.0, math.sqrt(variance[j])), 4))

            lo = min(psi_means) - 9.0 * 0.9
            hi = max(psi_means) + 9.0 * 0.9

            cases.append(
                {
                    "name": name,
                    "kind": kind,
                    "K": K,
                    "n": n,
                    "z0": z0,
                    "lo": lo,
                    "hi": hi,
                    "z": z,
                    "y": y,
                    "variance": variance,
                    "mean": mean,
                    "covariance": packed_cov,
                }
            )
    return cases


def main():
    mp.mp.dps = DPS
    OUT.parent.mkdir(parents=True, exist_ok=True)
    gl14_x, gl14_w = gauss_legendre_rule(14)
    gl20_x, gl20_w = gauss_legendre_rule(20)

    cases = generate_cases()
    rows = []

    for case in cases:
        ld = integrate_log_density(case, gl14_x, gl14_w)
        lp = log_order_probability(case)

        if case["K"] == 1:
            ld20 = integrate_log_density(case, gl20_x, gl20_w)
            diff = abs(ld - ld20)
            print(
                f"{case['name']}: log_density = {mp.nstr(ld, 18)}, "
                f"log_order_prob = {mp.nstr(lp, 18)}, |GL14 - GL20| = {mp.nstr(diff, 4)}",
                flush=True,
            )
        else:
            print(
                f"{case['name']}: log_density = {mp.nstr(ld, 18)}, "
                f"log_order_prob = {mp.nstr(lp, 18)}",
                flush=True,
            )

        ld_hi, ld_lo = split_dd(ld)
        lp_hi, lp_lo = split_dd(lp)

        vals = [case["z0"], case["lo"], case["hi"]]
        vals.extend(case["z"])
        vals.extend(case["y"])
        vals.extend(case["variance"])
        vals.extend(case["mean"])
        vals.extend(case["covariance"])
        vals.extend([ld_hi, ld_lo, lp_hi, lp_lo])

        fields = [case["name"], str(case["kind"]), str(case["K"]), str(case["n"])]
        fields.extend(float(v).hex() for v in vals)
        rows.append(",".join(fields))

    with open(OUT, "w", newline="\n", encoding="utf-8") as f:
        f.write("name,kind,K,n,values...\n")
        for row in rows:
            f.write(row + "\n")
    print(f"{OUT.name}: {len(rows)} rows", flush=True)


if __name__ == "__main__":
    main()
