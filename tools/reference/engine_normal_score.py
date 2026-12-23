"""Reference values of the Laplace marginal criterion V(u), its gradient g, its Hessian H,
the exact quadrature value Vexact, and the posterior score modes zhat for Poisson GLMMs
with heterogeneous normal-score random effects.

Usage (from the repository root):  python -I tools/reference/engine_normal_score.py

File tests/data/reference/engine_normal_score.csv:
    case,dataset,field,values...
all values in hexadecimal doubles.
"""
import math
import multiprocessing
from pathlib import Path

import mpmath
import numpy as np
from scipy import stats

OUT = Path(__file__).resolve().parents[2] / "tests" / "data" / "reference" / "engine_normal_score.csv"

X_GROUP = (-1.0, -0.6, -0.2, 0.2, 0.6, 1.0)
TRUE_SCORES = {
    "centre": ((0.3, -0.5), (-1.2, 0.8), (1.5, 1.1), (-0.4, -1.7)),
    "tail": ((6.0, 5.5), (-5.5, 6.5), (7.5, -5.0), (-6.5, 7.8)),
}
CASES = {
    "gaussian_gamma": (math.log(0.2), 0.0, math.log(0.1), 0.3, 3.0),
    "gamma_student": (math.log(0.8), math.log(0.2), math.log(0.1), math.log(20.0), -0.3, 3.0),
}


def unpack_params(case, u):
    if case == "gaussian_gamma":
        sigma = mpmath.exp(u[0])
        mu = mpmath.exp(u[1])
        phi = mpmath.exp(u[2])
        eta = u[3]
        b0 = u[4]
        return ("gaussian1", (sigma,)), ("gamma1", (mu, phi)), eta, b0
    if case == "gamma_student":
        mu = mpmath.exp(u[0])
        phi = mpmath.exp(u[1])
        sigma = mpmath.exp(u[2])
        nu = mpmath.exp(u[3])
        eta = u[4]
        b0 = u[5]
        return ("gamma1", (mu, phi)), ("student_t1", (sigma, nu)), eta, b0
    raise ValueError(f"Unknown case: {case}")


def scipy_quantile(law, params_f, z_f):
    if law == "gaussian1":
        (sigma,) = params_f
        return float(sigma * z_f)
    if law == "gamma1":
        mu, phi = params_f
        d = stats.gamma(a=1.0 / phi, scale=mu * phi)
    elif law == "student_t1":
        sigma, nu = params_f
        d = stats.t(df=nu, loc=0.0, scale=sigma)
    else:
        raise ValueError(f"Unknown law: {law}")
    if z_f > 0.0:
        return float(d.isf(stats.norm.sf(z_f)))
    return float(d.ppf(stats.norm.cdf(z_f)))


def generate_y(case, dataset):
    u_f = CASES[case]
    if case == "gaussian_gamma":
        m1 = ("gaussian1", (math.exp(u_f[0]),))
        m2 = ("gamma1", (math.exp(u_f[1]), math.exp(u_f[2])))
        b0 = u_f[4]
    else:
        m1 = ("gamma1", (math.exp(u_f[0]), math.exp(u_f[1])))
        m2 = ("student_t1", (math.exp(u_f[2]), math.exp(u_f[3])))
        b0 = u_f[5]
    y = []
    for z1, z2 in TRUE_SCORES[dataset]:
        e1 = scipy_quantile(m1[0], m1[1], z1)
        e2 = scipy_quantile(m2[0], m2[1], z2)
        for x in X_GROUP:
            y.append(float(round(math.exp(b0 + e1 + e2 * x))))
    return y


def mp_log_Phi_tail(z):
    sqrt2 = mpmath.sqrt(2)
    if z <= 0:
        return mpmath.log(mpmath.erfc(-z / sqrt2) / 2), False
    return mpmath.log(mpmath.erfc(z / sqrt2) / 2), True


def mp_quantile_and_derivs(law, params, z, hint):
    if law == "gaussian1":
        (sigma,) = params
        return sigma * z, sigma, mpmath.mpf(0)

    target, upper = mp_log_Phi_tail(z)
    tol = mpmath.mpf("1e-45")

    if law == "gamma1":
        mu, phi = params
        k = mpmath.mpf(1) / phi
        scale = mu * phi
        if hint is None or hint <= 0:
            e0 = scipy_quantile("gamma1", (float(mu), float(phi)), float(z))
            t = mpmath.log(mpmath.mpf(e0))
        else:
            t = mpmath.log(hint)
        for _ in range(100):
            e = mpmath.exp(t)
            x = e / scale
            if upper:
                tail = mpmath.gammainc(k, x, mpmath.inf, regularized=True)
            else:
                tail = mpmath.gammainc(k, 0, x, regularized=True)
            log_tail = mpmath.log(tail)
            logf = (k - 1) * mpmath.log(e) - x - k * mpmath.log(scale) - mpmath.loggamma(k)
            deriv = mpmath.exp(t + logf - log_tail) * (-1 if upper else 1)
            step = (log_tail - target) / deriv
            if abs(step) > 2:
                step = mpmath.mpf(2) if step > 0 else mpmath.mpf(-2)
            t -= step
            if abs(step) <= tol:
                break
        e = mpmath.exp(t)
        x = e / scale
        logf = (k - 1) * mpmath.log(e) - x - k * mpmath.log(scale) - mpmath.loggamma(k)
        dlogf = (k - 1) / e - mpmath.mpf(1) / scale
    elif law == "student_t1":
        sigma, nu = params
        if hint is None:
            e = mpmath.mpf(scipy_quantile("student_t1", (float(sigma), float(nu)), float(z)))
        else:
            e = hint
        c_norm = mpmath.loggamma((nu + 1) / 2) - mpmath.loggamma(nu / 2) - mpmath.log(mpmath.pi * nu) / 2 - mpmath.log(sigma)
        for _ in range(100):
            u = e / sigma
            bt = mpmath.betainc(nu / 2, mpmath.mpf("0.5"), 0, nu / (nu + u * u), regularized=True) / 2
            if upper:
                log_tail = mpmath.log(bt) if u >= 0 else mpmath.log1p(-bt)
            else:
                log_tail = mpmath.log(bt) if u <= 0 else mpmath.log1p(-bt)
            logf = c_norm - ((nu + 1) / 2) * mpmath.log1p(u * u / nu)
            deriv = mpmath.exp(logf - log_tail) * (-1 if upper else 1)
            step = (log_tail - target) / deriv
            if abs(step) > 5 * sigma * (1 + abs(u)):
                e = mpmath.mpf(scipy_quantile("student_t1", (float(sigma), float(nu)), float(z)))
                continue
            e -= step
            if abs(step) <= tol * max(mpmath.mpf(1), abs(e)):
                break
        u = e / sigma
        logf = c_norm - ((nu + 1) / 2) * mpmath.log1p(u * u / nu)
        dlogf = -(nu + 1) * e / (nu * sigma * sigma + e * e)
    else:
        raise ValueError(f"Unknown law: {law}")

    ep = mpmath.exp(-z * z / 2 - mpmath.log(2 * mpmath.pi) / 2 - logf)
    epp = ep * (-z - dlogf * ep)
    return e, ep, epp


def group_eval(m1, m2, eta, b0, yg, z, hints):
    e1, e1p, e1pp = mp_quantile_and_derivs(m1[0], m1[1], z[0], hints[0])
    e2, e2p, e2pp = mp_quantile_and_derivs(m2[0], m2[1], z[1], hints[1])
    hints[0] = e1
    hints[1] = e2

    ll = mpmath.mpf(0)
    S1 = mpmath.mpf(0)
    S2 = mpmath.mpf(0)
    W0 = mpmath.mpf(0)
    W1 = mpmath.mpf(0)
    W2 = mpmath.mpf(0)
    for y_i, x_i in zip(yg, X_GROUP):
        x_mp = mpmath.mpf(x_i)
        eta_i = b0 + e1 + e2 * x_mp
        mu_i = mpmath.exp(eta_i)
        ll += y_i * eta_i - mu_i - mpmath.loggamma(y_i + 1)
        r_i = y_i - mu_i
        S1 += r_i
        S2 += r_i * x_mp
        W0 += mu_i
        W1 += mu_i * x_mp
        W2 += mu_i * x_mp * x_mp

    ch = mpmath.cosh(eta)
    rho = mpmath.tanh(eta)
    r00 = ch * ch
    r01 = -r00 * rho
    logdetR = -2 * mpmath.log(ch)
    quad = r00 * (z[0] * z[0] + z[1] * z[1]) + 2 * r01 * z[0] * z[1]
    h = ll - quad / 2 - logdetR / 2 - mpmath.log(2 * mpmath.pi)

    g0 = S1 * e1p - (r00 * z[0] + r01 * z[1])
    g1 = S2 * e2p - (r01 * z[0] + r00 * z[1])

    H00 = W0 * e1p * e1p - S1 * e1pp + r00
    H01 = W1 * e1p * e2p + r01
    H11 = W2 * e2p * e2p - S2 * e2pp + r00

    H00_fb = W0 * e1p * e1p + r00
    H11_fb = W2 * e2p * e2p + r00

    return h, (g0, g1), (H00, H01, H11), (H00_fb, H01, H11_fb)


def solve_group(m1, m2, eta, b0, yg, z_init):
    z = [mpmath.mpf(z_init[0]), mpmath.mpf(z_init[1])]
    hints = [None, None]
    tol = mpmath.mpf("1e-40")

    h, g, H, H_fb = group_eval(m1, m2, eta, b0, yg, z, hints)
    for _ in range(200):
        H00, H01, H11 = H
        det = H00 * H11 - H01 * H01
        if not (H00 > 0 and det > 0):
            H00, H01, H11 = H_fb
            det = H00 * H11 - H01 * H01
        dz0 = (H11 * g[0] - H01 * g[1]) / det
        dz1 = (-H01 * g[0] + H00 * g[1]) / det
        scale = max(mpmath.mpf(1), abs(z[0]), abs(z[1]))
        if max(abs(dz0), abs(dz1)) <= tol * scale:
            break
        alpha = mpmath.mpf(1)
        accepted = False
        for _ls in range(60):
            zt = [z[0] + alpha * dz0, z[1] + alpha * dz1]
            ht_hints = list(hints)
            ht, gt, Ht, H_fbt = group_eval(m1, m2, eta, b0, yg, zt, ht_hints)
            if ht > h or alpha < mpmath.mpf("1e-18"):
                z, h, g, H, H_fb, hints = zt, ht, gt, Ht, H_fbt, ht_hints
                accepted = True
                break
            alpha /= 2
        if not accepted:
            break

    H00, H01, H11 = H
    det = H00 * H11 - H01 * H01
    if not (H00 > 0 and det > 0):
        raise RuntimeError(f"Non-PD H_z at mode z=({float(z[0])}, {float(z[1])})")
    Vg = -(h + mpmath.log(2 * mpmath.pi) - mpmath.log(det) / 2)
    return Vg, z, H


def eval_V(case, u, y_groups, z_starts):
    m1, m2, eta, b0 = unpack_params(case, u)
    V = mpmath.mpf(0)
    zhats = []
    Hs = []
    for g_idx in range(4):
        Vg, zg, Hg = solve_group(m1, m2, eta, b0, y_groups[g_idx], z_starts[g_idx])
        V += Vg
        zhats.append(zg)
        Hs.append(Hg)
    return V, zhats, Hs


def compute_Vexact_double(case, u_f, y_groups_f, zhats_f, Hs_f):
    if case == "gaussian_gamma":
        m1 = ("gaussian1", (math.exp(u_f[0]),))
        m2 = ("gamma1", (math.exp(u_f[1]), math.exp(u_f[2])))
        eta = u_f[3]
        b0 = u_f[4]
    else:
        m1 = ("gamma1", (math.exp(u_f[0]), math.exp(u_f[1])))
        m2 = ("student_t1", (math.exp(u_f[2]), math.exp(u_f[3])))
        eta = u_f[4]
        b0 = u_f[5]

    ch = math.cosh(eta)
    rho = math.tanh(eta)
    r00 = ch * ch
    r01 = -r00 * rho
    logdetR = -2.0 * math.log(ch)
    x_arr = np.array(X_GROUP, dtype=float)

    grid = np.linspace(-8.0, 8.0, 81)  # step 0.2
    step = 0.2
    w1d = np.ones_like(grid)
    w1d[0] = 0.5
    w1d[-1] = 0.5
    t0, t1 = np.meshgrid(grid, grid, indexing="ij")
    w2d = np.outer(w1d, w1d)

    def vec_quantile(law, params_f, z_arr):
        if law == "gaussian1":
            return params_f[0] * z_arr
        if law == "gamma1":
            d = stats.gamma(a=1.0 / params_f[1], scale=params_f[0] * params_f[1])
        else:
            d = stats.t(df=params_f[1], loc=0.0, scale=params_f[0])
        out = np.empty_like(z_arr)
        pos = z_arr > 0.0
        if np.any(pos):
            out[pos] = d.isf(stats.norm.sf(z_arr[pos]))
        if np.any(~pos):
            out[~pos] = d.ppf(stats.norm.cdf(z_arr[~pos]))
        return out

    Vexact = 0.0
    for g_idx in range(4):
        yg = np.array(y_groups_f[g_idx], dtype=float)
        lg_y = np.array([math.lgamma(v + 1.0) for v in yg], dtype=float)
        zh = zhats_f[g_idx]
        H = np.array([[Hs_f[g_idx][0], Hs_f[g_idx][1]], [Hs_f[g_idx][1], Hs_f[g_idx][2]]], dtype=float)
        Hinv = np.linalg.inv(H)
        L = np.linalg.cholesky(Hinv)
        logdetH = math.log(np.linalg.det(H))

        z0 = zh[0] + L[0, 0] * t0 + L[0, 1] * t1
        z1 = zh[1] + L[1, 0] * t0 + L[1, 1] * t1

        e1 = vec_quantile(m1[0], m1[1], z0)
        e2 = vec_quantile(m2[0], m2[1], z1)

        # Evaluate h_g on the grid
        eta_grid = b0 + e1[:, :, None] + e2[:, :, None] * x_arr[None, None, :]
        ll = np.sum(yg[None, None, :] * eta_grid - np.exp(eta_grid) - lg_y[None, None, :], axis=2)
        quad = r00 * (z0 * z0 + z1 * z1) + 2.0 * r01 * z0 * z1
        h_grid = ll - 0.5 * quad - 0.5 * logdetR - math.log(2.0 * math.pi)

        hmax = float(np.max(h_grid))
        integ = float(np.sum(w2d * np.exp(h_grid - hmax))) * (step * step)
        log_int = hmax - 0.5 * logdetH + math.log(integ)
        Vexact -= log_int
    return Vexact


def compute_task(task):
    case, dataset = task
    u_f = CASES[case]
    y_all = generate_y(case, dataset)
    y_groups_f = [y_all[6 * g : 6 * (g + 1)] for g in range(4)]

    with mpmath.workdps(50):
        u0 = [mpmath.mpf(v) for v in u_f]
        y_groups = [[mpmath.mpf(v) for v in yg] for yg in y_groups_f]
        z_init = list(TRUE_SCORES[dataset])

        V0, zhats0, Hs0 = eval_V(case, u0, y_groups, z_init)

        A = len(u0)
        hg = mpmath.mpf("1e-10")
        g_vec = []
        for a in range(A):
            up = list(u0)
            um = list(u0)
            up[a] += hg
            um[a] -= hg
            Vp, _, _ = eval_V(case, up, y_groups, zhats0)
            Vm, _, _ = eval_V(case, um, y_groups, zhats0)
            g_vec.append((Vp - Vm) / (2 * hg))

        hH = mpmath.mpf("1e-8")
        # Cache 1D perturbations at +-hH for diagonal
        Vp1 = []
        Vm1 = []
        for a in range(A):
            up = list(u0)
            um = list(u0)
            up[a] += hH
            um[a] -= hH
            vp, _, _ = eval_V(case, up, y_groups, zhats0)
            vm, _, _ = eval_V(case, um, y_groups, zhats0)
            Vp1.append(vp)
            Vm1.append(vm)

        H_upper = []
        for a in range(A):
            for b in range(a, A):
                if a == b:
                    val = (Vp1[a] - 2 * V0 + Vm1[a]) / (hH * hH)
                else:
                    upp = list(u0)
                    upm = list(u0)
                    ump = list(u0)
                    umm = list(u0)
                    upp[a] += hH
                    upp[b] += hH
                    upm[a] += hH
                    upm[b] -= hH
                    ump[a] -= hH
                    ump[b] += hH
                    umm[a] -= hH
                    umm[b] -= hH
                    vpp, _, _ = eval_V(case, upp, y_groups, zhats0)
                    vpm, _, _ = eval_V(case, upm, y_groups, zhats0)
                    vmp, _, _ = eval_V(case, ump, y_groups, zhats0)
                    vmm, _, _ = eval_V(case, umm, y_groups, zhats0)
                    val = (vpp - vpm - vmp + vmm) / (4 * hH * hH)
                H_upper.append(val)

        zhats_f = [(float(z[0]), float(z[1])) for z in zhats0]
        Hs_f = [(float(H[0]), float(H[1]), float(H[2])) for H in Hs0]
        Vexact = compute_Vexact_double(case, u_f, y_groups_f, zhats_f, Hs_f)

        V0_f = float(V0)
        g_f = [float(v) for v in g_vec]
        H_f = [float(v) for v in H_upper]
        zhat_flat = [v for pair in zhats_f for v in pair]

        rows = [
            f"{case},{dataset},u," + ",".join(float(v).hex() for v in u_f),
            f"{case},{dataset},y," + ",".join(float(v).hex() for v in y_all),
            f"{case},{dataset},V,{V0_f.hex()}",
            f"{case},{dataset},g," + ",".join(v.hex() for v in g_f),
            f"{case},{dataset},H," + ",".join(v.hex() for v in H_f),
            f"{case},{dataset},Vexact,{float(Vexact).hex()}",
            f"{case},{dataset},zhat," + ",".join(v.hex() for v in zhat_flat),
        ]
        summary = f"{case}/{dataset}: V={V0_f:.12f}, V-Vexact={V0_f - Vexact:.6e}, zhat={zhat_flat}"
        return (case, dataset), rows, summary


def main():
    tasks = [
        ("gaussian_gamma", "centre"),
        ("gaussian_gamma", "tail"),
        ("gamma_student", "centre"),
        ("gamma_student", "tail"),
    ]
    results = {}
    with multiprocessing.Pool(4) as pool:
        for key, rows, summary in pool.imap_unordered(compute_task, tasks):
            results[key] = rows
            print(summary, flush=True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8", newline="\n") as f:
        f.write("case,dataset,field,values\n")
        for key in tasks:
            for line in results[key]:
                f.write(line + "\n")
    print(f"wrote {sum(len(results[k]) for k in tasks)} rows to {OUT}", flush=True)


if __name__ == "__main__":
    main()
