"""High-precision mpmath reference values for fourth and fifth directional
derivatives of multivariate laws along weighted triples of directions, with
scalar parameter links theta_j = g_j(eta_j).

Usage:
    python -I tools/reference/mv_unit_triples_reference.py
"""

import math
from pathlib import Path
import random
import mpmath as mp


LINK_IDENTITY = 0
LINK_EXP = 1
LINK_CUBE = 2


def inv_link_float(theta_val, code):
    if code == LINK_IDENTITY:
        return float(theta_val)
    if code == LINK_EXP:
        return float(math.log(theta_val))
    if code == LINK_CUBE:
        return float(math.copysign(abs(theta_val) ** (1.0 / 3.0), theta_val))
    raise ValueError(f"unknown link code {code}")


def apply_link_mp(eta_val, code):
    if code == LINK_IDENTITY:
        return eta_val
    if code == LINK_EXP:
        return mp.exp(eta_val)
    if code == LINK_CUBE:
        return eta_val * eta_val * eta_val
    raise ValueError(f"unknown link code {code}")


def make_base_params(d, rng):
    mu = [rng.gauss(0.0, 1.0) for _ in range(d)]
    y0 = [rng.gauss(0.0, 1.0) for _ in range(d)]
    theta = []
    for i in range(d):
        for j in range(i + 1):
            theta.append((0.2 if i == j else 0.3) * rng.gauss(0.0, 1.0))
    return mu, y0, theta


def softmax_float(eta):
    full = list(eta) + [0.0]
    m = max(full)
    exps = [math.exp(v - m) for v in full]
    s = sum(exps)
    return [v / s for v in exps]


def draw_multinomial_counts(mu, n_trials, rng):
    c = len(mu)
    counts = [0] * c
    cdf = []
    acc = 0.0
    for p in mu:
        acc += p
        cdf.append(acc)
    cdf[-1] = 1.0
    for _ in range(n_trials):
        u = rng.random()
        j = 0
        while j + 1 < c and u > cdf[j]:
            j += 1
        counts[j] += 1
    return [float(k) for k in counts]


def draw_dirichlet_y(mu, phi, rng):
    c = len(mu)
    while True:
        g = [rng.gammavariate(phi * mu[j], 1.0) for j in range(c)]
        s = sum(g)
        if s <= 0.0:
            continue
        y = [v / s for v in g]
        if all(v > 0.0 for v in y) and abs(sum(y) - 1.0) <= 1e-8:
            return y


def make_triples_and_dirs(P, T, A, links, shape_scale, rng):
    scale = [1.0] * P
    if shape_scale is not None and links[P - 1] == LINK_IDENTITY:
        scale[P - 1] = float(shape_scale)
    c_w = [float(rng.gauss(0.0, 1.0)) for _ in range(T)]
    U = [[float(rng.gauss(0.0, 1.0) * scale[j]) for j in range(P)] for _ in range(T)]
    V = [[float(rng.gauss(0.0, 1.0) * scale[j]) for j in range(P)] for _ in range(T)]
    W = [[float(rng.gauss(0.0, 1.0) * scale[j]) for j in range(P)] for _ in range(T)]
    xi = [[float(rng.gauss(0.0, 1.0) * scale[j]) for j in range(P)] for _ in range(A)]
    return c_w, U, V, W, xi


def build_eval_l_elliptical(law, d, form, y_mp):
    c_cache = {}
    d_mp = mp.mpf(d)
    half_d = d_mp / 2
    sigma_L = -1 if form == "cov" else 1
    d_log_2pi = d_mp * mp.log(2 * mp.pi)

    def c_nu(nu_val):
        res = c_cache.get(nu_val)
        if res is None:
            res = (
                mp.loggamma((nu_val + d_mp) / 2)
                - mp.loggamma(nu_val / 2)
                - half_d * mp.log(nu_val * mp.pi)
            )
            c_cache[nu_val] = res
        return res

    def eval_l(theta):
        r = [y_mp[i] - theta[i] for i in range(d)]
        L = [[mp.mpf(0)] * d for _ in range(d)]
        sum_s = mp.mpf(0)
        idx = d
        for i in range(d):
            Li = L[i]
            for j in range(i):
                Li[j] = theta[idx]
                idx += 1
            s_i = theta[idx]
            idx += 1
            sum_s += s_i
            Li[i] = mp.exp(s_i)

        z = [mp.mpf(0)] * d
        if form == "cov":
            for i in range(d):
                Li = L[i]
                s = r[i]
                for j in range(i):
                    s -= Li[j] * z[j]
                z[i] = s / Li[i]
        else:
            for j in range(d):
                s = L[j][j] * r[j]
                for i in range(j + 1, d):
                    s += L[i][j] * r[i]
                z[j] = s

        delta = mp.fsum(zi * zi for zi in z)
        if law == "gaussian":
            return sigma_L * sum_s - (delta + d_log_2pi) / 2
        nu_val = theta[idx]
        return sigma_L * sum_s + c_nu(nu_val) - (nu_val + d_mp) / 2 * mp.log1p(delta / nu_val)

    return eval_l


def build_eval_l_simplex(law, c, y_mp):
    if law == "multinomial":
        n_mp = mp.fsum(y_mp)
        const_term = mp.loggamma(n_mp + 1) - mp.fsum(mp.loggamma(yj + 1) for yj in y_mp)

        def eval_l(theta):
            eta_full = list(theta) + [mp.mpf(0)]
            m = max(eta_full)
            exps = [mp.exp(e - m) for e in eta_full]
            log_s = m + mp.log(mp.fsum(exps))
            return const_term + mp.fsum(y_mp[j] * (eta_full[j] - log_s) for j in range(c))

        return eval_l

    log_y = [mp.log(yj) for yj in y_mp]

    def eval_l(theta):
        eta_full = list(theta[: c - 1]) + [mp.mpf(0)]
        phi_val = theta[c - 1]
        m = max(eta_full)
        exps = [mp.exp(e - m) for e in eta_full]
        s = mp.fsum(exps)
        mu = [e / s for e in exps]
        al = [phi_val * muj for muj in mu]
        return (
            mp.loggamma(phi_val)
            - mp.fsum(mp.loggamma(aj) for aj in al)
            + mp.fsum((al[j] - 1) * log_y[j] for j in range(c))
        )

    return eval_l


def central_mixed_diff(eval_l, par_mp, dirs_mp, h):
    K = len(dirs_mp)
    nz_dirs = [[(j, v) for j, v in enumerate(vec) if v != 0] for vec in dirs_mp]
    acc = mp.mpf(0)
    for mask in range(1 << K):
        sign = 1
        par_e = list(par_mp)
        for i in range(K):
            ei = 1 if (mask & (1 << i)) else -1
            sign *= ei
            step = h * ei
            for j, vj in nz_dirs[i]:
                par_e[j] += step * vj
        acc += sign * eval_l(par_e)
    return acc / ((2 * h) ** K)


def fmt_list(vals):
    return ";".join(float(x).hex() for x in vals)


def evaluate_case(law, form, d, size, y, theta, links, c_w, U, V, W, xi, h):
    P = len(theta)
    T = len(c_w)
    A = len(xi)

    eta = [inv_link_float(theta[j], links[j]) for j in range(P)]
    y_mp = [mp.mpf(x) for x in y]
    eta_mp = [mp.mpf(x) for x in eta]
    c_mp = [mp.mpf(x) for x in c_w]
    U_mp = [[mp.mpf(U[t][j]) for j in range(P)] for t in range(T)]
    V_mp = [[mp.mpf(V[t][j]) for j in range(P)] for t in range(T)]
    W_mp = [[mp.mpf(W[t][j]) for j in range(P)] for t in range(T)]
    xi_mp = [[mp.mpf(xi[a][j]) for j in range(P)] for a in range(A)]

    if law in ("gaussian", "student"):
        eval_theta = build_eval_l_elliptical(law, d, form, y_mp)
    else:
        eval_theta = build_eval_l_simplex(law, d, y_mp)

    def eval_eta(e_vec):
        th = [apply_link_mp(e_vec[j], links[j]) for j in range(P)]
        return eval_theta(th)

    d4 = []
    for a in range(A):
        acc = mp.mpf(0)
        for t in range(T):
            acc += c_mp[t] * central_mixed_diff(eval_eta, eta_mp, [U_mp[t], V_mp[t], W_mp[t], xi_mp[a]], h)
        d4.append(acc)

    d5 = []
    for a in range(A):
        for b in range(a, A):
            acc = mp.mpf(0)
            for t in range(T):
                acc += c_mp[t] * central_mixed_diff(
                    eval_eta, eta_mp, [U_mp[t], V_mp[t], W_mp[t], xi_mp[a], xi_mp[b]], h
                )
            d5.append(acc)

    U_flat = [U[t][j] for t in range(T) for j in range(P)]
    V_flat = [V[t][j] for t in range(T) for j in range(P)]
    W_flat = [W[t][j] for t in range(T) for j in range(P)]
    xi_flat = [xi[a][j] for a in range(A) for j in range(P)]
    link_str = ";".join(str(k) for k in links)

    return ",".join([
        law,
        form,
        str(d),
        str(P),
        str(size),
        fmt_list(y),
        fmt_list(eta),
        link_str,
        fmt_list(c_w),
        fmt_list(U_flat),
        fmt_list(V_flat),
        fmt_list(W_flat),
        fmt_list(xi_flat),
        fmt_list(d4),
        fmt_list(d5),
    ])


def elliptical_links(d, has_nu, mode):
    Pb = d + d * (d + 1) // 2
    P = Pb + (1 if has_nu else 0)
    links = [LINK_IDENTITY] * P
    if mode == "identity":
        return links
    if mode == "single_exp":
        if has_nu:
            links[Pb] = LINK_EXP
        else:
            links[d] = LINK_EXP
        return links
    if mode == "all":
        for i in range(d):
            links[i] = LINK_CUBE
        for i in range(d):
            for j in range(i):
                links[d + i * (i + 1) // 2 + j] = LINK_CUBE
            links[d + i * (i + 1) // 2 + i] = LINK_EXP
        if has_nu:
            links[Pb] = LINK_EXP
        return links
    raise ValueError(f"unknown mode {mode}")


def main():
    mp.mp.dps = 200
    h = mp.mpf("1e-30")
    T = 2
    A = 2
    rng = random.Random(20261223)

    out_path = Path(__file__).resolve().parents[2] / "tests" / "data" / "reference" / "mv_unit_triples.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    gaussian_specs = [
        (2, 1.0, "identity"),
        (3, 1.0, "identity"),
        (2, 1e3, "identity"),
        (4, 1.0, "identity"),
        (2, 1.0, "single_exp"),
        (3, 1.0, "all"),
    ]
    student_specs = [
        (2, 1.0, 5.0, "identity"),
        (3, 1.0, 2.5, "identity"),
        (2, 1e3, 5.0, "identity"),
        (4, 1.0, 5.0, "identity"),
        (2, 1.0, 5.0, "single_exp"),
        (3, 1.0, 2.5, "all"),
        (2, 1.0, 1e6, "identity"),
    ]

    with open(out_path, "w", encoding="utf-8", newline="\n") as fout:
        fout.write("# law,form,d,P,size,y,eta,link,c,U,V,W,xi,d4,d5\n")

        for form in ("cov", "prec"):
            for d, f, mode in gaussian_specs:
                mu, y0, th = make_base_params(d, rng)
                links = elliptical_links(d, False, mode)
                par = mu + th
                for i in range(d):
                    diag_idx = d + i * (i + 1) // 2 + i
                    if links[diag_idx] == LINK_EXP:
                        par[diag_idx] = abs(par[diag_idx]) + 0.1
                y = [float(par[i] + f * (y0[i] - par[i])) for i in range(d)]
                P = len(par)
                c_w, U, V, W, xi = make_triples_and_dirs(P, T, A, links, None, rng)
                fout.write(evaluate_case("gaussian", form, d, 0, y, par, links, c_w, U, V, W, xi, h) + "\n")

        for form in ("cov", "prec"):
            for d, f, nu, mode in student_specs:
                mu, y0, th = make_base_params(d, rng)
                links = elliptical_links(d, True, mode)
                par = mu + th + [float(nu)]
                for i in range(d):
                    diag_idx = d + i * (i + 1) // 2 + i
                    if links[diag_idx] == LINK_EXP:
                        par[diag_idx] = abs(par[diag_idx]) + 0.1
                y = [float(par[i] + f * (y0[i] - par[i])) for i in range(d)]
                P = len(par)
                c_w, U, V, W, xi = make_triples_and_dirs(P, T, A, links, nu, rng)
                fout.write(evaluate_case("student", form, d, 0, y, par, links, c_w, U, V, W, xi, h) + "\n")

        # Multinomial: c=2,3,4 with N=1,20,1000 (identity) and c=3, N=20 with first eta through cube.
        multinomial_specs = [
            (2, 1, False),
            (3, 20, False),
            (4, 1000, False),
            (3, 20, True),
        ]
        for c, n_trials, first_cube in multinomial_specs:
            P = c - 1
            th = [rng.gauss(0.0, 1.0) for _ in range(P)]
            links = [LINK_IDENTITY] * P
            if first_cube:
                links[0] = LINK_CUBE
            y = draw_multinomial_counts(softmax_float(th), n_trials, rng)
            c_w, U, V, W, xi = make_triples_and_dirs(P, T, A, links, None, rng)
            fout.write(evaluate_case("multinomial", "mean", c, n_trials, y, th, links, c_w, U, V, W, xi, h) + "\n")

        # Dirichlet: c=2,3,4 with phi=0.5,5,1e4 (identity), c=3 phi=5 with phi through exp,
        # and c=3 phi=5 with phi through exp and all eta through cube.
        dirichlet_specs = [
            (2, 0.5, "identity"),
            (3, 5.0, "identity"),
            (4, 1e4, "identity"),
            (3, 5.0, "phi_exp"),
            (3, 5.0, "all"),
        ]
        for c, phi, mode in dirichlet_specs:
            P = c
            th_eta = [rng.gauss(0.0, 1.0) for _ in range(c - 1)]
            mu = softmax_float(th_eta)
            y = draw_dirichlet_y(mu, phi, rng)
            par = th_eta + [float(phi)]
            links = [LINK_IDENTITY] * P
            if mode == "phi_exp":
                links[c - 1] = LINK_EXP
            elif mode == "all":
                for j in range(c - 1):
                    links[j] = LINK_CUBE
                links[c - 1] = LINK_EXP
            c_w, U, V, W, xi = make_triples_and_dirs(P, T, A, links, phi, rng)
            fout.write(evaluate_case("dirichlet", "mean", c, 0, y, par, links, c_w, U, V, W, xi, h) + "\n")


if __name__ == "__main__":
    main()
