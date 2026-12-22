"""High-precision mpmath reference values for unit-level derivatives of the
multivariate Gaussian and Student t distributions (covariance and precision
log-Cholesky forms).

Usage:
    python -I tools/reference/mv_unit_reference.py
"""

import math
from pathlib import Path
import random
import mpmath as mp


def make_base_params(d, rng):
    mu = [rng.gauss(0.0, 1.0) for _ in range(d)]
    y0 = [rng.gauss(0.0, 1.0) for _ in range(d)]
    theta = []
    for i in range(d):
        for j in range(i + 1):
            theta.append((0.2 if i == j else 0.3) * rng.gauss(0.0, 1.0))
    return mu, y0, theta


def make_M_xi(P, A, kind, nu, rng):
    inv_sqrt_p = 1.0 / math.sqrt(P)
    B = [[rng.gauss(0.0, 1.0) * inv_sqrt_p for _ in range(P)] for _ in range(P)]
    signs = [1.0] * P
    if kind == "singular":
        signs[P - 2] = 0.0
        signs[P - 1] = 0.0
    elif kind == "indefinite":
        signs[P - 2] = -1.0
        signs[P - 1] = -1.0

    scale = [1.0] * P
    if nu is not None:
        scale[P - 1] = float(nu)

    M = [[0.0] * P for _ in range(P)]
    for i in range(P):
        si = scale[i]
        Bi = B[i]
        for j in range(i, P):
            sj = scale[j]
            Bj = B[j]
            s = 0.0
            for k in range(P):
                s += Bi[k] * signs[k] * Bj[k]
            v = si * s * sj
            M[i][j] = v
            M[j][i] = v

    xi = []
    for _ in range(A):
        row = [rng.gauss(0.0, 1.0) * scale[j] for j in range(P)]
        xi.append(row)
    return M, xi


def build_eval_l(law, d, form, y_mp):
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

    def eval_l(phi):
        r = [y_mp[i] - phi[i] for i in range(d)]
        L = [[mp.mpf(0)] * d for _ in range(d)]
        sum_s = mp.mpf(0)
        idx = d
        for i in range(d):
            Li = L[i]
            for j in range(i):
                Li[j] = phi[idx]
                idx += 1
            s_i = phi[idx]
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
        nu_val = phi[idx]
        return sigma_L * sum_s + c_nu(nu_val) - (nu_val + d_mp) / 2 * mp.log1p(delta / nu_val)

    return eval_l


def central_mixed_diff(eval_l, phi_mp, dirs_mp, h):
    K = len(dirs_mp)
    nz_dirs = [[(j, v) for j, v in enumerate(vec) if v != 0] for vec in dirs_mp]
    acc = mp.mpf(0)
    for mask in range(1 << K):
        sign = 1
        phi_e = list(phi_mp)
        for i in range(K):
            ei = 1 if (mask & (1 << i)) else -1
            sign *= ei
            step = h * ei
            for j, vj in nz_dirs[i]:
                phi_e[j] += step * vj
        acc += sign * eval_l(phi_e)
    return acc / ((2 * h) ** K)


def fmt_list(vals):
    return ";".join(float(x).hex() for x in vals)


def evaluate_case(law, form, d, A, y, par, M, xi, h):
    P = len(par)
    y_mp = [mp.mpf(x) for x in y]
    phi_mp = [mp.mpf(x) for x in par]
    M_mp = [[mp.mpf(M[i][j]) for j in range(P)] for i in range(P)]
    xi_mp = [[mp.mpf(xi[a][j]) for j in range(P)] for a in range(A)]

    eval_l = build_eval_l(law, d, form, y_mp)
    unit_dirs = []
    for p in range(P):
        e = [mp.mpf(0)] * P
        e[p] = mp.mpf(1)
        unit_dirs.append(e)

    val = eval_l(phi_mp)

    d1 = [central_mixed_diff(eval_l, phi_mp, [unit_dirs[p]], h) for p in range(P)]

    d2 = []
    for p in range(P):
        for q in range(p, P):
            d2.append(central_mixed_diff(eval_l, phi_mp, [unit_dirs[p], unit_dirs[q]], h))

    l3 = {}
    for i in range(P):
        for j in range(i, P):
            for k in range(j, P):
                l3[(i, j, k)] = central_mixed_diff(
                    eval_l, phi_mp, [unit_dirs[i], unit_dirs[j], unit_dirs[k]], h
                )

    c3 = []
    for t in range(P):
        acc = mp.mpf(0)
        for p in range(P):
            for q in range(p, P):
                w = mp.mpf(1) if p == q else mp.mpf(2)
                key = tuple(sorted((p, q, t)))
                acc += w * M_mp[p][q] * l3[key]
        c3.append(acc)

    C = []
    for a in range(A):
        xia = xi_mp[a]
        for p in range(P):
            for q in range(p, P):
                acc = mp.mpf(0)
                for t in range(P):
                    key = tuple(sorted((p, q, t)))
                    acc += l3[key] * xia[t]
                C.append(acc)

    n_out = []
    for a in range(A):
        for b in range(a, A):
            acc = mp.mpf(0)
            for p in range(P):
                for q in range(p, P):
                    w = mp.mpf(1) if p == q else mp.mpf(2)
                    d4_pqab = central_mixed_diff(
                        eval_l, phi_mp, [unit_dirs[p], unit_dirs[q], xi_mp[a], xi_mp[b]], h
                    )
                    acc += w * M_mp[p][q] * d4_pqab
            n_out.append(acc)

    M_flat = [M[i][j] for i in range(P) for j in range(P)]
    xi_flat = [xi[a][j] for a in range(A) for j in range(P)]
    return ",".join([
        law,
        form,
        str(d),
        str(A),
        fmt_list(y),
        fmt_list(par),
        fmt_list(M_flat),
        fmt_list(xi_flat),
        float(val).hex(),
        fmt_list(d1),
        fmt_list(d2),
        fmt_list(c3),
        fmt_list(C),
        fmt_list(n_out),
    ])


def main():
    mp.mp.dps = 200
    h = mp.mpf("1e-30")
    A = 2
    rng = random.Random(20261222)

    out_path = Path(__file__).resolve().parents[2] / "tests" / "data" / "reference" / "mv_unit.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    gaussian_specs = [
        (2, 1.0, "pd"),
        (2, 1.0, "singular"),
        (2, 1.0, "indefinite"),
        (2, 1e6, "pd"),
        (3, 1.0, "pd"),
        (3, 1e3, "indefinite"),
        (4, 1.0, "pd"),
    ]
    student_specs = [
        (2, 1.0, 1.0, "pd"),
        (2, 1.0, 10.0, "indefinite"),
        (2, 1e3, 2.5, "pd"),
        (2, 1e6, 10.0, "pd"),
        (2, 1.0, 1e8, "pd"),
        (3, 1.0, 3.0, "singular"),
        (3, 1e3, 1e3, "pd"),
        (4, 1.0, 5.0, "pd"),
    ]

    with open(out_path, "w", encoding="utf-8", newline="\n") as fout:
        fout.write("# law,form,d,A,y,par,M,xi,value,d1,d2,c3,C,n\n")

        for form in ("cov", "prec"):
            for d, f, kind in gaussian_specs:
                mu, y0, theta = make_base_params(d, rng)
                y = [float(mu[i] + f * (y0[i] - mu[i])) for i in range(d)]
                par = mu + theta
                P = len(par)
                M, xi = make_M_xi(P, A, kind, None, rng)
                fout.write(evaluate_case("gaussian", form, d, A, y, par, M, xi, h) + "\n")

        for form in ("cov", "prec"):
            for d, f, nu, kind in student_specs:
                mu, y0, theta = make_base_params(d, rng)
                y = [float(mu[i] + f * (y0[i] - mu[i])) for i in range(d)]
                par = mu + theta + [float(nu)]
                P = len(par)
                M, xi = make_M_xi(P, A, kind, nu, rng)
                fout.write(evaluate_case("student_t", form, d, A, y, par, M, xi, h) + "\n")


if __name__ == "__main__":
    main()
