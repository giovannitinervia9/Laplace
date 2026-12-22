"""High-precision mpmath reference values for unit-level derivatives of the
multinomial and Dirichlet distributions on the simplex.

Usage:
    python -I tools/reference/mv_unit_simplex_reference.py
"""

import math
from pathlib import Path
import random
import mpmath as mp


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


def draw_dirichlet_near_mu(mu, rng):
    c = len(mu)
    while True:
        raw = [mu[j] * (1.0 + 1e-3 * rng.gauss(0.0, 1.0)) for j in range(c)]
        if not all(v > 0.0 for v in raw):
            continue
        s = sum(raw)
        y = [v / s for v in raw]
        if all(v > 0.0 for v in y) and abs(sum(y) - 1.0) <= 1e-8:
            return y


def make_M_xi(P, A, kind, phi, rng):
    inv_sqrt_p = 1.0 / math.sqrt(P)
    B = [[rng.gauss(0.0, 1.0) * inv_sqrt_p for _ in range(P)] for _ in range(P)]
    signs = [1.0] * P
    if kind == "singular":
        if P >= 2:
            signs[P - 2] = 0.0
        signs[P - 1] = 0.0
    elif kind == "indefinite":
        if P >= 3:
            signs[P - 2] = -1.0
        signs[P - 1] = -1.0

    scale = [1.0] * P
    if phi is not None:
        scale[P - 1] = float(phi)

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


def build_eval_l(law, c, y_mp):
    if law == "multinomial":
        n_mp = mp.fsum(y_mp)
        const_term = mp.loggamma(n_mp + 1) - mp.fsum(mp.loggamma(yj + 1) for yj in y_mp)

        def eval_l(par):
            eta_full = list(par) + [mp.mpf(0)]
            m = max(eta_full)
            exps = [mp.exp(e - m) for e in eta_full]
            log_s = m + mp.log(mp.fsum(exps))
            return const_term + mp.fsum(y_mp[j] * (eta_full[j] - log_s) for j in range(c))

        return eval_l

    log_y = [mp.log(yj) for yj in y_mp]

    def eval_l(par):
        eta_full = list(par[: c - 1]) + [mp.mpf(0)]
        phi_val = par[c - 1]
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


def evaluate_case(law, form, c, A, y, par, M, xi, h):
    P = len(par)
    y_mp = [mp.mpf(x) for x in y]
    par_mp = [mp.mpf(x) for x in par]
    M_mp = [[mp.mpf(M[i][j]) for j in range(P)] for i in range(P)]
    xi_mp = [[mp.mpf(xi[a][j]) for j in range(P)] for a in range(A)]

    eval_l = build_eval_l(law, c, y_mp)
    unit_dirs = []
    for p in range(P):
        e = [mp.mpf(0)] * P
        e[p] = mp.mpf(1)
        unit_dirs.append(e)

    val = eval_l(par_mp)

    d1 = [central_mixed_diff(eval_l, par_mp, [unit_dirs[p]], h) for p in range(P)]

    d2 = []
    for p in range(P):
        for q in range(p, P):
            d2.append(central_mixed_diff(eval_l, par_mp, [unit_dirs[p], unit_dirs[q]], h))

    l3 = {}
    for i in range(P):
        for j in range(i, P):
            for k in range(j, P):
                l3[(i, j, k)] = central_mixed_diff(
                    eval_l, par_mp, [unit_dirs[i], unit_dirs[j], unit_dirs[k]], h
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
                        eval_l, par_mp, [unit_dirs[p], unit_dirs[q], xi_mp[a], xi_mp[b]], h
                    )
                    acc += w * M_mp[p][q] * d4_pqab
            n_out.append(acc)

    M_flat = [M[i][j] for i in range(P) for j in range(P)]
    xi_flat = [xi[a][j] for a in range(A) for j in range(P)]
    return ",".join([
        law,
        form,
        str(c),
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
    rng = random.Random(20261223)

    out_path = Path(__file__).resolve().parents[2] / "tests" / "data" / "reference" / "mv_unit_simplex.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(out_path, "w", encoding="utf-8", newline="\n") as fout:
        fout.write("# law,form,d,A,y,par,M,xi,value,d1,d2,c3,C,n\n")

        # Multinomial:
        # 1. c = 3, eta ~ N(0,1), N = 7, M pd
        # 2. the same (c = 3, same eta and y), M indefinite
        # 3. c = 3, eta = (12, -3), N = 50, M pd
        # 4. c = 4, eta ~ N(0,1), N = 1000, M singular
        # 5. c = 2, eta ~ N(0,1), N = 1, M pd
        eta_m1 = [rng.gauss(0.0, 1.0) for _ in range(2)]
        y_m1 = draw_multinomial_counts(softmax_float(eta_m1), 7, rng)
        for kind in ("pd", "indefinite"):
            M, xi = make_M_xi(2, A, kind, None, rng)
            fout.write(evaluate_case("multinomial", "mean", 3, A, y_m1, eta_m1, M, xi, h) + "\n")

        multinomial_rest = [
            (3, [12.0, -3.0], 50, "pd"),
            (4, None, 1000, "singular"),
            (2, None, 1, "pd"),
        ]
        for c, eta_fixed, n_trials, kind in multinomial_rest:
            eta = list(eta_fixed) if eta_fixed is not None else [rng.gauss(0.0, 1.0) for _ in range(c - 1)]
            y = draw_multinomial_counts(softmax_float(eta), n_trials, rng)
            M, xi = make_M_xi(c - 1, A, kind, None, rng)
            fout.write(evaluate_case("multinomial", "mean", c, A, y, eta, M, xi, h) + "\n")

        # Dirichlet:
        # 1. c = 3, phi = 3.7, M pd
        # 2. c = 3, phi = 0.05, M indefinite
        # 3. c = 3, phi = 1e6, y = mu (1 + 1e-3 g) renormalized, M pd
        # 4. c = 4, phi = 40, M singular
        # 5. c = 2, phi = 2, M pd
        # 6. c = 3, eta = (9, -2), phi = 10, M pd
        dirichlet_specs = [
            (3, None, 3.7, False, "pd"),
            (3, None, 0.05, False, "indefinite"),
            (3, None, 1e6, True, "pd"),
            (4, None, 40.0, False, "singular"),
            (2, None, 2.0, False, "pd"),
            (3, [9.0, -2.0], 10.0, False, "pd"),
        ]
        for c, eta_fixed, phi, near_mu, kind in dirichlet_specs:
            eta = list(eta_fixed) if eta_fixed is not None else [rng.gauss(0.0, 1.0) for _ in range(c - 1)]
            mu = softmax_float(eta)
            y = draw_dirichlet_near_mu(mu, rng) if near_mu else draw_dirichlet_y(mu, phi, rng)
            par = eta + [float(phi)]
            M, xi = make_M_xi(c, A, kind, phi, rng)
            fout.write(evaluate_case("dirichlet", "mean", c, A, y, par, M, xi, h) + "\n")


if __name__ == "__main__":
    main()
