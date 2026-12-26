"""High-precision mpmath reference values for the ordinal law across
sequential, adjacent and cumulative forms, five links (logit, probit,
cauchit, cloglog, loglog) and both orientations (reverse 0 and 1).

Generates three CSV files under tests/data/reference/:
  - mv_unit_ordinal.csv: unit-level log-mass and derivatives up to order 4.
  - mv_unit_ordinal_triples.csv: fourth and fifth directional derivatives
    along weighted triples of directions (identity parameter links, and a cubic one on the first predictor of the cases with K = 3, N = 20).
  - distrib_ordinal.csv: log-probabilities, lower/upper cumulative
    probabilities, and single-trial expected Fisher information.

Usage:
    python -I tools/reference/mv_unit_ordinal_reference.py
"""

import math
from pathlib import Path
import random
import mpmath as mp


TYPES = ("sequential", "adjacent", "cumulative")
LINKS = ("logit", "probit", "cauchit", "cloglog", "loglog")
REVERSES = (0, 1)


def link_F(link, z):
    if link == "logit":
        return mp.mpf(1) / (1 + mp.exp(-z))
    if link == "probit":
        return mp.erfc(-z / mp.sqrt(2)) / 2
    if link == "cauchit":
        return mp.atan2(mp.mpf(1), -z) / mp.pi
    if link == "cloglog":
        return -mp.expm1(-mp.exp(z))
    if link == "loglog":
        return mp.exp(-mp.exp(-z))
    raise ValueError(f"unknown link {link}")


def link_S(link, z):
    if link == "logit":
        return mp.mpf(1) / (1 + mp.exp(z))
    if link == "probit":
        return mp.erfc(z / mp.sqrt(2)) / 2
    if link == "cauchit":
        return mp.atan2(mp.mpf(1), z) / mp.pi
    if link == "cloglog":
        return mp.exp(-mp.exp(z))
    if link == "loglog":
        return -mp.expm1(-mp.exp(-z))
    raise ValueError(f"unknown link {link}")


def link_G_H(link, reverse, z):
    if reverse == 0:
        return link_F(link, z), link_S(link, z)
    return link_S(link, z), link_F(link, z)


def ordinal_probs(ord_type, link, reverse, eta):
    P = len(eta)
    K = P + 1
    G = [None] * P
    H = [None] * P
    for k in range(P):
        G[k], H[k] = link_G_H(link, reverse, eta[k])

    if ord_type == "sequential":
        p = [mp.mpf(0)] * K
        prod_H = mp.mpf(1)
        for k in range(P):
            p[k] = G[k] * prod_H
            prod_H *= H[k]
        p[P] = prod_H
    elif ord_type == "adjacent":
        r = [mp.mpf(0)] * K
        r[P] = mp.mpf(1)
        for k in range(P - 1, -1, -1):
            r[k] = r[k + 1] * G[k] / H[k]
        total = mp.fsum(r)
        p = [rk / total for rk in r]
    elif ord_type == "cumulative":
        p = [mp.mpf(0)] * K
        p[0] = G[0]
        for k in range(1, P):
            p[k] = G[k] - G[k - 1]
        p[P] = H[P - 1]
    else:
        raise ValueError(f"unknown ordinal type {ord_type}")

    for pk in p:
        if pk <= 0:
            raise ValueError(f"non-positive ordinal probability {pk} for {ord_type}:{link}:{reverse}")
    return p


def eta_from_p(ord_type, link, reverse, p):
    p_mp = [mp.mpf(x) for x in p]
    K = len(p_mp)
    P = K - 1
    R = [mp.fsum(p_mp[k:]) for k in range(K)]
    eta = []

    for k in range(P):
        if ord_type == "sequential":
            t = p_mp[k] / R[k]
            one_minus_t = R[k + 1] / R[k]
        elif ord_type == "adjacent":
            denom = p_mp[k] + p_mp[k + 1]
            t = p_mp[k] / denom
            one_minus_t = p_mp[k + 1] / denom
        elif ord_type == "cumulative":
            t = mp.fsum(p_mp[: k + 1]) / R[0]
            one_minus_t = R[k + 1] / R[0]
        else:
            raise ValueError(f"unknown ordinal type {ord_type}")

        if reverse == 1:
            t, one_minus_t = one_minus_t, t

        if link == "logit":
            ek = mp.log(t / one_minus_t)
        elif link == "probit":
            ek = mp.sqrt(2) * mp.erfinv(2 * t - 1)
        elif link == "cauchit":
            ek = mp.tan(mp.pi * (t - mp.mpf("0.5")))
        elif link == "cloglog":
            ek = mp.log(-mp.log(one_minus_t))
        elif link == "loglog":
            ek = -mp.log(-mp.log(t))
        else:
            raise ValueError(f"unknown link {link}")

        eta.append(float(ek))
    return eta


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


def make_triples_and_dirs(P, T, A, links, shape_scale, rng):
    scale = [1.0] * P
    if shape_scale is not None and links[P - 1] == 0:
        scale[P - 1] = float(shape_scale)
    c_w = [float(rng.gauss(0.0, 1.0)) for _ in range(T)]
    U = [[float(rng.gauss(0.0, 1.0) * scale[j]) for j in range(P)] for _ in range(T)]
    V = [[float(rng.gauss(0.0, 1.0) * scale[j]) for j in range(P)] for _ in range(T)]
    W = [[float(rng.gauss(0.0, 1.0) * scale[j]) for j in range(P)] for _ in range(T)]
    xi = [[float(rng.gauss(0.0, 1.0) * scale[j]) for j in range(P)] for _ in range(A)]
    return c_w, U, V, W, xi


def build_eval_l(ord_type, link, reverse, y_mp):
    n_mp = mp.fsum(y_mp)
    const_term = mp.loggamma(n_mp + 1) - mp.fsum(mp.loggamma(yk + 1) for yk in y_mp)
    K = len(y_mp)

    def eval_l(eta):
        p = ordinal_probs(ord_type, link, reverse, eta)
        return const_term + mp.fsum(y_mp[k] * mp.log(p[k]) for k in range(K) if y_mp[k] > 0)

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


def evaluate_unit_case(ord_type, link, reverse, K, A, y, eta, M, xi, h):
    P = len(eta)
    form = f"{ord_type}:{link}:{reverse}"
    y_mp = [mp.mpf(x) for x in y]
    par_mp = [mp.mpf(x) for x in eta]
    M_mp = [[mp.mpf(M[i][j]) for j in range(P)] for i in range(P)]
    xi_mp = [[mp.mpf(xi[a][j]) for j in range(P)] for a in range(A)]

    eval_l = build_eval_l(ord_type, link, reverse, y_mp)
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
        "ordinal",
        form,
        str(K),
        str(A),
        fmt_list(y),
        fmt_list(eta),
        fmt_list(M_flat),
        fmt_list(xi_flat),
        float(val).hex(),
        fmt_list(d1),
        fmt_list(d2),
        fmt_list(c3),
        fmt_list(C),
        fmt_list(n_out),
    ])


def evaluate_triples_case(ord_type, link, reverse, K, size, y, eta, links, c_w, U, V, W, xi, h):
    P = len(eta)
    T = len(c_w)
    A = len(xi)
    form = f"{ord_type}:{link}:{reverse}"

    y_mp = [mp.mpf(x) for x in y]
    eta_mp = [mp.mpf(x) for x in eta]
    c_mp = [mp.mpf(x) for x in c_w]
    U_mp = [[mp.mpf(U[t][j]) for j in range(P)] for t in range(T)]
    V_mp = [[mp.mpf(V[t][j]) for j in range(P)] for t in range(T)]
    W_mp = [[mp.mpf(W[t][j]) for j in range(P)] for t in range(T)]
    xi_mp = [[mp.mpf(xi[a][j]) for j in range(P)] for a in range(A)]

    eval_theta = build_eval_l(ord_type, link, reverse, y_mp)

    def eval_l(e_vec):  # link code 2: theta = eta^3
        return eval_theta([e**3 if k == 2 else e for e, k in zip(e_vec, links)])

    d4 = []
    for a in range(A):
        acc = mp.mpf(0)
        for t in range(T):
            acc += c_mp[t] * central_mixed_diff(eval_l, eta_mp, [U_mp[t], V_mp[t], W_mp[t], xi_mp[a]], h)
        d4.append(acc)

    d5 = []
    for a in range(A):
        for b in range(a, A):
            acc = mp.mpf(0)
            for t in range(T):
                acc += c_mp[t] * central_mixed_diff(
                    eval_l, eta_mp, [U_mp[t], V_mp[t], W_mp[t], xi_mp[a], xi_mp[b]], h
                )
            d5.append(acc)

    U_flat = [U[t][j] for t in range(T) for j in range(P)]
    V_flat = [V[t][j] for t in range(T) for j in range(P)]
    W_flat = [W[t][j] for t in range(T) for j in range(P)]
    xi_flat = [xi[a][j] for a in range(A) for j in range(P)]
    link_str = ";".join(str(k) for k in links)

    return ",".join([
        "ordinal",
        form,
        str(K),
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


def evaluate_distrib_case(ord_type, link, reverse, K, eta, h):
    P = K - 1
    form = f"{ord_type}:{link}:{reverse}"
    eta_mp = [mp.mpf(x) for x in eta]

    p = ordinal_probs(ord_type, link, reverse, eta_mp)
    logp = [mp.log(pk) for pk in p]
    lower = [mp.fsum(p[: k + 1]) for k in range(P)]
    upper = [mp.fsum(p[k + 1 :]) for k in range(P)]

    unit_dirs = []
    for a in range(P):
        e = [mp.mpf(0)] * P
        e[a] = mp.mpf(1)
        unit_dirs.append(e)

    dlogp = []
    for k in range(K):
        def eval_logp_k(e_vec, idx=k):
            return mp.log(ordinal_probs(ord_type, link, reverse, e_vec)[idx])

        row = [central_mixed_diff(eval_logp_k, eta_mp, [unit_dirs[a]], h) for a in range(P)]
        dlogp.append(row)

    info = []
    for a in range(P):
        for b in range(a + 1):
            acc = mp.fsum(p[k] * dlogp[k][a] * dlogp[k][b] for k in range(K))
            info.append(acc)

    return ",".join([
        form,
        str(K),
        fmt_list(eta),
        fmt_list(logp),
        fmt_list(lower),
        fmt_list(upper),
        fmt_list(info),
    ])


def draw_simplex_p(K, rng):
    a = [rng.gammavariate(2.0, 1.0) for _ in range(K)]
    s = sum(a)
    return [v / s for v in a]


def main():
    mp.mp.dps = 260
    h = mp.mpf("1e-30")
    T = 2
    A = 2
    rng = random.Random(20261226)

    ref_dir = Path(__file__).resolve().parents[2] / "tests" / "data" / "reference"
    ref_dir.mkdir(parents=True, exist_ok=True)

    unit_path = ref_dir / "mv_unit_ordinal.csv"
    triples_path = ref_dir / "mv_unit_ordinal_triples.csv"
    distrib_path = ref_dir / "distrib_ordinal.csv"

    with open(unit_path, "w", encoding="utf-8", newline="\n") as f_unit, \
         open(triples_path, "w", encoding="utf-8", newline="\n") as f_triples, \
         open(distrib_path, "w", encoding="utf-8", newline="\n") as f_distrib:
        f_unit.write("# law,form,d,A,y,par,M,xi,value,d1,d2,c3,C,n\n")
        f_triples.write("# law,form,d,P,size,y,eta,link,c,U,V,W,xi,d4,d5\n")
        f_distrib.write("# form,K,eta,logp,lower,upper,info\n")

        def emit_case(ord_type, link, reverse, K, size, y, eta, kind):
            P = K - 1
            M, xi = make_M_xi(P, A, kind, None, rng)
            xi[0] = [0.7] * P
            f_unit.write(
                evaluate_unit_case(ord_type, link, reverse, K, A, y, eta, M, xi, h) + "\n"
            )

            # case 2 has a cubic link on the first predictor of the triples file, eta = cbrt(theta)
            links = [2] + [0] * (P - 1) if kind == "indefinite" else [0] * P
            eta_t = [math.copysign(abs(e) ** (1.0 / 3.0), e) if k == 2 else e for e, k in zip(eta, links)]
            c_w, U, V, W, xi_t = make_triples_and_dirs(P, T, A, links, None, rng)
            xi_t[0] = [0.7] * P
            U[0] = [1.0] * P
            V[0] = [-0.4] * P
            W[0] = [1.3] * P
            f_triples.write(
                evaluate_triples_case(
                    ord_type, link, reverse, K, size, y, eta_t, links, c_w, U, V, W, xi_t, h
                ) + "\n"
            )

            f_distrib.write(
                evaluate_distrib_case(ord_type, link, reverse, K, eta, h) + "\n"
            )

        case1_idx = 0
        for ord_type in TYPES:
            for link in LINKS:
                for reverse in REVERSES:
                    # Case 1: K = 4, N = 1, M pd.
                    p1 = draw_simplex_p(4, rng)
                    eta1 = eta_from_p(ord_type, link, reverse, p1)
                    y1 = [0.0] * 4
                    y1[case1_idx % 4] = 1.0
                    case1_idx += 1
                    emit_case(ord_type, link, reverse, 4, 1, y1, eta1, "pd")

                    # Case 2: K = 3, N = 20, M indefinite.
                    p2 = draw_simplex_p(3, rng)
                    eta2 = eta_from_p(ord_type, link, reverse, p2)
                    y2 = draw_multinomial_counts(p2, 20, rng)
                    emit_case(ord_type, link, reverse, 3, 20, y2, eta2, "indefinite")

                    # Case 3: K = 3, N = 7, rare, M positive definite.
                    if reverse == 0:
                        p3 = [0.6, 1e-4, 0.3999]
                    else:
                        p3 = [1e-6, 1e-6, 1.0 - 2e-6]
                    eta3 = eta_from_p(ord_type, link, reverse, p3)
                    y3 = [3.0, 1.0, 3.0]
                    emit_case(ord_type, link, reverse, 3, 7, y3, eta3, "pd")


if __name__ == "__main__":
    main()
