"""Reference order-4 outer pass of recursive GAS models with scaled score.

Uses the same two-series data and three models (t, gamma, poisson) as engine_recursive_outer.py at
each model's X0 for d in ("0", "1", "0.37"), with W = w1 w1' + w2 w2' (w1_c = (c + 1) / N * 0.3,
w2_c = (-1)^c * 0.2) and directions v1_c = 0.1 + 0.05 * c, v2_c = (-1)^c * 0.15. Computes
T[v_a]_{r,c} = D3F[v_a, e_r, e_c] (r >= c), T[v_a, v_b]_c = D3F[v_a, v_b, e_c], and
q_{a,b} = sum_{k=1,2} D4F[w_k, w_k, v_a, v_b] for pairs (1,1), (1,2), (2,2) by mp.diff at 40 and
60 decimal digits; exits with status 1 if any entry differs by more than 1e-20 * max(1, |value|).

Writes tests/data/reference/engine_recursive_outer4.csv (header model,d,kind,i,j,hi,lo: v1, v2, w1
and w2 rows per model with d = -, i = c, j = 0, then T, TT and q rows per (model, d) as hi and lo
hex doubles). Run with python -I from the repository root.
"""

import sys
import mpmath as mp

Z_DATA = (("0.1", "0.5", "-0.2", "0.8", "-0.6"), ("0.3", "-0.7", "0.4", "0.0", "1.1"))
W_DATA = (("1.0", "-0.5", "0.2", "0.7", "-1.2"), ("-0.3", "0.6", "0.9", "-0.8", "0.4"))
Y_DATA = (("0.5", "-0.3", "1.2", "0.1", "-0.8"), ("1.5", "0.2", "-0.4", "0.9", "0.3"))
Y_GAMMA = (("0.8", "1.9", "0.4", "2.6", "1.1"), ("3.1", "0.7", "1.4", "0.5", "2.2"))
Y_POIS = (("1", "0", "3", "2", "0"), ("4", "1", "0", "2", "5"))

MODELS = ("t", "gamma", "poisson")
D_VALUES = ("0", "1", "0.37")
PAIRS = ((0, 0), (0, 1), (1, 1))

X0_BY_MODEL = {
    "t": ("0.3", "-0.4", "-0.2", "0.25", "0.6", "0.7"),
    "gamma": ("0.2", "0.3", "-0.5", "0.2", "0.4", "0.6"),
    "poisson": ("0.4", "0.3", "0.3", "0.5"),
}


def to_double_mpf(s):
    return mp.mpf(float(s))


def unit_terms_t(y, eta_0, eta_1):
    nu = mp.mpf(5)
    const_t = mp.loggamma((nu + 1) / 2) - mp.loggamma(nu / 2) - mp.log(nu * mp.pi) / 2
    sigma = mp.exp(eta_1)
    r = y - eta_0
    denom = nu * sigma * sigma + r * r
    ell = const_t - eta_1 - (nu + 1) / 2 * mp.log(1 + (r * r) / (nu * sigma * sigma))
    s = (nu + 1) * r / denom
    K = (nu + 1) / ((nu + 3) * sigma * sigma)
    return ell, s, K


def unit_terms_gamma(y, eta_0, eta_1):
    mu = mp.exp(eta_0)
    phi = mp.exp(eta_1)
    shape = 1 / phi
    ell = (shape - 1) * mp.log(y) - shape * (y / mu) - mp.loggamma(shape) - shape * (eta_0 + eta_1)
    s = shape * (y / mu - 1)
    K = shape
    return ell, s, K


def unit_terms_poisson(y, eta_0):
    mu = mp.exp(eta_0)
    ell = y * eta_0 - mu - mp.loggamma(y + 1)
    s = y - mu
    K = mu
    return ell, s, K


def objective(x, model, d):
    total_ll = mp.mpf(0)
    if model == "t":
        b0, b1, g0, g1, kappa, xi = x
        y_table = Y_DATA
    elif model == "gamma":
        b0, b1, g0, g1, kappa, xi = x
        y_table = Y_GAMMA
    elif model == "poisson":
        b0, b1, kappa, xi = x
        y_table = Y_POIS
    else:
        raise ValueError("unknown model: %r" % (model,))

    for g in range(len(y_table)):
        f = mp.mpf(0)
        for t in range(len(y_table[g])):
            y = to_double_mpf(y_table[g][t])
            z = to_double_mpf(Z_DATA[g][t])
            eta_0 = b0 + b1 * z + f
            if model == "t":
                w = to_double_mpf(W_DATA[g][t])
                ell_t, s_t, K_t = unit_terms_t(y, eta_0, g0 + g1 * w)
            elif model == "gamma":
                w = to_double_mpf(W_DATA[g][t])
                ell_t, s_t, K_t = unit_terms_gamma(y, eta_0, g0 + g1 * w)
            else:
                ell_t, s_t, K_t = unit_terms_poisson(y, eta_0)
            total_ll += ell_t
            u_t = s_t if d == 0 else mp.power(K_t, -d) * s_t
            f = kappa * u_t + xi * f
    return -total_ll


def make_weights(n_coords):
    n = mp.mpf(n_coords)
    w1 = [mp.mpf(c + 1) / n * mp.mpf("0.3") for c in range(n_coords)]
    w2 = [(mp.mpf(1) if c % 2 == 0 else mp.mpf(-1)) * mp.mpf("0.2") for c in range(n_coords)]
    return w1, w2


def make_directions(n_coords):
    v1 = [mp.mpf("0.1") + mp.mpf("0.05") * c for c in range(n_coords)]
    v2 = [(mp.mpf(1) if c % 2 == 0 else mp.mpf(-1)) * mp.mpf("0.15") for c in range(n_coords)]
    return v1, v2


def compute_order4(model, d_str, dps):
    with mp.workdps(dps):
        x0 = [to_double_mpf(s) for s in X0_BY_MODEL[model]]
        d = to_double_mpf(d_str)
        n_coords = len(x0)
        w1, w2 = make_weights(n_coords)
        v1, v2 = make_directions(n_coords)
        dirs = (v1, v2)

        t_entries = []
        for a_idx in range(2):
            va = dirs[a_idx]
            for r in range(n_coords):
                for c in range(r + 1):
                    if r == c:
                        def g(s, t, vec=va, idx=r):
                            xx = [x0[m] + s * vec[m] for m in range(n_coords)]
                            xx[idx] += t
                            return objective(xx, model, d)

                        val = mp.diff(g, (0, 0), (1, 2))
                    else:
                        def g(s, t, u, vec=va, ir=r, ic=c):
                            xx = [x0[m] + s * vec[m] for m in range(n_coords)]
                            xx[ir] += t
                            xx[ic] += u
                            return objective(xx, model, d)

                        val = mp.diff(g, (0, 0, 0), (1, 1, 1))
                    t_entries.append((a_idx, r * n_coords + c, val))

        tt_entries = []
        for ab, (a_idx, b_idx) in enumerate(PAIRS):
            va = dirs[a_idx]
            vb = dirs[b_idx]
            for c in range(n_coords):
                if a_idx == b_idx:
                    def g(s, t, vec=va, idx=c):
                        xx = [x0[m] + s * vec[m] for m in range(n_coords)]
                        xx[idx] += t
                        return objective(xx, model, d)

                    val = mp.diff(g, (0, 0), (2, 1))
                else:
                    def g(s, t, u, vec_a=va, vec_b=vb, idx=c):
                        xx = [x0[m] + s * vec_a[m] + t * vec_b[m] for m in range(n_coords)]
                        xx[idx] += u
                        return objective(xx, model, d)

                    val = mp.diff(g, (0, 0, 0), (1, 1, 1))
                tt_entries.append((ab, c, val))

        q_entries = []
        for ab, (a_idx, b_idx) in enumerate(PAIRS):
            va = dirs[a_idx]
            vb = dirs[b_idx]
            total = mp.mpf(0)
            for wk in (w1, w2):
                if a_idx == b_idx:
                    def g(s, t, wvec=wk, vvec=va):
                        xx = [x0[m] + s * wvec[m] + t * vvec[m] for m in range(n_coords)]
                        return objective(xx, model, d)

                    total += mp.diff(g, (0, 0), (2, 2))
                else:
                    def g(s, t, u, wvec=wk, vec_a=va, vec_b=vb):
                        xx = [x0[m] + s * wvec[m] + t * vec_a[m] + u * vec_b[m] for m in range(n_coords)]
                        return objective(xx, model, d)

                    total += mp.diff(g, (0, 0, 0), (2, 1, 1))
            q_entries.append((ab, 0, total))

        return t_entries, tt_entries, q_entries, v1, v2, w1, w2


def split(x):
    hi = float(x)
    lo = float(x - mp.mpf(hi))
    return hi, lo


def main():
    tol = mp.mpf("1e-20")
    results = {}
    vectors = {}
    max_rel = mp.mpf(0)
    for model in MODELS:
        for d_str in D_VALUES:
            t40, tt40, q40, _, _, _, _ = compute_order4(model, d_str, 40)
            t60, tt60, q60, v1, v2, w1, w2 = compute_order4(model, d_str, 60)
            vectors[model] = (v1, v2, w1, w2)
            with mp.workdps(60):
                for kind, e40, e60 in (("T", t40, t60), ("TT", tt40, tt60), ("q", q40, q60)):
                    for (i40, j40, val40), (i60, j60, val60) in zip(e40, e60):
                        assert i40 == i60 and j40 == j60
                        scale = max(mp.mpf(1), abs(val60))
                        rel = abs(val60 - val40) / scale
                        if rel > max_rel:
                            max_rel = rel
                        if rel > tol:
                            print(
                                "FAIL %s d=%s %s[%d,%d] rel diff %s" % (model, d_str, kind, i60, j60, rel),
                                file=sys.stderr,
                            )
                            sys.exit(1)
            results[(model, d_str)] = (t60, tt60, q60)

    with mp.workdps(60):
        with open("tests/data/reference/engine_recursive_outer4.csv", "w", newline="\n") as out:
            out.write("model,d,kind,i,j,hi,lo\n")
            for model in MODELS:
                v1, v2, w1, w2 = vectors[model]
                for kind, vec in (("v1", v1), ("v2", v2), ("w1", w1), ("w2", w2)):
                    for c, val in enumerate(vec):
                        hi, lo = split(val)
                        out.write("%s,-,%s,%d,0,%s,%s\n" % (model, kind, c, hi.hex(), lo.hex()))
            for model in MODELS:
                for d_str in D_VALUES:
                    t60, tt60, q60 = results[(model, d_str)]
                    for kind, entries in (("T", t60), ("TT", tt60), ("q", q60)):
                        for i_idx, j_idx, val in entries:
                            hi, lo = split(val)
                            out.write("%s,%s,%s,%d,%d,%s,%s\n" % (model, d_str, kind, i_idx, j_idx, hi.hex(), lo.hex()))

    print("ok, max rel diff (40 vs 60 digits):", max_rel)


if __name__ == "__main__":
    main()
