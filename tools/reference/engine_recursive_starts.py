"""Reference objective, gradient, Hessian, and order-3/4 outer passes of recursive GAS models with starts and a level.

Uses the two-series Student t (nu = 5) data of engine_recursive_outer4.py for three models (free,
given_level, shared_level) at each model's X0 for d in ("0", "1"), with W = w1 w1' + w2 w2'
(w1_c = (c + 1) / N * 0.3, w2_c = (-1)^c * 0.2) and directions v1_c = 0.1 + 0.05 * c,
v2_c = (-1)^c * 0.15. Computes F, g, H (r >= c), tau_c = sum_{k=1,2} D3F[w_k, w_k, e_c],
T[v_a]_{r,c} = D3F[v_a, e_r, e_c] (r >= c), T[v_a, v_b]_c = D3F[v_a, v_b, e_c], and
q_{a,b} = sum_{k=1,2} D4F[w_k, w_k, v_a, v_b] for pairs (1,1), (1,2), (2,2) by mp.diff at 40 and
60 decimal digits; exits with status 1 if any entry differs by more than 1e-20 * max(1, |value|).

Writes tests/data/reference/engine_recursive_starts.csv (header model,d,kind,i,j,hi,lo: x0, v1, v2,
w1 and w2 rows per model with d = -, i = c, j = 0, then F, g, H, tau, T, TT and q rows per
(model, d) as hi and lo hex doubles). Run with python -I from the repository root.
"""

import sys
import mpmath as mp

Z_DATA = (("0.1", "0.5", "-0.2", "0.8", "-0.6"), ("0.3", "-0.7", "0.4", "0.0", "1.1"))
W_DATA = (("1.0", "-0.5", "0.2", "0.7", "-1.2"), ("-0.3", "0.6", "0.9", "-0.8", "0.4"))
Y_DATA = (("0.5", "-0.3", "1.2", "0.1", "-0.8"), ("1.5", "0.2", "-0.4", "0.9", "0.3"))

MODELS = ("free", "given_level", "shared_level")
D_VALUES = ("0", "1")
PAIRS = ((0, 0), (0, 1), (1, 1))
GIVEN = ("0.3", "-0.2")

X0_BY_MODEL = {
    "free": ("0.3", "-0.4", "-0.2", "0.25", "0.6", "0.7", "0.2", "-0.35"),
    "given_level": ("-0.4", "-0.2", "0.25", "0.6", "0.7", "0.15"),
    "shared_level": ("-0.4", "-0.2", "0.25", "0.6", "0.7", "0.15", "0.1"),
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


def objective(x, model, d):
    total_ll = mp.mpf(0)
    if model == "free":
        b0, b1, g0, g1, kappa, xi, c1, c2 = x
        starts = (c1, c2)
        omega = mp.mpf(0)
    elif model == "given_level":
        b1, g0, g1, kappa, xi, omega = x
        b0 = mp.mpf(0)
        starts = (to_double_mpf(GIVEN[0]), to_double_mpf(GIVEN[1]))
    elif model == "shared_level":
        b1, g0, g1, kappa, xi, omega, c = x
        b0 = mp.mpf(0)
        starts = (c, c)
    else:
        raise ValueError("unknown model: %r" % (model,))

    for g in range(len(Y_DATA)):
        f = starts[g]
        for t in range(len(Y_DATA[g])):
            y = to_double_mpf(Y_DATA[g][t])
            z = to_double_mpf(Z_DATA[g][t])
            w = to_double_mpf(W_DATA[g][t])
            eta_0 = b0 + b1 * z + f
            ell_t, s_t, K_t = unit_terms_t(y, eta_0, g0 + g1 * w)
            total_ll += ell_t
            u_t = s_t if d == 0 else mp.power(K_t, -d) * s_t
            f = kappa * u_t + xi * f + omega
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


def compute_all(model, d_str, dps):
    with mp.workdps(dps):
        x0 = [to_double_mpf(s) for s in X0_BY_MODEL[model]]
        d = to_double_mpf(d_str)
        n_coords = len(x0)
        w1, w2 = make_weights(n_coords)
        v1, v2 = make_directions(n_coords)
        dirs = (v1, v2)

        f_entries = [(0, 0, objective(x0, model, d))]

        g_entries = []
        for c in range(n_coords):
            def fn_g(t, idx=c):
                xx = list(x0)
                xx[idx] += t
                return objective(xx, model, d)

            g_entries.append((c, 0, mp.diff(fn_g, 0, 1)))

        h_entries = []
        for r in range(n_coords):
            for c in range(r + 1):
                if r == c:
                    def fn_h(t, idx=r):
                        xx = list(x0)
                        xx[idx] += t
                        return objective(xx, model, d)

                    val = mp.diff(fn_h, 0, 2)
                else:
                    def fn_h(s, t, ir=r, ic=c):
                        xx = list(x0)
                        xx[ir] += s
                        xx[ic] += t
                        return objective(xx, model, d)

                    val = mp.diff(fn_h, (0, 0), (1, 1))
                h_entries.append((r, c, val))

        tau_entries = []
        for c in range(n_coords):
            total = mp.mpf(0)
            for wk in (w1, w2):
                def fn_tau(s, t, vec=wk, idx=c):
                    xx = [x0[m] + s * vec[m] for m in range(n_coords)]
                    xx[idx] += t
                    return objective(xx, model, d)

                total += mp.diff(fn_tau, (0, 0), (2, 1))
            tau_entries.append((c, 0, total))

        t_entries = []
        for a_idx in range(2):
            va = dirs[a_idx]
            for r in range(n_coords):
                for c in range(r + 1):
                    if r == c:
                        def fn_t(s, t, vec=va, idx=r):
                            xx = [x0[m] + s * vec[m] for m in range(n_coords)]
                            xx[idx] += t
                            return objective(xx, model, d)

                        val = mp.diff(fn_t, (0, 0), (1, 2))
                    else:
                        def fn_t(s, t, u, vec=va, ir=r, ic=c):
                            xx = [x0[m] + s * vec[m] for m in range(n_coords)]
                            xx[ir] += t
                            xx[ic] += u
                            return objective(xx, model, d)

                        val = mp.diff(fn_t, (0, 0, 0), (1, 1, 1))
                    t_entries.append((a_idx, r * n_coords + c, val))

        tt_entries = []
        for ab, (a_idx, b_idx) in enumerate(PAIRS):
            va = dirs[a_idx]
            vb = dirs[b_idx]
            for c in range(n_coords):
                if a_idx == b_idx:
                    def fn_tt(s, t, vec=va, idx=c):
                        xx = [x0[m] + s * vec[m] for m in range(n_coords)]
                        xx[idx] += t
                        return objective(xx, model, d)

                    val = mp.diff(fn_tt, (0, 0), (2, 1))
                else:
                    def fn_tt(s, t, u, vec_a=va, vec_b=vb, idx=c):
                        xx = [x0[m] + s * vec_a[m] + t * vec_b[m] for m in range(n_coords)]
                        xx[idx] += u
                        return objective(xx, model, d)

                    val = mp.diff(fn_tt, (0, 0, 0), (1, 1, 1))
                tt_entries.append((ab, c, val))

        q_entries = []
        for ab, (a_idx, b_idx) in enumerate(PAIRS):
            va = dirs[a_idx]
            vb = dirs[b_idx]
            total = mp.mpf(0)
            for wk in (w1, w2):
                if a_idx == b_idx:
                    def fn_q(s, t, wvec=wk, vvec=va):
                        xx = [x0[m] + s * wvec[m] + t * vvec[m] for m in range(n_coords)]
                        return objective(xx, model, d)

                    total += mp.diff(fn_q, (0, 0), (2, 2))
                else:
                    def fn_q(s, t, u, wvec=wk, vec_a=va, vec_b=vb):
                        xx = [x0[m] + s * wvec[m] + t * vec_a[m] + u * vec_b[m] for m in range(n_coords)]
                        return objective(xx, model, d)

                    total += mp.diff(fn_q, (0, 0, 0), (2, 1, 1))
            q_entries.append((ab, 0, total))

        return f_entries, g_entries, h_entries, tau_entries, t_entries, tt_entries, q_entries, x0, v1, v2, w1, w2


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
            r40 = compute_all(model, d_str, 40)
            r60 = compute_all(model, d_str, 60)
            vectors[model] = r60[7:]
            with mp.workdps(60):
                for kind, e40, e60 in zip(("F", "g", "H", "tau", "T", "TT", "q"), r40[:7], r60[:7]):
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
            results[(model, d_str)] = r60[:7]

    with mp.workdps(60):
        with open("tests/data/reference/engine_recursive_starts.csv", "w", newline="\n") as out:
            out.write("model,d,kind,i,j,hi,lo\n")
            for model in MODELS:
                x0, v1, v2, w1, w2 = vectors[model]
                for kind, vec in (("x0", x0), ("v1", v1), ("v2", v2), ("w1", w1), ("w2", w2)):
                    for c, val in enumerate(vec):
                        hi, lo = split(val)
                        out.write("%s,-,%s,%d,0,%s,%s\n" % (model, kind, c, hi.hex(), lo.hex()))
            for model in MODELS:
                for d_str in D_VALUES:
                    r60 = results[(model, d_str)]
                    for kind, entries in zip(("F", "g", "H", "tau", "T", "TT", "q"), r60):
                        for i_idx, j_idx, val in entries:
                            hi, lo = split(val)
                            out.write("%s,%s,%s,%d,%d,%s,%s\n" % (model, d_str, kind, i_idx, j_idx, hi.hex(), lo.hex()))

    print("ok, max rel diff (40 vs 60 digits):", max_rel)


if __name__ == "__main__":
    main()
