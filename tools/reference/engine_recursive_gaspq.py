"""Reference objective, gradient, and Hessian of recursive GAS(p, q) models.

Uses the two-series Student t (nu = 5) data of engine_recursive_starts.py for six GAS(p, q)
models (p2q1_free, p1q2_given_level, p2q2_shared_level, p3q2_stationary, p4q4_free, p1q1_free)
at each model's X0 for d in ("0", "1"). Evaluates the recursion in ARMA form and computes F, g,
and H (r >= c) by mp.diff at 40 and 60 decimal digits; exits with status 1 if any entry differs
by more than 1e-20 * max(1, |value|), or if p1q1_free differs from engine_recursive_starts.py's
free model by more than 1e-30 * max(1, |value|).

Writes tests/data/reference/engine_recursive_gaspq.csv (header model,d,kind,i,j,hi,lo: x0 rows
per model with d = -, i = c, j = 0, then F, g, and H rows per (model, d) as hi and lo hex
doubles). Run with python -I from the repository root.
"""

import importlib.util
import sys
import mpmath as mp

Z_DATA = (("0.1", "0.5", "-0.2", "0.8", "-0.6"), ("0.3", "-0.7", "0.4", "0.0", "1.1"))
W_DATA = (("1.0", "-0.5", "0.2", "0.7", "-1.2"), ("-0.3", "0.6", "0.9", "-0.8", "0.4"))
Y_DATA = (("0.5", "-0.3", "1.2", "0.1", "-0.8"), ("1.5", "0.2", "-0.4", "0.9", "0.3"))

D_VALUES = ("0", "1")
GIVEN = ("0.3", "-0.2")

MODELS = (
    "p2q1_free",
    "p1q2_given_level",
    "p2q2_shared_level",
    "p3q2_stationary",
    "p4q4_free",
    "p1q1_free",
)

# (p, q, start_kind, has_level, x0)
MODEL_SPECS = {
    "p2q1_free": (
        2,
        1,
        "free",
        False,
        ("0.3", "-0.4", "-0.2", "0.25", "0.5", "0.2", "0.6", "0.2", "-0.35"),
    ),
    "p1q2_given_level": (
        1,
        2,
        "given",
        True,
        ("-0.4", "-0.2", "0.25", "0.5", "0.5", "0.2", "0.15"),
    ),
    "p2q2_shared_level": (
        2,
        2,
        "shared",
        True,
        ("-0.4", "-0.2", "0.25", "0.5", "0.2", "0.5", "0.2", "0.15", "0.1"),
    ),
    "p3q2_stationary": (
        3,
        2,
        "stationary",
        False,
        ("0.3", "-0.4", "-0.2", "0.25", "0.5", "0.2", "-0.1", "0.5", "0.2"),
    ),
    "p4q4_free": (
        4,
        4,
        "free",
        False,
        ("0.3", "-0.4", "-0.2", "0.25", "0.5", "0.2", "-0.1", "0.05", "0.5", "0.2", "-0.15", "0.1", "0.2", "-0.35"),
    ),
    "p1q1_free": (
        1,
        1,
        "free",
        False,
        ("0.3", "-0.4", "-0.2", "0.25", "0.6", "0.7", "0.2", "-0.35"),
    ),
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


def unpack_coords(x, model):
    p, q, start_kind, has_level, _ = MODEL_SPECS[model]
    idx = 0
    if has_level:
        b0 = mp.mpf(0)
    else:
        b0 = x[idx]
        idx += 1
    b1 = x[idx]
    g0 = x[idx + 1]
    g1 = x[idx + 2]
    idx += 3
    kappas = x[idx : idx + p]
    idx += p
    xis = x[idx : idx + q]
    idx += q
    if has_level:
        omega = x[idx]
        idx += 1
    else:
        omega = mp.mpf(0)
    if start_kind == "free":
        starts = (x[idx], x[idx + 1])
        idx += 2
    elif start_kind == "given":
        starts = (to_double_mpf(GIVEN[0]), to_double_mpf(GIVEN[1]))
    elif start_kind == "shared":
        starts = (x[idx], x[idx])
        idx += 1
    elif start_kind == "stationary":
        starts = (mp.mpf(0), mp.mpf(0))
    else:
        raise ValueError("unknown start_kind: %r" % (start_kind,))
    assert idx == len(x)
    return p, q, b0, b1, g0, g1, kappas, xis, omega, starts


def objective(x, model, d):
    p, q, b0, b1, g0, g1, kappas, xis, omega, starts = unpack_coords(x, model)
    total_ll = mp.mpf(0)
    for g in range(len(Y_DATA)):
        f_hist = [starts[g]]
        u_hist = []
        for t in range(len(Y_DATA[g])):
            y = to_double_mpf(Y_DATA[g][t])
            z = to_double_mpf(Z_DATA[g][t])
            w = to_double_mpf(W_DATA[g][t])
            f_t = f_hist[-1]
            eta_0 = b0 + b1 * z + f_t
            ell_t, s_t, K_t = unit_terms_t(y, eta_0, g0 + g1 * w)
            total_ll += ell_t
            u_t = s_t if d == 0 else mp.power(K_t, -d) * s_t
            u_hist.append(u_t)
            f_next = omega
            for j in range(1, q + 1):
                if j <= len(f_hist):
                    f_next += xis[j - 1] * f_hist[-j]
            for i in range(1, p + 1):
                if i <= len(u_hist):
                    f_next += kappas[i - 1] * u_hist[-i]
            f_hist.append(f_next)
    return -total_ll


def compute_fgh(obj_fn, x0, dps):
    with mp.workdps(dps):
        n_coords = len(x0)
        f_entries = [(0, 0, obj_fn(x0))]

        g_entries = []
        for c in range(n_coords):
            def fn_g(t, idx=c):
                xx = list(x0)
                xx[idx] += t
                return obj_fn(xx)

            g_entries.append((c, 0, mp.diff(fn_g, 0, 1)))

        h_entries = []
        for r in range(n_coords):
            for c in range(r + 1):
                if r == c:
                    def fn_h(t, idx=r):
                        xx = list(x0)
                        xx[idx] += t
                        return obj_fn(xx)

                    val = mp.diff(fn_h, 0, 2)
                else:
                    def fn_h(s, t, ir=r, ic=c):
                        xx = list(x0)
                        xx[ir] += s
                        xx[ic] += t
                        return obj_fn(xx)

                    val = mp.diff(fn_h, (0, 0), (1, 1))
                h_entries.append((r, c, val))

        return f_entries, g_entries, h_entries


def compute_all(model, d_str, dps):
    with mp.workdps(dps):
        x0 = [to_double_mpf(s) for s in MODEL_SPECS[model][4]]
        d = to_double_mpf(d_str)
        f_entries, g_entries, h_entries = compute_fgh(lambda xx: objective(xx, model, d), x0, dps)
        return f_entries, g_entries, h_entries, x0


def load_starts_module():
    spec = importlib.util.spec_from_file_location(
        "engine_recursive_starts", "tools/reference/engine_recursive_starts.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def split(x):
    hi = float(x)
    lo = float(x - mp.mpf(hi))
    return hi, lo


def main():
    tol = mp.mpf("1e-20")
    starts_tol = mp.mpf("1e-30")
    starts_mod = load_starts_module()
    results = {}
    x0_by_model = {}
    max_rel = mp.mpf(0)
    max_starts_rel = mp.mpf(0)

    for model in MODELS:
        for d_str in D_VALUES:
            r40 = compute_all(model, d_str, 40)
            r60 = compute_all(model, d_str, 60)
            x0_by_model[model] = r60[3]
            with mp.workdps(60):
                for kind, e40, e60 in zip(("F", "g", "H"), r40[:3], r60[:3]):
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
            if model == "p1q1_free":
                with mp.workdps(60):
                    x0 = [to_double_mpf(s) for s in MODEL_SPECS[model][4]]
                    d = to_double_mpf(d_str)
                    r_starts = compute_fgh(lambda xx: starts_mod.objective(xx, "free", d), x0, 60)
                    for kind, e_pq, e_st in zip(("F", "g", "H"), r60[:3], r_starts):
                        for (ip, jp, val_pq), (is_, js, val_st) in zip(e_pq, e_st):
                            assert ip == is_ and jp == js
                            scale = max(mp.mpf(1), abs(val_st))
                            rel = abs(val_pq - val_st) / scale
                            if rel > max_starts_rel:
                                max_starts_rel = rel
                            if rel > starts_tol:
                                print(
                                    "FAIL p1q1_free vs starts free d=%s %s[%d,%d] rel diff %s"
                                    % (d_str, kind, ip, jp, rel),
                                    file=sys.stderr,
                                )
                                sys.exit(1)
            results[(model, d_str)] = r60[:3]

    with mp.workdps(60):
        with open("tests/data/reference/engine_recursive_gaspq.csv", "w", newline="\n") as out:
            out.write("model,d,kind,i,j,hi,lo\n")
            for model in MODELS:
                x0 = x0_by_model[model]
                for c, val in enumerate(x0):
                    hi, lo = split(val)
                    out.write("%s,-,x0,%d,0,%s,%s\n" % (model, c, hi.hex(), lo.hex()))
            for model in MODELS:
                for d_str in D_VALUES:
                    r60 = results[(model, d_str)]
                    for kind, entries in zip(("F", "g", "H"), r60):
                        for i_idx, j_idx, val in entries:
                            hi, lo = split(val)
                            out.write("%s,%s,%s,%d,%d,%s,%s\n" % (model, d_str, kind, i_idx, j_idx, hi.hex(), lo.hex()))

    print("ok, max rel diff (40 vs 60 digits):", max_rel, "p1q1_free vs starts:", max_starts_rel)


if __name__ == "__main__":
    main()
