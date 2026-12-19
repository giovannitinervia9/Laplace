"""Reference objective, gradient, and Hessian of joint score-driven (gas_joint) models.

Uses the two-series Student t (nu = 5) data of engine_recursive_gaspq.py, extended with two
exogenous covariates and count responses for six gas_joint models (j1_cross_stationary,
j2_lags_free_level, j3_driver_given, j4_exog_free, j5_cross_persistence, j6_negbin2) at each
model's X0 for d = 0. Scores in eta_0 and eta_1 are computed symbolically from the log-density
by SymPy and lambdified for mpmath. Evaluates the recursion directly from its lag definition
(never in observer form) and computes F, g, and H (r >= c) by mp.diff at 40 and 60 decimal
digits; exits with status 1 if any entry differs by more than 1e-20 * max(1, |value|).

Writes tests/data/reference/engine_recursive_joint_data.csv (header
series,order,z,w,y,x0,x1,count) and tests/data/reference/engine_recursive_joint.csv (header
model,d,kind,i,j,hi,lo: x0 rows per model with d = -, i = c, j = 0, then F, g, and H rows per
model with d = 0 as hi and lo hex doubles). Run with python -I from the repository root.
"""

import sys
import mpmath as mp
import sympy as sp

Z_DATA = (("0.1", "0.5", "-0.2", "0.8", "-0.6"), ("0.3", "-0.7", "0.4", "0.0", "1.1"))
W_DATA = (("1.0", "-0.5", "0.2", "0.7", "-1.2"), ("-0.3", "0.6", "0.9", "-0.8", "0.4"))
Y_DATA = (("0.5", "-0.3", "1.2", "0.1", "-0.8"), ("1.5", "0.2", "-0.4", "0.9", "0.3"))
X0_DATA = (("0.4", "-0.1", "0.6", "-0.5", "0.2"), ("-0.3", "0.8", "0.1", "-0.6", "0.5"))
X1_DATA = (("1.0", "0.5", "-0.4", "0.3", "-0.9"), ("0.2", "-0.7", "1.1", "0.6", "-0.2"))
COUNTS = ((2, 0, 3, 1, 4), (1, 5, 2, 0, 3))

GIVEN_J3 = ("0.3", "-0.2")

MODELS = (
    "j1_cross_stationary",
    "j2_lags_free_level",
    "j3_driver_given",
    "j4_exog_free",
    "j5_cross_persistence",
    "j6_negbin2",
)

# Symbolic log-densities and scores in (eta_0, eta_1), lambdified for mpmath.
_y_sym, _eta0_sym, _eta1_sym = sp.symbols("y eta0 eta1", real=True)

_nu_sym = sp.Integer(5)
_sigma_sym = sp.exp(_eta1_sym)
_r_sym = _y_sym - _eta0_sym
_const_t_sym = sp.loggamma((_nu_sym + 1) / 2) - sp.loggamma(_nu_sym / 2) - sp.log(_nu_sym * sp.pi) / 2
_ell_t_sym = _const_t_sym - _eta1_sym - (_nu_sym + 1) / 2 * sp.log(1 + (_r_sym * _r_sym) / (_nu_sym * _sigma_sym * _sigma_sym))
_u0_t_sym = sp.diff(_ell_t_sym, _eta0_sym)
_u1_t_sym = sp.diff(_ell_t_sym, _eta1_sym)

_ell_t_fn = sp.lambdify((_y_sym, _eta0_sym, _eta1_sym), _ell_t_sym, modules="mpmath")
_u0_t_fn = sp.lambdify((_y_sym, _eta0_sym, _eta1_sym), _u0_t_sym, modules="mpmath")
_u1_t_fn = sp.lambdify((_y_sym, _eta0_sym, _eta1_sym), _u1_t_sym, modules="mpmath")

_mu_sym = sp.exp(_eta0_sym)
_theta_sym = sp.exp(_eta1_sym)
_ell_nb_sym = (
    sp.loggamma(_y_sym + _theta_sym)
    - sp.loggamma(_theta_sym)
    - sp.loggamma(_y_sym + 1)
    + _theta_sym * sp.log(_theta_sym / (_theta_sym + _mu_sym))
    + _y_sym * sp.log(_mu_sym / (_theta_sym + _mu_sym))
)
_u0_nb_sym = sp.diff(_ell_nb_sym, _eta0_sym)
_u1_nb_sym = sp.diff(_ell_nb_sym, _eta1_sym)

_ell_nb_fn = sp.lambdify((_y_sym, _eta0_sym, _eta1_sym), _ell_nb_sym, modules="mpmath")
_u0_nb_fn = sp.lambdify((_y_sym, _eta0_sym, _eta1_sym), _u0_nb_sym, modules="mpmath")
_u1_nb_fn = sp.lambdify((_y_sym, _eta0_sym, _eta1_sym), _u1_nb_sym, modules="mpmath")

# Each model spec:
#   distrib: "t" or "negbin2"
#   filtered: tuple of predictor indices for levels 0..K-1
#   drivers: tuple of driver predictor indices
#   has_intercepts: whether b0 and g0 are present
#   terms: tuple of (target, source_kind, source_index, lag)
#   has_levels: whether omega_0..omega_{K-1} are global coordinates
#   exog_terms: tuple of (level, covariate_index)
#   start_kind: "stationary", "free", or "given"
#   x0: tuple of decimal strings
MODEL_SPECS = {
    "j1_cross_stationary": {
        "distrib": "t",
        "filtered": (0, 1),
        "drivers": (),
        "has_intercepts": True,
        "terms": (
            (0, "score", 0, 1),
            (0, "level", 0, 1),
            (1, "score", 1, 1),
            (1, "level", 1, 1),
            (0, "score", 1, 1),
            (1, "score", 0, 1),
        ),
        "has_levels": False,
        "exog_terms": (),
        "start_kind": "stationary",
        "x0": ("0.3", "-0.4", "-0.2", "0.25", "0.5", "0.6", "0.1", "0.5", "0.2", "0.05"),
    },
    "j2_lags_free_level": {
        "distrib": "t",
        "filtered": (0, 1),
        "drivers": (),
        "has_intercepts": False,
        "terms": (
            (0, "score", 0, 1),
            (0, "score", 0, 2),
            (0, "level", 0, 1),
            (1, "score", 1, 1),
            (1, "level", 1, 1),
            (1, "level", 1, 2),
            (0, "score", 1, 3),
        ),
        "has_levels": True,
        "exog_terms": (),
        "start_kind": "free",
        "x0": (
            "-0.4",
            "0.25",
            "0.5",
            "0.2",
            "0.5",
            "0.1",
            "0.4",
            "0.2",
            "0.15",
            "0.1",
            "-0.1",
            "0.2",
            "-0.1",
            "-0.35",
            "0.15",
        ),
    },
    "j3_driver_given": {
        "distrib": "t",
        "filtered": (0,),
        "drivers": (1,),
        "has_intercepts": True,
        "terms": (
            (0, "score", 0, 1),
            (0, "level", 0, 1),
            (0, "score", 1, 1),
            (0, "score", 1, 2),
        ),
        "has_levels": False,
        "exog_terms": (),
        "start_kind": "given",
        "x0": ("0.3", "-0.4", "-0.2", "0.25", "0.5", "0.6", "0.2", "-0.1"),
    },
    "j4_exog_free": {
        "distrib": "t",
        "filtered": (0, 1),
        "drivers": (),
        "has_intercepts": True,
        "terms": (
            (0, "score", 0, 1),
            (0, "level", 0, 1),
            (1, "score", 1, 1),
            (1, "level", 1, 1),
            (0, "score", 1, 1),
            (1, "score", 0, 1),
        ),
        "has_levels": False,
        "exog_terms": ((0, 0), (0, 1), (1, 0)),
        "start_kind": "free",
        "x0": (
            "0.3",
            "-0.4",
            "-0.2",
            "0.25",
            "0.5",
            "0.6",
            "0.1",
            "0.5",
            "0.2",
            "0.05",
            "0.3",
            "-0.2",
            "0.1",
            "0.2",
            "-0.1",
            "-0.35",
            "0.15",
        ),
    },
    "j5_cross_persistence": {
        "distrib": "t",
        "filtered": (0, 1),
        "drivers": (),
        "has_intercepts": True,
        "terms": (
            (0, "score", 0, 1),
            (0, "level", 0, 1),
            (1, "score", 1, 1),
            (1, "level", 1, 1),
            (0, "score", 1, 1),
            (1, "score", 0, 1),
            (0, "level", 1, 1),
        ),
        "has_levels": False,
        "exog_terms": (),
        "start_kind": "stationary",
        "x0": ("0.3", "-0.4", "-0.2", "0.25", "0.5", "0.6", "0.1", "0.5", "0.2", "0.05", "0.1"),
    },
    "j6_negbin2": {
        "distrib": "negbin2",
        "filtered": (0, 1),
        "drivers": (),
        "has_intercepts": True,
        "terms": (
            (0, "score", 0, 1),
            (0, "level", 0, 1),
            (1, "score", 1, 1),
            (1, "level", 1, 1),
            (0, "score", 1, 1),
        ),
        "has_levels": False,
        "exog_terms": (),
        "start_kind": "stationary",
        "x0": ("0.5", "0.2", "0.7", "-0.1", "0.3", "0.5", "0.1", "0.4", "0.05"),
    },
}


def to_double_mpf(s):
    return mp.mpf(float(s))


def unit_eval(distrib, y, eta_0, eta_1):
    if distrib == "t":
        return _ell_t_fn(y, eta_0, eta_1), (_u0_t_fn(y, eta_0, eta_1), _u1_t_fn(y, eta_0, eta_1))
    if distrib == "negbin2":
        return _ell_nb_fn(y, eta_0, eta_1), (_u0_nb_fn(y, eta_0, eta_1), _u1_nb_fn(y, eta_0, eta_1))
    raise ValueError("unknown distrib: %r" % (distrib,))


def unpack_coords(x, model):
    spec = MODEL_SPECS[model]
    K = len(spec["filtered"])
    idx = 0
    if spec["has_intercepts"]:
        b0 = x[idx]
        b1 = x[idx + 1]
        g0 = x[idx + 2]
        g1 = x[idx + 3]
        idx += 4
    else:
        b0 = mp.mpf(0)
        b1 = x[idx]
        g0 = mp.mpf(0)
        g1 = x[idx + 1]
        idx += 2
    n_terms = len(spec["terms"])
    coeffs = x[idx : idx + n_terms]
    idx += n_terms
    if spec["has_levels"]:
        levels = x[idx : idx + K]
        idx += K
    else:
        levels = [mp.mpf(0)] * K
    n_exog_terms = len(spec["exog_terms"])
    exog_coeffs = x[idx : idx + n_exog_terms]
    idx += n_exog_terms
    n_series = len(Y_DATA)
    start_kind = spec["start_kind"]
    if start_kind == "stationary":
        starts = [[mp.mpf(0)] * K for _ in range(n_series)]
    elif start_kind == "free":
        starts = []
        for _ in range(n_series):
            starts.append(list(x[idx : idx + K]))
            idx += K
    elif start_kind == "given":
        assert K == 1
        starts = [[to_double_mpf(GIVEN_J3[g])] for g in range(n_series)]
    else:
        raise ValueError("unknown start_kind: %r" % (start_kind,))
    assert idx == len(x)
    return b0, b1, g0, g1, coeffs, levels, exog_coeffs, starts


def objective(x, model):
    spec = MODEL_SPECS[model]
    distrib = spec["distrib"]
    filtered = spec["filtered"]
    drivers = spec["drivers"]
    score_predictors = filtered + drivers
    K = len(filtered)
    n_u = len(score_predictors)
    terms = spec["terms"]
    exog_terms = spec["exog_terms"]

    b0, b1, g0, g1, coeffs, levels, exog_coeffs, starts = unpack_coords(x, model)
    total_ll = mp.mpf(0)
    for g in range(len(Y_DATA)):
        f_hist = [[starts[g][k]] for k in range(K)]
        u_hist = [[] for _ in range(n_u)]
        for t in range(len(Y_DATA[g])):
            z = to_double_mpf(Z_DATA[g][t])
            w = to_double_mpf(W_DATA[g][t])
            y = mp.mpf(COUNTS[g][t]) if distrib == "negbin2" else to_double_mpf(Y_DATA[g][t])
            exog_t = (to_double_mpf(X0_DATA[g][t]), to_double_mpf(X1_DATA[g][t]))

            eta = [b0 + b1 * z, g0 + g1 * w]
            for k in range(K):
                eta[filtered[k]] += f_hist[k][t]

            ell_t, grad_eta = unit_eval(distrib, y, eta[0], eta[1])
            total_ll += ell_t
            for j in range(n_u):
                u_hist[j].append(grad_eta[score_predictors[j]])

            f_next = [levels[k] for k in range(K)]
            for (lev, cov), gamma in zip(exog_terms, exog_coeffs):
                f_next[lev] += gamma * exog_t[cov]
            for (target, src_kind, src_idx, lag), c in zip(terms, coeffs):
                src_t = t + 1 - lag
                if src_t >= 0:
                    if src_kind == "level":
                        f_next[target] += c * f_hist[src_idx][src_t]
                    else:
                        f_next[target] += c * u_hist[src_idx][src_t]
            for k in range(K):
                f_hist[k].append(f_next[k])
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


def compute_all(model, dps):
    with mp.workdps(dps):
        x0 = [to_double_mpf(s) for s in MODEL_SPECS[model]["x0"]]
        f_entries, g_entries, h_entries = compute_fgh(lambda xx: objective(xx, model), x0, dps)
        return f_entries, g_entries, h_entries, x0


def split(x):
    hi = float(x)
    lo = float(x - mp.mpf(hi))
    return hi, lo


def write_data_csv():
    with open("tests/data/reference/engine_recursive_joint_data.csv", "w", newline="\n") as out:
        out.write("series,order,z,w,y,x0,x1,count\n")
        for g in range(len(Y_DATA)):
            for t in range(len(Y_DATA[g])):
                out.write(
                    "%d,%d,%s,%s,%s,%s,%s,%d\n"
                    % (
                        g,
                        t,
                        float(Z_DATA[g][t]).hex(),
                        float(W_DATA[g][t]).hex(),
                        float(Y_DATA[g][t]).hex(),
                        float(X0_DATA[g][t]).hex(),
                        float(X1_DATA[g][t]).hex(),
                        COUNTS[g][t],
                    )
                )


def main():
    tol = mp.mpf("1e-20")
    results = {}
    x0_by_model = {}
    max_rel = mp.mpf(0)

    for model in MODELS:
        r40 = compute_all(model, 40)
        r60 = compute_all(model, 60)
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
                            "FAIL %s d=0 %s[%d,%d] rel diff %s" % (model, kind, i60, j60, rel),
                            file=sys.stderr,
                        )
                        sys.exit(1)
        results[model] = r60[:3]

    write_data_csv()

    with mp.workdps(60):
        with open("tests/data/reference/engine_recursive_joint.csv", "w", newline="\n") as out:
            out.write("model,d,kind,i,j,hi,lo\n")
            for model in MODELS:
                x0 = x0_by_model[model]
                for c, val in enumerate(x0):
                    hi, lo = split(val)
                    out.write("%s,-,x0,%d,0,%s,%s\n" % (model, c, hi.hex(), lo.hex()))
            for model in MODELS:
                r60 = results[model]
                for kind, entries in zip(("F", "g", "H"), r60):
                    for i_idx, j_idx, val in entries:
                        hi, lo = split(val)
                        out.write("%s,0,%s,%d,%d,%s,%s\n" % (model, kind, i_idx, j_idx, hi.hex(), lo.hex()))

    print("ok, max rel diff (40 vs 60 digits):", max_rel)


if __name__ == "__main__":
    main()
