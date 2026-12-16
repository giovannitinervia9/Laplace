"""Reference order-3 outer pass tau = grad_x tr(W H(x)) of recursive GAS models with scaled score.

Uses the same two-series data and three models (t, gamma, poisson) as engine_recursive_score.py at
each model's X0 for d in ("0", "1", "0.37"), with W = w1 w1' + w2 w2' where w1_c = (c + 1) / N * 0.3
and w2_c = (-1)^c * 0.2. Computes tau_c = sum_{k=1,2} D3F[w_k, w_k, e_c] by mp.diff at 40 and 60
decimal digits; exits with status 1 if any entry differs by more than 1e-20 * max(1, |value|).

Writes tests/data/reference/engine_recursive_outer.csv (header model,d,kind,i,hi,lo: w1 and w2 rows
per model with d = -, then tau rows per (model, d) as hi and lo hex doubles). Run with python -I
from the repository root.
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


def compute_tau(model, d_str, dps):
    with mp.workdps(dps):
        x0 = [to_double_mpf(s) for s in X0_BY_MODEL[model]]
        d = to_double_mpf(d_str)
        n_coords = len(x0)
        w1, w2 = make_weights(n_coords)
        tau = []
        for c in range(n_coords):
            total = mp.mpf(0)
            for a in (w1, w2):
                def g(s, t, vec=a, idx=c):
                    xx = [x0[j] + s * vec[j] for j in range(n_coords)]
                    xx[idx] += t
                    return objective(xx, model, d)

                total += mp.diff(g, (0, 0), (2, 1))
            tau.append(total)
        return tau, w1, w2


def split(x):
    hi = float(x)
    lo = float(x - mp.mpf(hi))
    return hi, lo


def main():
    tol = mp.mpf("1e-20")
    results = {}
    weights = {}
    max_rel = mp.mpf(0)
    for model in MODELS:
        n_coords = len(X0_BY_MODEL[model])
        for d_str in D_VALUES:
            tau40, _, _ = compute_tau(model, d_str, 40)
            tau60, w1, w2 = compute_tau(model, d_str, 60)
            weights[model] = (w1, w2)
            with mp.workdps(60):
                for c in range(n_coords):
                    scale = max(mp.mpf(1), abs(tau60[c]))
                    rel = abs(tau60[c] - tau40[c]) / scale
                    if rel > max_rel:
                        max_rel = rel
                    if rel > tol:
                        print("FAIL %s d=%s tau[%d] rel diff %s" % (model, d_str, c, rel), file=sys.stderr)
                        sys.exit(1)
            results[(model, d_str)] = tau60

    with mp.workdps(60):
        with open("tests/data/reference/engine_recursive_outer.csv", "w", newline="\n") as out:
            out.write("model,d,kind,i,hi,lo\n")
            for model in MODELS:
                w1, w2 = weights[model]
                for c, val in enumerate(w1):
                    hi, lo = split(val)
                    out.write("%s,-,w1,%d,%s,%s\n" % (model, c, hi.hex(), lo.hex()))
                for c, val in enumerate(w2):
                    hi, lo = split(val)
                    out.write("%s,-,w2,%d,%s,%s\n" % (model, c, hi.hex(), lo.hex()))
            for model in MODELS:
                n_coords = len(X0_BY_MODEL[model])
                for d_str in D_VALUES:
                    tau = results[(model, d_str)]
                    for c in range(n_coords):
                        hi, lo = split(tau[c])
                        out.write("%s,%s,tau,%d,%s,%s\n" % (model, d_str, c, hi.hex(), lo.hex()))

    print("ok, max rel diff (40 vs 60 digits):", max_rel)


if __name__ == "__main__":
    main()
