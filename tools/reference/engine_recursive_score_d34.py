"""Reference third and fourth derivatives of the scaled score u = K^{-d} s in two linear predictors.

Three models with E = 2 linear predictors (eta_0, eta_1) and state predictor G = 0, where
u(eta_0, eta_1) = K^{-d} * s with s = d ell / d eta_0 and K = -E[d^2 ell / d eta_0^2]:
- t: Student t with nu = 5 held, theta_0 = mu = eta_0 (identity), theta_1 = sigma = exp(eta_1).
- gamma: gamma1_distrib with mean mu = exp(eta_0) and dispersion phi = exp(eta_1).
- poisson: mean mu = exp(eta_0); eta_1 is present but unused (every derivative involving index 1 is 0).

Evaluated for d in ("0", "1", "0.37", "-0.5") at three points per model, for orders 3 and 4 and every
sorted index tuple in {0, 1} (indexed by n1, the count of 1s), by mpmath differentiation at 40 and 60
decimal digits; exits with status 1 if any value differs between the two precisions by more than
1e-20 * max(1, |value|).

Writes tests/data/reference/engine_recursive_score_d34.csv (header model,d,point,order,n1,hi,lo: point
0, 1, 2; hi and lo the double-double split as hex doubles from the 60-digit values). Run with
python -I from the repository root.
"""

import sys
import mpmath as mp

MODELS = ("t", "gamma", "poisson")
D_VALUES = ("0", "1", "0.37", "-0.5")

POINTS_BY_MODEL = {
    "t": (("0.3", "-0.2", "0.5"), ("-0.4", "0.25", "1.7"), ("1.1", "0.6", "-0.9")),
    "gamma": (("0.2", "-0.5", "0.8"), ("-0.3", "0.2", "2.6"), ("0.7", "-1.0", "0.4")),
    "poisson": (("0.4", "0", "3"), ("-0.5", "0", "0"), ("1.2", "0", "5")),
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


def scaled_score_value(model, y, eta_0, eta_1, d):
    if model == "t":
        _, s, K = unit_terms_t(y, eta_0, eta_1)
    elif model == "gamma":
        _, s, K = unit_terms_gamma(y, eta_0, eta_1)
    elif model == "poisson":
        _, s, K = unit_terms_poisson(y, eta_0)
    else:
        raise ValueError("unknown model: %r" % (model,))
    return s if d == 0 else mp.power(K, -d) * s


def compute_point(model, d_str, pt_strs, dps):
    with mp.workdps(dps):
        eta_0 = to_double_mpf(pt_strs[0])
        eta_1 = to_double_mpf(pt_strs[1])
        y = to_double_mpf(pt_strs[2])
        d = to_double_mpf(d_str)

        def u(a, b):
            return scaled_score_value(model, y, a, b, d)

        out = {}
        for n in (3, 4):
            for n1 in range(n + 1):
                out[(n, n1)] = mp.diff(lambda a, b: u(a, b), (eta_0, eta_1), (n - n1, n1))
        return out


def split(x):
    hi = float(x)
    lo = float(x - mp.mpf(hi))
    return hi, lo


def main():
    tol = mp.mpf("1e-20")
    results = {}
    max_rel = mp.mpf(0)

    for model in MODELS:
        pts = POINTS_BY_MODEL[model]
        for d_str in D_VALUES:
            for pt_idx, pt_strs in enumerate(pts):
                v40 = compute_point(model, d_str, pt_strs, 40)
                v60 = compute_point(model, d_str, pt_strs, 60)
                with mp.workdps(60):
                    for n in (3, 4):
                        for n1 in range(n + 1):
                            diff = abs(v60[(n, n1)] - v40[(n, n1)])
                            scale = max(mp.mpf(1), abs(v60[(n, n1)]))
                            rel = diff / scale
                            if rel > max_rel:
                                max_rel = rel
                            if diff > tol * scale:
                                print(
                                    "FAIL %s d=%s point=%d order=%d n1=%d diff=%s scale=%s"
                                    % (model, d_str, pt_idx, n, n1, diff, scale),
                                    file=sys.stderr,
                                )
                                sys.exit(1)
                results[(model, d_str, pt_idx)] = v60

    with mp.workdps(60):
        with open("tests/data/reference/engine_recursive_score_d34.csv", "w", newline="\n") as out:
            out.write("model,d,point,order,n1,hi,lo\n")
            for model in MODELS:
                pts = POINTS_BY_MODEL[model]
                for d_str in D_VALUES:
                    for pt_idx in range(len(pts)):
                        v60 = results[(model, d_str, pt_idx)]
                        for n in (3, 4):
                            for n1 in range(n + 1):
                                hi, lo = split(v60[(n, n1)])
                                out.write(
                                    "%s,%s,%d,%d,%d,%s,%s\n"
                                    % (model, d_str, pt_idx, n, n1, hi.hex(), lo.hex())
                                )

    print("ok, max rel diff (40 vs 60 digits):", max_rel)


if __name__ == "__main__":
    main()
