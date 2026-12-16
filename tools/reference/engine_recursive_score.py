"""Reference values, gradients, and Hessians of recursive GAS models with scaled score u = K^{-d} s.

Two independent series g in {0, 1}, each with five time points t = 0..4, with no group effects and
no penalties. State recursion f_{t+1} = kappa * u_t + xi * f_t starting from f_0 = 0 (identity
chart), where u_t = K_t^{-d} * (d ell_t / d eta_0) and K_t = -E[d^2 ell_t / d eta_0^2] is the
expected information of linear predictor eta_0.

Three models:
- t: Student t with nu = 5 held, eta_0 = b0 + b1 * z + f (location, identity),
  eta_1 = g0 + g1 * w (log sigma), K = (nu + 1) / ((nu + 3) * sigma^2),
  x = (b0, b1, g0, g1, kappa, xi).
- gamma: gamma1_distrib with mean mu = exp(eta_0), eta_0 = b0 + b1 * z + f, dispersion
  phi = exp(eta_1), eta_1 = g0 + g1 * w, shape 1 / phi and scale mu * phi, K = 1 / phi,
  x = (b0, b1, g0, g1, kappa, xi).
- poisson: mean mu = exp(eta_0), eta_0 = b0 + b1 * z + f, K = mu,
  x = (b0, b1, kappa, xi).

Evaluated for d in ("0", "1", "0.37", "-0.5") at each model's X0 by mpmath differentiation at 40
and 60 decimal digits; exits with status 1 if any value, gradient, or Hessian entry differs by
more than 1e-20 between the two precisions. Also verifies each closed form for K against
-E[d^2 ell / d eta_0^2] by mp.quad (t, gamma) or mp.nsum (poisson) at three points to within 1e-30,
exiting with status 1 on failure.

Writes tests/data/reference/engine_recursive_score.csv (header model,d,kind,i,j,hi,lo: x0 rows per
model with d = -, then value, grad, and upper-triangular hess per (model, d) as hi and lo hex
doubles) and tests/data/reference/engine_recursive_score_data.csv (header
series,t,z,w,y_t,y_gamma,y_poisson as hex doubles). Run with python -I from the repository root.
"""

import sys
import mpmath as mp

Z_DATA = (("0.1", "0.5", "-0.2", "0.8", "-0.6"), ("0.3", "-0.7", "0.4", "0.0", "1.1"))
W_DATA = (("1.0", "-0.5", "0.2", "0.7", "-1.2"), ("-0.3", "0.6", "0.9", "-0.8", "0.4"))
Y_DATA = (("0.5", "-0.3", "1.2", "0.1", "-0.8"), ("1.5", "0.2", "-0.4", "0.9", "0.3"))
Y_GAMMA = (("0.8", "1.9", "0.4", "2.6", "1.1"), ("3.1", "0.7", "1.4", "0.5", "2.2"))
Y_POIS = (("1", "0", "3", "2", "0"), ("4", "1", "0", "2", "5"))

MODELS = ("t", "gamma", "poisson")
D_VALUES = ("0", "1", "0.37", "-0.5")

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


def check_closed_forms():
    pts = (("0.1", "-0.2"), ("-0.4", "0.3"), ("0.7", "0.0"))
    tol = mp.mpf("1e-30")
    with mp.workdps(60):
        nu = mp.mpf(5)
        const_t = mp.loggamma((nu + 1) / 2) - mp.loggamma(nu / 2) - mp.log(nu * mp.pi) / 2
        for e0_s, e1_s in pts:
            eta_0 = mp.mpf(e0_s)
            eta_1 = mp.mpf(e1_s)

            # Student t
            sigma = mp.exp(eta_1)
            A = nu * sigma * sigma
            K_t = (nu + 1) / ((nu + 3) * sigma * sigma)

            def integrand_t(y):
                r = y - eta_0
                denom = A + r * r
                ell = const_t - eta_1 - (nu + 1) / 2 * mp.log(1 + (r * r) / A)
                neg_d2 = (nu + 1) * (A - r * r) / (denom * denom)
                return mp.exp(ell) * neg_d2

            num_t = mp.quad(integrand_t, [-mp.inf, eta_0, mp.inf])
            diff_t = abs(num_t - K_t)
            if diff_t > tol:
                print("FAIL closed form t at (%s, %s): diff %s" % (e0_s, e1_s, diff_t), file=sys.stderr)
                sys.exit(1)

            # Gamma
            mu = mp.exp(eta_0)
            phi = mp.exp(eta_1)
            shape = 1 / phi
            K_g = shape

            def integrand_g(y):
                ell = (shape - 1) * mp.log(y) - shape * (y / mu) - mp.loggamma(shape) - shape * (eta_0 + eta_1)
                neg_d2 = shape * (y / mu)
                return mp.exp(ell) * neg_d2

            num_g = mp.quad(integrand_g, [0, mu, mp.inf])
            diff_g = abs(num_g - K_g)
            if diff_g > tol:
                print("FAIL closed form gamma at (%s, %s): diff %s" % (e0_s, e1_s, diff_g), file=sys.stderr)
                sys.exit(1)

            # Poisson
            K_p = mu

            def term_p(y):
                ell = y * eta_0 - mu - mp.loggamma(y + 1)
                return mp.exp(ell) * mu

            num_p = mp.nsum(term_p, [0, mp.inf])
            diff_p = abs(num_p - K_p)
            if diff_p > tol:
                print("FAIL closed form poisson at (%s,): diff %s" % (e0_s, diff_p), file=sys.stderr)
                sys.exit(1)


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


def compute_all(model, d_str, dps):
    with mp.workdps(dps):
        x0 = [to_double_mpf(s) for s in X0_BY_MODEL[model]]
        d = to_double_mpf(d_str)
        val = objective(x0, model, d)
        grad = []
        hess = {}
        for i in range(len(x0)):
            def f1(a, idx=i):
                xx = list(x0)
                xx[idx] = a
                return objective(xx, model, d)

            grad.append(mp.diff(f1, x0[i]))
            hess[(i, i)] = mp.diff(f1, x0[i], 2)
        for i in range(len(x0)):
            for j in range(i + 1, len(x0)):
                def f2(a, b, idx1=i, idx2=j):
                    xx = list(x0)
                    xx[idx1] = a
                    xx[idx2] = b
                    return objective(xx, model, d)

                hess[(i, j)] = mp.diff(f2, (x0[i], x0[j]), (1, 1))
        return val, grad, hess


def split(x):
    hi = float(x)
    lo = float(x - mp.mpf(hi))
    return hi, lo


def main():
    check_closed_forms()

    tol = mp.mpf("1e-20")
    results = {}
    max_diff = mp.mpf(0)
    for model in MODELS:
        n_coords = len(X0_BY_MODEL[model])
        for d_str in D_VALUES:
            val40, grad40, hess40 = compute_all(model, d_str, 40)
            val60, grad60, hess60 = compute_all(model, d_str, 60)
            with mp.workdps(60):
                diff = abs(val60 - val40)
                if diff > max_diff:
                    max_diff = diff
                if diff > tol:
                    print("FAIL %s d=%s value diff %s" % (model, d_str, diff), file=sys.stderr)
                    sys.exit(1)
                for i in range(n_coords):
                    diff = abs(grad60[i] - grad40[i])
                    if diff > max_diff:
                        max_diff = diff
                    if diff > tol:
                        print("FAIL %s d=%s grad[%d] diff %s" % (model, d_str, i, diff), file=sys.stderr)
                        sys.exit(1)
                for i in range(n_coords):
                    for j in range(i, n_coords):
                        diff = abs(hess60[(i, j)] - hess40[(i, j)])
                        if diff > max_diff:
                            max_diff = diff
                        if diff > tol:
                            print("FAIL %s d=%s hess[%d,%d] diff %s" % (model, d_str, i, j, diff), file=sys.stderr)
                            sys.exit(1)
            results[(model, d_str)] = (val60, grad60, hess60)

    with mp.workdps(60):
        with open("tests/data/reference/engine_recursive_score.csv", "w", newline="\n") as out:
            out.write("model,d,kind,i,j,hi,lo\n")
            for model in MODELS:
                for i, s in enumerate(X0_BY_MODEL[model]):
                    out.write("%s,-,x0,%d,-1,%s,0x0p+0\n" % (model, i, float(s).hex()))
            for model in MODELS:
                n_coords = len(X0_BY_MODEL[model])
                for d_str in D_VALUES:
                    val, grad, hess = results[(model, d_str)]
                    hi, lo = split(val)
                    out.write("%s,%s,value,-1,-1,%s,%s\n" % (model, d_str, hi.hex(), lo.hex()))
                    for i in range(n_coords):
                        hi, lo = split(grad[i])
                        out.write("%s,%s,grad,%d,-1,%s,%s\n" % (model, d_str, i, hi.hex(), lo.hex()))
                    for i in range(n_coords):
                        for j in range(i, n_coords):
                            hi, lo = split(hess[(i, j)])
                            out.write("%s,%s,hess,%d,%d,%s,%s\n" % (model, d_str, i, j, hi.hex(), lo.hex()))

    with open("tests/data/reference/engine_recursive_score_data.csv", "w", newline="\n") as out:
        out.write("series,t,z,w,y_t,y_gamma,y_poisson\n")
        for g in range(len(Z_DATA)):
            for t in range(len(Z_DATA[g])):
                out.write(
                    "%d,%d,%s,%s,%s,%s,%s\n"
                    % (
                        g,
                        t,
                        float(Z_DATA[g][t]).hex(),
                        float(W_DATA[g][t]).hex(),
                        float(Y_DATA[g][t]).hex(),
                        float(Y_GAMMA[g][t]).hex(),
                        float(Y_POIS[g][t]).hex(),
                    )
                )

    print("ok, max diff (40 vs 60 digits):", max_diff)


if __name__ == "__main__":
    main()
