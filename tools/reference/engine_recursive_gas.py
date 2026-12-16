"""Reference value, gradient, and Hessian of a two-series recursive Student-t GAS model.

Two independent series g in {0, 1}, each with five time points t = 0..4, Student-t
observations with nu = 5 degrees of freedom, location predictor eta_mu = b0 + b1 * z + u_g + f,
log-scale predictor eta_sigma = g0 + g1 * w, sigma = exp(eta_sigma), unscaled score
s_t = (nu + 1) * r / (nu * sigma^2 + r^2) with r = y - eta_mu, and state recursion
f_{t+1} = kappa * s_t + xi * f_t starting from f_0 = 0. The penalized negative log-likelihood
is -sum ell_t + (u1^2 + u2^2) / (2 * tau^2) with tau = 0.8 and eight coordinates
x = (b0, b1, g0, g1, kappa, xi_coord, u1, u2).

Evaluated under two charts for the sixth coordinate: "identity" (xi = xi_coord) and "atanh"
(xi = tanh(xi_coord)), at the same point X0_STR. Computed by mpmath differentiation at 40 and
60 decimal digits; exits with status 1 if any value, gradient, or Hessian entry differs by
more than 1e-20 between the two precisions.

Writes tests/data/reference/engine_recursive_gas.csv (header chart,kind,i,j,hi,lo: x0, tau,
and penalty under chart = all, then value, grad, and upper-triangular hess for each chart as
hi and lo hex doubles) and tests/data/reference/engine_recursive_gas_data.csv (header
series,t,y,z,w: the ten observations as hex doubles). Run with python -I from the repository
root.
"""

import sys
import mpmath as mp

Y_DATA = (("0.5", "-0.3", "1.2", "0.1", "-0.8"), ("1.5", "0.2", "-0.4", "0.9", "0.3"))
Z_DATA = (("0.1", "0.5", "-0.2", "0.8", "-0.6"), ("0.3", "-0.7", "0.4", "0.0", "1.1"))
W_DATA = (("1.0", "-0.5", "0.2", "0.7", "-1.2"), ("-0.3", "0.6", "0.9", "-0.8", "0.4"))
X0_STR = ("0.3", "-0.4", "-0.2", "0.25", "0.6", "0.7", "0.15", "-0.1")
TAU_STR = "0.8"
CHARTS = ("identity", "atanh")


def to_double_mpf(s):
    return mp.mpf(float(s))


def objective(x, chart):
    nu = mp.mpf(5)
    tau = to_double_mpf(TAU_STR)
    const_t = mp.loggamma((nu + 1) / 2) - mp.loggamma(nu / 2) - mp.log(nu * mp.pi) / 2
    b0, b1, g0, g1, kappa, xi_coord, u1, u2 = x
    if chart == "identity":
        xi = xi_coord
    elif chart == "atanh":
        xi = mp.tanh(xi_coord)
    else:
        raise ValueError("unknown chart: %r" % (chart,))
    total_ll = mp.mpf(0)
    for g, u_g in ((0, u1), (1, u2)):
        f = mp.mpf(0)
        for t in range(len(Y_DATA[g])):
            y = to_double_mpf(Y_DATA[g][t])
            z = to_double_mpf(Z_DATA[g][t])
            w = to_double_mpf(W_DATA[g][t])
            eta_mu = b0 + b1 * z + u_g + f
            eta_sigma = g0 + g1 * w
            sigma = mp.exp(eta_sigma)
            r = y - eta_mu
            ell_t = const_t - eta_sigma - (nu + 1) / 2 * mp.log(1 + (r * r) / (nu * sigma * sigma))
            total_ll += ell_t
            s_t = (nu + 1) * r / (nu * sigma * sigma + r * r)
            u_t = s_t
            f = kappa * u_t + xi * f
    return -total_ll + (u1 * u1 + u2 * u2) / (2 * tau * tau)


def compute_all(chart, dps):
    with mp.workdps(dps):
        x0 = [to_double_mpf(s) for s in X0_STR]
        val = objective(x0, chart)
        grad = []
        hess = {}
        for i in range(len(x0)):
            def f1(a, idx=i):
                xx = list(x0)
                xx[idx] = a
                return objective(xx, chart)

            grad.append(mp.diff(f1, x0[i]))
            hess[(i, i)] = mp.diff(f1, x0[i], 2)
        for i in range(len(x0)):
            for j in range(i + 1, len(x0)):
                def f2(a, b, idx1=i, idx2=j):
                    xx = list(x0)
                    xx[idx1] = a
                    xx[idx2] = b
                    return objective(xx, chart)

                hess[(i, j)] = mp.diff(f2, (x0[i], x0[j]), (1, 1))
        return val, grad, hess


def split(x):
    hi = float(x)
    lo = float(x - mp.mpf(hi))
    return hi, lo


def main():
    tol = mp.mpf("1e-20")
    results = {}
    max_diff = mp.mpf(0)
    for chart in CHARTS:
        val40, grad40, hess40 = compute_all(chart, 40)
        val60, grad60, hess60 = compute_all(chart, 60)
        with mp.workdps(60):
            d = abs(val60 - val40)
            if d > max_diff:
                max_diff = d
            if d > tol:
                print("FAIL %s value diff %s" % (chart, d), file=sys.stderr)
                sys.exit(1)
            for i in range(len(X0_STR)):
                d = abs(grad60[i] - grad40[i])
                if d > max_diff:
                    max_diff = d
                if d > tol:
                    print("FAIL %s grad[%d] diff %s" % (chart, i, d), file=sys.stderr)
                    sys.exit(1)
            for i in range(len(X0_STR)):
                for j in range(i, len(X0_STR)):
                    d = abs(hess60[(i, j)] - hess40[(i, j)])
                    if d > max_diff:
                        max_diff = d
                    if d > tol:
                        print("FAIL %s hess[%d,%d] diff %s" % (chart, i, j, d), file=sys.stderr)
                        sys.exit(1)
        results[chart] = (val60, grad60, hess60)

    with mp.workdps(60):
        x0 = [to_double_mpf(s) for s in X0_STR]
        tau = to_double_mpf(TAU_STR)
        penalty = (x0[6] * x0[6] + x0[7] * x0[7]) / (2 * tau * tau)
        pen_hi, pen_lo = split(penalty)

        with open("tests/data/reference/engine_recursive_gas.csv", "w", newline="\n") as out:
            out.write("chart,kind,i,j,hi,lo\n")
            for i, s in enumerate(X0_STR):
                out.write("all,x0,%d,-1,%s,0x0p+0\n" % (i, float(s).hex()))
            out.write("all,tau,-1,-1,%s,0x0p+0\n" % (float(TAU_STR).hex(),))
            out.write("all,penalty,-1,-1,%s,%s\n" % (pen_hi.hex(), pen_lo.hex()))
            for chart in CHARTS:
                val, grad, hess = results[chart]
                hi, lo = split(val)
                out.write("%s,value,-1,-1,%s,%s\n" % (chart, hi.hex(), lo.hex()))
                for i in range(len(X0_STR)):
                    hi, lo = split(grad[i])
                    out.write("%s,grad,%d,-1,%s,%s\n" % (chart, i, hi.hex(), lo.hex()))
                for i in range(len(X0_STR)):
                    for j in range(i, len(X0_STR)):
                        hi, lo = split(hess[(i, j)])
                        out.write("%s,hess,%d,%d,%s,%s\n" % (chart, i, j, hi.hex(), lo.hex()))

    with open("tests/data/reference/engine_recursive_gas_data.csv", "w", newline="\n") as out:
        out.write("series,t,y,z,w\n")
        for g in range(len(Y_DATA)):
            for t in range(len(Y_DATA[g])):
                out.write(
                    "%d,%d,%s,%s,%s\n"
                    % (g, t, float(Y_DATA[g][t]).hex(), float(Z_DATA[g][t]).hex(), float(W_DATA[g][t]).hex())
                )

    print("ok, max diff (40 vs 60 digits):", max_diff)


if __name__ == "__main__":
    main()
