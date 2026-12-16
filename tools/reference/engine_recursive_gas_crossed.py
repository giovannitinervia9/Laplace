"""Reference value, gradient, and Hessian of a crossed-panel recursive Student-t GAS model.

Three firms (the series) f in {0, 1, 2} observed across five years y in {0, 1, 2, 3, 4}:
firm 0 in years 0..4, firm 1 in years 1..3, and firm 2 in years 0..3 (12 observations in
total). Student-t observations with nu = 5 degrees of freedom, location predictor
eta_mu = b0 + b1 * z + a_year + u_firm + f, log-scale predictor eta_sigma = g0 + g1 * w,
sigma = exp(eta_sigma), unscaled score s_t = (nu + 1) * r / (nu * sigma^2 + r^2) with
r = y - eta_mu, and state recursion f_{t+1} = kappa * s_t + xi * f_t starting from f = 0
at each firm's first year, taking each firm's observations in increasing year order.

Identity chart only (xi = x[5]) and no penalty: the objective is -sum ell_t over the 14
coordinates x = (b0, b1, g0, g1, kappa, xi, a_0 .. a_4, u_0 .. u_2) evaluated at X0_STR.
Computed by mpmath differentiation at 40 and 60 decimal digits; exits with status 1 if any
value, gradient, or Hessian entry differs by more than 1e-20 between the two precisions.

Writes tests/data/reference/engine_recursive_gas_crossed.csv (header kind,i,j,hi,lo: x0
for the 14 coordinates, then value, grad, and upper-triangular hess as hi and lo hex
doubles) and tests/data/reference/engine_recursive_gas_crossed_data.csv (header
firm,year,y,z,w: the 12 observations as hex doubles). Run with python -I from the
repository root.
"""

import sys
import mpmath as mp

YEARS = ((0, 1, 2, 3, 4), (1, 2, 3), (0, 1, 2, 3))
Y_DATA = (
    ("0.5", "-0.3", "1.2", "0.1", "-0.8"),
    ("1.5", "0.2", "-0.4"),
    ("0.9", "-1.1", "0.4", "0.6"),
)
Z_DATA = (
    ("0.1", "0.5", "-0.2", "0.8", "-0.6"),
    ("0.3", "-0.7", "0.4"),
    ("-0.5", "0.2", "1.0", "-0.3"),
)
W_DATA = (
    ("1.0", "-0.5", "0.2", "0.7", "-1.2"),
    ("-0.3", "0.6", "0.9"),
    ("0.5", "-0.9", "0.3", "0.1"),
)
X0_STR = (
    "0.3",
    "-0.4",
    "-0.2",
    "0.25",
    "0.6",
    "0.7",
    "0.1",
    "-0.2",
    "0.15",
    "0.05",
    "-0.1",
    "0.15",
    "-0.1",
    "0.2",
)


def to_double_mpf(s):
    return mp.mpf(float(s))


def objective(x):
    nu = mp.mpf(5)
    const_t = mp.loggamma((nu + 1) / 2) - mp.loggamma(nu / 2) - mp.log(nu * mp.pi) / 2
    b0, b1, g0, g1, kappa, xi = x[:6]
    a = x[6:11]
    u = x[11:14]
    total_ll = mp.mpf(0)
    for firm in range(len(YEARS)):
        f = mp.mpf(0)
        for k, year in enumerate(YEARS[firm]):
            y = to_double_mpf(Y_DATA[firm][k])
            z = to_double_mpf(Z_DATA[firm][k])
            w = to_double_mpf(W_DATA[firm][k])
            eta_mu = b0 + b1 * z + a[year] + u[firm] + f
            eta_sigma = g0 + g1 * w
            sigma = mp.exp(eta_sigma)
            r = y - eta_mu
            ell_t = const_t - eta_sigma - (nu + 1) / 2 * mp.log(1 + (r * r) / (nu * sigma * sigma))
            total_ll += ell_t
            s_t = (nu + 1) * r / (nu * sigma * sigma + r * r)
            u_t = s_t
            f = kappa * u_t + xi * f
    return -total_ll


def compute_all(dps):
    with mp.workdps(dps):
        x0 = [to_double_mpf(s) for s in X0_STR]
        val = objective(x0)
        grad = []
        hess = {}
        for i in range(len(x0)):
            def f1(a, idx=i):
                xx = list(x0)
                xx[idx] = a
                return objective(xx)

            grad.append(mp.diff(f1, x0[i]))
            hess[(i, i)] = mp.diff(f1, x0[i], 2)
        for i in range(len(x0)):
            for j in range(i + 1, len(x0)):
                def f2(a, b, idx1=i, idx2=j):
                    xx = list(x0)
                    xx[idx1] = a
                    xx[idx2] = b
                    return objective(xx)

                hess[(i, j)] = mp.diff(f2, (x0[i], x0[j]), (1, 1))
        return val, grad, hess


def split(x):
    hi = float(x)
    lo = float(x - mp.mpf(hi))
    return hi, lo


def main():
    tol = mp.mpf("1e-20")
    max_diff = mp.mpf(0)
    val40, grad40, hess40 = compute_all(40)
    val60, grad60, hess60 = compute_all(60)
    with mp.workdps(60):
        d = abs(val60 - val40)
        if d > max_diff:
            max_diff = d
        if d > tol:
            print("FAIL value diff %s" % (d,), file=sys.stderr)
            sys.exit(1)
        for i in range(len(X0_STR)):
            d = abs(grad60[i] - grad40[i])
            if d > max_diff:
                max_diff = d
            if d > tol:
                print("FAIL grad[%d] diff %s" % (i, d), file=sys.stderr)
                sys.exit(1)
        for i in range(len(X0_STR)):
            for j in range(i, len(X0_STR)):
                d = abs(hess60[(i, j)] - hess40[(i, j)])
                if d > max_diff:
                    max_diff = d
                if d > tol:
                    print("FAIL hess[%d,%d] diff %s" % (i, j, d), file=sys.stderr)
                    sys.exit(1)

        with open("tests/data/reference/engine_recursive_gas_crossed.csv", "w", newline="\n") as out:
            out.write("kind,i,j,hi,lo\n")
            for i, s in enumerate(X0_STR):
                out.write("x0,%d,-1,%s,0x0p+0\n" % (i, float(s).hex()))
            hi, lo = split(val60)
            out.write("value,-1,-1,%s,%s\n" % (hi.hex(), lo.hex()))
            for i in range(len(X0_STR)):
                hi, lo = split(grad60[i])
                out.write("grad,%d,-1,%s,%s\n" % (i, hi.hex(), lo.hex()))
            for i in range(len(X0_STR)):
                for j in range(i, len(X0_STR)):
                    hi, lo = split(hess60[(i, j)])
                    out.write("hess,%d,%d,%s,%s\n" % (i, j, hi.hex(), lo.hex()))

    with open("tests/data/reference/engine_recursive_gas_crossed_data.csv", "w", newline="\n") as out:
        out.write("firm,year,y,z,w\n")
        for firm in range(len(YEARS)):
            for k, year in enumerate(YEARS[firm]):
                out.write(
                    "%d,%d,%s,%s,%s\n"
                    % (
                        firm,
                        year,
                        float(Y_DATA[firm][k]).hex(),
                        float(Z_DATA[firm][k]).hex(),
                        float(W_DATA[firm][k]).hex(),
                    )
                )

    print("ok, max diff (40 vs 60 digits):", max_diff)


if __name__ == "__main__":
    main()
