"""Reference Laplace marginal criterion V(u), V'(u), V''(u), and inner mode xhat for a recursive Student-t gas_joint model.

Reads the four-series panel of 50 points tests/data/reference/engine_recursive_joint_criterion_data.csv
(written by engine_recursive_joint_criterion_data.py) and reuses the predictors, the random intercepts,
the inner solver and the criterion of engine_recursive_gaspq_criterion.py, with the GAS(2, 1) step
replaced by a gas_joint step: one level
f on the location predictor eta_0, driven by two scores, the score of eta_0 (own) and the score of
the log-scale predictor eta_1 (a driver):
    f_{t+1} = xi * f_t + kappa_own * u_{0,t} + kappa_cross * u_{1,t},  f_0 = 0 (stationary start),
with u_t = I_t^{-d} s_t, s_t = (dl_t/deta_0, dl_t/deta_1) and I_t the expected information of
(eta_0, eta_1): for the Student t with nu = 5 held, I_t = diag((nu + 1) / ((nu + 3) sigma^2),
2 nu / (nu + 3)), so I_t^{-d} s_t is taken componentwise. Coordinates
x = (b0, b1, g0, g1, kappa_own, kappa_cross, xi, r_0, .., r_3) on the identity chart (N = 11). The start of
each d is the lowest minimum found in double precision (BFGS from random starts); the other end points
found there are far higher and have an indefinite Hessian.

Evaluated at u0 = log(0.4) for d in {0, 0.5, 1} at 40 and 60 decimal digits; exits with status 1 if
no start converges, if H at xhat is not positive definite, or if V, V', V'', or xhat differ by more
than 1e-20 * max(1, |value|) between the two precisions.

Writes tests/data/reference/engine_recursive_joint_criterion.csv (header d,kind,i,hi,lo; d as a decimal).
Run with python -I from the repository root.
"""

import importlib.util
import sys
import time
import mpmath as mp

SCORE_POWERS = ("0", "0.5", "1")
N_SERIES, T_POINTS = 4, 50
X_STARTS = {
    "0": ("0.2990", "-0.3156", "-0.9340", "0.2101", "0.0996", "0.0749", "0.5817", "0.1726", "0.0746", "0.0511", "-0.2983"),
    "0.5": ("0.2941", "-0.3140", "-0.9513", "0.2897", "0.2265", "0.0957", "0.5324", "0.1279", "0.0672", "0.0771", "-0.2722"),
    "1": ("0.2804", "-0.3141", "-0.9425", "0.2735", "0.4657", "0.1362", "0.4795", "0.0848", "0.0624", "0.1030", "-0.2502"),
}


def read_data():
    data = [[None] * T_POINTS for _ in range(N_SERIES)]
    with open("tests/data/reference/engine_recursive_joint_criterion_data.csv", "r") as f:
        next(f)
        for line in f:
            if line.strip():
                s, t, y, z, w = line.strip().split(",")
                data[int(s)][int(t)] = (float.fromhex(y), float.fromhex(z), float.fromhex(w))
    return data


def load_criterion_module():
    spec = importlib.util.spec_from_file_location(
        "engine_recursive_gaspq_criterion", "tools/reference/engine_recursive_gaspq_criterion.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def objective_joint(x, u, d, data, n_series, t_points):
    nu = mp.mpf(5)
    dd = mp.mpf(d)
    const_t = mp.loggamma((nu + 1) / 2) - mp.loggamma(nu / 2) - mp.log(nu * mp.pi) / 2
    b0, b1, g0, g1, k_own, k_cross, xi = x[:7]
    r_list = x[7:]
    i_sig = 2 * nu / (nu + 3)
    total_ll = mp.mpf(0)
    for s in range(n_series):
        f = mp.mpf(0)
        for t in range(t_points):
            y_f, z_f, w_f = data[s][t]
            y, z, w = mp.mpf(y_f), mp.mpf(z_f), mp.mpf(w_f)
            eta_mu = b0 + b1 * z + r_list[s] + f
            eta_sigma = g0 + g1 * w
            sigma2 = mp.exp(2 * eta_sigma)
            res = y - eta_mu
            q = nu * sigma2 + res * res
            total_ll += const_t - eta_sigma - (nu + 1) / 2 * mp.log(1 + (res * res) / (nu * sigma2))
            s_mu = (nu + 1) * res / q
            s_sig = -1 + (nu + 1) * res * res / q
            i_mu = (nu + 1) / ((nu + 3) * sigma2)
            u_mu = s_mu * i_mu ** (-dd)
            u_sig = s_sig * i_sig ** (-dd)
            f = xi * f + k_own * u_mu + k_cross * u_sig
    tau = mp.exp(u)
    pen = sum(r * r for r in r_list) / (2 * tau * tau) + n_series * (u + mp.log(2 * mp.pi) / 2)
    return -total_ll + pen


def main():
    t0 = time.perf_counter()
    crit = load_criterion_module()
    crit.objective = lambda x, u, d, data: objective_joint(x, u, d, data, crit.N_SERIES, crit.T_POINTS)
    crit.N_SERIES, crit.T_POINTS, crit.N_COORD = N_SERIES, T_POINTS, 7 + N_SERIES

    data = read_data()
    tol = mp.mpf("1e-20")
    results = {}
    max_rel = mp.mpf(0)
    try:
        for d in SCORE_POWERS:
            crit.X_STARTS_STR = (X_STARTS[d],)
            v40, dv40, d2v40, x40 = crit.compute_for_d(float(d), data, 40)
            v60, dv60, d2v60, x60 = crit.compute_for_d(float(d), data, 60)
            with mp.workdps(60):
                for name, a40, a60 in (("V", v40, v60), ("dV", dv40, dv60), ("d2V", d2v40, d2v60)):
                    scale = max(mp.mpf(1), abs(a60))
                    rel = abs(a60 - a40) / scale
                    max_rel = max(max_rel, rel)
                    if abs(a60 - a40) > tol * scale:
                        print("FAIL d=%s %s diff %s (scale %s)" % (d, name, abs(a60 - a40), scale), file=sys.stderr)
                        sys.exit(1)
                for i in range(crit.N_COORD):
                    scale = max(mp.mpf(1), abs(x60[i]))
                    if abs(x60[i] - x40[i]) > tol * scale:
                        print("FAIL d=%s xhat[%d] diff %s" % (d, i, abs(x60[i] - x40[i])), file=sys.stderr)
                        sys.exit(1)
            results[d] = (v60, dv60, d2v60, x60)
            print("d=%s V %s V' %s V'' %s" % (d, mp.nstr(v60, 17), mp.nstr(dv60, 17), mp.nstr(d2v60, 17)), file=sys.stderr)
    except RuntimeError as exc:
        print("FAIL: %s" % (exc,), file=sys.stderr)
        sys.exit(1)

    with mp.workdps(60):
        with open("tests/data/reference/engine_recursive_joint_criterion.csv", "w", newline="\n") as out:
            out.write("d,kind,i,hi,lo\n")
            for d in SCORE_POWERS:
                v_val, dv_val, d2v_val, xhat = results[d]
                for kind, val in (("V", v_val), ("dV", dv_val), ("d2V", d2v_val)):
                    hi, lo = crit.split(val)
                    out.write("%s,%s,0,%s,%s\n" % (d, kind, hi.hex(), lo.hex()))
                for i, xi in enumerate(xhat):
                    hi, lo = crit.split(xi)
                    out.write("%s,xhat,%d,%s,%s\n" % (d, i, hi.hex(), lo.hex()))

    print("ok, max rel diff (40 vs 60 digits): %s, elapsed: %.2f s" % (max_rel, time.perf_counter() - t0))


if __name__ == "__main__":
    main()
