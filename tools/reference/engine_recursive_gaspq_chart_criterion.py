"""Reference Laplace marginal criterion V(u), V'(u), V''(u), and inner mode yhat for a recursive Student-t GAS(2, 1) model on the pacf_ar(1) chart.

Reuses the three-series dataset, model, and inner solver of engine_recursive_gaspq_criterion.py
with coordinate 6 (xi_1) mapped through xi_1 = tanh(y_6). The criterion integrates in y with no
Jacobian: V(u) = F(yhat; u) + (1/2) * log det H_y - (10/2) * log(2 * pi), where H_y is the 10 x 10
Hessian of F in y at the inner minimum yhat.

Evaluated at u0 = log(0.4) for d in {0, 1} at 40 and 60 decimal digits; exits with status 1 if no
start converges, if H_y at yhat is not positive definite, or if V, V', V'', or yhat differ by more
than 1e-20 * max(1, |value|) between the two precisions.

Writes tests/data/reference/engine_recursive_gaspq_chart_criterion.csv (header d,kind,i,hi,lo).
Run with python -I from the repository root.
"""

import importlib.util
import sys
import time
import mpmath as mp


def load_criterion_module():
    spec = importlib.util.spec_from_file_location(
        "engine_recursive_gaspq_criterion", "tools/reference/engine_recursive_gaspq_criterion.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    t0 = time.perf_counter()
    crit = load_criterion_module()
    orig_objective = crit.objective

    def objective_y(x, u, d, data):
        xx = list(x)
        xx[6] = mp.tanh(x[6])
        return orig_objective(xx, u, d, data)

    crit.objective = objective_y

    with mp.workdps(60):
        # Include a start in the basin of the d = 1 optimum (the three identity-chart starts
        # do not converge under solve_inner's damped Newton on the tanh chart for d = 1).
        extra_starts = (
            ("0.44", "-0.32", "-1.24", "0.11", "-0.59", "0.53", "-0.04", "-0.26", "0.04", "0.22"),
        )
        mapped_starts = []
        for start in crit.X_STARTS_STR + extra_starts:
            s_list = list(start)
            s_list[6] = repr(float(mp.atanh(mp.mpf(start[6]))))
            mapped_starts.append(tuple(s_list))
        crit.X_STARTS_STR = tuple(mapped_starts)

    data = crit.read_data()
    tol = mp.mpf("1e-20")
    results = {}
    max_rel = mp.mpf(0)

    try:
        for d in crit.SCORE_POWERS:
            v40, dv40, d2v40, x40 = crit.compute_for_d(d, data, 40)
            v60, dv60, d2v60, x60 = crit.compute_for_d(d, data, 60)
            with mp.workdps(60):
                for name, a40, a60 in (("V", v40, v60), ("dV", dv40, dv60), ("d2V", d2v40, d2v60)):
                    scale = max(mp.mpf(1), abs(a60))
                    rel = abs(a60 - a40) / scale
                    if rel > max_rel:
                        max_rel = rel
                    if abs(a60 - a40) > tol * scale:
                        print("FAIL d=%d %s diff %s (scale %s)" % (d, name, abs(a60 - a40), scale), file=sys.stderr)
                        sys.exit(1)
                for i in range(crit.N_COORD):
                    scale = max(mp.mpf(1), abs(x60[i]))
                    if abs(x60[i] - x40[i]) > tol * scale:
                        print("FAIL d=%d xhat[%d] diff %s" % (d, i, abs(x60[i] - x40[i])), file=sys.stderr)
                        sys.exit(1)
            results[d] = (v60, dv60, d2v60, x60)
    except RuntimeError as exc:
        print("FAIL: %s" % (exc,), file=sys.stderr)
        sys.exit(1)

    with mp.workdps(60):
        with open("tests/data/reference/engine_recursive_gaspq_chart_criterion.csv", "w", newline="\n") as out:
            out.write("d,kind,i,hi,lo\n")
            for d in crit.SCORE_POWERS:
                v_val, dv_val, d2v_val, xhat = results[d]
                for kind, val in (("V", v_val), ("dV", dv_val), ("d2V", d2v_val)):
                    hi, lo = crit.split(val)
                    out.write("%d,%s,0,%s,%s\n" % (d, kind, hi.hex(), lo.hex()))
                for i, xi in enumerate(xhat):
                    hi, lo = crit.split(xi)
                    out.write("%d,xhat,%d,%s,%s\n" % (d, i, hi.hex(), lo.hex()))

    elapsed = time.perf_counter() - t0
    print("ok, max rel diff (40 vs 60 digits): %s, elapsed: %.2f s" % (max_rel, elapsed))


if __name__ == "__main__":
    main()
