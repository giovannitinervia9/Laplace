"""Reference order-3 and order-4 outer passes of recursive GAS(p, q) models on the PACF-AR chart.

Uses the two-series Student t (nu = 5) data and objective of engine_recursive_gaspq.py for two
models (p2q2_shared_level, p4q4_free) at each model's y0 for d in ("0", "1"), where the xi
coordinates are mapped through the inverse of pacf_ar_bijector(q) (r_k = tanh(y_k), Durbin-Levinson
recursion to phi^(q) = xi) and y0 is the double-rounded forward image of X0. With W = w1 w1' +
w2 w2' and directions v1, v2 from engine_recursive_gaspq_outer.py, computes tau, T[v_a] (r >= c),
T[v_a, v_b], and q_{a,b} in y by mp.diff at 40 and 60 decimal digits; exits with status 1 if any
entry differs by more than 1e-20 * max(1, |value|).

Writes tests/data/reference/engine_recursive_gaspq_chart.csv (header model,d,kind,i,j,hi,lo: y rows
per model with d = -, i = c, j = 0, then tau, T, TT and q rows per (model, d) as hi and lo hex
doubles). Run with python -I from the repository root.
"""

import importlib.util
import sys
import time
import mpmath as mp

MODELS = ("p2q2_shared_level", "p4q4_free")
D_VALUES = ("0", "1")


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def xi_slice(gaspq_mod, model):
    p, q, _, has_level, _ = gaspq_mod.MODEL_SPECS[model]
    xi0 = (0 if has_level else 1) + 3 + p
    return xi0, q


def pacf_ar_forward(xi):
    q = len(xi)
    phi = list(xi)
    y = [mp.mpf(0)] * q
    for k in range(q, 0, -1):
        rk = phi[k - 1]
        y[k - 1] = mp.atanh(rk)
        if k > 1:
            denom = mp.mpf(1) - rk * rk
            phi_prev = [(phi[j] + rk * phi[k - 2 - j]) / denom for j in range(k - 1)]
            phi = phi_prev
    return y


def pacf_ar_inverse(y_xi):
    q = len(y_xi)
    r = [mp.tanh(v) for v in y_xi]
    phi = [r[0]]
    for k in range(2, q + 1):
        rk = r[k - 1]
        phi_next = [phi[j] - rk * phi[k - 2 - j] for j in range(k - 1)]
        phi_next.append(rk)
        phi = phi_next
    return phi


class ChartGaspqModule:
    def __init__(self, gaspq_mod):
        self._gaspq = gaspq_mod
        self.to_double_mpf = gaspq_mod.to_double_mpf
        self.MODEL_SPECS = {}
        self.y0_by_model = {}
        with mp.workdps(60):
            for model, spec in gaspq_mod.MODEL_SPECS.items():
                p, q, start_kind, has_level, x0_str = spec
                xi0 = (0 if has_level else 1) + 3 + p
                x0 = [gaspq_mod.to_double_mpf(s) for s in x0_str]
                y_xi = pacf_ar_forward(x0[xi0 : xi0 + q])
                y0 = list(x0)
                for j in range(q):
                    y0[xi0 + j] = mp.mpf(float(y_xi[j]))
                y0_str = tuple(repr(float(v)) for v in y0)
                self.MODEL_SPECS[model] = (p, q, start_kind, has_level, y0_str)
                self.y0_by_model[model] = [gaspq_mod.to_double_mpf(s) for s in y0_str]

    def objective(self, y, model, d):
        xi0, q = xi_slice(self._gaspq, model)
        x = list(y)
        x[xi0 : xi0 + q] = pacf_ar_inverse(y[xi0 : xi0 + q])
        return self._gaspq.objective(x, model, d)


def main():
    t0 = time.perf_counter()
    gaspq_mod = load_module("engine_recursive_gaspq", "tools/reference/engine_recursive_gaspq.py")
    outer_mod = load_module("engine_recursive_gaspq_outer", "tools/reference/engine_recursive_gaspq_outer.py")
    chart_mod = ChartGaspqModule(gaspq_mod)

    tol = mp.mpf("1e-20")
    results = {}
    max_rel = mp.mpf(0)
    for model in MODELS:
        for d_str in D_VALUES:
            tau40, t40, tt40, q40, _, _, _, _ = outer_mod.compute_outer(chart_mod, model, d_str, 40)
            tau60, t60, tt60, q60, _, _, _, _ = outer_mod.compute_outer(chart_mod, model, d_str, 60)
            with mp.workdps(60):
                for kind, e40, e60 in (
                    ("tau", tau40, tau60),
                    ("T", t40, t60),
                    ("TT", tt40, tt60),
                    ("q", q40, q60),
                ):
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
            results[(model, d_str)] = (tau60, t60, tt60, q60)

    with mp.workdps(60):
        with open("tests/data/reference/engine_recursive_gaspq_chart.csv", "w", newline="\n") as out:
            out.write("model,d,kind,i,j,hi,lo\n")
            for model in MODELS:
                for c, val in enumerate(chart_mod.y0_by_model[model]):
                    hi, lo = outer_mod.split(val)
                    out.write("%s,-,y,%d,0,%s,%s\n" % (model, c, hi.hex(), lo.hex()))
            for model in MODELS:
                for d_str in D_VALUES:
                    tau60, t60, tt60, q60 = results[(model, d_str)]
                    for kind, entries in (("tau", tau60), ("T", t60), ("TT", tt60), ("q", q60)):
                        for i_idx, j_idx, val in entries:
                            hi, lo = outer_mod.split(val)
                            out.write("%s,%s,%s,%d,%d,%s,%s\n" % (model, d_str, kind, i_idx, j_idx, hi.hex(), lo.hex()))

    elapsed = time.perf_counter() - t0
    print("ok, max rel diff (40 vs 60 digits): %s, elapsed: %.2f s" % (max_rel, elapsed))


if __name__ == "__main__":
    main()
