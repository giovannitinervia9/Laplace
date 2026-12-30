"""Reference of gas_pq and gas_joint recursions whose step coefficients are read from values of the model.

The coefficient applied to the state and the score of unit t is that of unit t, whatever the lag. The objectives are
written from the lag form of the recursions, Student t (nu = 5) on the data of engine_recursive_gaspq.py.
  pq_d0, pq_d1: gas_pq(2, 2), score scaled by I^(-d), I = (nu + 1) / ((nu + 3) sigma^2); eta_0 = b0 + b1 z + f,
    log sigma = g0 + g1 w, f_{t+1} = exp(a0 + a1 w_t) u_t + k2 u_{t-1} + tanh(c0 + c1 z_t) f_t + x2 f_{t-1}, f_1 = c_s,
    u_0 = f_0 = 0; coordinates b0, b1, g0, g1, a0, a1, c0, c1, k2, x2, then c_s per series.
  joint: two levels, d = 0, f0' = a00 u0 + tanh(eta_0) f0 + exp(e0 + e1 w_{t-1}) u1_{t-1}, f1' = (a11 + a11w w) u1 + p1 f1,
    zero starts, eta_0 = b0 + b1 z + f0 (a coefficient that reads the predictor of the state), log sigma = g0 + g1 w + f1;
    coordinates b0, b1, g0, g1, e0, e1, a00, a11, a11w, p1.
Writes tests/data/reference/engine_recursive_value.csv (header model,kind,i,j,hi,lo: x0, F, g, H with i >= j; 40 against
60 digits within 1e-20). Run with python -I from the repository root.
"""

import importlib.util

import mpmath as mp


def load(name):
    spec = importlib.util.spec_from_file_location(name, "tools/reference/%s.py" % name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def models():
    tools = load("engine_recursive_tools")
    d_series = tools.data(load("engine_recursive_gaspq"))
    ell, u_0, u_1, info = tools.unit_functions(lambda sp, a, b: a)

    def pq(d):
        def f(x):
            b0, b1, g0, g1, a0, a1, c0, c1, k2, x2 = x[:10]
            total = mp.mpf(0)
            for s, series in enumerate(d_series):
                level, u_before, level_before = x[10 + s], mp.mpf(0), mp.mpf(0)
                for z, w, y in series:
                    e0, e1 = b0 + b1 * z + level, g0 + g1 * w
                    total -= ell(y, e0, e1)
                    u = u_0(y, e0, e1) / info(y, e0, e1) ** d
                    following = (mp.exp(a0 + a1 * w) * u + k2 * u_before + mp.tanh(c0 + c1 * z) * level
                                 + x2 * level_before)
                    level_before, level, u_before = level, following, u
            return total
        return f

    def joint(x):
        b0, b1, g0, g1, c0, c1, a00, a11, a11w, p1 = x[:10]
        total = mp.mpf(0)
        for series in d_series:
            f0 = f1 = before = mp.mpf(0)
            for z, w, y in series:
                e0, e1 = b0 + b1 * z + f0, g0 + g1 * w + f1
                total -= ell(y, e0, e1)
                u0, u1 = u_0(y, e0, e1), u_1(y, e0, e1)
                f0, f1 = a00 * u0 + mp.tanh(e0) * f0 + before, (a11 + a11w * w) * u1 + p1 * f1
                before = mp.exp(c0 + c1 * w) * u1
        return total

    x_pq = [0.3, -0.4, -0.2, 0.25, -0.6, 0.2, 0.4, -0.3, 0.2, 0.15, 0.1, -0.12]
    return {
        "pq_d0": (pq(0), x_pq),
        "pq_d1": (pq(1), x_pq),
        "joint": (joint, [0.3, -0.4, -0.2, 0.25, -1.2, 0.15, 0.4, 0.1, -0.05, 0.5]),
    }


if __name__ == "__main__":
    load("engine_recursive_tools").write_reference("tests/data/reference/engine_recursive_value.csv", models(), False)
    print("ok")
