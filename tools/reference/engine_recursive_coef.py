"""Reference of vector-state recursions whose coefficients carry explanatory variables and random effects.

A coefficient of the step is theta_e,t = x_e + sum_c a_t,c x_(e,c); the one applied to the state and the score of unit
t is that of unit t, whatever the lag. The objectives are written from the lag form of the recursions.
  pq_d0, pq_d1: gas_pq(2, 1), Student t (nu = 5) on the data of engine_recursive_gaspq.py, score scaled by
    I^(-d), I = (nu + 1) / ((nu + 3) sigma^2); eta_0 = b0 + b1 z + f, log sigma = g0 + g1 w,
    f_{t+1} = kappa1_t u_t + kappa2 u_{t-1} + xi_t f_t, kappa1_t = k1 + k1w w_t + r_s, xi_t = x1 + x1z z_t, f_1 = c_s;
    coordinates b0, b1, g0, g1, k1, k2, x1, k1w, x1z, then (c_s, r_s) per series.
  joint: two levels, f0' = a00 u0 + p0_t f0 + a01_{t-1} u1_{t-1}, f1' = a11_t u1 + p1 f1, p0_t = p0 + p0z z_t,
    a01_t = a01 + a01w w_t, a11_t = a11 + r_s, zero starts, d = 0; coordinates b0, b1, g0, g1, a00, p0, a11, p1, a01,
    p0z, a01w, then r_s per series.
  regime: three-state Poisson chain on the data of engine_regime_k_inner.py, with gamma_01,t = gamma_01 + d1 x_t,
    gamma_12,t = gamma_12 + d2 x_t, gamma_21,t = gamma_21 + h_s, the row of unit t giving the transition from t to t + 1;
    coordinates b (6), gamma (6), d1, d2, then (r_s, h_s) per series, r_s added to every log mean.
Writes tests/data/reference/engine_recursive_coef.csv (header model,kind,i,j,hi,lo: x0, F, g, H with i >= j; 40 against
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
            b0, b1, g0, g1, k1, k2, x1, k1w, x1z = x[:9]
            total = mp.mpf(0)
            for s, series in enumerate(d_series):
                level, u_before = x[9 + 2 * s], mp.mpf(0)
                for z, w, y in series:
                    e0, e1 = b0 + b1 * z + level, g0 + g1 * w
                    total -= ell(y, e0, e1)
                    u = u_0(y, e0, e1) / info(y, e0, e1) ** d
                    level = (k1 + k1w * w + x[10 + 2 * s]) * u + k2 * u_before + (x1 + x1z * z) * level
                    u_before = u
            return total
        return f

    def joint(x):
        b0, b1, g0, g1, a00, p0, a11, p1, a01, p0z, a01w = x[:11]
        total = mp.mpf(0)
        for s, series in enumerate(d_series):
            f0 = f1 = before = mp.mpf(0)
            for z, w, y in series:
                e0, e1 = b0 + b1 * z + f0, g0 + g1 * w + f1
                total -= ell(y, e0, e1)
                u0, u1 = u_0(y, e0, e1), u_1(y, e0, e1)
                f0, f1 = a00 * u0 + (p0 + p0z * z) * f0 + before, (a11 + x[11 + s]) * u1 + p1 * f1
                before = (a01 + a01w * w) * u1
        return total

    chain = load("engine_regime_k_inner")
    c = chain.CASES[3]
    rows = chain.simulate(3, c)

    def regime(x):
        b, gam, d1, d2 = x[:6], x[6:12], x[12], x[13]
        total = mp.mpf(0)
        for s in range(c["S"]):
            r, h = x[14 + 2 * s], x[15 + 2 * s]
            pred = [mp.mpf(1) / 3] * 3
            for series, _, xt, y in rows:
                if series != s:
                    continue
                xt = mp.mpf(xt)
                joint_p = [pred[k] * mp.exp(chain.log_poisson(y, mp.exp(b[2 * k] + b[2 * k + 1] * xt + r)))
                           for k in range(3)]
                lik = mp.fsum(joint_p)
                total -= mp.log(lik)
                g = list(gam)
                g[0] += d1 * xt
                g[3] += d2 * xt
                g[5] += h
                G = chain.transition(3, g, mp.exp, mp.mpf(1))
                pred = [mp.fsum(joint_p[j] * G[j][k] for j in range(3)) / lik for k in range(3)]
        return total

    x_pq = [0.3, -0.4, -0.2, 0.25, 0.5, 0.2, 0.4, 0.15, -0.2, 0.2, 0.1, -0.35, -0.12]
    return {
        "pq_d0": (pq(0), x_pq),
        "pq_d1": (pq(1), x_pq),
        "joint": (joint, [0.3, -0.4, -0.2, 0.25, 0.5, 0.6, 0.1, 0.5, 0.2, 0.15, -0.1, 0.07, -0.05]),
        "regime": (regime, c["x0_b"] + c["x0_gamma"] + [0.3, -0.4] + [0.1, 0.2, -0.2, -0.3, 0.05, 0.15]),
    }


if __name__ == "__main__":
    load("engine_recursive_tools").write_reference("tests/data/reference/engine_recursive_coef.csv", models(), False)
    print("ok")
