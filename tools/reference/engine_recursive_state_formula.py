"""Reference of score-driven models whose filtered level enters a formula of several inputs.

Data: the two series of engine_recursive_gaspq.py (Student t, nu = 5). Models, with l the log-density of a unit and
the score the derivative of l in the level's predictor, through every node that reads it (SymPy):
  gas_formula: gas(1, 1); eta_0 = b0 + b1 z + r_s + f, eta_1 = g0 + g1 w, mu = eta_0 + exp(eta_1) tanh(eta_0),
    sigma = exp(eta_1), f_{t+1} = kappa u_t + xi f_t, xi = 0.95 tanh(c), u = I^(-d) dl/deta_0 with I the expected
    information in eta_0, (nu + 1) / ((nu + 3) sigma^2) (dmu/deta_0)^2, f_1 = 0;
    coordinates b0, b1, g0, g1, kappa, c, r_0, r_1; d = 0 and 1.
  joint_formula: two levels, eta_0 = b0 + b1 z + f0, eta_1 = g0 + g1 w + f1, mu = eta_0 + log(1 + exp(eta_0 - eta_1)) / 2,
    sigma = exp(eta_1), f0' = a00 u0 + p0 f0 + a01 u1, f1' = a11 u1 + p1 f1, zero starts, d = 0;
    coordinates b0, b1, g0, g1, a00, p0, a11, p1, a01.
F(x) = -sum l_t. F, its gradient g and Hessian H (r >= c), and the outer objects for W = w1 w1' + w2 w2' and the
directions v1, v2: tau_c = tr(W D3F[e_c]), T[v_a] (r >= c), T[v_a, v_b] and q_ab = tr(W D4F[v_a, v_b]) for the pairs
(1, 1), (1, 2), (2, 2), by mp.diff at 40 and 60 digits; exits with status 1 where they differ by more than
1e-20 max(1, |value|).

Writes tests/data/reference/engine_recursive_state_formula.csv (header model,kind,i,j,hi,lo). Run with python -I from the repository root.
"""

import importlib.util

import mpmath as mp


def load(name):
    spec = importlib.util.spec_from_file_location(name, "tools/reference/%s.py" % name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    tools = load("engine_recursive_tools")
    d_series = tools.data(load("engine_recursive_gaspq"))
    ell_g, u_g, _, info_g = tools.unit_functions(lambda sp, a, b: a + sp.exp(b) * sp.tanh(a))
    ell_j, u0_j, u1_j, _ = tools.unit_functions(lambda sp, a, b: a + sp.log(1 + sp.exp(a - b)) / 2)

    def gas_formula(d):
        def f(x):
            b0, b1, g0, g1, kappa, c = x[:6]
            xi = mp.mpf(0.95) * mp.tanh(c)
            total = mp.mpf(0)
            for s, series in enumerate(d_series):
                level = mp.mpf(0)
                for z, w, y in series:
                    e0, e1 = b0 + b1 * z + x[6 + s] + level, g0 + g1 * w
                    total -= ell_g(y, e0, e1)
                    level = kappa * u_g(y, e0, e1) / info_g(y, e0, e1) ** d + xi * level
            return total
        return f

    def joint_formula(x):
        b0, b1, g0, g1, a00, p0, a11, p1, a01 = x
        total = mp.mpf(0)
        for series in d_series:
            f0 = f1 = mp.mpf(0)
            for z, w, y in series:
                e0, e1 = b0 + b1 * z + f0, g0 + g1 * w + f1
                total -= ell_j(y, e0, e1)
                u0, u1 = u0_j(y, e0, e1), u1_j(y, e0, e1)
                f0, f1 = a00 * u0 + p0 * f0 + a01 * u1, a11 * u1 + p1 * f1
        return total

    x_gas = [0.3, -0.4, -0.2, 0.25, 0.3, 0.6, 0.1, -0.15]
    models = {
        "gas_formula_d0": (gas_formula(0), x_gas),
        "gas_formula_d1": (gas_formula(1), x_gas),
        "joint_formula": (joint_formula, [0.3, -0.4, -0.2, 0.25, 0.3, 0.6, 0.1, 0.5, 0.15]),
    }
    tools.write_reference("tests/data/reference/engine_recursive_state_formula.csv", models, True)
    print("ok")


if __name__ == "__main__":
    main()
