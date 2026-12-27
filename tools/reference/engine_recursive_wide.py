"""Reference of vector-route recursive models with 5 or 6 linear predictors.

Models:
  gaspq_d0, gaspq_d1: Student t unit (location mu, scale sigma = exp(e4), nu = exp(e5)) on the two series of
    engine_recursive_gaspq.py, 6 linear predictors: e0 = b0 + r_s + f, e1 = b1, e2 = b2, e3 = b3, e4 = b4 + c4 w,
    e5 = b5, mu = e0 (1 + exp(e3) exp(-(z - e1) / exp(e2)))^(-exp(-e3)), f_1 = 0, f_{t+1} = kappa u_t + xi f_t,
    u = I^(-d) dl/de0 with I = (nu + 1) / ((nu + 3) sigma^2) (dmu/de0)^2, d = 0 or 1;
    coordinates b0, b1, b2, b3, b4, c4, b5, kappa, xi, r_0, r_1.
  joint_d0, joint_d1: Student t unit on the same series, 5 linear predictors: e0 = b0 + r_s + f0, e1 = b1, e2 = b2,
    e3 = b3 + f1, e4 = b4, mu = e0 / (1 + exp(-(z - e1) / exp(e2))), sigma = exp(e3), nu = exp(e4), f0 = f1 = 0
    at the first row, f0' = a00 u0 + p0 f0 + a01 u1, f1' = a11 u1 + p1 f1, u0 = I0^(-d) dl/de0, u1 = I1^(-d) dl/de3,
    I0 = (nu + 1) / ((nu + 3) sigma^2) (dmu/de0)^2, I1 = 2 nu / (nu + 3), d = 0 or 1;
    coordinates b0, b1, b2, b3, b4, a00, p0, a11, p1, a01, r_0, r_1.
  regime: two-state hidden Markov chain over a Poisson response on engine_regime_inner_data.csv, 5 linear predictors:
    mu_0 = exp(b0 + r_s) / (1 + exp(-(x - b1))), mu_1 = exp(b2 + r_s) / (1 + exp(-(x - b3))), uniform initial law,
    G[0][1] = 1 / (1 + exp(g01)), G[1][0] = 1 / (1 + exp(g10));
    coordinates b0, b1, b2, b3, g01, g10, r_0, r_1, r_2.
F(x) = -sum l_t. F, its gradient g and Hessian H (r >= c), and the outer objects for W = w1 w1' + w2 w2' and the
directions v1, v2: tau_c = tr(W D3F[e_c]), T[v_a] (r >= c), T[v_a, v_b] and q_ab = tr(W D4F[v_a, v_b]) for the pairs
(1, 1), (1, 2), (2, 2), by mp.diff at 40 and 60 digits; exits with status 1 where they differ by more than
1e-20 max(1, |value|).

Writes tests/data/reference/engine_recursive_wide.csv (header model,kind,i,j,hi,lo). Run with python -I from the repository root.
"""

import importlib.util

import mpmath as mp
import sympy as sp


def load(name):
    spec = importlib.util.spec_from_file_location(name, "tools/reference/%s.py" % name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def student_ell(y, mu, sigma, nu):
    return (
        sp.loggamma((nu + 1) / 2)
        - sp.loggamma(nu / 2)
        - sp.log(nu * sp.pi) / 2
        - sp.log(sigma)
        - (nu + 1) / 2 * sp.log(1 + (y - mu) ** 2 / (nu * sigma ** 2))
    )


def load_regime_data(path):
    by_series = {}
    with open(path, newline="") as f:
        next(f)
        for line in f:
            line = line.strip()
            if not line:
                continue
            s, t, x, y = line.split(",")
            by_series.setdefault(int(s), []).append((float(t), mp.mpf(float.fromhex(x)), int(y)))
    return [
        [(x, y) for _, x, y in sorted(by_series[s], key=lambda r: r[0])]
        for s in sorted(by_series)
    ]


def main():
    tools = load("engine_recursive_tools")
    d_series = tools.data(load("engine_recursive_gaspq"))
    regime_series = load_regime_data("tests/data/reference/engine_regime_inner_data.csv")

    y, z, e0, e1, e2, e3, e4, e5 = sp.symbols("y z e0 e1 e2 e3 e4 e5", real=True)

    mu_g = e0 * (1 + sp.exp(e3) * sp.exp(-(z - e1) / sp.exp(e2))) ** (-sp.exp(-e3))
    sigma_g, nu_g = sp.exp(e4), sp.exp(e5)
    ell_g_expr = student_ell(y, mu_g, sigma_g, nu_g)
    info_g_expr = (nu_g + 1) / ((nu_g + 3) * sigma_g ** 2) * sp.diff(mu_g, e0) ** 2
    ell_g, u_g, info_g = [
        sp.lambdify((y, z, e0, e1, e2, e3, e4, e5), q, modules="mpmath")
        for q in (ell_g_expr, sp.diff(ell_g_expr, e0), info_g_expr)
    ]

    mu_j = e0 / (1 + sp.exp(-(z - e1) / sp.exp(e2)))
    sigma_j, nu_j = sp.exp(e3), sp.exp(e4)
    ell_j_expr = student_ell(y, mu_j, sigma_j, nu_j)
    info0_j_expr = (nu_j + 1) / ((nu_j + 3) * sigma_j ** 2) * sp.diff(mu_j, e0) ** 2
    info1_j_expr = 2 * nu_j / (nu_j + 3)
    ell_j, u0_j, u1_j, info0_j, info1_j = [
        sp.lambdify((y, z, e0, e1, e2, e3, e4), q, modules="mpmath")
        for q in (ell_j_expr, sp.diff(ell_j_expr, e0), sp.diff(ell_j_expr, e3), info0_j_expr, info1_j_expr)
    ]

    def gaspq(d):
        def f(x):
            b0, b1, b2, b3, b4, c4, b5, kappa, xi = x[:9]
            total = mp.mpf(0)
            for s, series in enumerate(d_series):
                level = mp.mpf(0)
                for zv, wv, yv in series:
                    p0, p4 = b0 + x[9 + s] + level, b4 + c4 * wv
                    total -= ell_g(yv, zv, p0, b1, b2, b3, p4, b5)
                    u = u_g(yv, zv, p0, b1, b2, b3, p4, b5)
                    if d != 0:
                        u = u / info_g(yv, zv, p0, b1, b2, b3, p4, b5) ** d
                    level = kappa * u + xi * level
            return total
        return f

    def joint(d):
        def f(x):
            b0, b1, b2, b3, b4, a00, p0, a11, p1, a01 = x[:10]
            total = mp.mpf(0)
            for s, series in enumerate(d_series):
                f0 = f1 = mp.mpf(0)
                for zv, _wv, yv in series:
                    q0, q3 = b0 + x[10 + s] + f0, b3 + f1
                    total -= ell_j(yv, zv, q0, b1, b2, q3, b4)
                    u0 = u0_j(yv, zv, q0, b1, b2, q3, b4)
                    u1 = u1_j(yv, zv, q0, b1, b2, q3, b4)
                    if d != 0:
                        u0 = u0 / info0_j(yv, zv, q0, b1, b2, q3, b4) ** d
                        u1 = u1 / info1_j(yv, zv, q0, b1, b2, q3, b4) ** d
                    f0, f1 = a00 * u0 + p0 * f0 + a01 * u1, a11 * u1 + p1 * f1
            return total
        return f

    def regime(x):
        b0, b1, b2, b3, g01, g10 = x[:6]
        g01_p = 1 / (1 + mp.exp(g01))
        g10_p = 1 / (1 + mp.exp(g10))
        G = ((1 - g01_p, g01_p), (g10_p, 1 - g10_p))
        total = mp.mpf(0)
        for s, series in enumerate(regime_series):
            rs = x[6 + s]
            a0 = a1 = None
            for xv, yv in series:
                mu0 = mp.exp(b0 + rs) / (1 + mp.exp(-(xv - b1)))
                mu1 = mp.exp(b2 + rs) / (1 + mp.exp(-(xv - b3)))
                p0 = mp.exp(-mu0) * (mu0 ** yv) / mp.factorial(yv)
                p1 = mp.exp(-mu1) * (mu1 ** yv) / mp.factorial(yv)
                if a0 is None:
                    a0, a1 = p0 / 2, p1 / 2
                else:
                    a0, a1 = p0 * (a0 * G[0][0] + a1 * G[1][0]), p1 * (a0 * G[0][1] + a1 * G[1][1])
            total -= mp.log(a0 + a1)
        return total

    x_gaspq = [0.9, 0.1, -0.7, -0.3, -0.2, 0.25, 1.6, 0.3, 0.6, 0.1, -0.15]
    x_joint = [0.9, 0.1, -0.7, -0.2, 1.6, 0.3, 0.6, 0.1, 0.5, 0.15, 0.1, -0.15]
    x_regime = [0.6, -0.4, 1.9, 0.3, 1.8, 2.2, 0.1, -0.2, 0.05]
    models = {
        "gaspq_d0": (gaspq(0), x_gaspq),
        "gaspq_d1": (gaspq(1), x_gaspq),
        "joint_d0": (joint(0), x_joint),
        "joint_d1": (joint(1), x_joint),
        "regime": (regime, x_regime),
    }
    tools.write_reference("tests/data/reference/engine_recursive_wide.csv", models, True)
    print("ok")


if __name__ == "__main__":
    main()
