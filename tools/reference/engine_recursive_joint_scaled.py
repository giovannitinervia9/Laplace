"""Reference objective, gradient, Hessian and outer passes of a gas_joint model with a scaled joint score.

The DAX-shaped model: Student t (mu, sigma, nu all free) on the two-series data of
engine_recursive_joint.py, with three predictors eta_0 = b0 + b1 z, eta_1 = g0 + g1 w + f^(0)_t,
eta_2 = c0 + f^(1)_t, mu = eta_0, sigma = exp(eta_1), nu = exp(eta_2). Levels f^(0) (on log sigma) and f^(1)
(on log nu), stationary start f_0 = 0:
    f^(k)_(t+1) = p_kk f^(k)_t + a_k0 u_(t,0) + a_k1 u_(t,1),
with u_t = I_t^(-d) s_t, s_t = (dl/deta_1, dl/deta_2) (SymPy), and I_t the expected information of
(eta_1, eta_2): I_ab = Ifish_ab(theta) dtheta_a/deta_a dtheta_b/deta_b, Ifish in (sigma, nu) in closed form
(engine_joint_score.py, checked there against quadrature), I^(-d) = V diag(lambda^(-d)) V' by mp.eigsy.
Coordinates x = (b0, b1, g0, g1, c0, a00, p00, a11, p11, a01, a10) (N = 11), d in {1, 0.5}.

F = -sum l_t; g and H (r >= c) by mp.diff; the outer passes tau, T[v_a], T[v_a, v_b], q_ab with the weights
and directions of engine_recursive_joint_outer.py (its compute_outer), at 40 and 60 decimal digits, which
must agree to 1e-20 relative to max(1, |value|), else exit status 1.

Writes tests/data/reference/engine_recursive_joint_scaled.csv (header model,d,kind,i,j,hi,lo: x0 rows with
d = -, then F, g, H, tau, T, TT and q rows per d). Run with python -I from the repository root.
"""

import importlib.util
import sys
import time

import mpmath as mp
import sympy as sp


def load(name):
    spec = importlib.util.spec_from_file_location(name, "tools/reference/%s.py" % name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


joint = load("engine_recursive_joint")
outer = load("engine_recursive_joint_outer")
score = load("engine_joint_score")

X0 = ("0.3", "-0.4", "-0.2", "0.25", "1.8", "0.1", "0.5", "0.1", "0.4", "0.05", "0.03")
D_VALUES = ("1", "0.5")
# terms (target level, score index, coefficient position in x) and persistence (level, position)
LOADINGS = ((0, 0, 5), (1, 1, 7), (0, 1, 9), (1, 0, 10))
PERSIST = ((0, 6), (1, 8))

_y, _e0, _e1, _e2 = sp.symbols("y e0 e1 e2", real=True)
_sig, _nu = sp.exp(_e1), sp.exp(_e2)
_ell = (sp.loggamma((_nu + 1) / 2) - sp.loggamma(_nu / 2) - sp.log(_nu * sp.pi) / 2 - _e1
        - (_nu + 1) / 2 * sp.log(1 + ((_y - _e0) / _sig) ** 2 / _nu))
_ell_f = sp.lambdify((_y, _e0, _e1, _e2), _ell, "mpmath")
_s_f = [sp.lambdify((_y, _e0, _e1, _e2), sp.diff(_ell, v), "mpmath") for v in (_e1, _e2)]


def objective_d(x, d):
    b0, b1, g0, g1, c0 = x[0:5]
    total = mp.mpf(0)
    for g in range(len(joint.Y_DATA)):
        f = [mp.mpf(0), mp.mpf(0)]
        for t in range(len(joint.Y_DATA[g])):
            z = joint.to_double_mpf(joint.Z_DATA[g][t])
            w = joint.to_double_mpf(joint.W_DATA[g][t])
            y = joint.to_double_mpf(joint.Y_DATA[g][t])
            e = (b0 + b1 * z, g0 + g1 * w + f[0], c0 + f[1])
            total += _ell_f(y, *e)
            sig, nu = mp.exp(e[1]), mp.exp(e[2])
            fi = score.fisher(e[0], sig, nu)
            I = mp.matrix([[fi[1][1] * sig * sig, fi[1][2] * sig * nu], [fi[1][2] * sig * nu, fi[2][2] * nu * nu]])
            lam, V = mp.eigsy(I)
            F = V * mp.diag([l ** (-d) for l in lam]) * V.T
            u = F * mp.matrix([_s_f[0](y, *e), _s_f[1](y, *e)])
            fn = [mp.mpf(0), mp.mpf(0)]
            for k, pos in PERSIST:
                fn[k] += x[pos] * f[k]
            for k, j, pos in LOADINGS:
                fn[k] += x[pos] * u[j]
            f = fn
    return -total


class shim:
    """The interface of engine_recursive_joint that compute_outer reads, over the scaled models."""
    MODEL_SPECS = {"dax_" + ds: {"x0": X0} for ds in D_VALUES}
    to_double_mpf = staticmethod(joint.to_double_mpf)

    @staticmethod
    def objective(x, model):
        return objective_d(x, mp.mpf(model[4:]))


def compute(model, dps):
    with mp.workdps(dps):
        x0 = [joint.to_double_mpf(s) for s in X0]
        f, g, h = joint.compute_fgh(lambda xx: shim.objective(xx, model), x0, dps)
    tau, T, TT, q, v1, v2, w1, w2 = outer.compute_outer(shim, model, dps)
    return {"F": f, "g": g, "H": h, "tau": tau, "T": T, "TT": TT, "q": q}, (v1, v2, w1, w2), x0


def main():
    t0 = time.perf_counter()
    rows = []
    worst = mp.mpf(0)
    for ds in D_VALUES:
        model = "dax_" + ds
        lo, _, _ = compute(model, 40)
        hi, vecs, x0 = compute(model, 60)
        with mp.workdps(60):
            for kind in hi:
                for (i, j, v60), (_, _, v40) in zip(hi[kind], lo[kind]):
                    r = abs(v60 - v40) / max(1, abs(v60))
                    worst = max(worst, r)
                    if r > mp.mpf("1e-20"):
                        print("FAIL %s %s[%d,%d] 40 vs 60 digits %s" % (model, kind, i, j, r), file=sys.stderr)
                        sys.exit(1)
                    rows.append((ds, kind, i, j, v60))
        if ds == D_VALUES[0]:
            for kind, vec in zip(("v1", "v2", "w1", "w2"), vecs):
                rows.extend(("-", kind, c, 0, v) for c, v in enumerate(vec))
            rows.extend(("-", "x0", c, 0, v) for c, v in enumerate(x0))
    with mp.workdps(60), open("tests/data/reference/engine_recursive_joint_scaled.csv", "w", newline="\n") as f:
        f.write("model,d,kind,i,j,hi,lo\n")
        for ds, kind, i, j, v in rows:
            h = float(v)
            f.write("dax,%s,%s,%d,%d,%s,%s\n" % (ds, kind, i, j, h.hex(), float(v - mp.mpf(h)).hex()))
    print("ok, max rel diff (40 vs 60 digits): %s, elapsed: %.1f s" % (mp.nstr(worst, 6), time.perf_counter() - t0))


if __name__ == "__main__":
    main()
