"""mpmath references for the Laplace marginal criterion with a lasso on the route of Expectation
Propagation (marginal_kink_integral::expectation_propagation) of
include/laplace/engine/marginal_criterion.hpp.

Run with python -I from the repository root. Writes tests/data/reference/engine_kinked_ep.csv (one
row per case) and tests/data/reference/engine_kinked_ep_data.csv (the data, one row per observation).

The models, the inner minimum b^, the near set N and V_B are those of engine_kinked_criterion.py
(its functions are imported), with the Gaussian-lasso integral L replaced by EP's normalizer:

    V_B^EP = F(b^) - sum_N lambda |b^_k| - (1/2) g~' Sigma g~ + (1/2) log|H| - (p/2) log 2 pi - log Z_EP,

log Z_EP of N(m, Sigma_NN) prod_N exp(-lambda |b_k|) at the EP fixed point found by
gaussian_laplace_ep.py (sequential sweeps from the definition, tilted moments by quadrature).

dV_B^EP / dpsi and d2V_B^EP / dpsi2 are the five-point first and second differences of V_B^EP in psi
with h = 1e-5 (truncation about h^4 V^(5) / 30 and h^4 V^(6) / 90); the near set must be the same at the
five points. Each case is computed at 40 and at 60 digits; a case is kept only when V_B^EP agrees within
1e-25 and the two differences within 1e-18 between the two (the 60-digit values are written).
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import mpmath as mp  # noqa: E402

import engine_kinked_criterion as ekc  # noqa: E402
import gaussian_laplace_ep as gle  # noqa: E402

ROOT = "tests/data/reference/"


def log_z_ep(m, S, lam, dps):
    k = len(m)
    if k == 0:
        return mp.mpf(0)
    lamv = [lam] * k
    fp = gle.ep_fixed_point(m, S, lamv, dps)
    if fp is None:
        raise RuntimeError("EP did not converge")
    tau, nu, _ = fp
    out = gle.eval_ep(m, S, lamv, tau, nu, dps)
    if out is None:
        raise RuntimeError("EP evaluation failed")
    return out[0]


def v_b_ep(mod, dps):
    b = mod.minimum()
    p = mod.p
    _, g, H = mod.f(b, 2)
    Hm = mp.matrix(H)
    Sig = Hm ** -1
    z = [abs(b[k]) / mp.sqrt(Sig[k, k]) for k in range(p)]
    near = [k for k in range(p) if z[k] <= mp.mpf("7.5")]
    gt = [g[k] + (mod.lam * mp.sign(b[k]) if k not in near else 0) for k in range(p)]
    Sg = [mp.fsum(Sig[k, j] * gt[j] for j in range(p)) for k in range(p)]
    m = [b[k] - Sg[k] for k in near]
    S = [[Sig[i, j] for j in near] for i in near]
    V = (mod.F(b) - mp.fsum(mod.lam * abs(b[k]) for k in near) - mp.fsum(gt[k] * Sg[k] for k in range(p)) / 2
         + mp.log(mp.det(Hm)) / 2 - p * mp.log(2 * mp.pi) / 2 - log_z_ep(m, S, mod.lam, dps))
    return V, b, len(near)


CASES = [
    # name, family, n, p, true beta (b_0 first), seed, psi, log sigma, lambda
    ("gauss_ep_k6", "gauss", 60, 6, [0.4, 0.05, 0.0, 0.3, -0.05, 0.0, 0.1], 21, 0.4, 0.0, 4.0),
    ("poisson_ep_k5", "poisson", 80, 5, [0.3, 0.0, 0.05, -0.04, 0.0, 0.3], 22, 0.3, 0.0, 3.0),
]


def at(case, xs, ys, psi, dps):
    name, family, n, p, beta, seed, _, ls, lam = case
    mp.mp.dps = dps
    return v_b_ep(ekc.model(family, xs, ys, psi, ls, lam), dps)


def both(case):
    name, family, n, p, beta, seed, psi, ls, lam = case
    xs, ys = ekc.data(family, n, p, beta, seed, sigma=float(mp.e ** ls))
    res = {}
    for dps in (40, 60):
        mp.mp.dps = dps
        h, psi0 = mp.mpf("1e-5"), mp.mpf(psi)
        vals, ks = {}, []
        for j in (-2, -1, 0, 1, 2):
            V, b, k = at(case, xs, ys, psi0 + j * h, dps)
            vals[j] = V
            ks.append(k)
            if j == 0:
                b0, k0 = b, k
        if len(set(ks)) != 1:
            raise RuntimeError("near set changes inside the stencil of " + name)
        d1 = (-vals[2] + 8 * vals[1] - 8 * vals[-1] + vals[-2]) / (12 * h)
        d2 = (-vals[2] + 16 * vals[1] - 30 * vals[0] + 16 * vals[-1] - vals[-2]) / (12 * h * h)
        res[dps] = (vals[0], d1, d2, b0, k0)
    V40, D40, E40, _, _ = res[40]
    V60, D60, E60, b, k = res[60]
    if abs(V40 - V60) > mp.mpf("1e-25") or abs(D40 - D60) > mp.mpf("1e-18") or abs(E40 - E60) > mp.mpf("1e-18"):
        raise RuntimeError("40 and 60 digits disagree on " + name)
    return xs, ys, V60, D60, E60, b, k


def main():
    import multiprocessing
    with multiprocessing.Pool(len(CASES)) as pool:
        results = pool.map(both, CASES)
    rows, drows = [], []
    for case, res in zip(CASES, results):
        name, family, n, p, beta, seed, psi, ls, lam = case
        xs, ys, V, D, E, b, k = res
        print(name, "k", k, "V_B^EP", mp.nstr(V, 20), "dV/dpsi", mp.nstr(D, 16), "d2V/dpsi2", mp.nstr(E, 16))
        mp.mp.dps = 60
        bh = "|".join(repr(float(t)) for t in b)
        rows.append(f"{name},{family},{n},{p},{psi!r},{ls!r},{lam!r},{k},{bh},{mp.nstr(V, 25)},{mp.nstr(D, 20)},{mp.nstr(E, 20)}")
        for i in range(n):
            drows.append(f"{name},{i},{ys[i]!r}," + ",".join(repr(v) for v in xs[i]))
    with open(ROOT + "engine_kinked_ep.csv", "w", newline="\n") as fh:
        fh.write("# tools/reference/engine_kinked_ep.py: case,family,n,p,psi,log_sigma,lambda,k_near,"
                 "bhat (| separated),V_B^EP,dV_B^EP/dpsi,d2V_B^EP/dpsi2 (five-point differences at h = 1e-5)\n")
        fh.write("\n".join(rows) + "\n")
    with open(ROOT + "engine_kinked_ep_data.csv", "w", newline="\n") as fh:
        fh.write("# tools/reference/engine_kinked_ep.py: case,i,y,x_1..x_p\n")
        fh.write("\n".join(drows) + "\n")


if __name__ == "__main__":
    main()
