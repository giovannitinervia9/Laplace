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

C3^EP, the cubic correction under EP (third and higher cumulants of the near functionals taken as zero),
is E_G[T[d, d, d]] / 6 with G the Gaussian law of d = b - b^ whose near part b_N is EP's N(mu_EP, V_EP) and
whose remainder follows the prior's conditional law of d given b_N:

    mean mu_d = -Sigma g~ + B (mu_EP - m),  covariance C = Sigma + B (V_EP - Sigma_NN) B',  B = Sigma_{., N} Sigma_NN^-1,
    C3^EP = (T[mu_d, mu_d, mu_d] + 3 T[mu_d, C]) / 6,  T = sum_i t3(eta_i) x_i (x) x_i (x) x_i.

dV_B^EP / dpsi and d2V_B^EP / dpsi2 (and those of V_B^EP + C3^EP) are the five-point first and second differences of V_B^EP in psi
with h = 1e-5 (truncation about h^4 V^(5) / 30 and h^4 V^(6) / 90); the near set must be the same at the
five points. C3^EP and the differences of V_B^EP + C3^EP go to tests/data/reference/engine_kinked_ep_c3.csv.
Each case is computed at 40 and at 60 digits; a case is kept only when V_B^EP agrees within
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
    return out


def c3_ep(mod, b, Sig, gt, near, m, mu_ep, v_up):
    p, k = mod.p, len(near)
    T = {}
    for xi in mod.x:
        t = ekc.t3(mod, mod.psi + mp.fsum(b[j] * xi[j] for j in range(p)))
        for i in range(p):
            for j in range(p):
                for l in range(p):
                    T[i, j, l] = T.get((i, j, l), 0) + t * xi[i] * xi[j] * xi[l]
    VE = mp.matrix(k, k)
    q = 0
    for i in range(k):
        for j in range(i, k):
            VE[i, j] = VE[j, i] = v_up[q]
            q += 1
    SNN = mp.matrix([[Sig[i, j] for j in near] for i in near])
    B = mp.matrix([[Sig[r, j] for j in near] for r in range(p)]) * SNN ** -1
    mu = [-mp.fsum(Sig[r, j] * gt[j] for j in range(p)) + mp.fsum(B[r, c] * (mu_ep[c] - m[c]) for c in range(k))
          for r in range(p)]
    C = Sig + B * (VE - SNN) * B.T
    t3m = mp.fsum(T[i, j, l] * mu[i] * mu[j] * mu[l] for i in range(p) for j in range(p) for l in range(p))
    t3c = mp.fsum(T[i, j, l] * mu[i] * C[j, l] for i in range(p) for j in range(p) for l in range(p))
    return (t3m + 3 * t3c) / 6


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
         + mp.log(mp.det(Hm)) / 2 - p * mp.log(2 * mp.pi) / 2)
    if near:
        logz, mu_ep, v_up = log_z_ep(m, S, mod.lam, dps)
        V -= logz
        C3 = c3_ep(mod, b, Sig, gt, near, m, mu_ep, v_up)
    else:
        C3 = mp.mpf(0)
    return V, b, len(near), C3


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
        vals, tots, ks = {}, {}, []
        for j in (-2, -1, 0, 1, 2):
            V, b, k, C3 = at(case, xs, ys, psi0 + j * h, dps)
            vals[j], tots[j] = V, V + C3
            ks.append(k)
            if j == 0:
                b0, k0, c0 = b, k, C3
        if len(set(ks)) != 1:
            raise RuntimeError("near set changes inside the stencil of " + name)
        d1 = lambda f: (-f[2] + 8 * f[1] - 8 * f[-1] + f[-2]) / (12 * h)
        d2 = lambda f: (-f[2] + 16 * f[1] - 30 * f[0] + 16 * f[-1] - f[-2]) / (12 * h * h)
        res[dps] = (vals[0], d1(vals), d2(vals), b0, k0, c0, d1(tots), d2(tots))
    V40, D40, E40, _, _, C40, DC40, EC40 = res[40]
    V60, D60, E60, b, k, C60, DC60, EC60 = res[60]
    if (abs(V40 - V60) > mp.mpf("1e-25") or abs(D40 - D60) > mp.mpf("1e-18") or abs(E40 - E60) > mp.mpf("1e-18")
            or abs(C40 - C60) > mp.mpf("1e-25") or abs(DC40 - DC60) > mp.mpf("1e-18")
            or abs(EC40 - EC60) > mp.mpf("1e-18")):
        raise RuntimeError("40 and 60 digits disagree on " + name)
    return xs, ys, V60, D60, E60, b, k, C60, DC60, EC60


def main():
    import multiprocessing
    with multiprocessing.Pool(len(CASES)) as pool:
        results = pool.map(both, CASES)
    rows, drows, crows = [], [], []
    for case, res in zip(CASES, results):
        name, family, n, p, beta, seed, psi, ls, lam = case
        xs, ys, V, D, E, b, k, C3, DC, EC = res
        print(name, "k", k, "V_B^EP", mp.nstr(V, 20), "dV/dpsi", mp.nstr(D, 16), "d2V/dpsi2", mp.nstr(E, 16),
              "C3^EP", mp.nstr(C3, 20), "d(V+C3)/dpsi", mp.nstr(DC, 16), "d2(V+C3)/dpsi2", mp.nstr(EC, 16))
        mp.mp.dps = 60
        crows.append(f"{name},{mp.nstr(C3, 25)},{mp.nstr(DC, 20)},{mp.nstr(EC, 20)}")
        bh = "|".join(repr(float(t)) for t in b)
        rows.append(f"{name},{family},{n},{p},{psi!r},{ls!r},{lam!r},{k},{bh},{mp.nstr(V, 25)},{mp.nstr(D, 20)},{mp.nstr(E, 20)}")
        for i in range(n):
            drows.append(f"{name},{i},{ys[i]!r}," + ",".join(repr(v) for v in xs[i]))
    with open(ROOT + "engine_kinked_ep.csv", "w", newline="\n") as fh:
        fh.write("# tools/reference/engine_kinked_ep.py: case,family,n,p,psi,log_sigma,lambda,k_near,"
                 "bhat (| separated),V_B^EP,dV_B^EP/dpsi,d2V_B^EP/dpsi2 (five-point differences at h = 1e-5)\n")
        fh.write("\n".join(rows) + "\n")
    with open(ROOT + "engine_kinked_ep_c3.csv", "w", newline="\n") as fh:
        fh.write("# tools/reference/engine_kinked_ep.py: case,C3^EP,d(V_B^EP + C3^EP)/dpsi,"
                 "d2(V_B^EP + C3^EP)/dpsi2 (five-point differences at h = 1e-5)\n")
        fh.write("\n".join(crows) + "\n")
    with open(ROOT + "engine_kinked_ep_data.csv", "w", newline="\n") as fh:
        fh.write("# tools/reference/engine_kinked_ep.py: case,i,y,x_1..x_p\n")
        fh.write("\n".join(drows) + "\n")


if __name__ == "__main__":
    main()
