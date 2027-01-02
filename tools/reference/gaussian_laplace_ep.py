"""mpmath references for Expectation Propagation on the Gaussian-lasso integral
(include/laplace/math/gaussian_laplace_ep.hpp, gaussian_laplace_ep_cumulants).

Run with python -I from the repository root. Writes
tests/data/reference/gaussian_laplace_ep.csv.

The target integral is

    I(m, Sigma, lam) = int N(s; m, Sigma) prod_j exp(-lam_j |s_j|) ds.

EP approximates each factor exp(-lam_j |s_j|) by a Gaussian site exp(-tau_j s_j^2 / 2 + nu_j s_j).
To remain independent of the C++ implementation, this script computes the EP fixed point directly
from its definition:
- Each site's tilted moments (Z, M1, M2) against N(s; mc, vc) exp(-lam |s|) are integrated by
  mpmath's quadrature (mp.quad) on pieces cut at {mc - 12 sd, -12 / lam, 0, 12 / lam, mc + 12 sd},
  with the variance M2 computed in a second pass as the central moment int (s - M1)^2 f / Z.
- Sequential sweeps over j = 0..k-1 recompute V = (Sigma^-1 + diag(tau))^-1 and
  mu = V (Sigma^-1 m + nu) from scratch via mp.matrix inverses, with no clamping and no damping,
  stopping when max_j max(|dtau_j| / P_j, |dnu_j| / sqrt(P_j)) < 10^-(dps - 10) (at most 400
  sweeps).
- At the fixed point, log Z_EP = sum_j log(Z_j / G_j) + log J is evaluated from the site
  normalisation ratios Z_j / G_j and the Gaussian integral
  J = int N(s; m, Sigma) exp(-s' T s / 2 + nu' s) ds.

Each case is solved twice, at dps = 40 and at dps = 60, and kept only when the two agree within
1e-28 absolute for log Z_EP and 1e-25 for every entry of mu and V (the dps = 60 values are
written). For k <= 4, a damped parallel schedule (damping 0.5, up to 2000 sweeps) is also run at
dps = 40 and checked against the sequential dps = 40 result within 1e-25.

Cases (153 total):
- k = 1 (Sigma = [[1]]): ls in {0.3, 1, 3, 9} x m in {0, 2} (8 cases).
- k = 2, 3, 4: Sigma in {equi 0.1, equi 0.5, equi 0.9, equi -0.3, tri} x rates {r0.3, r3, rmix} x
  distances {d0, d2, dmix} (135 cases).
- k = 6, 20: Sigma in {gmc, diff} x ls in {1, 9} x distance dmix (8 cases).
- k3_lamzero: equi 0.5, k = 3, lam = (0, 1, 3), m = (0.5, 0, -1).
- k2_far: equi 0.5, k = 2, ls = 100 on both, m = (0, 5).

Cases with a shift eps (the optional argument of the C++ function) go to gaussian_laplace_ep_shift.csv:
the target is int N(s; m, Sigma) prod_j exp(eps_j s_j^2 / 2 - lam_j |s_j|) ds, the same sweeps run on the
precision Sigma^-1 - diag(eps) from tau = eps. Sigma is the inverse of X'X + diag(eps) rounded to double,
with X of fewer rows than columns or with equal columns, so X'X is singular; m = Sigma X'y. In k2_neg the
precision has an eigenvalue below zero. Their rows have eps[k] after lam[k].

Columns (variable width per row):
name, k, m[k], S[k(k+1)/2] (packed lower by rows), lam[k], hi, lo, mu[k], V[k(k+1)/2] (packed
upper by rows), sweeps. All floating-point numbers are hexadecimal (float.hex); k and sweeps are
decimal integers.
"""
import itertools
import math
import multiprocessing
import sys
import time

import mpmath as mp

OUT = "tests/data/reference"


def tilted_quad(mc, vc, lam):
    """Tilted moments (Z, M1, M2) of f(s) = N(s; mc, vc) exp(-lam |s|) by mp.quad."""
    if lam == 0:
        return mp.mpf(1), mc, vc
    sd = mp.sqrt(vc)
    pts = sorted(set([
        -mp.inf,
        mc - 12 * sd,
        -12 / lam,
        mp.mpf(0),
        12 / lam,
        mc + 12 * sd,
        mp.inf,
    ]))
    inv_2vc = 1 / (2 * vc)
    norm = 1 / (sd * mp.sqrt(2 * mp.pi))
    f = lambda s: norm * mp.exp(-(s - mc) ** 2 * inv_2vc - lam * abs(s))
    Z = mp.quad(f, pts)
    M1 = mp.quad(lambda s: s * f(s), pts) / Z
    M2 = mp.quad(lambda s: (s - M1) ** 2 * f(s), pts) / Z
    return Z, M1, M2


def ep_fixed_point(m, S, lam, dps, parallel=False, damping=1, max_sweeps=400, eps=None):
    """Find the EP site parameters (tau, nu) by sequential (or damped parallel) sweeps."""
    k = len(m)
    with mp.workdps(dps):
        m_vec = mp.matrix([mp.mpf(x) for x in m])
        S_mat = mp.matrix([[mp.mpf(S[i][j]) for j in range(k)] for i in range(k)])
        lam_mp = [mp.mpf(x) for x in lam]
        S_inv = mp.inverse(S_mat)
        S_inv_m = S_inv * m_vec
        tau = [mp.mpf(e) for e in eps] if eps else [mp.mpf(0)] * k
        S_inv -= mp.diag(tau)
        nu = [mp.mpf(0)] * k
        damp = mp.mpf(damping)
        tol = mp.mpf(10) ** -(dps - 10)

        def posterior(t, n):
            A = S_inv.copy()
            for i in range(k):
                A[i, i] += t[i]
            V = mp.inverse(A)
            mu = V * (S_inv_m + mp.matrix(n))
            return V, mu

        for sw in range(1, max_sweeps + 1):
            change = mp.mpf(0)
            if parallel:
                V, mu = posterior(tau, nu)
                tau_next = list(tau)
                nu_next = list(nu)
                for j in range(k):
                    vjj = V[j, j]
                    tau_c = 1 / vjj - tau[j]
                    nu_c = mu[j] / vjj - nu[j]
                    if tau_c <= 0:
                        return None
                    vc = 1 / tau_c
                    mc = nu_c * vc
                    _, M1, M2 = tilted_quad(mc, vc, lam_mp[j])
                    if M2 <= 0:
                        return None
                    P = 1 / M2
                    new_tau = P - tau_c
                    new_nu = M1 * P - nu_c
                    dtau = damp * (new_tau - tau[j])
                    dnu = damp * (new_nu - nu[j])
                    cj = max(abs(dtau) / P, abs(dnu) / mp.sqrt(P))
                    if cj > change:
                        change = cj
                    tau_next[j] = tau[j] + dtau
                    nu_next[j] = nu[j] + dnu
                tau = tau_next
                nu = nu_next
            else:
                for j in range(k):
                    V, mu = posterior(tau, nu)
                    vjj = V[j, j]
                    tau_c = 1 / vjj - tau[j]
                    nu_c = mu[j] / vjj - nu[j]
                    if tau_c <= 0:
                        return None
                    vc = 1 / tau_c
                    mc = nu_c * vc
                    _, M1, M2 = tilted_quad(mc, vc, lam_mp[j])
                    if M2 <= 0:
                        return None
                    P = 1 / M2
                    new_tau = P - tau_c
                    new_nu = M1 * P - nu_c
                    dtau = new_tau - tau[j]
                    dnu = new_nu - nu[j]
                    cj = max(abs(dtau) / P, abs(dnu) / mp.sqrt(P))
                    if cj > change:
                        change = cj
                    tau[j] = new_tau
                    nu[j] = new_nu
            if change < tol:
                return tau, nu, sw
        return None


def eval_ep(m, S, lam, tau, nu, dps, eps=None):
    """Evaluate log Z_EP, mu, and upper-packed V at a fixed point (tau, nu)."""
    k = len(m)
    with mp.workdps(dps):
        m_vec = mp.matrix([mp.mpf(x) for x in m])
        S_mat = mp.matrix([[mp.mpf(S[i][j]) for j in range(k)] for i in range(k)])
        lam_mp = [mp.mpf(x) for x in lam]
        S_inv = mp.inverse(S_mat)
        S_inv_m = S_inv * m_vec
        net = [tau[i] - mp.mpf(eps[i]) for i in range(k)] if eps else tau
        A = S_inv.copy()
        for i in range(k):
            A[i, i] += net[i]
        V = mp.inverse(A)
        h = S_inv_m + mp.matrix(nu)
        mu = V * h

        sum_log_c = mp.mpf(0)
        for j in range(k):
            vjj = V[j, j]
            tau_c = 1 / vjj - tau[j]
            nu_c = mu[j] / vjj - nu[j]
            if tau_c <= 0:
                return None
            vc = 1 / tau_c
            mc = nu_c * vc
            Z_j, _, _ = tilted_quad(mc, vc, lam_mp[j])
            log_g = (
                -mp.mpf("0.5") * mp.log(1 + tau[j] * vc)
                + (nu[j] + mc / vc) ** 2 / (2 * (tau[j] + 1 / vc))
                - mc ** 2 / (2 * vc)
            )
            sum_log_c += mp.log(Z_j) - log_g

        I_ST = mp.eye(k) + S_mat * mp.diag(net)
        det_val = mp.det(I_ST)
        if det_val <= 0:
            return None
        quad_h = sum(h[i] * mu[i] for i in range(k))
        quad_m = sum(m_vec[i] * S_inv_m[i] for i in range(k))
        log_j = -mp.mpf("0.5") * mp.log(det_val) + mp.mpf("0.5") * quad_h - mp.mpf("0.5") * quad_m
        log_z = sum_log_c + log_j

        mu_out = [mu[i] for i in range(k)]
        V_upper = [V[i, j] for i in range(k) for j in range(i, k)]
        return log_z, mu_out, V_upper


def make_sigma(kind, k):
    """Build a k x k covariance matrix as Python floats."""
    if kind.startswith("equi"):
        r = -float(kind[5:]) if kind.startswith("equim") else float(kind[4:])
        return [[1.0 if i == j else r for j in range(k)] for i in range(k)]
    if kind == "tri":
        return [[1.0 if i == j else (-0.5 if abs(i - j) == 1 else 0.0) for j in range(k)] for i in range(k)]
    if kind == "gmc":
        return [[0.9 ** abs(i - j) for j in range(k)] for i in range(k)]
    if kind == "diff":
        return [[2.0 if i == j else (-1.0 if abs(i - j) == 1 else 0.0) for j in range(k)] for i in range(k)]
    raise ValueError(f"unknown covariance kind: {kind}")


def make_mean(dist, sd):
    """Build the mean vector m as Python floats from the distance specification and standard deviations."""
    k = len(sd)
    if dist == "d0":
        return [0.0] * k
    if dist == "d2":
        return [2.0 * sd[j] if j % 2 == 0 else -2.0 * sd[j] for j in range(k)]
    if dist == "dmix":
        out = []
        for j in range(k):
            if j % 2 == 0:
                out.append(0.0)
            elif j % 4 == 1:
                out.append(2.0 * sd[j])
            else:
                out.append(-2.0 * sd[j])
        return out
    raise ValueError(f"unknown distance: {dist}")


def make_rates(rate_kind, sd):
    """Build the rate vector lam as Python floats from the rate set name and standard deviations."""
    k = len(sd)
    if rate_kind == "r0.3":
        ls = [0.3] * k
    elif rate_kind == "r3":
        ls = [3.0] * k
    elif rate_kind == "rmix":
        cycle = (0.3, 1.0, 3.0)
        ls = [cycle[j % 3] for j in range(k)]
    else:
        raise ValueError(f"unknown rate set: {rate_kind}")
    return [ls[j] / sd[j] for j in range(k)]


def cases():
    """Return the exact list of (name, m, S, lam) cases with all inputs as Python floats."""
    out = []

    for ls_label, ls_val in (("0.3", 0.3), ("1", 1.0), ("3", 3.0), ("9", 9.0)):
        for m_label, m_val in (("0", 0.0), ("2", 2.0)):
            out.append((f"k1_ls{ls_label}_m{m_label}", [m_val], [[1.0]], [ls_val]))

    sigmas_234 = ("equi0.1", "equi0.5", "equi0.9", "equim0.3", "tri")
    rate_sets = ("r0.3", "r3", "rmix")
    dists = ("d0", "d2", "dmix")
    for k, sig, rates, dist in itertools.product((2, 3, 4), sigmas_234, rate_sets, dists):
        S = make_sigma(sig, k)
        sd = [math.sqrt(S[j][j]) for j in range(k)]
        m = make_mean(dist, sd)
        lam = make_rates(rates, sd)
        out.append((f"k{k}_{sig}_{rates}_{dist}", m, S, lam))

    for k, sig, (ls_label, ls_val) in itertools.product((6, 20), ("gmc", "diff"), (("1", 1.0), ("9", 9.0))):
        S = make_sigma(sig, k)
        sd = [math.sqrt(S[j][j]) for j in range(k)]
        m = make_mean("dmix", sd)
        lam = [ls_val / sd[j] for j in range(k)]
        out.append((f"k{k}_{sig}_ls{ls_label}_dmix", m, S, lam))

    out.append(("k3_lamzero", [0.5, 0.0, -1.0], make_sigma("equi0.5", 3), [0.0, 1.0, 3.0]))
    out.append(("k2_far", [0.0, 5.0], make_sigma("equi0.5", 2), [100.0, 100.0]))

    return out


def shift_cases():
    """Return the list of (name, m, S, lam, eps) cases whose unshifted precision is singular or indefinite."""
    def design(n, k):
        return [[math.sin(1.0 + 3.0 * i + 1.7 * j * j + i * j) for j in range(k)] for i in range(n)]

    def make(name, Q, h, lam, eps):
        k = len(lam)
        with mp.workdps(60):
            S = mp.inverse(mp.matrix(Q) + mp.diag([mp.mpf(e) for e in eps]))
            m = S * mp.matrix(h)
            return name, [float(m[i]) for i in range(k)], [[float(S[i, j]) for j in range(k)] for i in range(k)], lam, eps

    out = []
    designs = [("1x2", design(1, 2)), ("2x3", design(2, 3)), ("4x6", design(4, 6)), ("equal", [[x, x] for x in (0.4, -1.1, 0.9)])]
    for (label, X), (c_label, c) in itertools.product(designs, (("0.01", 0.01), ("1", 1.0), ("100", 100.0))):
        n, k = len(X), len(X[0])
        lam = [1.5 + 0.25 * j for j in range(k)]
        y = [1.0 + 0.5 * i for i in range(n)]
        Q = [[mp.fsum(mp.mpf(X[i][a]) * X[i][b] for i in range(n)) for b in range(k)] for a in range(k)]
        h = [mp.fsum(mp.mpf(X[i][a]) * y[i] for i in range(n)) for a in range(k)]
        out.append(make(f"{label}_c{c_label}", Q, h, lam, [0.5 * c * l * l for l in lam]))
    out.append(make("k2_neg", [[1.0, 1.0], [1.0, 0.99]], [0.5, 0.25], [2.0, 2.0], [2.0, 2.0]))
    out.append(make("k3_lamzero", [[1.0, 1.0, 0.2], [1.0, 1.0, 0.2], [0.2, 0.2, 2.0]], [0.5, 0.5, 1.0], [2.0, 2.0, 0.0], [2.0, 2.0, 0.0]))
    return out


def run_case(case):
    """Compute one case at dps = 40 and dps = 60, plus the parallel check for k <= 4."""
    name, m, S, lam = case[:4]
    eps = case[4] if len(case) > 4 else None
    k = len(m)

    res40 = ep_fixed_point(m, S, lam, 40, eps=eps)
    if res40 is None:
        print(f"drop {name}: sequential dps=40 did not converge", file=sys.stderr)
        return name, None, None, None
    tau40, nu40, _ = res40
    ev40 = eval_ep(m, S, lam, tau40, nu40, 40, eps)
    if ev40 is None:
        print(f"drop {name}: sequential dps=40 evaluation failed", file=sys.stderr)
        return name, None, None, None
    log_z_40, mu_40, V_40 = ev40

    res60 = ep_fixed_point(m, S, lam, 60, eps=eps)
    if res60 is None:
        print(f"drop {name}: sequential dps=60 did not converge", file=sys.stderr)
        return name, None, None, None
    tau60, nu60, sweeps60 = res60
    ev60 = eval_ep(m, S, lam, tau60, nu60, 60, eps)
    if ev60 is None:
        print(f"drop {name}: sequential dps=60 evaluation failed", file=sys.stderr)
        return name, None, None, None
    log_z_60, mu_60, V_60 = ev60

    with mp.workdps(60):
        tol_z = mp.mpf("1e-28")
        tol_mv = mp.mpf("1e-25")
        diff_z = abs(log_z_40 - log_z_60)
        if diff_z > tol_z:
            print(f"drop {name}: dps 40 vs 60 log Z_EP diff {mp.nstr(diff_z, 6)}", file=sys.stderr)
            return name, None, None, None
        max_mu = max(abs(a - b) for a, b in zip(mu_40, mu_60))
        if max_mu > tol_mv:
            print(f"drop {name}: dps 40 vs 60 mu diff {mp.nstr(max_mu, 6)}", file=sys.stderr)
            return name, None, None, None
        max_V = max(abs(a - b) for a, b in zip(V_40, V_60))
        if max_V > tol_mv:
            print(f"drop {name}: dps 40 vs 60 V diff {mp.nstr(max_V, 6)}", file=sys.stderr)
            return name, None, None, None

    par_diff = None
    if k <= 4:
        res_par = ep_fixed_point(m, S, lam, 40, parallel=True, damping=0.5, max_sweeps=2000, eps=eps)
        if res_par is None:
            print(f"drop {name}: parallel dps=40 did not converge", file=sys.stderr)
            return name, None, None, None
        tau_p, nu_p, _ = res_par
        ev_par = eval_ep(m, S, lam, tau_p, nu_p, 40, eps)
        if ev_par is None:
            print(f"drop {name}: parallel dps=40 evaluation failed", file=sys.stderr)
            return name, None, None, None
        log_z_p, mu_p, V_p = ev_par
        with mp.workdps(40):
            tol_par = mp.mpf("1e-25")
            diffs = (
                [abs(log_z_p - log_z_40)]
                + [abs(a - b) for a, b in zip(mu_p, mu_40)]
                + [abs(a - b) for a, b in zip(V_p, V_40)]
            )
            worst = max(diffs)
            if worst > tol_par:
                print(f"drop {name}: parallel vs sequential diff {mp.nstr(worst, 6)}", file=sys.stderr)
                return name, None, None, None
            par_diff = float(worst)

    with mp.workdps(60):
        hi = float(log_z_60)
        lo = float(log_z_60 - mp.mpf(hi))
        mu_f = [float(x) for x in mu_60]
        V_f = [float(x) for x in V_60]

    S_lower = [S[i][j] for i in range(k) for j in range(i + 1)]
    fields = (
        [name, str(k)]
        + [float.hex(float(x)) for x in m]
        + [float.hex(float(x)) for x in S_lower]
        + [float.hex(float(x)) for x in lam]
        + [float.hex(float(x)) for x in eps or []]
        + [float.hex(hi), float.hex(lo)]
        + [float.hex(x) for x in mu_f]
        + [float.hex(x) for x in V_f]
        + [str(sweeps60)]
    )
    return name, ",".join(fields), sweeps60, par_diff


def write(all_cases, file, columns):
    t0 = time.perf_counter()
    with multiprocessing.Pool(8) as pool:
        results = pool.map(run_case, all_cases, chunksize=1)

    kept = []
    dropped = []
    max_sweeps = 0
    worst_par = None
    for name, line, sweeps, par_diff in results:
        if line is None:
            dropped.append(name)
        else:
            kept.append(line)
            if sweeps > max_sweeps:
                max_sweeps = sweeps
            if par_diff is not None and (worst_par is None or par_diff > worst_par):
                worst_par = par_diff

    header = (
        "# generated by tools/reference/gaussian_laplace_ep.py; "
        f"columns: name,k,m[k],S_lower[k(k+1)/2],{columns},hi,lo,mu[k],V_upper[k(k+1)/2],sweeps\n"
    )
    with open(f"{OUT}/{file}", "w") as fh:
        fh.write(header)
        if kept:
            fh.write("\n".join(kept) + "\n")

    elapsed = time.perf_counter() - t0
    print(f"cases kept: {len(kept)} / {len(all_cases)}")
    if dropped:
        print(f"cases dropped: {len(dropped)} ({', '.join(dropped)})")
    else:
        print("cases dropped: 0")
    print(f"max sequential sweeps: {max_sweeps}")
    if worst_par is not None:
        print(f"parallel vs sequential: {worst_par:.3e}")
    else:
        print("parallel vs sequential: n/a")
    print(f"total time: {elapsed:.2f}s")


if __name__ == "__main__":
    write(cases(), "gaussian_laplace_ep.csv", "lam[k]")
    write(shift_cases(), "gaussian_laplace_ep_shift.csv", "lam[k],eps[k]")
