"""mpmath references for the cumulants to order 7 of the basin form of the
one-dimensional Gaussian-lasso integral continued to a negative variance
(include/laplace/math/gaussian_laplace_basin.hpp, gaussian_laplace_basin_cumulants).

Run with python -I from the repository root. Writes
tests/data/reference/gaussian_laplace_basin.csv.

For sigma < 0, with s = -1/sigma and the slacks a_+ = lam + s m, a_- = lam - s m
(both > 0),

    I(m, sigma) = sqrt(s / (2 pi)) * integral from b = -a_-/s to b = a_+/s
                  of exp(s (b - m)^2 / 2 - lam |b|) db,

evaluated from its definition with mpmath.quad on the two smooth pieces
[-a_-/s, 0] and [0, a_+/s]. The derivatives l^(r)(m) of l(m) = log I(m, sigma)
for r = 1..7 are computed with mpmath.diff(f, m, r), where f(m) is that
quadrature with m-dependent endpoints, and the cumulants follow as

    kap[0] = 0,
    kap[1] = m + sigma l'(m),
    kap[2] = sigma + sigma^2 l''(m),
    kap[r] = sigma^r l^(r)(m)   for r = 3..7.

Each row is computed twice, at mp.dps = 50 and at mp.dps = 70, and kept only
when log I agrees within 1e-30 relative and every kap[r] within 1e-25 of the
scale |sigma|^(r/2); otherwise the row is printed and the script stops with an
error.

Cases:
- x_+ = a_+ / sqrt(2 s) and x_- = a_- / sqrt(2 s) over the grid
  {0.05, 0.3, 1.0, 2.5, 6.0} x {0.05, 0.3, 1.0, 2.5, 6.0} with lam = 1
  (25 pairs; sqrt(2 s) = 2 / (x_+ + x_-), s = 2 / (x_+ + x_-)^2,
  a_+ = x_+ sqrt(2 s), a_- = x_- sqrt(2 s), m = (a_+ - a_-) / (2 s),
  sigma = -1 / s).
- The BCG point of the engine test: lam = 250, a_+ = 43.0751, a_- = 456.925,
  s = 899.3 (m = (a_+ - a_-) / (2 s), sigma = -1 / s).

Columns: m,sigma,lam,hi,lo,kap[8], where hi + lo is log I as a double-double
and kap[0..7] are single doubles, all hexadecimal.
"""
import multiprocessing
import sys

import mpmath as mp

OUT = "tests/data/reference"
R = 7
GRID = (0.05, 0.3, 1.0, 2.5, 6.0)


def eval_point(m, sigma, lam, dps):
    """log I and kap[0..7] at (m, sigma, lam) from the definition at working precision dps"""
    with mp.workdps(dps):
        m_mp = mp.mpf(m)
        sig_mp = mp.mpf(sigma)
        lam_mp = mp.mpf(lam)
        s_mp = -mp.mpf(1) / sig_mp
        pref = mp.sqrt(s_mp / (2 * mp.pi))

        def log_i(mv):
            ap = lam_mp + s_mp * mv
            am = lam_mp - s_mp * mv
            i_neg = mp.quad(lambda b: mp.exp(s_mp * (b - mv) ** 2 / 2 + lam_mp * b), [-am / s_mp, mp.mpf(0)])
            i_pos = mp.quad(lambda b: mp.exp(s_mp * (b - mv) ** 2 / 2 - lam_mp * b), [mp.mpf(0), ap / s_mp])
            return mp.log(pref * (i_neg + i_pos))

        logI = log_i(m_mp)
        derivs = [mp.mpf(0)] + [mp.diff(log_i, m_mp, r) for r in range(1, R + 1)]
        kap = [mp.mpf(0)] * (R + 1)
        kap[1] = m_mp + sig_mp * derivs[1]
        kap[2] = sig_mp + sig_mp * sig_mp * derivs[2]
        for r in range(3, R + 1):
            kap[r] = (sig_mp ** r) * derivs[r]
        return logI, kap


def cases():
    out = []
    for xp in GRID:
        for xm in GRID:
            lam = 1.0
            rt2s = 2.0 / (xp + xm)
            s = 2.0 / ((xp + xm) ** 2)
            ap = xp * rt2s
            am = xm * rt2s
            m = (ap - am) / (2.0 * s)
            sigma = -1.0 / s
            out.append((m, sigma, lam))
    lam_bcg = 250.0
    ap_bcg = 43.0751
    am_bcg = 456.925
    s_bcg = 899.3
    m_bcg = (ap_bcg - am_bcg) / (2.0 * s_bcg)
    sigma_bcg = -1.0 / s_bcg
    out.append((m_bcg, sigma_bcg, lam_bcg))
    return out


def row(pt):
    m, sigma, lam = pt
    logI_a, kap_a = eval_point(m, sigma, lam, 50)
    logI_b, kap_b = eval_point(m, sigma, lam, 70)
    with mp.workdps(70):
        if abs(logI_a - logI_b) > mp.mpf(10) ** -30 * max(mp.mpf(1), abs(logI_b)):
            print("disagree logI", pt, file=sys.stderr)
            return None
        abs_sig = abs(mp.mpf(sigma))
        for r in range(1, R + 1):
            scale = abs_sig ** (mp.mpf(r) / 2)
            if abs(kap_a[r] - kap_b[r]) > mp.mpf(10) ** -25 * scale:
                print(f"disagree kap[{r}]", pt, file=sys.stderr)
                return None
        hi = float(logI_b)
        lo = float(logI_b - mp.mpf(hi))
        kap = [0.0] + [float(kap_b[r]) for r in range(1, R + 1)]
    cols = [m, sigma, lam, hi, lo] + kap
    return ",".join(float.hex(float(x)) for x in cols)


def main():
    pts = cases()
    with multiprocessing.Pool(8) as pool:
        results = pool.map(row, pts, chunksize=1)
    if any(r is None for r in results):
        sys.exit(1)
    with open(f"{OUT}/gaussian_laplace_basin.csv", "w", newline="\n") as fh:
        fh.write("m,sigma,lam,hi,lo,kap[8]\n")
        fh.write("\n".join(results) + "\n")
    print("gaussian_laplace_basin", len(results), "of", len(pts), "rows")


if __name__ == "__main__":
    main()
