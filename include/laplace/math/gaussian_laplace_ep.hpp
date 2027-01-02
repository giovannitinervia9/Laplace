// Expectation Propagation (EP) for the Gaussian-lasso integral
//
//   I(m, Sigma, lam) = int N(s; m, Sigma) prod_j exp(-lam_j |s_j|) ds,
//
// an approximation of log I and of the mean and covariance of the law proportional to the integrand,
// for any k (the exact orthant sum of gaussian_laplace.hpp costs 2^k orthants).
//
// Each factor exp(-lam_j |s_j|) is replaced by a Gaussian site exp(-tau_j s_j^2 / 2 + nu_j s_j); the
// approximation is q = N(mu, V), V = (Sigma^-1 + T)^-1, T = diag(tau), mu = m + V (nu - T m). The sites
// are found by moment matching: the marginal of q on s_j has the mean and variance of the tilted law
// N(s_j; mc_j, vc_j) exp(-lam_j |s_j|), where N(mc_j, vc_j) is q's marginal with site j removed (the
// cavity). The factor is log-concave, so tau_j >= 0 and every cavity is proper.
//
// The tilted law is a mixture of two truncated normals: with sd = sqrt(vc), cp = (lam vc - mc) / sd,
// cm = (lam vc + mc) / sd and M(x) = Phi(-x) / phi(x) the Mills ratio (normal.hpp: log_mills),
//   log Z = -mc^2 / (2 vc) - log(2 pi) / 2 + log(M(cp) + M(cm)),
// the weights M(cp) and M(cm) over their sum, the pieces' means -sd (log M)'(cp) and +sd (log M)'(cm),
// their variances vc (log M)''(cp) and vc (log M)''(cm); the mixture's variance is the weighted
// variances plus wp wm (mean difference)^2, a sum of non-negative terms.
//
// Sweeps update the sites in order j = 0..k-1 with rank-one updates of V and mu. A sweep's change is
// max_j max(|dtau_j| / P_j, |dnu_j| / sqrt(P_j)), P_j = 1 / (tilted variance), the precision of the
// tilted marginal: dimensionless, and above the rounding floor of the rank-one updates at large
// lam_j sd_j, where a change measured against the cavity's precision is not. The run has converged when
// the change is at most ep_tol. A damping level (1, then 0.5, then 0.2, each from a fresh start) is
// abandoned after ep_max_sweeps sweeps, on a non-finite or improper cavity, or when its best change
// has not halved in ep_stall_sweeps sweeps. After convergence V and mu are rebuilt without Sigma^-1:
// B = I + T^1/2 Sigma T^1/2 = L L', W = L^-1 T^1/2 Sigma, V = Sigma - W' W, and
//   log Z_EP = sum_j [log Z_j + log(vc_j / V_jj) / 2 - mu_j^2 / (2 V_jj) + mc_j^2 / (2 vc_j)]
//              - log|B| / 2 + [(nu - T m)' (I + Sigma T)^-1 m + mu' nu] / 2,
//   (I + Sigma T)^-1 m = m - Sigma T^1/2 B^-1 T^1/2 m.
// At the fixed point d log Z_EP / dm = Sigma^-1 (mu - m) and
// d log Z_EP / dSigma = Sigma^-1 [(mu - m)(mu - m)' + V - Sigma] Sigma^-1 / 2: the identities of the
// exact integral with q's mean and covariance in place of the tilted law's.
//
// An optional non-negative shift eps_j multiplies the integrand by prod_j exp(eps_j s_j^2 / 2), for a
// caller that added eps to the Gaussian precision so the product does not depend on it. Each site starts
// at tau_j = eps_j, and the rebuild uses the net site precision t_j = tau_j - eps_j (which may be
// negative) through the Cholesky factor L of Sigma: B = I + L' diag(t) L = L_B L_B', W = L_B^-1 L',
// V = W' W, mu = m + V (nu - diag(t) m), and (I + Sigma diag(t))^-1 m = m - V diag(t) m.
//
// All functions are LAPLACE_HD, allocate nothing, and take their workspace from the caller.
//
// The derivative of q's moments along the natural parameters of the Gaussian factor follows EP's fixed point
// (implicit differentiation). In moment form the fixed point is R1_j = E_j[s] - mu_j = 0 and
// R2_j = Var_j[s] - V_jj = 0 (E_j, Var_j under the tilted law of site j); J = d(R1, R2)/d(tau, nu) comes from the
// tilted cumulants to order 4 (the derivatives of a tilted moment in its cavity's natural parameters are
// cumulants) and from dV = -V dT V, dmu = -V (dtau o mu) + V dnu. Along (c, M), with the sites held,
// dmu0 = V (c + M mu) and dV0 = V M V; the sites move by -J^-1 dR, dR_1j = (k3_j / (2 V_jj^2)) dV0_jj,
// dR_2j = (k3_j / V_jj) dmu0_j + (k4_j / (2 V_jj^2)) dV0_jj. The adjoint solves once with J'.
#pragma once

#include <laplace/math/mvnormal.hpp>
#include <laplace/math/normal.hpp>

namespace laplace::math {

/**
 * \ingroup gaussian_laplace
 * \brief How a call of gaussian_laplace_ep_cumulants() ended.
 *
 * Records whether a damping level converged, which damping factor was reached
 * (`1.0`, `0.5`, or `0.2`), and how many sweeps it ran. On refused arguments,
 * `sweeps` is `0`, `damping` is `0.0`, and `converged` is `false`. On
 * non-convergence after all three damping levels, `sweeps` is `500`, `damping`
 * is `0.2`, and `converged` is `false`.
 *
 * \see gaussian_laplace_ep_cumulants(), gaussian_laplace_ep_scratch()
 */
struct gaussian_laplace_ep_status {
  int sweeps = 0;        ///< sweeps of the damping level that converged (of the last level tried otherwise)
  double damping = 0.0;  ///< damping of that level: 1, 0.5 or 0.2 (0 when the arguments were refused)
  bool converged = false;  ///< whether a damping level converged
};

namespace detail_gaussian_laplace_ep {

inline constexpr double ep_tol = 1e-12;  // the sweep's change at convergence (dimensionless)
inline constexpr int ep_max_sweeps = 500;
inline constexpr int ep_stall_sweeps = 50;
inline constexpr double half_log_2pi = 0.91893853320467274178;

struct tilted_moments {
  double log_z, k1, k2;
};

// the law proportional to N(s; mc, vc) exp(-lam |s|), lam > 0
LAPLACE_HD tilted_moments tilted(double mc, double vc, double lam) {
  const double sd = Kokkos::sqrt(vc);
  const double cp = (lam * vc - mc) / sd, cm = (lam * vc + mc) / sd;
  const double lp = log_mills(cp), lm = log_mills(cm);
  const double d = lm - lp, e = math::exp(-Kokkos::fabs(d));
  const double big = 1.0 / (1.0 + e), small = e / (1.0 + e);
  const double wp = d > 0.0 ? small : big, wm = d > 0.0 ? big : small;
  const double mp = -sd * log_mills_d1(cp), mn = sd * log_mills_d1(cm);
  const double vp = vc * log_mills_d2(cp), vn = vc * log_mills_d2(cm);
  tilted_moments t;
  t.log_z = -mc * mc / (2.0 * vc) - half_log_2pi + (d > 0.0 ? lm : lp) + Kokkos::log1p(e);
  t.k1 = wp * mp + wm * mn;
  t.k2 = wp * vp + wm * vn + wp * wm * (mp - mn) * (mp - mn);
  return t;
}

// one damping level from all sites at zero (or at eps when given); returns the sweeps at convergence, or -1. S full k x k
// (row-major), V, mu, tau, nu, col of size k x k, k, k, k, k (col: scratch). trace, when given, receives each sweep's change
// (ep_max_sweeps entries).
LAPLACE_HD int level(int k, const double* m, const double* S, const double* lam, double delta, double tol,
                     int max_sweeps, int stall, double* V, double* mu, double* tau, double* nu, double* col,
                     double* trace = nullptr, const double* eps = nullptr) {
  for (int i = 0; i < k * k; ++i) V[i] = S[i];
  for (int j = 0; j < k; ++j) mu[j] = m[j], tau[j] = eps ? eps[j] : 0.0, nu[j] = 0.0;
  double ref = 0.0;
  int ref_sweep = 0;
  for (int sw = 1; sw <= max_sweeps; ++sw) {
    double change = 0.0;
    for (int j = 0; j < k; ++j) {
      if (lam[j] == 0.0) continue;  // the factor is 1: the site stays at zero
      const double vjj = V[j * k + j];
      const double tc = 1.0 / vjj - tau[j], nc = mu[j] / vjj - nu[j];
      if (!(tc > 0.0) || !(tc < detail_mvnormal::inf()) || nc != nc) return -1;
      const double vc = 1.0 / tc, mc = nc * vc;
      const tilted_moments t = tilted(mc, vc, lam[j]);
      if (!(t.k2 > 0.0) || !(t.k2 < detail_mvnormal::inf()) || t.k1 != t.k1) return -1;
      const double p = 1.0 / t.k2;
      double tn = p - tc;
      if (tn < 0.0) tn = 0.0;  // log-concavity gives k2 <= vc: a negative value is rounding
      const double nn = t.k1 * p - nc;
      const double dt = delta * (tn - tau[j]), dn = delta * (nn - nu[j]);
      const double cj = Kokkos::fmax(Kokkos::fabs(dt) / p, Kokkos::fabs(dn) / Kokkos::sqrt(p));
      change = cj > change ? cj : change;
      tau[j] += dt, nu[j] += dn;
      // rank-one update: den = 1 + dt V_jj > 0 since tau_j V_jj < 1 (a proper cavity) and tau_j + dt >= 0
      const double den = 1.0 + dt * vjj, g = (dn - dt * mu[j]) / den, h = dt / den;
      for (int i = 0; i < k; ++i) col[i] = V[i * k + j];  // the column j, read before V changes
      for (int i = 0; i < k; ++i) mu[i] += col[i] * g;
      for (int i = 0; i < k; ++i) {
        const double vij = col[i] * h;
        for (int l = 0; l < k; ++l) V[i * k + l] -= vij * col[l];
      }
    }
    if (trace) trace[sw - 1] = change;
    if (!(change < detail_mvnormal::inf())) return -1;
    if (change <= tol) return sw;
    if (sw == 1 || change < ref / 2.0) ref = change, ref_sweep = sw;
    else if (sw - ref_sweep >= stall) return -1;
  }
  return -1;
}

struct tilted_cumulants4 {
  double k1, k2, k3, k4;
};

// first four cumulants of the law proportional to N(s; mc, vc) exp(-lam |s|), lam > 0
LAPLACE_HD tilted_cumulants4 tilted4(double mc, double vc, double lam) {
  const double sd = Kokkos::sqrt(vc);
  const double cp = (lam * vc - mc) / sd, cm = (lam * vc + mc) / sd;
  const double lp = log_mills(cp), lm = log_mills(cm);
  const double d = lm - lp, e = math::exp(-Kokkos::fabs(d));
  const double big = 1.0 / (1.0 + e), small = e / (1.0 + e);
  const double wp = d > 0.0 ? small : big, wm = d > 0.0 ? big : small;
  const double sd_vc = sd * vc, vc2 = vc * vc;
  const double kp1 = -sd * log_mills_d1(cp), kn1 = sd * log_mills_d1(cm);
  const double kp2 = vc * log_mills_d2(cp), kn2 = vc * log_mills_d2(cm);
  const double kp3 = -sd_vc * log_mills_d3(cp), kn3 = sd_vc * log_mills_d3(cm);
  const double kp4 = vc2 * log_mills_d4(cp), kn4 = vc2 * log_mills_d4(cm);
  const double D = kp1 - kn1, D2 = D * D;
  const double w2 = wp * wm, dw = wm - wp;
  const double dk2 = kp2 - kn2, dk3 = kp3 - kn3;
  tilted_cumulants4 t;
  t.k1 = wp * kp1 + wm * kn1;
  t.k2 = wp * kp2 + wm * kn2 + w2 * D2;
  t.k3 = wp * kp3 + wm * kn3 + 3.0 * w2 * D * dk2 + w2 * dw * D2 * D;
  t.k4 = wp * kp4 + wm * kn4 + 3.0 * w2 * dk2 * dk2 + 6.0 * w2 * dw * D2 * dk2 + 4.0 * w2 * D * dk3 +
         w2 * (1.0 - 6.0 * w2) * D2 * D2;
  return t;
}

struct tilted_cumulants6 {
  double k1, k2, k3, k4, k5, k6;
};

// first six cumulants of the law proportional to N(s; mc, vc) exp(-lam |s|), lam > 0
LAPLACE_HD tilted_cumulants6 tilted6(double mc, double vc, double lam) {
  const tilted_cumulants4 t4 = tilted4(mc, vc, lam);
  const double sd = Kokkos::sqrt(vc);
  const double cp = (lam * vc - mc) / sd, cm = (lam * vc + mc) / sd;
  const double lp = log_mills(cp), lm = log_mills(cm);
  const double d = lm - lp, e = math::exp(-Kokkos::fabs(d));
  const double big = 1.0 / (1.0 + e), small = e / (1.0 + e);
  const double wp = d > 0.0 ? small : big, wm = d > 0.0 ? big : small;
  const double sd_vc = sd * vc, vc2 = vc * vc, sd_vc2 = sd * vc2, vc3 = vc2 * vc;
  const double kp1 = -sd * log_mills_d1(cp), kn1 = sd * log_mills_d1(cm);
  const double kp2 = vc * log_mills_d2(cp), kn2 = vc * log_mills_d2(cm);
  const double kp3 = -sd_vc * log_mills_d3(cp), kn3 = sd_vc * log_mills_d3(cm);
  const double kp4 = vc2 * log_mills_d4(cp), kn4 = vc2 * log_mills_d4(cm);
  const double kp5 = -sd_vc2 * log_mills_d5(cp), kn5 = sd_vc2 * log_mills_d5(cm);
  const double kp6 = vc3 * log_mills_d6(cp), kn6 = vc3 * log_mills_d6(cm);
  const double D = kp1 - kn1;
  const double dp = wm * D, dn = -wp * D;
  const double up2 = kp2;
  const double up3 = kp3;
  const double up4 = kp4 + 3.0 * kp2 * kp2;
  const double up5 = kp5 + 10.0 * kp3 * kp2;
  const double up6 = kp6 + 15.0 * kp4 * kp2 + 10.0 * kp3 * kp3 + 15.0 * kp2 * kp2 * kp2;
  const double un2 = kn2;
  const double un3 = kn3;
  const double un4 = kn4 + 3.0 * kn2 * kn2;
  const double un5 = kn5 + 10.0 * kn3 * kn2;
  const double un6 = kn6 + 15.0 * kn4 * kn2 + 10.0 * kn3 * kn3 + 15.0 * kn2 * kn2 * kn2;
  const double dp2 = dp * dp, dp3 = dp2 * dp, dp4 = dp2 * dp2, dp5 = dp4 * dp, dp6 = dp3 * dp3;
  const double dn2 = dn * dn, dn3 = dn2 * dn, dn4 = dn2 * dn2, dn5 = dn4 * dn, dn6 = dn3 * dn3;
  const double M2 = wp * (dp2 + up2) + wm * (dn2 + un2);
  const double M3 = wp * (dp3 + 3.0 * up2 * dp + up3) + wm * (dn3 + 3.0 * un2 * dn + un3);
  const double M4 = wp * (dp4 + 6.0 * up2 * dp2 + 4.0 * up3 * dp + up4) +
                    wm * (dn4 + 6.0 * un2 * dn2 + 4.0 * un3 * dn + un4);
  const double M5 = wp * (dp5 + 10.0 * up2 * dp3 + 10.0 * up3 * dp2 + 5.0 * up4 * dp + up5) +
                    wm * (dn5 + 10.0 * un2 * dn3 + 10.0 * un3 * dn2 + 5.0 * un4 * dn + un5);
  const double M6 = wp * (dp6 + 15.0 * up2 * dp4 + 20.0 * up3 * dp3 + 15.0 * up4 * dp2 + 6.0 * up5 * dp + up6) +
                    wm * (dn6 + 15.0 * un2 * dn4 + 20.0 * un3 * dn3 + 15.0 * un4 * dn2 + 6.0 * un5 * dn + un6);
  tilted_cumulants6 t;
  t.k1 = t4.k1;
  t.k2 = t4.k2;
  t.k3 = t4.k3;
  t.k4 = t4.k4;
  t.k5 = M5 - 10.0 * M3 * M2;
  t.k6 = M6 - 15.0 * M4 * M2 - 10.0 * M3 * M3 + 30.0 * M2 * M2 * M2;
  return t;
}

// LU factorization with partial pivoting by rows, in place on row-major n x n matrix A.
// Stores row permutation indices in piv (length n) as doubles; returns false on a zero or non-finite pivot.
LAPLACE_HD bool lu_factor(int n, double* A, double* piv) {
  for (int p = 0; p < n; ++p) {
    int q = p;
    double best = Kokkos::fabs(A[p * n + p]);
    for (int i = p + 1; i < n; ++i) {
      const double a = Kokkos::fabs(A[i * n + p]);
      if (a > best) best = a, q = i;
    }
    if (q != p) {
      for (int j = 0; j < n; ++j) {
        const double tmp = A[p * n + j];
        A[p * n + j] = A[q * n + j];
        A[q * n + j] = tmp;
      }
    }
    piv[p] = double(q);
    const double pv = A[p * n + p];
    if (pv == 0.0 || !(pv < detail_mvnormal::inf()) || !(pv > -detail_mvnormal::inf())) return false;
    for (int i = p + 1; i < n; ++i) {
      const double mult = A[i * n + p] / pv;
      A[i * n + p] = mult;
      for (int j = p + 1; j < n; ++j) A[i * n + j] -= mult * A[p * n + j];
    }
  }
  return true;
}

// Solves A x = b in place on b (length n) using the LU factors and row swaps from lu_factor().
LAPLACE_HD void lu_solve(int n, const double* A, const double* piv, double* b) {
  for (int p = 0; p < n; ++p) {
    const int q = int(piv[p]);
    if (q != p) {
      const double tmp = b[p];
      b[p] = b[q];
      b[q] = tmp;
    }
  }
  for (int i = 0; i < n; ++i) {
    double s = b[i];
    for (int j = 0; j < i; ++j) s -= A[i * n + j] * b[j];
    b[i] = s;
  }
  for (int i = n - 1; i >= 0; --i) {
    double s = b[i];
    for (int j = i + 1; j < n; ++j) s -= A[i * n + j] * b[j];
    b[i] = s / A[i * n + i];
  }
}

// Solves A' y = b in place on b (length n) using the LU factors and row swaps from lu_factor().
LAPLACE_HD void lu_solve_transpose(int n, const double* A, const double* piv, double* b) {
  for (int i = 0; i < n; ++i) {
    double s = b[i];
    for (int j = 0; j < i; ++j) s -= A[j * n + i] * b[j];
    b[i] = s / A[i * n + i];
  }
  for (int i = n - 1; i >= 0; --i) {
    double s = b[i];
    for (int j = i + 1; j < n; ++j) s -= A[j * n + i] * b[j];
    b[i] = s;
  }
  for (int p = n - 1; p >= 0; --p) {
    const int q = int(piv[p]);
    if (q != p) {
      const double tmp = b[p];
      b[p] = b[q];
      b[q] = tmp;
    }
  }
}

}  // namespace detail_gaussian_laplace_ep

/**
 * \ingroup gaussian_laplace
 * \brief Workspace size in doubles of gaussian_laplace_ep_cumulants(): \f$4k^2 + 8k\f$.
 *
 * Returns the number of `double` elements required in `w` for dimension `k`.
 *
 * \param k Dimension, \f$k \ge 1\f$.
 * \return \f$4k^2 + 8k\f$, the required length of `w` in doubles.
 *
 * \see gaussian_laplace_ep_cumulants(), gaussian_laplace_ep_status
 */
LAPLACE_HD int gaussian_laplace_ep_scratch(int k) { return 4 * k * k + 8 * k; }

/**
 * \ingroup gaussian_laplace
 * \brief Expectation Propagation approximation for \f$\log I\f$ and the mean and covariance of
 *        the law proportional to \f$N(\beta; m, \Sigma) \exp(-\sum_{j=0}^{k-1} \lambda_j |\beta_j|)\f$.
 *
 * Approximates each factor \f$\exp(-\lambda_j |\beta_j|)\f$ by a Gaussian site
 * \f$\exp(-\tau_j \beta_j^2 / 2 + \nu_j \beta_j)\f$ via sequential moment-matching sweeps with
 * rank-one updates, using damping levels `1`, `0.5`, and `0.2` (stopping when the scale-relative
 * change is at most \f$10^{-12}\f$, with at most `500` sweeps per level and a `50`-sweep stall
 * limit), then rebuilds \f$q = N(\mu, V)\f$ and \f$\log Z_{\mathrm{EP}}\f$ without forming
 * \f$\Sigma^{-1}\f$. Writes \f$1 + k + k(k + 1)/2\f$ doubles to `kap` in the same layout as
 * gaussian_laplace_cumulants() at order `2`: `kap[0]` is `0.0`, `kap[1 .. k]` holds \f$\mu\f$,
 * and the remaining entries hold the upper triangle of \f$V\f$ packed by rows.
 *
 * If `k < 1`, returns quiet NaN without writing `kap` (and sets `*st` to `{0, 0.0, false}` if
 * non-null). If any entry of `m` is non-finite, any entry of `lam` is negative, NaN, or infinite,
 * or `S` is non-finite or not positive definite, fills every entry of `kap` with quiet NaN and
 * returns quiet NaN with `*st` set to `{0, 0.0, false}`. If no damping level converges, fills
 * `kap` with quiet NaN, returns quiet NaN, and sets `*st` to `{500, 0.2, false}`; if the
 * post-convergence rebuild fails (non-positive-definite matrix, improper cavity, or NaN), fills
 * `kap` with quiet NaN and returns quiet NaN.
 *
 * Measured worst error against 153 mpmath fixed-point references (`k = 1` to `20`, gcc/OpenMP and
 * CUDA): \f$1.12 \times 10^{-11}\f$ on \f$\log Z_{\mathrm{EP}}\f$, \f$2.06 \times 10^{-10}\f$
 * reference standard deviations on \f$\mu\f$, and \f$1.82 \times 10^{-12}\f$ standard-deviation
 * products on \f$V\f$; at \f$k = 1\f$, within \f$4.53 \times 10^{-14}\f$ of the exact integral.
 *
 * \param k Dimension, \f$k \ge 1\f$ (no upper dimension limit).
 * \param m Mean vector \f$m\f$ of the Gaussian (\f$k\f$ finite elements).
 * \param S Positive-definite covariance matrix \f$\Sigma\f$ (\f$k(k + 1)/2\f$ elements), packed
 *        lower-triangular by rows as in log_mvn_rect().
 * \param lam Non-negative finite rates \f$\lambda_j \ge 0\f$ (\f$k\f$ elements).
 * \param kap Output array of \f$1 + k + k(k + 1)/2\f$ doubles receiving `0.0`, \f$\mu\f$, and
 *        the upper triangle of \f$V\f$ packed by rows (filled with quiet NaN on invalid `m`,
 *        `lam`, `S` or non-convergence; untouched if `k < 1`).
 * \param w Workspace of at least `gaussian_laplace_ep_scratch(k)` (\f$4k^2 + 8k\f$) doubles.
 * \param st Optional pointer to a gaussian_laplace_ep_status struct receiving the sweep count,
 *        damping level, and convergence flag (may be `nullptr`).
 * \param eps Optional non-negative precision shifts \f$\varepsilon_j \ge 0\f$ (\f$k\f$ elements,
 *        zero where \f$\lambda_j = 0\f$) taken back from the Gaussian precision through
 *        \f$\prod_j \exp(\varepsilon_j \beta_j^2 / 2)\f$ when the caller added them to make the
 *        precision positive definite (may be `nullptr`).
 * \return \f$\log Z_{\mathrm{EP}}\f$ (equal to `0.0` when every \f$\lambda_j = 0\f$); quiet NaN
 *         on invalid arguments or non-convergence.
 *
 * \see gaussian_laplace_ep_scratch(), gaussian_laplace_ep_status, gaussian_laplace_cumulants(),
 *      log_mvn_rect()
 */
LAPLACE_HD double gaussian_laplace_ep_cumulants(int k, const double* m, const double* S, const double* lam,
                                                double* kap, double* w, gaussian_laplace_ep_status* st = nullptr,
                                                const double* eps = nullptr) {
  using namespace detail_gaussian_laplace_ep;
  using detail_mvnormal::chol;
  using detail_mvnormal::nan;
  using detail_mvnormal::pk;
  if (st) *st = gaussian_laplace_ep_status{};
  if (k < 1) return nan();
  const int nt = 1 + k + k * (k + 1) / 2;
  auto refuse = [&]() {
    for (int q = 0; q < nt; ++q) kap[q] = nan();
    return nan();
  };
  for (int i = 0; i < k; ++i)
    if (m[i] != m[i] || m[i] == detail_mvnormal::inf() || m[i] == -detail_mvnormal::inf() || !(lam[i] >= 0.0) ||
        lam[i] == detail_mvnormal::inf())
      return refuse();
  if (eps)
    for (int i = 0; i < k; ++i)
      if (!(eps[i] >= 0.0) || eps[i] == detail_mvnormal::inf() || (lam[i] == 0.0 && eps[i] != 0.0)) return refuse();
  double* Sf = w;
  double* V = w + k * k;
  double* B = w + 2 * k * k;
  double* W = w + 3 * k * k;
  double* mu = w + 4 * k * k;
  double* tau = mu + k;
  double* nu = tau + k;
  double* sq = nu + k;
  double* y = sq + k;
  double* z = y + k;
  double* r = z + k;
  for (int i = 0; i < k; ++i)
    for (int l = 0; l < k; ++l) Sf[i * k + l] = S[pk(i, l)];
  {
    for (int i = 0; i < k * k; ++i) B[i] = Sf[i];
    double ld = 0.0;
    if (!chol(k, B, ld)) return refuse();  // Sigma not positive definite (or not finite)
  }
  const double damping[3] = {1.0, 0.5, 0.2};
  int sweeps = -1, used = 0;
  for (; used < 3 && sweeps < 0; ++used)
    sweeps = level(k, m, Sf, lam, damping[used], ep_tol, ep_max_sweeps, ep_stall_sweeps, V, mu, tau, nu, y, nullptr, eps);
  if (st) st->damping = damping[used - 1], st->sweeps = sweeps;
  if (sweeps < 0) {
    if (st) st->sweeps = ep_max_sweeps;
    return refuse();
  }
  if (st) st->converged = true;
  double log_det_b = 0.0;
  if (!eps) {
    // the rebuild: B = I + T^1/2 Sigma T^1/2 = L L', W = L^-1 T^1/2 Sigma, V = Sigma - W'W
    for (int j = 0; j < k; ++j) sq[j] = Kokkos::sqrt(tau[j]);
    for (int i = 0; i < k; ++i)
      for (int l = 0; l < k; ++l) B[i * k + l] = (i == l ? 1.0 : 0.0) + sq[i] * Sf[i * k + l] * sq[l];
    if (!chol(k, B, log_det_b)) return refuse();
    for (int c = 0; c < k; ++c)  // column c of W: L x = (T^1/2 Sigma) e_c
      for (int i = 0; i < k; ++i) {
        double s = sq[i] * Sf[i * k + c];
        for (int p = 0; p < i; ++p) s -= B[i * k + p] * W[p * k + c];
        W[i * k + c] = s / B[i * k + i];
      }
    for (int i = 0; i < k; ++i)
      for (int l = 0; l < k; ++l) {
        double s = Sf[i * k + l];
        for (int p = 0; p < k; ++p) s -= W[p * k + i] * W[p * k + l];
        V[i * k + l] = s;
      }
    // mu = m + V (nu - T m); y = nu - T m
    for (int j = 0; j < k; ++j) y[j] = nu[j] - tau[j] * m[j];
    for (int i = 0; i < k; ++i) {
      double s = m[i];
      for (int l = 0; l < k; ++l) s += V[i * k + l] * y[l];
      mu[i] = s;
    }
    // r = (I + Sigma T)^-1 m = m - Sigma T^1/2 B^-1 T^1/2 m
    for (int i = 0; i < k; ++i) {  // z = L^-1 T^1/2 m
      double s = sq[i] * m[i];
      for (int p = 0; p < i; ++p) s -= B[i * k + p] * z[p];
      z[i] = s / B[i * k + i];
    }
    for (int i = k - 1; i >= 0; --i) {  // z = L'^-1 z
      double s = z[i];
      for (int p = i + 1; p < k; ++p) s -= B[p * k + i] * z[p];
      z[i] = s / B[i * k + i];
    }
    for (int i = 0; i < k; ++i) {
      double s = m[i];
      for (int l = 0; l < k; ++l) s -= Sf[i * k + l] * sq[l] * z[l];
      r[i] = s;
    }
  } else {
    // shifted rebuild with net precision t = tau - eps (may be negative): Sigma = L L', B = I + L' diag(t) L = L_B L_B'
    double ld = 0.0;
    if (!chol(k, Sf, ld)) return refuse();
    for (int j = 0; j < k; ++j) sq[j] = tau[j] - eps[j];
    for (int i = 0; i < k; ++i)
      for (int l = 0; l < k; ++l) {
        double s = i == l ? 1.0 : 0.0;
        for (int p = i > l ? i : l; p < k; ++p) s += Sf[p * k + i] * sq[p] * Sf[p * k + l];
        B[i * k + l] = s;
      }
    if (!chol(k, B, log_det_b)) return refuse();
    for (int c = 0; c < k; ++c)  // column c of W = L_B^-1 L': L_B x = (L')_{.c}
      for (int i = 0; i < k; ++i) {
        double s = i <= c ? Sf[c * k + i] : 0.0;
        for (int p = 0; p < i; ++p) s -= B[i * k + p] * W[p * k + c];
        W[i * k + c] = s / B[i * k + i];
      }
    for (int i = 0; i < k; ++i)
      for (int l = 0; l < k; ++l) {
        double s = 0.0;
        for (int p = 0; p < k; ++p) s += W[p * k + i] * W[p * k + l];
        V[i * k + l] = s;
      }
    for (int j = 0; j < k; ++j) y[j] = nu[j] - sq[j] * m[j];
    for (int i = 0; i < k; ++i) {
      double s = m[i];
      for (int l = 0; l < k; ++l) s += V[i * k + l] * y[l];
      mu[i] = s;
    }
    for (int i = 0; i < k; ++i) {
      double s = m[i];
      for (int l = 0; l < k; ++l) s -= V[i * k + l] * sq[l] * m[l];
      r[i] = s;
    }
  }
  double log_z = -0.5 * log_det_b;
  double quad = 0.0;
  for (int j = 0; j < k; ++j) {
    quad += y[j] * r[j] + mu[j] * nu[j];
    if (lam[j] == 0.0) continue;  // site zero: tilted law = cavity = q's marginal, the term vanishes
    const double vjj = V[j * k + j];
    const double tc = 1.0 / vjj - tau[j], nc = mu[j] / vjj - nu[j];
    if (!(tc > 0.0)) return refuse();
    const double vc = 1.0 / tc, mc = nc * vc;
    const tilted_moments t = tilted(mc, vc, lam[j]);
    log_z += t.log_z + 0.5 * math::log(vc / vjj) - mu[j] * mu[j] / (2.0 * vjj) + mc * mc / (2.0 * vc);
  }
  log_z += 0.5 * quad;
  if (!(log_z == log_z)) return refuse();
  kap[0] = 0.0;
  for (int i = 0; i < k; ++i) kap[1 + i] = mu[i];
  for (int i = 0, q = 1 + k; i < k; ++i)
    for (int l = i; l < k; ++l, ++q) kap[q] = V[i * k + l];
  return log_z;
}

/**
 * \ingroup gaussian_laplace
 * \brief Workspace size in doubles of gaussian_laplace_ep_response_scratch(): \f$8k^2 + 19k\f$.
 *
 * Returns the number of `double` elements required in `r` for dimension `k`.
 *
 * \param k Dimension, \f$k \ge 1\f$.
 * \return \f$8k^2 + 19k\f$, the required length of `r` in doubles.
 *
 * \see gaussian_laplace_ep_response_scratch(), gaussian_laplace_ep_tangent(),
 *      gaussian_laplace_ep_second_tangent(), gaussian_laplace_ep_adjoint()
 */
LAPLACE_HD int gaussian_laplace_ep_response_scratch_size(int k) { return 8 * k * k + 19 * k; }

/**
 * \ingroup gaussian_laplace
 * \brief Builds and LU-factors the fixed-point Jacobian \f$J = \partial(R_1, R_2)/\partial(\tau, \nu)\f$
 *        of the EP moment-matching equations.
 *
 * Reads the converged approximation \f$q = N(\mu, V)\f$ and site parameters \f$(\tau, \nu)\f$ from
 * the workspace `w` left by gaussian_laplace_ep_cumulants(), evaluates per-site tilted cumulants to
 * order 4, assembles the \f$2k \times 2k\f$ Jacobian \f$J\f$, and factors it in place with partial
 * pivoting by rows inside `r`.
 *
 * Must be called after a converged gaussian_laplace_ep_cumulants() with the same `k` and `lam` and
 * with `w` unchanged. Returns `false` if `k < 1`, any cavity is improper or non-finite, or \f$J\f$
 * is singular.
 *
 * \param k Dimension, \f$k \ge 1\f$.
 * \param lam Non-negative finite rates \f$\lambda_j \ge 0\f$ (\f$k\f$ elements, same as in
 *        gaussian_laplace_ep_cumulants()).
 * \param w Unmodified workspace of at least `gaussian_laplace_ep_scratch(k)` doubles from a
 *        converged gaussian_laplace_ep_cumulants() call.
 * \param r Response workspace of at least `gaussian_laplace_ep_response_scratch_size(k)`
 *        (\f$8k^2 + 19k\f$) doubles.
 * \return `true` if \f$J\f$ was built and factored; `false` on an improper cavity or singular \f$J\f$.
 *
 * \see gaussian_laplace_ep_response_scratch_size(), gaussian_laplace_ep_tangent(),
 *      gaussian_laplace_ep_adjoint(), gaussian_laplace_ep_cumulants()
 */
LAPLACE_HD bool gaussian_laplace_ep_response_scratch(int k, const double* lam, const double* w, double* r) {
  using namespace detail_gaussian_laplace_ep;
  if (k < 1) return false;
  const double* V = w + k * k;
  const double* mu = w + 4 * k * k;
  const double* tau = mu + k;
  const double* nu = tau + k;
  double* J = r;
  double* piv = r + 4 * k * k;
  double* T = piv + 2 * k;
  double* sa = T + k * k;
  double* sb1 = sa + k;
  double* sb2 = sb1 + k;
  double* se1 = sb2 + k;
  double* se2 = se1 + k;
  double* sk3 = se2 + k;
  for (int j = 0; j < k; ++j) {
    const double vjj = V[j * k + j], mj = mu[j];
    if (!(vjj > 0.0) || !(vjj < detail_mvnormal::inf()) || mj != mj) return false;
    double k3 = 0.0, k4 = 0.0;
    if (lam[j] != 0.0) {
      const double tc = 1.0 / vjj - tau[j], nc = mj / vjj - nu[j];
      if (!(tc > 0.0) || !(tc < detail_mvnormal::inf()) || nc != nc) return false;
      const double vc = 1.0 / tc, mc = nc * vc;
      const tilted_cumulants4 t = tilted4(mc, vc, lam[j]);
      k3 = t.k3;
      k4 = t.k4;
    }
    const double vjj2 = vjj * vjj;
    sa[j] = k3 / vjj;
    sb1[j] = k3 / (2.0 * vjj2);
    sb2[j] = k4 / (2.0 * vjj2);
    se1[j] = 0.5 * k3 + mj * vjj;
    se2[j] = 0.5 * k4 + vjj2 + mj * k3;
    sk3[j] = k3;
  }
  const int n = 2 * k;
  for (int j = 0; j < k; ++j) {
    const double vjj = V[j * k + j];
    for (int l = 0; l < k; ++l) {
      const double vjl = V[j * k + l];
      const double vjl2 = vjl * vjl;
      const bool diag = (j == l);
      J[j * n + l] = -sb1[j] * vjl2 + (diag ? se1[j] : 0.0);
      J[j * n + (k + l)] = diag ? -vjj : 0.0;
      J[(k + j) * n + l] = -sa[j] * vjl * mu[l] - sb2[j] * vjl2 + (diag ? se2[j] : 0.0);
      J[(k + j) * n + (k + l)] = sa[j] * vjl + (diag ? -sk3[j] : 0.0);
    }
  }
  return lu_factor(n, J, piv);
}

/**
 * \ingroup gaussian_laplace
 * \brief Forward directional derivative (tangent) of EP's mean and covariance along a tilt of the
 *        Gaussian natural parameters.
 *
 * Tilting the Gaussian factor \f$N(s; m, \Sigma) \to N(s; m, \Sigma) \exp(\varepsilon (c' s + s' M s / 2))\f$
 * with \f$c \in \mathbb{R}^k\f$ and symmetric \f$M \in \mathbb{R}^{k \times k}\f$, computes
 * \f$(\mathrm{d}\mu / \mathrm{d}\varepsilon, \mathrm{d}V / \mathrm{d}\varepsilon)\f$ at
 * \f$\varepsilon = 0\f$ following EP's fixed point.
 *
 * Must be called after a converged gaussian_laplace_ep_cumulants() with `w` unchanged, a `true`
 * return of gaussian_laplace_ep_response_scratch() on `r` with the same `k` and `w`, and
 * symmetric `M`.
 *
 * \param k Dimension, \f$k \ge 1\f$.
 * \param w Unmodified workspace of at least `gaussian_laplace_ep_scratch(k)` doubles from a
 *        converged gaussian_laplace_ep_cumulants() call.
 * \param r Response workspace of at least `gaussian_laplace_ep_response_scratch_size(k)` doubles
 *        prepared by a `true` return of gaussian_laplace_ep_response_scratch() (temporaries inside
 *        `r` are overwritten; the factored Jacobian and per-site coefficients are preserved).
 * \param c Linear tilt direction \f$c\f$ (\f$k\f$ elements).
 * \param M Symmetric quadratic tilt direction \f$M\f$ (\f$k \times k\f$, row-major).
 * \param dmu Output derivative \f$\mathrm{d}\mu / \mathrm{d}\varepsilon\f$ (\f$k\f$ elements).
 * \param dV Output derivative \f$\mathrm{d}V / \mathrm{d}\varepsilon\f$ (\f$k \times k\f$, row-major).
 *
 * \see gaussian_laplace_ep_response_scratch_size(), gaussian_laplace_ep_response_scratch(),
 *      gaussian_laplace_ep_second_tangent(), gaussian_laplace_ep_adjoint(),
 *      gaussian_laplace_ep_cumulants()
 */
LAPLACE_HD void gaussian_laplace_ep_tangent(int k, const double* w, double* r, const double* c, const double* M,
                                            double* dmu, double* dV) {
  using namespace detail_gaussian_laplace_ep;
  const double* V = w + k * k;
  const double* mu = w + 4 * k * k;
  const double* J = r;
  const double* piv = r + 4 * k * k;
  double* T = r + 4 * k * k + 2 * k;
  const double* sa = T + k * k;
  const double* sb1 = sa + k;
  const double* sb2 = sb1 + k;
  double* x1 = T + k * k + 6 * k;
  double* x2 = x1 + k;
  double* x3 = x2 + k;
  // 1. x1 = c + M mu; dmu = V x1
  for (int i = 0; i < k; ++i) {
    double s = c[i];
    for (int l = 0; l < k; ++l) s += M[i * k + l] * mu[l];
    x1[i] = s;
  }
  for (int i = 0; i < k; ++i) {
    double s = 0.0;
    for (int l = 0; l < k; ++l) s += V[i * k + l] * x1[l];
    dmu[i] = s;
  }
  // 2. T = M V; dV = V T
  for (int i = 0; i < k; ++i)
    for (int l = 0; l < k; ++l) {
      double s = 0.0;
      for (int p = 0; p < k; ++p) s += M[i * k + p] * V[p * k + l];
      T[i * k + l] = s;
    }
  for (int i = 0; i < k; ++i)
    for (int l = 0; l < k; ++l) {
      double s = 0.0;
      for (int p = 0; p < k; ++p) s += V[i * k + p] * T[p * k + l];
      dV[i * k + l] = s;
    }
  // 3-4. Solve J p = -rhs in place on contiguous (x2, x3)
  for (int j = 0; j < k; ++j) {
    const double dvjj = dV[j * k + j];
    x2[j] = -sb1[j] * dvjj;
    x3[j] = -(sa[j] * dmu[j] + sb2[j] * dvjj);
  }
  lu_solve(2 * k, J, piv, x2);
  // 5. Add the site-movement contributions: dtau = x2, dnu = x3
  for (int j = 0; j < k; ++j) x1[j] = x3[j] - x2[j] * mu[j];
  for (int i = 0; i < k; ++i) {
    double s = 0.0;
    for (int j = 0; j < k; ++j) s += V[i * k + j] * x1[j];
    dmu[i] += s;
  }
  for (int i = 0; i < k; ++i)
    for (int j = 0; j < k; ++j) {
      const double vt = V[i * k + j] * x2[j];
      for (int l = 0; l < k; ++l) dV[i * k + l] -= vt * V[j * k + l];
    }
}

/**
 * \ingroup gaussian_laplace
 * \brief Second directional derivative of EP's mean and covariance along two tilts of the Gaussian
 *        natural parameters.
 *
 * Tilting the Gaussian factor
 * \f$N(s; m, \Sigma) \to N(s; m, \Sigma) \exp(\varepsilon_a (c_a' s + s' M_a s / 2) + \varepsilon_b (c_b' s + s' M_b s / 2))\f$
 * with \f$c_a, c_b \in \mathbb{R}^k\f$ and symmetric \f$M_a, M_b \in \mathbb{R}^{k \times k}\f$,
 * computes \f$(\partial^2 \mu / (\partial \varepsilon_a \partial \varepsilon_b),\, \partial^2 V / (\partial \varepsilon_a \partial \varepsilon_b))\f$
 * at \f$\varepsilon_a = \varepsilon_b = 0\f$ following EP's fixed point. The result is symmetric in
 * \f$(a, b)\f$.
 *
 * Calls gaussian_laplace_ep_tangent() twice internally to obtain the first-order derivatives along
 * \f$a\f$ and \f$b\f$, evaluates per-site tilted cumulants to order 6 to form the second-order
 * residual right-hand side, and solves once with the factored Jacobian in `r`. Cost is
 * \f$O(k^3)\f$.
 *
 * Must be called after a converged gaussian_laplace_ep_cumulants() with `w` unchanged, a `true`
 * return of gaussian_laplace_ep_response_scratch() on `r` with the same `k`, `lam`, and `w`, and
 * symmetric `M_a`, `M_b`.
 *
 * \param k Dimension, \f$k \ge 1\f$.
 * \param lam Non-negative finite rates \f$\lambda_j \ge 0\f$ (\f$k\f$ elements, same as in
 *        gaussian_laplace_ep_cumulants() and gaussian_laplace_ep_response_scratch()).
 * \param w Unmodified workspace of at least `gaussian_laplace_ep_scratch(k)` doubles from a
 *        converged gaussian_laplace_ep_cumulants() call.
 * \param r Response workspace of at least `gaussian_laplace_ep_response_scratch_size(k)` doubles
 *        prepared by a `true` return of gaussian_laplace_ep_response_scratch() (temporaries inside
 *        `r` are overwritten; the factored Jacobian and per-site coefficients are preserved).
 * \param c_a First linear tilt direction \f$c_a\f$ (\f$k\f$ elements).
 * \param M_a First symmetric quadratic tilt direction \f$M_a\f$ (\f$k \times k\f$, row-major).
 * \param c_b Second linear tilt direction \f$c_b\f$ (\f$k\f$ elements).
 * \param M_b Second symmetric quadratic tilt direction \f$M_b\f$ (\f$k \times k\f$, row-major).
 * \param d2mu Output second derivative \f$\partial^2 \mu / (\partial \varepsilon_a \partial \varepsilon_b)\f$
 *        (\f$k\f$ elements).
 * \param d2V Output second derivative \f$\partial^2 V / (\partial \varepsilon_a \partial \varepsilon_b)\f$
 *        (\f$k \times k\f$, row-major, returned symmetric).
 *
 * \see gaussian_laplace_ep_tangent(), gaussian_laplace_ep_adjoint(),
 *      gaussian_laplace_ep_response_scratch(), gaussian_laplace_ep_response_scratch_size(),
 *      gaussian_laplace_ep_cumulants()
 */
LAPLACE_HD void gaussian_laplace_ep_second_tangent(int k, const double* lam, const double* w, double* r,
                                                   const double* c_a, const double* M_a, const double* c_b,
                                                   const double* M_b, double* d2mu, double* d2V) {
  using namespace detail_gaussian_laplace_ep;
  const double* V = w + k * k;
  const double* mu = w + 4 * k * k;
  const double* tau = mu + k;
  const double* nu = tau + k;
  const double* J = r;
  const double* piv = r + 4 * k * k;
  double* T = r + 4 * k * k + 2 * k;
  const double* sa = T + k * k;
  const double* sb1 = sa + k;
  const double* sb2 = sb1 + k;
  double* x1 = T + k * k + 6 * k;
  double* x2 = x1 + k;
  double* x3 = x2 + k;
  double* e = r + 5 * k * k + 12 * k;
  double* dmu_a = e;
  double* dV_a = dmu_a + k;
  double* dtau_a = dV_a + k * k;
  double* dnu_a = dtau_a + k;
  double* dmu_b = dnu_a + k;
  double* dV_b = dmu_b + k;
  double* dtau_b = dV_b + k * k;
  double* dnu_b = dtau_b + k;
  double* Y = dnu_b + k;
  double* y = Y + k * k;
  // 1. First-order tangent along a, saving site derivatives (dtau_a, dnu_a) from (x2, x3).
  gaussian_laplace_ep_tangent(k, w, r, c_a, M_a, dmu_a, dV_a);
  for (int j = 0; j < k; ++j) {
    dtau_a[j] = x2[j];
    dnu_a[j] = x3[j];
  }
  // 2. First-order tangent along b, saving site derivatives (dtau_b, dnu_b) from (x2, x3).
  gaussian_laplace_ep_tangent(k, w, r, c_b, M_b, dmu_b, dV_b);
  for (int j = 0; j < k; ++j) {
    dtau_b[j] = x2[j];
    dnu_b[j] = x3[j];
  }
  // 3. Second-order changes with the sites' second derivatives held at zero.
  for (int i = 0; i < k; ++i)
    for (int l = 0; l < k; ++l) {
      double s = dtau_a[i] * dV_b[i * k + l] + dtau_b[i] * dV_a[i * k + l];
      for (int p = 0; p < k; ++p) s -= M_a[i * k + p] * dV_b[p * k + l] + M_b[i * k + p] * dV_a[p * k + l];
      Y[i * k + l] = s;
    }
  for (int i = 0; i < k; ++i)
    for (int l = 0; l < k; ++l) {
      double s = 0.0;
      for (int p = 0; p < k; ++p) s += V[i * k + p] * Y[p * k + l];
      d2V[i * k + l] = -s;
    }
  for (int i = 0; i < k; ++i) {
    double s = dtau_a[i] * dmu_b[i] + dtau_b[i] * dmu_a[i];
    for (int p = 0; p < k; ++p) s -= M_a[i * k + p] * dmu_b[p] + M_b[i * k + p] * dmu_a[p];
    y[i] = s;
  }
  for (int i = 0; i < k; ++i) {
    double s = 0.0;
    for (int p = 0; p < k; ++p) s += V[i * k + p] * y[p];
    d2mu[i] = -s;
  }
  // 4. Per-site second-order residual right-hand side in contiguous (x2, x3).
  for (int j = 0; j < k; ++j) {
    const double m = mu[j], v = V[j * k + j];
    double k3 = 0.0, k4 = 0.0, k5 = 0.0, k6 = 0.0;
    if (lam[j] != 0.0) {
      const double tc = 1.0 / v - tau[j], nc = m / v - nu[j];
      const double vc = 1.0 / tc, mc = nc * vc;
      const tilted_cumulants6 t = tilted6(mc, vc, lam[j]);
      k3 = t.k3;
      k4 = t.k4;
      k5 = t.k5;
      k6 = t.k6;
    }
    const double g1 = -0.5 * (k3 + 2.0 * m * v);
    const double g2 = -0.5 * (k4 + 2.0 * m * k3 + 2.0 * v * v);
    const double g3 = -0.5 * (k5 + 2.0 * m * k4 + 6.0 * v * k3);
    const double g4 = -0.5 * (k6 + 2.0 * m * k5 + 8.0 * v * k4 + 6.0 * k3 * k3);
    const double h1 = -0.5 * (g3 + 2.0 * g1 * v + 2.0 * m * g2);
    const double h2 = -0.5 * (g4 + 2.0 * g1 * k3 + 2.0 * m * g3 + 4.0 * v * g2);
    const double v2 = v * v, v3 = v2 * v;
    const double dm_a = dmu_a[j], dv_a = dV_a[j * k + j];
    const double dm_b = dmu_b[j], dv_b = dV_b[j * k + j];
    const double dn_a = dm_a / v - m * dv_a / v2 - dnu_a[j];
    const double dt_a = -dv_a / v2 - dtau_a[j];
    const double dn_b = dm_b / v - m * dv_b / v2 - dnu_b[j];
    const double dt_b = -dv_b / v2 - dtau_b[j];
    const double n2 = -(dm_a * dv_b + dm_b * dv_a) / v2 + 2.0 * m * dv_a * dv_b / v3;
    const double t2 = 2.0 * dv_a * dv_b / v3;
    const double dndt = dn_a * dt_b + dt_a * dn_b;
    const double F1 = k3 * dn_a * dn_b + g2 * dndt + h1 * dt_a * dt_b + v * n2 + g1 * t2;
    const double F2 = k4 * dn_a * dn_b + g3 * dndt + h2 * dt_a * dt_b + k3 * n2 + g2 * t2;
    const double d2vjj = d2V[j * k + j];
    x2[j] = -(sb1[j] * d2vjj + F1);
    x3[j] = -(sa[j] * d2mu[j] + sb2[j] * d2vjj + F2);
  }
  // 5. Solve J (d2tau, d2nu) = rhs in place on (x2, x3).
  lu_solve(2 * k, J, piv, x2);
  // 6. Add the sites' second-order contributions: d2tau = x2, d2nu = x3.
  for (int j = 0; j < k; ++j) x1[j] = x3[j] - x2[j] * mu[j];
  for (int i = 0; i < k; ++i) {
    double s = 0.0;
    for (int j = 0; j < k; ++j) s += V[i * k + j] * x1[j];
    d2mu[i] += s;
  }
  for (int i = 0; i < k; ++i)
    for (int j = 0; j < k; ++j) {
      const double vt = V[i * k + j] * x2[j];
      for (int l = 0; l < k; ++l) d2V[i * k + l] -= vt * V[j * k + l];
    }
  // 7. Symmetrize d2V.
  for (int i = 0; i < k; ++i)
    for (int l = i + 1; l < k; ++l) {
      const double sym = 0.5 * (d2V[i * k + l] + d2V[l * k + i]);
      d2V[i * k + l] = sym;
      d2V[l * k + i] = sym;
    }
}

/**
 * \ingroup gaussian_laplace
 * \brief Reverse-mode derivative (adjoint) of a scalar function of EP's mean and covariance with
 *        respect to the Gaussian natural parameters.
 *
 * Given gradients \f$(g_\mu, g_V)\f$ of a scalar \f$\phi(\mu, V)\f$ with
 * \f$\mathrm{d}\phi = g_\mu' \mathrm{d}\mu + \sum_{i,j} g_{V,ij} \mathrm{d}V_{ij}\f$, computes
 * \f$(g_c, g_M)\f$ with \f$g_M\f$ symmetric such that
 * \f$\mathrm{d}\phi = g_c' c + \sum_{i,j} g_{M,ij} M_{ij}\f$ for every natural-parameter tilt
 * \f$(c, M)\f$ with symmetric \f$M\f$.
 *
 * Must be called after a converged gaussian_laplace_ep_cumulants() with `w` unchanged and a `true`
 * return of gaussian_laplace_ep_response_scratch() on `r` with the same `k` and `w`.
 *
 * \param k Dimension, \f$k \ge 1\f$.
 * \param w Unmodified workspace of at least `gaussian_laplace_ep_scratch(k)` doubles from a
 *        converged gaussian_laplace_ep_cumulants() call.
 * \param r Response workspace of at least `gaussian_laplace_ep_response_scratch_size(k)` doubles
 *        prepared by a `true` return of gaussian_laplace_ep_response_scratch() (temporaries inside
 *        `r` are overwritten; the factored Jacobian and per-site coefficients are preserved).
 * \param g_mu Gradient \f$g_\mu\f$ with respect to \f$\mu\f$ (\f$k\f$ elements).
 * \param g_V Gradient \f$g_V\f$ with respect to \f$V\f$ (\f$k \times k\f$, row-major; need not be
 *        symmetric).
 * \param g_c Output gradient \f$g_c\f$ with respect to \f$c\f$ (\f$k\f$ elements).
 * \param g_M Output gradient \f$g_M\f$ with respect to \f$M\f$ (\f$k \times k\f$, row-major,
 *        returned symmetric).
 *
 * \see gaussian_laplace_ep_response_scratch_size(), gaussian_laplace_ep_response_scratch(),
 *      gaussian_laplace_ep_tangent(), gaussian_laplace_ep_cumulants()
 */
LAPLACE_HD void gaussian_laplace_ep_adjoint(int k, const double* w, double* r, const double* g_mu, const double* g_V,
                                            double* g_c, double* g_M) {
  using namespace detail_gaussian_laplace_ep;
  const double* V = w + k * k;
  const double* mu = w + 4 * k * k;
  const double* J = r;
  const double* piv = r + 4 * k * k;
  double* T = r + 4 * k * k + 2 * k;
  const double* sa = T + k * k;
  const double* sb1 = sa + k;
  const double* sb2 = sb1 + k;
  double* x1 = T + k * k + 6 * k;
  double* x2 = x1 + k;
  double* x3 = x2 + k;
  // 1. x1 = V g_mu; T = g_V V; g_M = V T
  for (int i = 0; i < k; ++i) {
    double s = 0.0;
    for (int l = 0; l < k; ++l) s += V[i * k + l] * g_mu[l];
    x1[i] = s;
  }
  for (int i = 0; i < k; ++i)
    for (int l = 0; l < k; ++l) {
      double s = 0.0;
      for (int p = 0; p < k; ++p) s += g_V[i * k + p] * V[p * k + l];
      T[i * k + l] = s;
    }
  for (int i = 0; i < k; ++i)
    for (int l = 0; l < k; ++l) {
      double s = 0.0;
      for (int p = 0; p < k; ++p) s += V[i * k + p] * T[p * k + l];
      g_M[i * k + l] = s;
    }
  // 2-3. b = (-mu o x1 - diag(g_M), x1); solve J' y = b in place on (x2, x3)
  for (int l = 0; l < k; ++l) {
    x2[l] = -mu[l] * x1[l] - g_M[l * k + l];
    x3[l] = x1[l];
  }
  lu_solve_transpose(2 * k, J, piv, x2);
  // 4-5. ct = Lambda2 o sa, et = Lambda1 o sb1 + Lambda2 o sb2; g_c = V (g_mu - ct)
  for (int j = 0; j < k; ++j) {
    x1[j] = g_mu[j] - x3[j] * sa[j];
    x2[j] = x2[j] * sb1[j] + x3[j] * sb2[j];
  }
  for (int i = 0; i < k; ++i) {
    double s = 0.0;
    for (int l = 0; l < k; ++l) s += V[i * k + l] * x1[l];
    g_c[i] = s;
  }
  // 6. g_M -= V diag(et) V, then symmetrize and add (g_c mu' + mu g_c') / 2
  for (int i = 0; i < k; ++i)
    for (int j = 0; j < k; ++j) {
      const double ve = V[i * k + j] * x2[j];
      for (int l = 0; l < k; ++l) g_M[i * k + l] -= ve * V[j * k + l];
    }
  for (int i = 0; i < k; ++i)
    for (int l = i; l < k; ++l) {
      const double sym = 0.5 * (g_M[i * k + l] + g_M[l * k + i]) + 0.5 * (g_c[i] * mu[l] + mu[i] * g_c[l]);
      g_M[i * k + l] = sym;
      g_M[l * k + i] = sym;
    }
}

}  // namespace laplace::math
