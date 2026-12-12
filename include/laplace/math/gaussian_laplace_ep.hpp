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
// All functions are LAPLACE_HD, allocate nothing, and take their workspace from the caller.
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

// one damping level from all sites at zero; returns the sweeps at convergence, or -1. S full k x k
// (row-major), V, mu, tau, nu, col of size k x k, k, k, k, k (col: scratch). trace, when given, receives each sweep's change
// (ep_max_sweeps entries).
LAPLACE_HD int level(int k, const double* m, const double* S, const double* lam, double delta, double tol,
                     int max_sweeps, int stall, double* V, double* mu, double* tau, double* nu, double* col,
                     double* trace = nullptr) {
  for (int i = 0; i < k * k; ++i) V[i] = S[i];
  for (int j = 0; j < k; ++j) mu[j] = m[j], tau[j] = 0.0, nu[j] = 0.0;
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
 * \return \f$\log Z_{\mathrm{EP}}\f$ (equal to `0.0` when every \f$\lambda_j = 0\f$); quiet NaN
 *         on invalid arguments or non-convergence.
 *
 * \see gaussian_laplace_ep_scratch(), gaussian_laplace_ep_status, gaussian_laplace_cumulants(),
 *      log_mvn_rect()
 */
LAPLACE_HD double gaussian_laplace_ep_cumulants(int k, const double* m, const double* S, const double* lam,
                                                double* kap, double* w, gaussian_laplace_ep_status* st = nullptr) {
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
    sweeps = level(k, m, Sf, lam, damping[used], ep_tol, ep_max_sweeps, ep_stall_sweeps, V, mu, tau, nu, y);
  if (st) st->damping = damping[used - 1], st->sweeps = sweeps;
  if (sweeps < 0) {
    if (st) st->sweeps = ep_max_sweeps;
    return refuse();
  }
  if (st) st->converged = true;
  // the rebuild: B = I + T^1/2 Sigma T^1/2 = L L', W = L^-1 T^1/2 Sigma, V = Sigma - W'W
  for (int j = 0; j < k; ++j) sq[j] = Kokkos::sqrt(tau[j]);
  for (int i = 0; i < k; ++i)
    for (int l = 0; l < k; ++l) B[i * k + l] = (i == l ? 1.0 : 0.0) + sq[i] * Sf[i * k + l] * sq[l];
  double log_det_b = 0.0;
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

}  // namespace laplace::math
