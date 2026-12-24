// The integral of a Gaussian density against the lasso's exponential, on the log scale,
//
//   I(m, Sigma, lam) = int N(beta; m, Sigma) exp(-sum_i lam_i |beta_i|) dbeta,
//
// and the mean and covariance of the law proportional to its integrand.
// On the orthant of signs s (s_i beta_i > 0), with ell = lam o s, the integrand is
// exp(c_s) N(beta; mu_s, Sigma), mu_s = m - Sigma ell, c_s = ell' Sigma ell / 2 - ell' m
// = -ell' (m + mu_s) / 2, so
//
//   log I = log sum_s exp(c_s + log P_s),  P_s = Pr(s o beta > 0), beta ~ N(mu_s, Sigma),
//
// summed as log-sum-exp: in the tail c_s and log P_s are large and of opposite sign,
// and only their sum is formed. P_s and the moments of the truncated law on each
// orthant come from math/mvnormal.hpp (log_mvn_rect, log_mvn_trunc_cumulants); the
// moments of the whole law are their mixture with weights exp(c_s + log P_s) / I,
// accumulated one orthant at a time as convex combinations centred on the running
// mean, never as second moments minus the square of the mean.
//
// The value takes log_mvn_rect's lattice from four coordinates on, as the moments do.
// The cost is 2^k orthant probabilities. All functions are LAPLACE_HD, allocate
// nothing, and take their workspace from the caller.
#pragma once

#include <laplace/math/mvnormal.hpp>

namespace laplace::math {

namespace detail_gaussian_laplace {

// the orthant whose bit i is set where beta_i > 0: writes mu_s and the limits of
// Y = beta - mu_s (Y ~ N(0, Sigma)), returns c_s
LAPLACE_HD double orthant(int k, unsigned s, const double* m, const double* S, const double* lam, double* mu,
                          double* lo, double* hi) {
  using detail_mvnormal::inf;
  using detail_mvnormal::pk;
  double c = 0.0;
  for (int i = 0; i < k; ++i) {
    double v = m[i];
    for (int j = 0; j < k; ++j) v -= S[pk(i, j)] * ((s >> j) & 1u ? lam[j] : -lam[j]);
    mu[i] = v;
    const bool pos = (s >> i) & 1u;
    c -= (pos ? lam[i] : -lam[i]) * (m[i] + v) / 2;
    lo[i] = pos ? -v : -inf();
    hi[i] = pos ? inf() : -v;
  }
  return c;
}

LAPLACE_HD bool bad_arguments(int k, const double* m, const double* lam) {
  if (k < 1 || k > mvn_max_dim) return true;
  for (int i = 0; i < k; ++i)
    if (m[i] != m[i] || !(lam[i] >= 0.0) || lam[i] == detail_mvnormal::inf()) return true;
  return false;
}

// log_mvn_trunc_cumulants returns a finite log P with NaN cumulants for a rectangle that it refuses: two or
// three coordinates with a correlation close to one in size, far in the tail. The log weight of the refused orthants is summed apart (lost) and compared, after the
// loop, with that of the others. An orthant of relative weight e^-w lies within about sqrt(2 w) standard
// deviations, so it adds up to (2 w)^(order/2) e^-w to a moment: below 1e-16 from w = 37 + 2.5 order on, for
// the orders to 7.
LAPLACE_HD_FORCEINLINE bool lost_weight_counts(double lost, double L, int order) {
  return lost > -detail_mvnormal::inf() && !(lost <= L - (37.0 + 2.5 * order));
}

// Order 1 writes the mean, 2 the covariance packed lower; returns log I
template <int Order>
LAPLACE_HD double moments(int k, const double* m, const double* S, const double* lam, double* out, double* w,
                          int n_lattice) {
  using namespace detail_mvnormal;
  const int no = Order == 1 ? k : k * (k + 1) / 2;
  if (bad_arguments(k, m, lam)) {
    for (int q = 0; q < no; ++q) out[q] = nan();
    return nan();
  }
  double* mu = w;
  double* lo = w + k;
  double* hi = w + 2 * k;
  double* mean = w + 3 * k;
  int* keep = reinterpret_cast<int*>(w + 4 * k);  // k ints in k doubles
  double* kap = w + 5 * k;
  double* ws = kap + tuples_upto(k, Order);
  for (int q = 0; q < no; ++q) out[q] = 0.0;
  for (int i = 0; i < k; ++i) mean[i] = 0.0;
  double L = -inf(), lost = -inf();
  for (unsigned s = 0; s < (1u << k); ++s) {
    const double c = orthant(k, s, m, S, lam, mu, lo, hi);
    int mm = 0;
    const double lP = log_mvn_trunc_cumulants(k, Order, lo, hi, S, mm, keep, kap, ws, n_lattice);
    if (lP != lP) {
      for (int q = 0; q < no; ++q) out[q] = nan();
      return nan();
    }
    if (!(lP > -inf())) continue;
    if (kap[1] != kap[1]) {
      lost = logaddexp(lost, c + lP);
      continue;
    }
    // every coordinate has one finite limit, so mm == k; the weights f of this
    // orthant and g = 1 - f of those before, both from the log scale
    const double lw = c + lP, Ln = logaddexp(L, lw);
    const double f = math::exp(lw - Ln), g = math::exp(L - Ln);
    L = Ln;
    // d (in mu): this orthant's mean minus the running mean
    for (int p = 0; p < mm; ++p) {
      const int i = keep[p];
      mu[i] += kap[1 + p] - mean[i];
    }
    if (Order == 2) {
      for (int p = 0; p < mm; ++p)
        for (int q = 0; q <= p; ++q) {
          const int i = keep[p], j = keep[q];
          const int t[2] = {q, p};
          const double kv = kap[1 + mm + tuple_rank(mm, 2, t)];
          double& o = out[pk(i, j)];
          o = g * o + f * kv + f * g * mu[i] * mu[j];
        }
    }
    for (int i = 0; i < k; ++i) mean[i] += f * mu[i];
  }
  if (Order == 1)
    for (int i = 0; i < k; ++i) out[i] = mean[i];
  if (lost_weight_counts(lost, L, Order))
    for (int q = 0; q < no; ++q) out[q] = nan();
  return logaddexp(L, lost);
}

// Packed symmetric tensors of orders 0..N over k coordinates, as log_mvn_trunc_cumulants packs
// them: the block of order n at tuples_upto(k, n - 1), its sorted tuples lexicographic. For a
// tuple t of length n and a subset of its positions (bit q of mask for position q), the sorted
// sub-tuple's packed position.
LAPLACE_HD_FORCEINLINE int sub_position(int k, int n, const int* t, unsigned mask, int& len) {
  int u[7];
  len = 0;
  for (int q = 0; q < n; ++q)
    if ((mask >> q) & 1u) u[len++] = t[q];
  return detail_mvnormal::tuples_upto(k, len - 1) + detail_mvnormal::tuple_rank(k, len, u);
}

// The moments about b of a law from its central moments M about a (M[0] = 1, order 1 zero), for
// the tuple t of length n: sum over the subsets A of the positions of M(t_A) prod_{q not in A}
// (a - b)_{t_q}, with a - b = s d.
LAPLACE_HD double shifted_moment(int k, int n, const int* t, const double* M, const double* d, double s) {
  double v = 0.0;
  for (unsigned mask = 0; mask < (1u << n); ++mask) {
    int len;
    const int pos = sub_position(k, n, t, mask, len);
    if (len == 1) continue;
    double p = M[pos];
    for (int q = 0; q < n; ++q)
      if (!((mask >> q) & 1u)) p *= s * d[t[q]];
    v += p;
  }
  return v;
}

// The central moments mom of a centred law from its cumulants cum (orders 2..N; mom[0] = 1 and
// order 1 zero on return): m(S) = sum over B containing the first position of kappa(B) m(S \ B).
LAPLACE_HD void central_from_cumulants(int k, int N, const double* cum, double* mom) {
  using namespace detail_mvnormal;
  mom[0] = 1.0;
  for (int i = 0; i < k; ++i) mom[1 + i] = 0.0;
  for (int o = 2; o <= N; ++o) {
    int t[7];
    for (int q = 0; q < o; ++q) t[q] = 0;
    int pos = tuples_upto(k, o - 1);
    do {
      double v = 0.0;
      // B = position 0 and the positions q >= 1 with bit q - 1 of mask
      for (unsigned mask = 0; mask < (1u << (o - 1)); ++mask) {
        const unsigned b = 1u | (mask << 1), r = ((1u << o) - 1) & ~b;
        int nb, nr;
        const int pb = sub_position(k, o, t, b, nb), pr = sub_position(k, o, t, r, nr);
        if (nb < 2 || nr == 1) continue;
        v += cum[pb] * mom[pr];
      }
      mom[pos++] = v;
    } while (next_tuple(k, o, t));
  }
}

// The cumulants cum of orders 2..N from the central moments mom (mom[0] = 1, order 1 zero):
// kappa(S) = m(S) - sum over B containing the first position, B != S, of kappa(B) m(S \ B).
LAPLACE_HD void cumulants_from_central(int k, int N, const double* mom, double* cum) {
  using namespace detail_mvnormal;
  for (int o = 2; o <= N; ++o) {
    int t[7];
    for (int q = 0; q < o; ++q) t[q] = 0;
    int pos = tuples_upto(k, o - 1);
    do {
      double v = mom[pos];
      for (unsigned mask = 0; mask + 1 < (1u << (o - 1)); ++mask) {
        const unsigned b = 1u | (mask << 1), r = ((1u << o) - 1) & ~b;
        int nb, nr;
        const int pb = sub_position(k, o, t, b, nb), pr = sub_position(k, o, t, r, nr);
        if (nb < 2 || nr < 2) continue;
        v -= cum[pb] * mom[pr];
      }
      cum[pos++] = v;
    } while (next_tuple(k, o, t));
  }
}

}  // namespace detail_gaussian_laplace

/**
 * \ingroup gaussian_laplace
 * \brief Workspace size in doubles for the Gaussian-lasso functions.
 *
 * Returns `3 * k + mvn_rect_scratch(k)` when `order` is `0`, and the workspace size needed by
 * gaussian_laplace_mean() (`order` `1`) or gaussian_laplace_cov() (`order` `2`), comprising
 * \f$5k\f$ doubles, the cumulant array of order `order`, and `mvn_trunc_scratch(k, order)`.
 * For `order` from `3` to `7` (used by gaussian_laplace_cumulants()), it returns
 * \f$5k + 3 C(k + n, n)\f$ plus `mvn_trunc_scratch(k, n)` doubles, where \f$n\f$ is `order`.
 *
 * \param k Dimension, \f$1 \le k \le\f$ `mvn_max_dim`.
 * \param order `0` for gaussian_laplace_log_integral(), `1` for gaussian_laplace_mean(),
 *        `2` for gaussian_laplace_cov(), or `1` to `7` for gaussian_laplace_cumulants().
 * \return Number of `double` elements required in `w`.
 *
 * \see gaussian_laplace_log_integral(), gaussian_laplace_mean(), gaussian_laplace_cov(),
 *      gaussian_laplace_cumulants()
 */
LAPLACE_HD int gaussian_laplace_scratch(int k, int order) {
  if (order == 0) return 3 * k + mvn_rect_scratch(k);
  // orders 3..7 (gaussian_laplace_cumulants) hold three packed arrays, orders 1 and 2 one
  return 5 * k + (order >= 3 ? 3 : 1) * detail_mvnormal::tuples_upto(k, order) + mvn_trunc_scratch(k, order);
}

/**
 * \ingroup gaussian_laplace
 * \brief Log of the Gaussian-lasso integral \f$\log \int N(\beta; m, \Sigma) \exp(-\sum_i \lambda_i |\beta_i|) \, \mathrm{d}\beta\f$.
 *
 * Sums the \f$2^k\f$ orthants on the log scale as \f$\log \sum_s \exp(c_s + \log P_s)\f$, where
 * \f$s \in \{-1, 1\}^k\f$, \f$\ell = \lambda \circ s\f$, \f$\mu_s = m - \Sigma \ell\f$,
 * \f$c_s = -\ell^\top (m + \mu_s) / 2\f$, and \f$P_s = \Pr(s \circ \beta > 0)\f$ for
 * \f$\beta \sim N(\mu_s, \Sigma)\f$, computed by log_mvn_rect() using its lattice rule from four
 * coordinates onward.
 *
 * \param k Dimension, \f$1 \le k \le\f$ `mvn_max_dim` (19); cost is \f$2^k\f$ orthant probabilities.
 * \param m Mean vector of the Gaussian (\f$k\f$ elements).
 * \param S Covariance matrix \f$\Sigma\f$ (\f$k(k+1)/2\f$ elements), positive definite, packed
 *        lower-triangular as in log_mvn_rect().
 * \param lam Non-negative finite rates \f$\lambda_i \ge 0\f$ (\f$k\f$ elements).
 * \param w Workspace of at least `gaussian_laplace_scratch(k, 0)` doubles.
 * \param n_lattice Lattice size passed to log_mvn_rect() for \f$k \ge 4\f$ (default
 *        `mvn_default_lattice`, 16381).
 * \return \f$\log I\f$ (equal to \f$0\f$ when every \f$\lambda_i = 0\f$); quiet NaN for \f$k\f$ out
 *         of range, a NaN entry in `m`, a negative, NaN, or infinite rate in `lam`, or a NaN from
 *         log_mvn_rect().
 *
 * Measured max error across 195 one-factor cases (gcc/OpenMP and CUDA): \f$3.6 \times 10^{-14}\f$
 * (\f$k = 1\f$), \f$6.5 \times 10^{-14}\f$ (\f$k = 2\f$), \f$1.1 \times 10^{-13}\f$ (\f$k = 3\f$),
 * \f$3.3 \times 10^{-6}\f$ (\f$k = 4\f$), and \f$5.8 \times 10^{-6}\f$ (\f$k = 5\f$).
 *
 * \see gaussian_laplace_scratch(), gaussian_laplace_mean(), gaussian_laplace_cov(), log_mvn_rect()
 */
LAPLACE_HD double gaussian_laplace_log_integral(int k, const double* m, const double* S, const double* lam, double* w,
                                                int n_lattice = mvn_default_lattice) {
  using namespace detail_mvnormal;
  if (detail_gaussian_laplace::bad_arguments(k, m, lam)) return nan();
  double* mu = w;
  double* lo = w + k;
  double* hi = w + 2 * k;
  double* ws = w + 3 * k;
  double L = -inf();
  for (unsigned s = 0; s < (1u << k); ++s) {
    const double c = detail_gaussian_laplace::orthant(k, s, m, S, lam, mu, lo, hi);
    // the lattice from four coordinates on (the tensor rule costs 20 times more there)
    const double lP = log_mvn_rect(k, lo, hi, S, ws, n_lattice, 3);
    if (lP != lP) return nan();
    L = logaddexp(L, c + lP);
  }
  return L;
}

/**
 * \ingroup gaussian_laplace
 * \brief Mean of the law proportional to \f$N(\beta; m, \Sigma) \exp(-\sum_i \lambda_i |\beta_i|)\f$, returning \f$\log I\f$.
 *
 * Accumulates the mixture of shifted truncated orthant means from log_mvn_trunc_cumulants() as
 * convex combinations \f$\bar{\beta} \leftarrow \bar{\beta} + f (\mu_s + \kappa_{1,s} - \bar{\beta})\f$,
 * with orthant weight ratio \f$f\f$ computed from log weights.
 *
 * \param k Dimension, as in gaussian_laplace_log_integral().
 * \param m Mean vector of the Gaussian, as in gaussian_laplace_log_integral().
 * \param S Packed lower-triangular covariance matrix, as in gaussian_laplace_log_integral().
 * \param lam Non-negative finite rates, as in gaussian_laplace_log_integral().
 * \param mean Output array receiving \f$k\f$ mean coordinates (filled with quiet NaN on invalid input).
 * \param w Workspace of at least `gaussian_laplace_scratch(k, 1)` doubles.
 * \param n_lattice Lattice size passed to log_mvn_trunc_cumulants() for \f$k \ge 5\f$ (default
 *        `mvn_trunc_default_lattice`, 65521).
 * \return \f$\log I\f$, or quiet NaN under the conditions of gaussian_laplace_log_integral(). With \f$k = 2\f$
 *         or \f$3\f$ and a correlation close to one in size, the output is NaN and \f$\log I\f$ is returned when
 *         an orthant whose moments log_mvn_trunc_cumulants() refuses has a weight that counts.
 *
 * Measured max error in standard-deviation units (16381-point lattice): \f$1.4 \times 10^{-14}\f$
 * (\f$k = 1\f$), \f$2.1 \times 10^{-13}\f$ (\f$k = 2\f$), \f$1.4 \times 10^{-12}\f$ (\f$k = 3\f$),
 * \f$9.5 \times 10^{-5}\f$ (\f$k = 4\f$), and \f$7.9 \times 10^{-5}\f$ (\f$k = 5\f$).
 *
 * \see gaussian_laplace_log_integral(), gaussian_laplace_cov(), gaussian_laplace_scratch(), log_mvn_trunc_cumulants()
 */
LAPLACE_HD double gaussian_laplace_mean(int k, const double* m, const double* S, const double* lam, double* mean,
                                        double* w, int n_lattice = mvn_trunc_default_lattice) {
  return detail_gaussian_laplace::moments<1>(k, m, S, lam, mean, w, n_lattice);
}

/**
 * \ingroup gaussian_laplace
 * \brief Covariance of the law proportional to \f$N(\beta; m, \Sigma) \exp(-\sum_i \lambda_i |\beta_i|)\f$, packed lower-triangular, returning \f$\log I\f$.
 *
 * Accumulates the mixture covariance one orthant at a time from log_mvn_trunc_cumulants() via the
 * centred convex update \f$C \leftarrow (1 - f) C + f C_s + f(1 - f) d d^\top\f$, where \f$f\f$
 * is the new orthant's relative weight, \f$C_s\f$ is its truncated covariance, and \f$d\f$ is its
 * mean minus the running mean.
 *
 * \param k Dimension, as in gaussian_laplace_log_integral().
 * \param m Mean vector of the Gaussian, as in gaussian_laplace_log_integral().
 * \param S Packed lower-triangular covariance matrix, as in gaussian_laplace_log_integral().
 * \param lam Non-negative finite rates, as in gaussian_laplace_log_integral().
 * \param cov Output array receiving \f$k(k+1)/2\f$ packed lower-triangular entries (filled with
 *        quiet NaN on invalid input).
 * \param w Workspace of at least `gaussian_laplace_scratch(k, 2)` doubles.
 * \param n_lattice Lattice size passed to log_mvn_trunc_cumulants() for \f$k \ge 5\f$ (default
 *        `mvn_trunc_default_lattice`, 65521).
 * \return \f$\log I\f$, or quiet NaN under the conditions of gaussian_laplace_log_integral(). With \f$k = 2\f$
 *         or \f$3\f$ and a correlation close to one in size, the output is NaN and \f$\log I\f$ is returned when
 *         an orthant whose moments log_mvn_trunc_cumulants() refuses has a weight that counts.
 *
 * Measured max error in standard-deviation-product units (16381-point lattice): \f$5.0 \times 10^{-14}\f$
 * (\f$k = 1\f$), \f$1.4 \times 10^{-13}\f$ (\f$k = 2\f$), \f$4.5 \times 10^{-12}\f$ (\f$k = 3\f$),
 * \f$1.8 \times 10^{-3}\f$ (\f$k = 4\f$), and \f$1.2 \times 10^{-3}\f$ (\f$k = 5\f$).
 *
 * \see gaussian_laplace_log_integral(), gaussian_laplace_mean(), gaussian_laplace_scratch(), log_mvn_trunc_cumulants()
 */
LAPLACE_HD double gaussian_laplace_cov(int k, const double* m, const double* S, const double* lam, double* cov,
                                       double* w, int n_lattice = mvn_trunc_default_lattice) {
  return detail_gaussian_laplace::moments<2>(k, m, S, lam, cov, w, n_lattice);
}

/**
 * \ingroup gaussian_laplace
 * \brief Joint cumulants up to order 7 of the law proportional to \f$N(\beta; m, \Sigma) \exp(-\sum_i \lambda_i |\beta_i|)\f$, returning \f$\log I\f$.
 *
 * Evaluates each orthant's truncated normal cumulants via log_mvn_trunc_cumulants(), converts them
 * to central moments, accumulates the mixture around the running mean using log-weight
 * differences, and converts the final central moments back to cumulants (at `order` `2`, updating
 * the covariance directly as in gaussian_laplace_cov()). Writes \f$C(k + n, n)\f$ doubles to
 * `kap`, where \f$n\f$ is `order`: entry `0` is set to `0`, and the block of order \f$j = 1 \dots n\f$
 * starts at \f$C(k + j - 1, j - 1)\f$ in lexicographic order over sorted tuples
 * \f$t_1 \le \dots \le t_j\f$, so order `1` is the mean and order `2` is the packed upper triangle
 * by rows, unlike the packed lower triangle of gaussian_laplace_cov().
 *
 * \param k Dimension, \f$1 \le k \le\f$ `mvn_max_dim` (19) for `order` `1` or `2`, and \f$1 \le k \le 4\f$
 *        for `order` `3` to `7`.
 * \param order Highest cumulant order, from `1` to `7`.
 * \param m Mean vector of the Gaussian (\f$k\f$ elements).
 * \param S Packed lower-triangular covariance matrix \f$\Sigma\f$ (\f$k(k+1)/2\f$ elements), as in
 *        gaussian_laplace_log_integral().
 * \param lam Non-negative finite rates \f$\lambda_i \ge 0\f$ (\f$k\f$ elements).
 * \param kap Output array of at least \f$C(k + n, n)\f$ doubles, where \f$n\f$ is `order`.
 * \param w Workspace of at least `gaussian_laplace_scratch(k, order)` doubles.
 * \param n_lattice Lattice size passed to log_mvn_trunc_cumulants() (default
 *        `mvn_trunc_default_lattice`, 65521).
 * \return \f$\log I\f$; quiet NaN without writing `kap` if `k` or `order` is out of range, or quiet
 *         NaN filling `kap` with NaN on invalid `m` or `lam`. With \f$k = 2\f$ or \f$3\f$ and a
 *         correlation close to one in size, `kap` is NaN and \f$\log I\f$ is returned when an orthant whose cumulants
 *         log_mvn_trunc_cumulants() refuses has a weight that counts.
 *
 * Measured max error in standard-deviation-product units (default lattice, gcc/OpenMP and CUDA):
 * up to \f$3.2 \times 10^{-13}\f$ (\f$k = 1\f$), \f$6.5 \times 10^{-12}\f$ (\f$k = 2\f$),
 * \f$1.2 \times 10^{-10}\f$ (\f$k = 3\f$), and \f$1.5 \times 10^{-10}\f$ (\f$k = 4\f$) at order 7,
 * and \f$5.3 \times 10^{-5}\f$ at \f$k = 5\f$ (orders 1 and 2).
 *
 * \see gaussian_laplace_mean(), gaussian_laplace_cov(), log_mvn_trunc_cumulants(),
 *      gaussian_laplace_scratch()
 */
LAPLACE_HD double gaussian_laplace_cumulants(int k, int order, const double* m, const double* S, const double* lam,
                                             double* kap, double* w, int n_lattice = mvn_trunc_default_lattice) {
  using namespace detail_mvnormal;
  using namespace detail_gaussian_laplace;
  // orders 3..7 only for k <= 4: beyond, the lattice of the orthants (65521 points) leaves them
  // noise (at k = 5 the order-3 error 1e-3 of the scale, order 7 above the scale)
  if (k < 1 || k > mvn_max_dim || order < 1 || order > 7 || (order >= 3 && k > 4)) return nan();
  const int nt = tuples_upto(k, order);
  if (bad_arguments(k, m, lam)) {
    for (int q = 0; q < nt; ++q) kap[q] = nan();
    return nan();
  }
  double* mu = w;
  double* lo = w + k;
  double* hi = w + 2 * k;
  double* mean = w + 3 * k;
  int* keep = reinterpret_cast<int*>(w + 4 * k);  // k ints in k doubles
  double* ks = w + 5 * k;                         // the orthant's cumulants
  // orders 3..7: the orthant's central moments and the mixture's so far; at order 2 the mixture's
  // covariance is updated in place in kap, as gaussian_laplace_cov does
  double* ms = ks + nt;
  double* acc = order >= 3 ? ms + nt : kap;
  double* ws = order >= 3 ? acc + nt : ks + nt;
  for (int q = 0; q < nt; ++q) acc[q] = 0.0;
  acc[0] = 1.0;
  for (int i = 0; i < k; ++i) mean[i] = 0.0;
  double L = -inf(), lost = -inf();
  for (unsigned s = 0; s < (1u << k); ++s) {
    const double c = orthant(k, s, m, S, lam, mu, lo, hi);
    int mm = 0;
    const double lP = log_mvn_trunc_cumulants(k, order, lo, hi, S, mm, keep, ks, ws, n_lattice);
    if (lP != lP) {
      for (int q = 0; q < nt; ++q) kap[q] = nan();
      return nan();
    }
    if (!(lP > -inf())) continue;
    if (ks[1] != ks[1]) {
      lost = logaddexp(lost, c + lP);
      continue;
    }
    // every coordinate has one finite limit, so mm == k and keep[p] == p
    const double lw = c + lP, Ln = logaddexp(L, lw);
    const double f = math::exp(lw - Ln), g = math::exp(L - Ln);
    L = Ln;
    // d (in mu): this orthant's mean minus the running mean
    for (int i = 0; i < k; ++i) mu[i] += ks[1 + i] - mean[i];
    if (order == 2) {
      int t[2] = {0, 0};
      int pos = 1 + k;
      do {
        acc[pos] = g * acc[pos] + f * ks[pos] + f * g * mu[t[0]] * mu[t[1]];
        ++pos;
      } while (next_tuple(k, 2, t));
    } else if (order >= 3) {
      central_from_cumulants(k, order, ks, ms);
      // the new moments into kap (scratch here), then back into acc
      for (int o = 2; o <= order; ++o) {
        int t[7];
        for (int q = 0; q < o; ++q) t[q] = 0;
        int pos = tuples_upto(k, o - 1);
        do {
          kap[pos++] = g * shifted_moment(k, o, t, acc, mu, -f) + f * shifted_moment(k, o, t, ms, mu, g);
        } while (next_tuple(k, o, t));
      }
      for (int q = 1 + k; q < nt; ++q) acc[q] = kap[q];
    }
    for (int i = 0; i < k; ++i) mean[i] += f * mu[i];
  }
  kap[0] = 0.0;
  for (int i = 0; i < k; ++i) kap[1 + i] = mean[i];
  if (order >= 3) cumulants_from_central(k, order, acc, kap);
  if (lost_weight_counts(lost, L, order))
    for (int q = 0; q < nt; ++q) kap[q] = nan();
  return logaddexp(L, lost);
}

}  // namespace laplace::math
