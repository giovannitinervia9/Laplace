// Normal score transformation z(y; theta) = Phi^-1(F(y; theta)) of a distribution
// and its derivatives in the parameters theta and in the observation y
// (laplace::distrib). Derivatives in y need a continuous distribution.
//
// Two routes produce derivatives of z:
//
// 1. Parameter-only route (orders 1 to 4). Let l = log F(y; theta) and s = +1 when
//    z <= 0, and l = log(1 - F(y; theta)) and s = -1 when z > 0. Setting t = s z <= 0
//    gives log Phi(t) = l. Differentiating this identity with L_k = d^k log Phi(t) / dt^k
//    and t_a = s z_a, t_ab = s z_ab, ... yields:
//      z_a    = s l_a / L_1
//      z_ab   = s (l_ab - L_2 t_a t_b) / L_1
//      z_abc  = s (l_abc - L_2 (t_ab t_c + t_ac t_b + t_bc t_a) - L_3 t_a t_b t_c) / L_1
//      z_abcd = s (l_abcd
//                  - L_2 (t_abc t_d + t_abd t_c + t_acd t_b + t_bcd t_a
//                         + t_ab t_cd + t_ac t_bd + t_ad t_bc)
//                  - L_3 (t_ab t_c t_d + t_ac t_b t_d + t_ad t_b t_c
//                         + t_bc t_a t_d + t_bd t_a t_c + t_cd t_a t_b)
//                  - L_4 t_a t_b t_c t_d) / L_1.
//    This route is used for the pure parameter derivatives because evaluating on the
//    smaller tail t <= 0 has no cancellation in the tails.
//
// 2. Log-slope route for derivatives in y (and mixed derivatives with up to two
//    derivatives in theta, total order up to 6). Since phi(z) dz/dy = f(y), the
//    logarithm of the slope dz/dy is
//      w = log(dz/dy) = log f(y) + z^2 / 2 + (1/2) log(2 pi).
//    Differentiating w by Leibniz's rule gives w_{J, K} from logpdf_dy_dk<J, K> and
//    lower-order derivatives of z:
//      w_{0, 0} = g_{0, 0} + z^2 / 2 + (1/2) log(2 pi)
//      w_{J, 0} = g_{J, 0} + (1/2) sum_{j=0..J} C(J, j) z_{j, 0} z_{J-j, 0}
//      w_{J, 1} = g_{J, 1} + sum_{j=0..J} C(J, j) z_{j, 0} z_{J-j, 1}
//      w_{J, 2} = g_{J, 2} + sum_{j=0..J} C(J, j) (z_{j, 0} z_{J-j, 2} + z_{j, p} z_{J-j, q}),
//    and differentiating dz/dy = exp(w) gives z_{J, K} for J >= 1 from lower-order
//    derivatives of w and z:
//      z_{1, 0} = exp(w_{0, 0}),
//      z_{1, p} = w_{0, p} z_{1, 0},
//      z_{1, pq} = w_{0, pq} z_{1, 0} + w_{0, p} z_{1, q},
//      z_{J, 0} = sum_{i=0..J-2} C(J-2, i) w_{i+1, 0} z_{J-1-i, 0},
//      z_{J, p} = sum_{i=0..J-2} C(J-2, i) (w_{i+1, 0} z_{J-1-i, p} + w_{i+1, p} z_{J-1-i, 0}),
//      z_{J, pq} = sum_{i=0..J-2} C(J-2, i) (w_{i+1, 0} z_{J-1-i, pq} + w_{i+1, p} z_{J-1-i, q}
//                                            + w_{i+1, q} z_{J-1-i, p} + w_{i+1, pq} z_{J-1-i, 0}).
//    (log f)' and z z' nearly cancel in the tails: relative to (dz/dy)^J the error of this
//    route grows by a factor of about |z| with every order.
#pragma once

#include <laplace/core/config.hpp>
#include <laplace/distrib/core.hpp>
#include <laplace/distrib/generic_cdf.hpp>
#include <laplace/math/elementary.hpp>
#include <laplace/math/normal.hpp>

namespace laplace::distrib {

namespace detail_normal_score {

constexpr double log_half = -0.69314718055994530942;
constexpr double half_log_2pi = 0.91893853320467274178;

template <class D, int J, int K>
concept has_logpdf_dy_dk = requires(const D& d, double y) { d.template logpdf_dy_dk<J, K>(y); };

// a law whose score is read from other tails than its own: a transformed law that loses mass takes the score of X
template <class D>
concept has_score_log_tail = requires(const D& d, double y) { d.score_log_tail(y, false); };

template <class D>
LAPLACE_HD double score_log_tail(const D& d, double y, bool upper) {
  if constexpr (has_score_log_tail<D>) {
    return d.score_log_tail(y, upper);
  } else {
    return upper ? distrib_log_ccdf(d, y) : distrib_log_cdf(d, y);
  }
}

template <int K, class D>
LAPLACE_HD sym_tensor<D::n_params, K> score_log_tail_dk(const D& d, double y, bool upper) {
  if constexpr (has_score_log_tail<D>) {
    return d.template score_log_tail_dk<K>(y, upper);
  } else {
    return upper ? distrib_log_ccdf_dk<K>(d, y) : distrib_log_cdf_dk<K>(d, y);
  }
}

template <int J, int K, class D>
LAPLACE_HD sym_tensor<D::n_params, K> eval_logpdf_dy_dk(const D& d, double y) {
  if constexpr (has_logpdf_dy_dk<D, J, K>) {
    return d.template logpdf_dy_dk<J, K>(y);
  } else if constexpr (J == 0 && K == 0) {
    sym_tensor<D::n_params, 0> t;
    t[0] = d.logpdf(y);
    return t;
  } else {
    static_assert(J == 0, "continuous distribution must provide logpdf_dy_dk<J, K> for J >= 1");
    return d.template logpdf_dk<K>(y);
  }
}

}  // namespace detail_normal_score

/**
 * \ingroup distrib_normal_score
 * \brief Normal score \f$z = \Phi^{-1}(F(y; \theta))\f$ of a univariate distribution.
 *
 * Evaluates \f$\Phi^{-1}(\exp(\log F(y)))\f$ when \f$\log F(y) \le -\log 2\f$ and
 * \f$-\Phi^{-1}(\exp(\log(1 - F(y))))\f$ otherwise, so the quantile is always computed
 * on the smaller tail.
 *
 * \tparam D Univariate distribution type.
 * \param d Distribution object.
 * \param y Evaluation point.
 * \return The normal score \f$z\f$, returning \f$-\infty\f$ at and below `d.support_lower()`
 *         (below `d.support_lower()` only for a discrete law) and \f$+\infty\f$ at and above `d.support_upper()`.
 */
template <class D>
LAPLACE_HD double distrib_normal_score(const D& d, double y) {
  if (y != y) return y;
  constexpr bool points = distrib_n_atoms<D>() > 0;  // an end of the support may then have mass: the tails below tell
  if (D::kind == distrib_kind::discrete || points ? y < d.support_lower() : y <= d.support_lower())
    return -distrib_infinity;
  if (points ? y > d.support_upper() : y >= d.support_upper()) return distrib_infinity;
  const double lc = detail_normal_score::score_log_tail(d, y, false);
  if (lc <= detail_normal_score::log_half) {
    if (lc == -distrib_infinity) return -distrib_infinity;
    return math::Phi_inv_logp(lc);
  }
  const double lu = detail_normal_score::score_log_tail(d, y, true);
  if (lu == -distrib_infinity) return distrib_infinity;
  return -math::Phi_inv_logp(lu);
}

/**
 * \ingroup distrib_normal_score
 * \brief First parameter derivatives \f$\partial z / \partial\theta\f$ of the normal score.
 *
 * Computed from \f$\log \Phi(s z) = l\f$ with \f$s = +1\f$ and \f$l = \log F\f$ when \f$z \le 0\f$,
 * and \f$s = -1\f$ and \f$l = \log(1 - F)\f$ when \f$z > 0\f$. Outside the support of \p d the
 * derivatives are not defined.
 *
 * \tparam D Univariate distribution type.
 * \param d Distribution object.
 * \param y Evaluation point.
 * \param z Normal score \f$z = \Phi^{-1}(F(y; \theta))\f$.
 * \return Packed symmetric tensor \c sym_tensor<D::n_params, 1> of first parameter derivatives.
 */
template <class D>
LAPLACE_HD sym_tensor<D::n_params, 1> distrib_normal_score_d1(const D& d, double y, double z) {
  constexpr int P = D::n_params;
  const bool lower = z <= 0.0;
  const double s = lower ? 1.0 : -1.0;
  const double t = s * z;
  const double L1 = math::log_Phi_d1(t);
  const sym_tensor<P, 1> l1 = detail_normal_score::score_log_tail_dk<1>(d, y, !lower);
  sym_tensor<P, 1> out;
  for (int a = 0; a < P; ++a) out[a] = s * l1[a] / L1;
  return out;
}

/**
 * \ingroup distrib_normal_score
 * \brief Second parameter derivatives \f$\partial^2 z / \partial\theta^2\f$ of the normal score.
 *
 * Differentiates \f$\log \Phi(s z) = l\f$ on the smaller tail using the first derivatives \p z1.
 * Outside the support of \p d the derivatives are not defined.
 *
 * \tparam D Univariate distribution type.
 * \param d Distribution object.
 * \param y Evaluation point.
 * \param z Normal score \f$z\f$.
 * \param z1 First parameter derivatives of \f$z\f$.
 * \return Packed symmetric tensor \c sym_tensor<D::n_params, 2> of second parameter derivatives.
 */
template <class D>
LAPLACE_HD sym_tensor<D::n_params, 2> distrib_normal_score_d2(const D& d, double y, double z,
                                                              const sym_tensor<D::n_params, 1>& z1) {
  constexpr int P = D::n_params;
  const bool lower = z <= 0.0;
  const double s = lower ? 1.0 : -1.0;
  const double t = s * z;
  const double L1 = math::log_Phi_d1(t);
  const double L2 = math::log_Phi_d2(t);
  const sym_tensor<P, 2> l2 = detail_normal_score::score_log_tail_dk<2>(d, y, !lower);
  double t1[P];
  for (int a = 0; a < P; ++a) t1[a] = s * z1[a];
  sym_tensor<P, 2> out;
  int idx = 0;
  for (int a = 0; a < P; ++a) {
    for (int b = a; b < P; ++b, ++idx) {
      out[idx] = s * (l2[idx] - L2 * t1[a] * t1[b]) / L1;
    }
  }
  return out;
}

/**
 * \ingroup distrib_normal_score
 * \brief Third parameter derivatives \f$\partial^3 z / \partial\theta^3\f$ of the normal score.
 *
 * Differentiates \f$\log \Phi(s z) = l\f$ on the smaller tail using \p z1 and \p z2.
 * Outside the support of \p d the derivatives are not defined.
 *
 * \tparam D Univariate distribution type.
 * \param d Distribution object.
 * \param y Evaluation point.
 * \param z Normal score \f$z\f$.
 * \param z1 First parameter derivatives of \f$z\f$.
 * \param z2 Second parameter derivatives of \f$z\f$.
 * \return Packed symmetric tensor \c sym_tensor<D::n_params, 3> of third parameter derivatives.
 */
template <class D>
LAPLACE_HD sym_tensor<D::n_params, 3> distrib_normal_score_d3(const D& d, double y, double z,
                                                              const sym_tensor<D::n_params, 1>& z1,
                                                              const sym_tensor<D::n_params, 2>& z2) {
  constexpr int P = D::n_params;
  const bool lower = z <= 0.0;
  const double s = lower ? 1.0 : -1.0;
  const double t = s * z;
  const double L1 = math::log_Phi_d1(t);
  const double L2 = math::log_Phi_d2(t);
  const double L3 = math::log_Phi_d3(t);
  const sym_tensor<P, 3> l3 = detail_normal_score::score_log_tail_dk<3>(d, y, !lower);
  double t1[P];
  for (int a = 0; a < P; ++a) t1[a] = s * z1[a];
  double t2[P][P];
  int k2 = 0;
  for (int a = 0; a < P; ++a) {
    for (int b = a; b < P; ++b, ++k2) {
      t2[a][b] = t2[b][a] = s * z2[k2];
    }
  }
  sym_tensor<P, 3> out;
  int idx = 0;
  for (int a = 0; a < P; ++a) {
    for (int b = a; b < P; ++b) {
      for (int c = b; c < P; ++c, ++idx) {
        const double term2 = t2[a][b] * t1[c] + t2[a][c] * t1[b] + t2[b][c] * t1[a];
        const double term3 = t1[a] * t1[b] * t1[c];
        out[idx] = s * (l3[idx] - L2 * term2 - L3 * term3) / L1;
      }
    }
  }
  return out;
}

/**
 * \ingroup distrib_normal_score
 * \brief Fourth parameter derivatives \f$\partial^4 z / \partial\theta^4\f$ of the normal score.
 *
 * Differentiates \f$\log \Phi(s z) = l\f$ on the smaller tail using \p z1, \p z2, and \p z3.
 * Outside the support of \p d the derivatives are not defined.
 *
 * \tparam D Univariate distribution type.
 * \param d Distribution object.
 * \param y Evaluation point.
 * \param z Normal score \f$z\f$.
 * \param z1 First parameter derivatives of \f$z\f$.
 * \param z2 Second parameter derivatives of \f$z\f$.
 * \param z3 Third parameter derivatives of \f$z\f$.
 * \return Packed symmetric tensor \c sym_tensor<D::n_params, 4> of fourth parameter derivatives.
 */
template <class D>
LAPLACE_HD sym_tensor<D::n_params, 4> distrib_normal_score_d4(const D& d, double y, double z,
                                                              const sym_tensor<D::n_params, 1>& z1,
                                                              const sym_tensor<D::n_params, 2>& z2,
                                                              const sym_tensor<D::n_params, 3>& z3) {
  constexpr int P = D::n_params;
  const bool lower = z <= 0.0;
  const double s = lower ? 1.0 : -1.0;
  const double t = s * z;
  const double L1 = math::log_Phi_d1(t);
  const double L2 = math::log_Phi_d2(t);
  const double L3 = math::log_Phi_d3(t);
  const double L4 = math::log_Phi_d4(t);
  const sym_tensor<P, 4> l4 = detail_normal_score::score_log_tail_dk<4>(d, y, !lower);
  double t1[P];
  for (int a = 0; a < P; ++a) t1[a] = s * z1[a];
  double t2[P][P];
  int k2 = 0;
  for (int a = 0; a < P; ++a) {
    for (int b = a; b < P; ++b, ++k2) {
      t2[a][b] = t2[b][a] = s * z2[k2];
    }
  }
  double t3[P][P][P];
  int k3 = 0;
  for (int a = 0; a < P; ++a) {
    for (int b = a; b < P; ++b) {
      for (int c = b; c < P; ++c, ++k3) {
        const double v = s * z3[k3];
        t3[a][b][c] = t3[a][c][b] = t3[b][a][c] = t3[b][c][a] = t3[c][a][b] = t3[c][b][a] = v;
      }
    }
  }
  sym_tensor<P, 4> out;
  int idx = 0;
  for (int a = 0; a < P; ++a) {
    for (int b = a; b < P; ++b) {
      for (int c = b; c < P; ++c) {
        for (int d_ = c; d_ < P; ++d_, ++idx) {
          const double term2 = t3[a][b][c] * t1[d_] + t3[a][b][d_] * t1[c] + t3[a][c][d_] * t1[b] +
                               t3[b][c][d_] * t1[a] + t2[a][b] * t2[c][d_] + t2[a][c] * t2[b][d_] +
                               t2[a][d_] * t2[b][c];
          const double term3 = t2[a][b] * t1[c] * t1[d_] + t2[a][c] * t1[b] * t1[d_] +
                               t2[a][d_] * t1[b] * t1[c] + t2[b][c] * t1[a] * t1[d_] +
                               t2[b][d_] * t1[a] * t1[c] + t2[c][d_] * t1[a] * t1[b];
          const double term4 = t1[a] * t1[b] * t1[c] * t1[d_];
          out[idx] = s * (l4[idx] - L2 * term2 - L3 * term3 - L4 * term4) / L1;
        }
      }
    }
  }
  return out;
}

/**
 * \ingroup distrib_normal_score
 * \brief Storage for derivatives of the normal score \f$z\f$ and its log-slope \f$w = \log(\partial z / \partial y)\f$.
 *
 * Holds mixed derivatives \f$z_{J, K}\f$ (\f$J\f$ derivatives in \f$y\f$, \f$K \le 2\f$ packed
 * derivatives in \f$\theta\f$, \f$J + K \le 6\f$) and \f$w_{J, K}\f$ (\f$J + K \le 5\f$).
 *
 * \tparam P Number of distribution parameters.
 */
template <int P>
struct normal_score_orders {
  /// \f$\partial^J z / \partial y^J\f$ for \f$J = 0 \dots 6\f$.
  double z0[7] = {};
  /// \f$\partial^{J+1} z / (\partial y^J \partial\theta_p)\f$ for \f$J = 0 \dots 5\f$.
  double z1[6][P] = {};
  /// \f$\partial^{J+2} z / (\partial y^J \partial\theta_p \partial\theta_q)\f$ (packed) for \f$J = 0 \dots 4\f$.
  double z2[5][P * (P + 1) / 2] = {};
  /// \f$\partial^J w / \partial y^J\f$ for \f$J = 0 \dots 5\f$.
  double w0[6] = {};
  /// \f$\partial^{J+1} w / (\partial y^J \partial\theta_p)\f$ for \f$J = 0 \dots 4\f$.
  double w1[5][P] = {};
  /// \f$\partial^{J+2} w / (\partial y^J \partial\theta_p \partial\theta_q)\f$ (packed) for \f$J = 0 \dots 3\f$.
  double w2[4][P * (P + 1) / 2] = {};
};

/**
 * \ingroup distrib_normal_score
 * \brief Mixed derivative of order \f$(J, K)\f$ of the log-slope \f$w = \log(\partial z / \partial y)\f$.
 *
 * Evaluates \f$\partial^{J+K} w / (\partial y^J \partial\theta^K)\f$ from
 * \f$w = \log f(y) + z^2/2 + \frac{1}{2}\log(2\pi)\f$ and the lower-order derivatives of \f$z\f$
 * stored in \p low (total order up to \f$J + K\f$). Outside the support of \p d the derivatives
 * are not defined.
 *
 * \tparam J Derivative order in \f$y\f$ (\f$J \ge 0\f$).
 * \tparam K Derivative order in \f$\theta\f$ (\f$0 \le K \le 2\f$, \f$J + K \le 5\f$).
 * \tparam D Continuous distribution type.
 * \param d Distribution object.
 * \param y Evaluation point.
 * \param low Struct containing \f$z\f$ derivatives up to total order \f$J + K\f$.
 * \return Packed symmetric tensor \c sym_tensor<D::n_params, K> of derivatives of \f$w\f$.
 */
template <int J, int K, class D>
LAPLACE_HD sym_tensor<D::n_params, K> distrib_normal_score_log_slope_dy_dk(
    const D& d, double y, const normal_score_orders<D::n_params>& low) {
  static_assert(D::kind == distrib_kind::continuous,
                "distrib_normal_score_log_slope_dy_dk requires a continuous distribution");
  static_assert(J >= 0 && K >= 0 && K <= 2 && J + K <= 5,
                "distrib_normal_score_log_slope_dy_dk requires J >= 0, 0 <= K <= 2, J + K <= 5");
  constexpr int P = D::n_params;
  const sym_tensor<P, K> g = detail_normal_score::eval_logpdf_dy_dk<J, K>(d, y);
  sym_tensor<P, K> out;
  if constexpr (K == 0) {
    if constexpr (J == 0) {
      out[0] = g[0] + 0.5 * low.z0[0] * low.z0[0] + detail_normal_score::half_log_2pi;
    } else {
      double acc = 0.0;
      for (int j = 0; j <= J; ++j) acc += binomial_coef(J, j) * low.z0[j] * low.z0[J - j];
      out[0] = g[0] + 0.5 * acc;
    }
  } else if constexpr (K == 1) {
    for (int p = 0; p < P; ++p) {
      double acc = 0.0;
      for (int j = 0; j <= J; ++j) acc += binomial_coef(J, j) * low.z0[j] * low.z1[J - j][p];
      out[p] = g[p] + acc;
    }
  } else {
    int pq = 0;
    for (int p = 0; p < P; ++p) {
      for (int q = p; q < P; ++q, ++pq) {
        double acc = 0.0;
        for (int j = 0; j <= J; ++j) {
          acc += binomial_coef(J, j) * (low.z0[j] * low.z2[J - j][pq] + low.z1[j][p] * low.z1[J - j][q]);
        }
        out[pq] = g[pq] + acc;
      }
    }
  }
  return out;
}

/**
 * \ingroup distrib_normal_score
 * \brief Mixed derivative of order \f$(J, K)\f$ of the normal score \f$z\f$.
 *
 * For \f$J = 0\f$, dispatches to distrib_normal_score(), distrib_normal_score_d1(), or
 * distrib_normal_score_d2(). For \f$J \ge 1\f$, computes \f$\partial^{J+K} z / (\partial y^J \partial\theta^K)\f$
 * from \f$\partial z / \partial y = \exp(w)\f$ using \f$w\f$ of total order up to \f$J + K - 1\f$
 * and \f$z\f$ of lower total order stored in \p low. Outside the support of \p d the derivatives
 * are not defined.
 *
 * \tparam J Derivative order in \f$y\f$ (\f$J \ge 0\f$).
 * \tparam K Derivative order in \f$\theta\f$ (\f$0 \le K \le 2\f$, \f$J + K \le 6\f$).
 * \tparam D Continuous distribution type.
 * \param d Distribution object.
 * \param y Evaluation point.
 * \param low Struct containing lower-order derivatives of \f$z\f$ and \f$w\f$.
 * \return Packed symmetric tensor \c sym_tensor<D::n_params, K> of derivatives of \f$z\f$.
 */
template <int J, int K, class D>
LAPLACE_HD sym_tensor<D::n_params, K> distrib_normal_score_dy_dk(const D& d, double y,
                                                                 const normal_score_orders<D::n_params>& low) {
  static_assert(D::kind == distrib_kind::continuous, "distrib_normal_score_dy_dk requires a continuous distribution");
  static_assert(J >= 0 && K >= 0 && K <= 2 && J + K <= 6,
                "distrib_normal_score_dy_dk requires J >= 0, 0 <= K <= 2, J + K <= 6");
  constexpr int P = D::n_params;
  if constexpr (J == 0) {
    if constexpr (K == 0) {
      (void)low;
      sym_tensor<P, 0> out;
      out[0] = distrib_normal_score(d, y);
      return out;
    } else if constexpr (K == 1) {
      return distrib_normal_score_d1(d, y, low.z0[0]);
    } else {
      sym_tensor<P, 1> z1;
      for (int p = 0; p < P; ++p) z1[p] = low.z1[0][p];
      return distrib_normal_score_d2(d, y, low.z0[0], z1);
    }
  } else if constexpr (J == 1) {
    (void)d;
    (void)y;
    sym_tensor<P, K> out;
    if constexpr (K == 0) {
      out[0] = math::exp(low.w0[0]);
    } else if constexpr (K == 1) {
      for (int p = 0; p < P; ++p) out[p] = low.w1[0][p] * low.z0[1];
    } else {
      int pq = 0;
      for (int p = 0; p < P; ++p) {
        for (int q = p; q < P; ++q, ++pq) {
          out[pq] = low.w2[0][pq] * low.z0[1] + low.w1[0][p] * low.z1[1][q];
        }
      }
    }
    return out;
  } else {
    (void)d;
    (void)y;
    sym_tensor<P, K> out;
    if constexpr (K == 0) {
      double acc = 0.0;
      for (int i = 0; i <= J - 2; ++i) acc += binomial_coef(J - 2, i) * low.w0[i + 1] * low.z0[J - 1 - i];
      out[0] = acc;
    } else if constexpr (K == 1) {
      for (int p = 0; p < P; ++p) {
        double acc = 0.0;
        for (int i = 0; i <= J - 2; ++i) {
          acc += binomial_coef(J - 2, i) *
                 (low.w0[i + 1] * low.z1[J - 1 - i][p] + low.w1[i + 1][p] * low.z0[J - 1 - i]);
        }
        out[p] = acc;
      }
    } else {
      int pq = 0;
      for (int p = 0; p < P; ++p) {
        for (int q = p; q < P; ++q, ++pq) {
          double acc = 0.0;
          for (int i = 0; i <= J - 2; ++i) {
            acc += binomial_coef(J - 2, i) *
                   (low.w0[i + 1] * low.z2[J - 1 - i][pq] + low.w1[i + 1][p] * low.z1[J - 1 - i][q] +
                    low.w1[i + 1][q] * low.z1[J - 1 - i][p] + low.w2[i + 1][pq] * low.z0[J - 1 - i]);
          }
          out[pq] = acc;
        }
      }
    }
    return out;
  }
}

namespace detail_normal_score {

template <int Order, int N, class D>
LAPLACE_HD void fill_orders(const D& d, double y, normal_score_orders<D::n_params>& out) {
  constexpr int P = D::n_params;
  constexpr int P2 = P * (P + 1) / 2;
  {
    const auto t0 = distrib_normal_score_dy_dk<Order, 0>(d, y, out);
    out.z0[Order] = t0[0];
  }
  if constexpr (Order >= 1) {
    const auto t1 = distrib_normal_score_dy_dk<Order - 1, 1>(d, y, out);
    for (int p = 0; p < P; ++p) out.z1[Order - 1][p] = t1[p];
  }
  if constexpr (Order >= 2) {
    const auto t2 = distrib_normal_score_dy_dk<Order - 2, 2>(d, y, out);
    for (int pq = 0; pq < P2; ++pq) out.z2[Order - 2][pq] = t2[pq];
  }
  if constexpr (Order <= N - 1) {
    {
      const auto s0 = distrib_normal_score_log_slope_dy_dk<Order, 0>(d, y, out);
      out.w0[Order] = s0[0];
    }
    if constexpr (Order >= 1) {
      const auto s1 = distrib_normal_score_log_slope_dy_dk<Order - 1, 1>(d, y, out);
      for (int p = 0; p < P; ++p) out.w1[Order - 1][p] = s1[p];
    }
    if constexpr (Order >= 2) {
      const auto s2 = distrib_normal_score_log_slope_dy_dk<Order - 2, 2>(d, y, out);
      for (int pq = 0; pq < P2; ++pq) out.w2[Order - 2][pq] = s2[pq];
    }
  }
  if constexpr (Order < N) {
    fill_orders<Order + 1, N>(d, y, out);
  }
}

}  // namespace detail_normal_score

/**
 * \ingroup distrib_normal_score
 * \brief Computes the normal score \f$z\f$, its log-slope \f$w\f$, and their mixed derivatives up to total order \p N.
 *
 * Fills a normal_score_orders<D::n_params> struct by increasing total order \f$n = 0, \dots, N\f$,
 * evaluating \f$z_{n-K, K}\f$ for \f$K = 0, \dots, \min(n, 2)\f$ and then \f$w_{n-K, K}\f$ when
 * \f$n \le N - 1\f$. Entries above total order \p N are zero. Outside the support of \p d the
 * derivatives are not defined.
 *
 * \tparam N Maximum total derivative order (\f$1 \le N \le 6\f$).
 * \tparam D Continuous distribution type.
 * \param d Distribution object.
 * \param y Evaluation point.
 * \return Populated \c normal_score_orders<D::n_params> struct.
 */
template <int N, class D>
LAPLACE_HD normal_score_orders<D::n_params> distrib_normal_score_orders(const D& d, double y) {
  static_assert(D::kind == distrib_kind::continuous, "distrib_normal_score_orders requires a continuous distribution");
  static_assert(N >= 1 && N <= 6, "distrib_normal_score_orders requires 1 <= N <= 6");
  normal_score_orders<D::n_params> out;
  detail_normal_score::fill_orders<0, N>(d, y, out);
  return out;
}

}  // namespace laplace::distrib
