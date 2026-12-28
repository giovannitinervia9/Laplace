#pragma once

// Log-density of one subject with random break-points whose effects have any
// law, by weighted points held fixed, with its gradient (laplace::engine).

#include <laplace/core/config.hpp>
#include <laplace/engine/break_point_histories.hpp>
#include <laplace/engine/weighted_points.hpp>

#include <Kokkos_Core.hpp>

#include <cstddef>

// The functions below call the law of the effects and the rows of the caller, which are host only in
// break_point_subjects. Such an instantiation is never called on the device, so nvcc's check of host calls is
// switched off on these templates.
#if defined(__CUDACC__)
#define LAPLACE_BREAK_POINT_NO_EXEC_CHECK _Pragma("nv_exec_check_disable")
#else
#define LAPLACE_BREAK_POINT_NO_EXEC_CHECK
#endif

namespace laplace::engine {

/**
 * \ingroup engine_break_point
 * \brief Break-points of one explanatory variable that enter one predictor of the rows.
 *
 * The effects of the set are one block for each break-point \f$k\f$: \f$(d_k, \psi_k)\f$ for `slope`,
 * \f$(g_k, \psi_k)\f$ for `jump`, \f$(d_k, g_k, \psi_k)\f$ for `slope_and_jump`. It adds
 * \f$\sum_k d_k (z_j - \psi_k)_+ + \sum_k g_k 1(z_j > \psi_k)\f$ to its predictor of row \f$j\f$. The
 * break-points of a set are in order; those of different sets are not compared.
 *
 * \see break_point_kind, break_point_design
 */
struct break_point_set {
  /// Kind of break-point effect.
  break_point_kind kind = break_point_kind::slope;
  /// Number of break-points of the set.
  int n_break_points = 0;
  /// Predictor that the set enters, from 0.
  int predictor = 0;
  /// Explanatory variable, one value for each row, in any order.
  const double* z = nullptr;

  /// \return Effects of one break-point, its position included: 2 or 3.
  LAPLACE_HD int block() const { return break_point_effect_count(kind) + 1; }
  /// \return Effects of the set.
  LAPLACE_HD int dim() const { return block() * n_break_points; }
};

/**
 * \ingroup engine_break_point
 * \brief Rows and design of one subject with random break-points and effects of any law.
 *
 * Each row has \f$R\f$ predictors, one for each parameter of its distribution that is modelled. The effects are
 * \f$u = (b_1, \dots, b_q, \mathrm{set}_1, \mathrm{set}_2, \dots)\f$. Effect \f$b_l\f$ enters the predictor
 * `effect_predictor[l]` with the coefficient \f$x_{jl}\f$, and each set of break-points enters its own
 * (break_point_set). The effects are totals: the constant part of each one is `shift`, and their law is that of
 * \f$u - \f$ `shift`.
 *
 * \see break_point_set, break_point_points_log_density()
 */
struct break_point_design {
  /// Number of predictors \f$R\f$ of a row.
  int n_predictors = 1;
  /// Number \f$q\f$ of the effects that are not of a break-point.
  int n_effects = 0;
  /// Number of rows.
  int n_rows = 0;
  /// Number of sets of break-points.
  int n_sets = 0;
  /// The sets, length `n_sets`.
  const break_point_set* sets = nullptr;
  /// Design of the \f$q\f$ effects, `n_rows` rows of `n_effects` entries.
  const double* x = nullptr;
  /// Predictor that each of the \f$q\f$ effects enters, length `n_effects`. Null: all enter predictor 0.
  const int* effect_predictor = nullptr;
  /// Part of the predictors that holds no effect of the subject, `n_rows` rows of `n_predictors` entries.
  const double* offset = nullptr;
  /// Constant part of the effects, length dim().
  const double* shift = nullptr;
  /// Whether an effect is its constant part alone, with no law and no integral, length dim(). Never a
  /// position. The law reads the other effects, in their order. Null: none.
  const bool* fixed = nullptr;
  /// Whether the derivative in the constant part of an effect goes through the rows, length dim(); not for the
  /// position of a jump, whose rows have no derivative. The points of such an effect move by `carry`, so that the
  /// law reads the same values. Null: none.
  const bool* carried = nullptr;
  /// How much the constant part of a carried effect has moved since the points were drawn, length dim().
  const double* carry = nullptr;
  /// Width over which the weight of the points near the edge of the order of two carried positions is averaged.
  double gap = 0.0;

  /// \return Whether the derivative in the constant part of effect `i` goes through the rows.
  LAPLACE_HD bool through_rows(int i) const {
    return (fixed != nullptr && fixed[i]) || (carried != nullptr && carried[i]);
  }
  /// \return The effects at a point `u` as it was drawn, after the moves of the carried ones; `w` holds them.
  LAPLACE_HD const double* at_point(const double* u, double* w) const {
    if (carried == nullptr) return u;
    for (int i = 0; i < dim(); ++i) w[i] = u[i] + (carried[i] ? carry[i] : 0.0);
    return w;
  }
  /// \return The number of effects.
  LAPLACE_HD int dim() const {
    int d = n_effects;
    for (int m = 0; m < n_sets; ++m) d += sets[m].dim();
    return d;
  }
  /// \return The number of break-points of all the sets.
  LAPLACE_HD int n_positions() const {
    int k = 0;
    for (int m = 0; m < n_sets; ++m) k += sets[m].n_break_points;
    return k;
  }
  /// \return Place among the effects of the position of break-point `k`, counted over the sets.
  LAPLACE_HD int position(int k) const {
    int at = n_effects, m = 0;
    for (; k >= sets[m].n_break_points; ++m) {
      k -= sets[m].n_break_points;
      at += sets[m].dim();
    }
    return at + (k + 1) * sets[m].block() - 1;
  }
  /// \return Place among the effects of the `i`-th one that is not a position.
  LAPLACE_HD int not_position(int i) const {
    if (i < n_effects) return i;
    i -= n_effects;
    int at = n_effects, m = 0;
    for (; i >= sets[m].dim() - sets[m].n_break_points; ++m) {
      i -= sets[m].dim() - sets[m].n_break_points;
      at += sets[m].dim();
    }
    return at + i + i / (sets[m].block() - 1);
  }
  /// \return Effect `i` at the point `u`: its constant part when it is fixed.
  LAPLACE_HD double effect(const double* u, int i) const { return fixed != nullptr && fixed[i] ? shift[i] : u[i]; }
  /// \brief Writes in `b` what the law reads at the point `u`: the effects that are not fixed, less their constant part.
  LAPLACE_HD void law_argument(const double* u, double* b) const {
    for (int i = 0, a = 0; i < dim(); ++i)
      if (fixed == nullptr || !fixed[i]) b[a++] = u[i] - shift[i];
  }
};

/// \ingroup engine_break_point
/// \brief Writes in `eta` the `s.n_predictors` predictors of row `j` at the effects `u`.
LAPLACE_HD void break_point_predictors(const break_point_design& s, const double* u, int j, double* eta) {
  for (int r = 0; r < s.n_predictors; ++r) eta[r] = s.offset[j * s.n_predictors + r];
  for (int l = 0; l < s.n_effects; ++l)
    eta[s.effect_predictor == nullptr ? 0 : s.effect_predictor[l]] += s.x[j * s.n_effects + l] * s.effect(u, l);
  int b = s.n_effects;
  for (int m = 0; m < s.n_sets; ++m) {
    const break_point_set& t = s.sets[m];
    const int nd = t.block() - 1;
    for (int k = 0; k < t.n_break_points; ++k, b += nd + 1) {
      const double h = t.z[j] - u[b + nd];
      if (h > 0.0)
        eta[t.predictor] += t.kind == break_point_kind::jump ? s.effect(u, b)
                                                             : s.effect(u, b) * h + (nd == 2 ? s.effect(u, b + 1) : 0.0);
    }
  }
}

/// \ingroup engine_break_point
/// \return Whether the break-points of each set are in order, \f$\psi_1 \le \dots \le \psi_K\f$, at the effects `u`.
LAPLACE_HD bool break_point_in_order(const break_point_design& s, const double* u) {
  const double* b = u + s.n_effects;
  for (int m = 0; m < s.n_sets; b += s.sets[m].dim(), ++m) {
    const int w = s.sets[m].block();
    for (int k = 1; k < s.sets[m].n_break_points; ++k)
      if (!(b[(k + 1) * w - 1] >= b[k * w - 1])) return false;
  }
  return true;
}

namespace detail {

// Minus the log-density of the effects: the penalty, with its criterion term where it has one (a penalty written
// on the normal scores is the density of the scores; the term is the logarithm of the change of variables).
LAPLACE_BREAK_POINT_NO_EXEC_CHECK
template <class P>
LAPLACE_HD double break_point_minus_log_law(const P& law, const typename P::state_type& st, const double* b, double* w) {
  double v = law.value(st, b, w);
  if constexpr (requires { law.criterion_term(st, b, w); }) v += law.criterion_term(st, b, w);
  return v;
}

}  // namespace detail

/// \ingroup engine_break_point
/// \return Doubles of `work` needed by break_point_effects_log_density().
LAPLACE_BREAK_POINT_NO_EXEC_CHECK
template <class P>
LAPLACE_HD int break_point_effects_work_size(const break_point_design& s, const P& law) {
  return s.dim() + law.scratch_size() + s.n_predictors;
}

/**
 * \ingroup engine_break_point
 * \brief Log of the joint density of the rows and the effects of one subject.
 *
 * Minus infinity when the break-points are not in order.
 *
 * \param s Design of the subject.
 * \param rows Callable `double(int j, const double* eta, double* d)`: the log-density of row `j` at the predictors
 *   `eta`. When `d` is not null it receives the \f$R\f$ first derivatives, then the \f$R(R + 1)/2\f$ second ones,
 *   lower triangle by rows.
 * \param law A penalty: minus the log-density of the effects, `criterion_term()` included when it has one, at the
 *   current hyperparameters.
 * \param st State of `law` from `theta_state()`.
 * \param u Total effects, length `s.dim()`.
 * \param work Scratch, break_point_effects_work_size() doubles.
 */
LAPLACE_BREAK_POINT_NO_EXEC_CHECK
template <class Rows, class P>
LAPLACE_HD double break_point_effects_log_density(const break_point_design& s, const Rows& rows, const P& law,
                                                  const typename P::state_type& st, const double* u, double* work) {
  const double none = -distrib::distrib_infinity;
  if (!break_point_in_order(s, u)) return none;
  const int D = s.dim();
  double* eta = work + D + law.scratch_size();
  s.law_argument(u, work);
  double v = -detail::break_point_minus_log_law(law, st, work, work + D);
  if (!detail_weighted_points::finite(v)) return none;
  for (int j = 0; j < s.n_rows; ++j) {
    break_point_predictors(s, u, j, eta);
    v += rows(j, static_cast<const double*>(eta), static_cast<double*>(nullptr));
  }
  return detail_weighted_points::finite(v) ? v : none;
}

/**
 * \ingroup engine_break_point
 * \brief Value of break_point_points_log_density().
 */
struct break_point_points_result {
  /// Log-density of the rows of the subject.
  double log_density = 0.0;
  /// Effective share \f$(\sum w)^2 / (N \sum w^2)\f$ of the points.
  double effective_share = 0.0;
};

namespace detail {

// The terms of the average over the points, in W divided by the largest one, whose logarithm is `top`; their sum and
// the sum of their squares. `top` is minus infinity where every term is zero.
struct break_point_point_weights_result {
  double top = -distrib::distrib_infinity, sum = 0.0, squares = 0.0;
};
LAPLACE_BREAK_POINT_NO_EXEC_CHECK
template <class Rows, class P>
LAPLACE_HD break_point_point_weights_result break_point_point_weights(const break_point_design& s, const Rows& rows, const P& law,
                                                                      const typename P::state_type& st, int n_points,
                                                                      const double* u, const double* log_g, double* W,
                                                                      double* moved, double* work) {
  const double inf = distrib::distrib_infinity;
  break_point_point_weights_result o;
  for (int r = 0; r < n_points; ++r) {
    W[r] = break_point_effects_log_density(s, rows, law, st, s.at_point(u + static_cast<std::size_t>(r) * s.dim(), moved), work) - log_g[r];
    if (W[r] != W[r]) W[r] = -inf;
    if (W[r] > o.top) o.top = W[r];
  }
  if (!(o.top > -inf)) return o;
  for (int r = 0; r < n_points; ++r) {
    W[r] = Kokkos::exp(W[r] - o.top);
    o.sum += W[r];
    o.squares += W[r] * W[r];
  }
  return o;
}

}  // namespace detail

/// \ingroup engine_break_point
/// \return Doubles of `work` needed by break_point_points_log_density() and by break_point_points_moments().
LAPLACE_BREAK_POINT_NO_EXEC_CHECK
template <class P>
LAPLACE_HD std::size_t break_point_points_work_size(const break_point_design& s, const P& law, int n_points) {
  const int R = s.n_predictors;
  return static_cast<std::size_t>(n_points) +
         static_cast<std::size_t>(break_point_effects_work_size(s, law) + 6 * s.dim() + R + R * (R + 1) / 2);
}

/**
 * \ingroup engine_break_point
 * \brief Log-density of the rows of one subject from points held fixed, with its gradient.
 *
 * \f[
 *   \log \frac1N \sum_{r=1}^N \frac{p(y \mid u_r)\, p(u_r - m \mid \theta)}{g(u_r)},
 * \f]
 * with \f$m\f$ = `s.shift`. The points `u` do not move with the parameters, so the value is as smooth as the
 * density of the rows in the predictors and the law of the effects, whatever the kind of the break-points. The
 * derivatives are the averages of those of the two logarithms, with weights proportional to the terms of the sum.
 * An effect of `s.carried` is the exception: its points move with its constant part, so the law reads the same values
 * and the derivative in the constant part goes through the rows. The derivative through the law is the average of
 * numbers of the size of the inverse of the standard deviation of the effect, which nearly cancel, and its error grows
 * without bound as the effect stops varying; that through the rows has no such term. With a carried position the value
 * has a kink where a point crosses a row, and a step of the weight of one point where two positions change order; the
 * gradient has the average of these steps, from the weight of the points within `s.gap` of the edge. With `s.carry`
 * zero the points stay, and the differences of the gradient are the second derivatives of the integral, kinks
 * included, which break_point_points_log_density_second() gives exactly.
 *
 * The value is the integral over the ordered break-points; subtract the log-probability of the order, the same
 * function with `n_rows` 0, for a law restricted to it.
 *
 * \param s Design of the subject.
 * \param rows Log-density of a row, as in break_point_effects_log_density().
 * \param law Penalty of the effects.
 * \param st State of `law` from `theta_state()`.
 * \param n_points \f$N\f$.
 * \param u Total effects at the points, `n_points * s.dim()` doubles.
 * \param log_g Log of the density the points were drawn from, in the units of the effects.
 * \param d_offset Output, `n_rows` rows of `n_predictors` entries: derivative in `s.offset`. Null skips the gradient.
 * \param d_shift Output, length `s.dim()`: derivative in `s.shift` at fixed total effects, or, for an effect of
 *   `s.fixed` or `s.carried`, through the rows.
 * \param d_theta Output, length `law.theta_size()`.
 * \param work Scratch, break_point_points_work_size() doubles.
 */
LAPLACE_BREAK_POINT_NO_EXEC_CHECK
template <class Rows, class P>
LAPLACE_HD break_point_points_result break_point_points_log_density(
    const break_point_design& s, const Rows& rows, const P& law, const typename P::state_type& st, int n_points,
    const double* u, const double* log_g, double* d_offset, double* d_shift, double* d_theta, double* work) {
  const int D = s.dim(), R = s.n_predictors, T = law.theta_size();
  double* W = work;
  double* w1 = W + n_points;
  double* eta = w1 + D + law.scratch_size();
  double* der = eta + R;
  double* d = der + D;
  double* moved = d + R + R * (R + 1) / 2;
  const double inf = distrib::distrib_infinity;
  const auto [top, s1, s2] = detail::break_point_point_weights(s, rows, law, st, n_points, u, log_g, W, moved, w1);
  if (d_offset != nullptr) {
    for (int j = 0; j < s.n_rows * R; ++j) d_offset[j] = 0.0;
    for (int i = 0; i < D; ++i) d_shift[i] = 0.0;
    for (int i = 0; i < T; ++i) d_theta[i] = 0.0;
  }
  if (!(top > -inf)) return {-inf, 0.0};
  const break_point_points_result res{top + Kokkos::log(s1 / n_points), s1 * s1 / (n_points * s2)};
  if (d_offset == nullptr) return res;
  int idx[1] = {0};
  for (int r = 0; r < n_points; ++r) {
    const double w = W[r] / s1;
    if (!(w > 0.0)) continue;
    const double* ur = s.at_point(u + static_cast<std::size_t>(r) * D, moved);
    for (int j = 0; j < s.n_rows; ++j) {
      break_point_predictors(s, ur, j, eta);
      (void)rows(j, static_cast<const double*>(eta), d);
      for (int a = 0; a < R; ++a) d_offset[j * R + a] += w * d[a];
      if (s.fixed == nullptr && s.carried == nullptr) continue;
      for (int l = 0; l < s.n_effects; ++l)
        if (s.through_rows(l)) d_shift[l] += w * d[s.effect_predictor == nullptr ? 0 : s.effect_predictor[l]] * s.x[j * s.n_effects + l];
      for (int e = 0, q = s.n_effects; e < s.n_sets; ++e) {
        const break_point_set& c = s.sets[e];
        for (int k = 0; k < c.n_break_points; ++k, q += c.block()) {
          const double h = c.z[j] - ur[q + c.block() - 1];
          if (!(h > 0.0)) continue;
          if (s.through_rows(q)) d_shift[q] += w * d[c.predictor] * (c.kind == break_point_kind::jump ? 1.0 : h);
          if (c.block() == 3 && s.through_rows(q + 1)) d_shift[q + 1] += w * d[c.predictor];
          const int at = q + c.block() - 1;
          if (s.through_rows(at)) d_shift[at] -= w * d[c.predictor] * s.effect(ur, q);
        }
      }
    }
    if (s.carried != nullptr)  // the points that a move of a carried position puts out of order
      for (int e = 0, q = s.n_effects; e < s.n_sets; q += s.sets[e].dim(), ++e) {
        const int b = s.sets[e].block();
        for (int k = 1; k < s.sets[e].n_break_points; ++k) {
          const int hi = q + (k + 1) * b - 1, lo = hi - b;
          const double t = (ur[hi] - ur[lo]) / s.gap;
          if (!(t < 1.0)) continue;
          const double v = w * (4.0 - 6.0 * t) / s.gap;  // the density at the edge, with an error of order gap^2
          if (s.carried[hi]) d_shift[hi] += v;
          if (s.carried[lo]) d_shift[lo] -= v;
        }
      }
    s.law_argument(ur, w1);
    const auto add_shift = [&]() {
      for (int i = 0, a = 0; i < D; ++i)
        if (s.fixed == nullptr || !s.fixed[i]) {
          if (s.carried == nullptr || !s.carried[i]) d_shift[i] += w * der[a];
          ++a;
        }
    };
    if (law.template value_dbeta_dk<1, 0>(st, w1, idx, der, w1 + D)) add_shift();
    for (idx[0] = 0; idx[0] < T; ++idx[0])
      if (law.template value_dbeta_dk<0, 1>(st, w1, idx, der, w1 + D)) d_theta[idx[0]] -= w * der[0];
    if constexpr (requires { law.criterion_term(st, w1, w1 + D); }) {
      idx[0] = 0;
      if (law.template criterion_term_dbeta_dk<1, 0>(st, w1, idx, der, w1 + D)) add_shift();
      for (idx[0] = 0; idx[0] < T; ++idx[0])
        if (law.template criterion_term_dbeta_dk<0, 1>(st, w1, idx, der, w1 + D)) d_theta[idx[0]] -= w * der[0];
    }
  }
  return res;
}

/// \ingroup engine_break_point
/**
 * \ingroup engine_break_point
 * \brief Mean and covariance matrix of the effects of one subject given its rows, from the points of
 *        break_point_points_log_density().
 *
 * They are the averages over the points with the weights of the log-density, so the covariance matrix has no negative
 * eigenvalue but for rounding. The law given the rows is that of the ordered break-points: the probability of the order
 * divides both the joint density and that of the rows, and does not enter.
 *
 * \param s, rows, law, st, n_points, u, log_g As in break_point_points_log_density().
 * \param mean Output, length `s.dim()`: the mean of the total effects; an effect of `s.fixed` has its constant part.
 * \param covariance Output, lower triangle by rows, `s.dim() * (s.dim() + 1) / 2` doubles; zero for an effect of
 *   `s.fixed`. Both outputs are quiet NaN where no point has a positive weight.
 * \param work Scratch, break_point_points_work_size() doubles.
 * \return The log-density and the effective share, as break_point_points_log_density().
 */
LAPLACE_BREAK_POINT_NO_EXEC_CHECK
template <class Rows, class P>
LAPLACE_HD break_point_points_result break_point_points_moments(const break_point_design& s, const Rows& rows, const P& law,
                                                                const typename P::state_type& st, int n_points, const double* u,
                                                                const double* log_g, double* mean, double* covariance, double* work) {
  const int D = s.dim();
  double* W = work;
  double* moved = W + n_points;
  double* d = moved + D;
  const auto [top, s1, s2] = detail::break_point_point_weights(s, rows, law, st, n_points, u, log_g, W, moved, d);
  const bool some = s1 > 0.0;
  const double start = some ? 0.0 : Kokkos::Experimental::quiet_NaN_v<double>;
  for (int i = 0; i < D; ++i) mean[i] = start;
  for (int q = 0; q < D * (D + 1) / 2; ++q) covariance[q] = start;
  if (!some) return {-distrib::distrib_infinity, 0.0};
  for (int r = 0; r < n_points; ++r) {
    const double* ur = s.at_point(u + static_cast<std::size_t>(r) * D, moved);
    for (int i = 0; i < D; ++i) mean[i] += W[r] / s1 * ur[i];
  }
  for (int r = 0; r < n_points; ++r) {
    const double* ur = s.at_point(u + static_cast<std::size_t>(r) * D, moved);
    for (int i = 0; i < D; ++i) d[i] = s.fixed != nullptr && s.fixed[i] ? 0.0 : ur[i] - mean[i];
    for (int i = 0, q = 0; i < D; ++i)
      for (int j = 0; j <= i; ++j, ++q) covariance[q] += W[r] / s1 * d[i] * d[j];
  }
  for (int i = 0; i < D; ++i)
    if (s.fixed != nullptr && s.fixed[i]) mean[i] = s.shift[i];
  return {top + Kokkos::log(s1 / n_points), s1 * s1 / (n_points * s2)};
}

/// \brief Adds to `by_law` and `by_rows`, length `s.dim()`, the variances over the weighted points of one subject of the
///        derivatives in its effects of the log-density of the law and of the rows.
LAPLACE_BREAK_POINT_NO_EXEC_CHECK
template <class Rows, class P>
LAPLACE_HD void break_point_derivative_spread(const break_point_design& s, const Rows& rows, const P& law,
                                              const typename P::state_type& st, int n_points, const double* u,
                                              const double* log_g, double* by_law, double* by_rows, double* work) {
  const int D = s.dim(), R = s.n_predictors;
  double* W = work;
  double* w1 = W + n_points;
  double* eta = w1 + D + law.scratch_size();
  double* der = eta + R;
  double* d = der + D;
  double* sum = d + R + R * (R + 1) / 2;  // means and mean squares of both, and the derivative of the rows: 5 D
  double* dr = sum + 4 * D;
  const double s1 = detail::break_point_point_weights(s, rows, law, st, n_points, u, log_g, W, dr, w1).sum;
  if (!(s1 > 0.0)) return;
  for (int i = 0; i < 4 * D; ++i) sum[i] = 0.0;
  const int none[1] = {0};
  for (int r = 0; r < n_points; ++r) {
    const double w = W[r] / s1;
    if (!(w > 0.0)) continue;
    const double* ur = u + static_cast<std::size_t>(r) * D;
    for (int i = 0; i < D; ++i) dr[i] = 0.0;
    for (int j = 0; j < s.n_rows; ++j) {
      break_point_predictors(s, ur, j, eta);
      (void)rows(j, static_cast<const double*>(eta), d);
      for (int l = 0; l < s.n_effects; ++l)
        dr[l] += d[s.effect_predictor == nullptr ? 0 : s.effect_predictor[l]] * s.x[j * s.n_effects + l];
      for (int e = 0, q = s.n_effects; e < s.n_sets; ++e) {
        const break_point_set& c = s.sets[e];
        for (int k = 0; k < c.n_break_points; ++k, q += c.block()) {
          const double h = c.z[j] - ur[q + c.block() - 1];
          if (!(h > 0.0)) continue;
          dr[q] += d[c.predictor] * (c.kind == break_point_kind::jump ? 1.0 : h);
          if (c.block() == 3) dr[q + 1] += d[c.predictor];
          dr[q + c.block() - 1] -= d[c.predictor] * s.effect(ur, q);
        }
      }
    }
    for (int i = 0; i < D; ++i) sum[2 * D + i] += w * dr[i], sum[3 * D + i] += w * dr[i] * dr[i];
    s.law_argument(ur, w1);
    for (int i = 0; i < D; ++i) dr[i] = 0.0;
    const auto add = [&]() {
      for (int i = 0, a = 0; i < D; ++i)
        if (s.fixed == nullptr || !s.fixed[i]) dr[i] += der[a++];
    };
    if (law.template value_dbeta_dk<1, 0>(st, w1, none, der, w1 + D)) add();
    if constexpr (requires { law.criterion_term(st, w1, w1 + D); })
      if (law.template criterion_term_dbeta_dk<1, 0>(st, w1, none, der, w1 + D)) add();
    for (int i = 0; i < D; ++i) sum[i] += w * dr[i], sum[D + i] += w * dr[i] * dr[i];
  }
  for (int i = 0; i < D; ++i) {
    by_law[i] += sum[D + i] - sum[i] * sum[i];
    by_rows[i] += sum[3 * D + i] - sum[2 * D + i] * sum[2 * D + i];
  }
}

namespace detail {

// Effect i in its working coordinate x: exp(x) when positive, x otherwise.
LAPLACE_HD double break_point_effect(bool positive, double x) { return positive ? Kokkos::exp(x) : x; }

// Doubles used by break_point_conditional after those of break_point_effects_log_density().
LAPLACE_HD int break_point_conditional_work_size(const break_point_design& s) {
  const int D = s.dim(), R = s.n_predictors;
  return 5 * D + 2 * R * D + D * (D + 1) + 2 * R + R * (R + 1) / 2;
}

// The effects that are neither positions nor fixed, given the positions: the maximum of their density in the working
// coordinates by Newton steps, and the Cholesky factor of minus the second derivatives there.
template <class Rows, class P>
struct break_point_conditional {
  const break_point_design& s;
  const Rows& rows;
  const P& law;
  const typename P::state_type& st;
  const bool* positive;
  const double* centre;
  double* work;

  LAPLACE_HD int n_smooth() const {
    int m = s.dim() - s.n_positions();
    if (s.fixed != nullptr)
      for (int i = 0; i < s.dim(); ++i) m -= s.fixed[i] ? 1 : 0;
    return m;
  }
  LAPLACE_HD int smooth(int i) const {
    if (s.fixed == nullptr) return s.not_position(i);
    int a = 0;
    while (s.fixed[s.not_position(a)] || i-- > 0) ++a;
    return s.not_position(a);
  }
  LAPLACE_HD double jacobian(const double* x) const {
    double v = 0.0;
    for (int i = 0; i < n_smooth(); ++i)
      if (positive[smooth(i)]) v += x[i];
    return v;
  }
  LAPLACE_BREAK_POINT_NO_EXEC_CHECK
  LAPLACE_HD double density(const double* x, double* u) const {
    for (int i = 0; i < n_smooth(); ++i) u[smooth(i)] = break_point_effect(positive[smooth(i)], x[i]);
    return jacobian(x) + break_point_effects_log_density(s, rows, law, st, u, work);
  }

  // u holds the positions and receives the effects at the maximum; x and L (packed by rows) are outputs. Returns
  // the logarithm of the integral over the smooth effects, by the second-order expansion at the maximum.
  LAPLACE_BREAK_POINT_NO_EXEC_CHECK
  LAPLACE_HD double maximum(double* u, double* x, double* L) const {
    const int D = s.dim(), R = s.n_predictors, m = n_smooth();
    double* w1 = work + break_point_effects_work_size(s, law);
    double* g = w1 + D;
    double* der = g + D;
    double* step = der + D;
    double* xn = step + D;
    double* J = xn + D;  // derivatives of the predictors in the effects, R rows of D
    double* HJ = J + R * D;
    double* H = HJ + R * D;
    double* A = H + D * (D + 1) / 2;
    double* eta = A + D * (D + 1) / 2;
    double* d = eta + R;
    for (int i = 0; i < m; ++i) x[i] = centre[smooth(i)];
    double v = density(x, u);
    if (!detail_weighted_points::finite(v)) return -distrib::distrib_infinity;
    double ridge = 0.0;
    for (int it = 0; it < 40; ++it) {
      for (int i = 0; i < m; ++i) u[smooth(i)] = break_point_effect(positive[smooth(i)], x[i]);
      s.law_argument(u, w1);
      for (int i = 0; i < D; ++i) g[i] = 0.0;
      for (int i = 0; i < D * (D + 1) / 2; ++i) H[i] = 0.0;
      const auto free = [&](int i) { return s.fixed == nullptr || !s.fixed[i]; };
      const auto add_g = [&]() {
        for (int i = 0, a = 0; i < D; ++i)
          if (free(i)) g[i] += der[a++];
      };
      const int none[1] = {0};
      if (law.template value_dbeta_dk<2, 0>(st, w1, none, A, work))
        for (int i = 0, t = 0; i < D; ++i)
          for (int j = 0; free(i) && j <= i; ++j)
            if (free(j)) H[i * (i + 1) / 2 + j] = A[t++];
      if (law.template value_dbeta_dk<1, 0>(st, w1, none, der, work)) add_g();
      if constexpr (requires { law.criterion_term(st, w1, work); }) {
        if (law.template criterion_term_dbeta_dk<1, 0>(st, w1, none, der, work)) add_g();
        if (law.template criterion_term_dbeta_dk<2, 0>(st, w1, none, der, work))
          for (int i = 0, a = 0; i < D; ++i)
            if (free(i)) H[i * (i + 1) / 2 + i] += der[a++];
      }
      for (int j = 0; j < s.n_rows; ++j) {
        break_point_predictors(s, u, j, eta);
        (void)rows(j, static_cast<const double*>(eta), d);
        for (int t = 0; t < R * D; ++t) J[t] = 0.0;
        for (int l = 0; l < s.n_effects; ++l)
          J[(s.effect_predictor == nullptr ? 0 : s.effect_predictor[l]) * D + l] = s.x[j * s.n_effects + l];
        for (int e = 0, q = s.n_effects; e < s.n_sets; ++e) {  // the columns of the positions stay zero
          const break_point_set& c = s.sets[e];
          for (int k = 0; k < c.n_break_points; ++k, q += c.block()) {
            const double h = c.z[j] - u[q + c.block() - 1];
            if (!(h > 0.0)) continue;
            J[c.predictor * D + q] = c.kind == break_point_kind::jump ? 1.0 : h;
            if (c.block() == 3) J[c.predictor * D + q + 1] = 1.0;
          }
        }
        for (int a = 0; a < R; ++a)
          for (int i = 0; i < D; ++i) {
            double q = 0.0;
            for (int b = 0; b < R; ++b) q += d[R + (a > b ? a * (a + 1) / 2 + b : b * (b + 1) / 2 + a)] * J[b * D + i];
            HJ[a * D + i] = q;
          }
        for (int r = 0; r < R; ++r)
          for (int a = 0, t = 0; a < D; ++a) {
            g[a] -= d[r] * J[r * D + a];
            for (int b = 0; b <= a; ++b, ++t) H[t] -= J[r * D + a] * HJ[r * D + b];
          }
      }
      // To the working coordinates, smooth effects only.
      for (int a = 0, t = 0; a < m; ++a) {
        const int ia = smooth(a);
        const double ja = positive[ia] ? u[ia] : 1.0;
        for (int b = 0; b <= a; ++b, ++t) {
          const int ib = smooth(b);
          A[t] = H[ia * (ia + 1) / 2 + ib] * ja * (positive[ib] ? u[ib] : 1.0);
          if (a == b && positive[ia]) A[t] += g[ia] * u[ia];
        }
        step[a] = -(g[ia] * ja - (positive[ia] ? 1.0 : 0.0));
      }
      // A ridge is added while the matrix is not positive definite; the last factor is kept for the draws.
      for (;;) {
        for (int a = 0, t = 0; a < m; ++a)
          for (int b = 0; b <= a; ++b, ++t) L[t] = A[t] + (a == b ? ridge * (1.0 + Kokkos::abs(A[t])) : 0.0);
        if (detail_weighted_points::cholesky(L, m)) break;
        ridge = ridge > 0.0 ? 4.0 * ridge : 1e-3;
        if (!(ridge < 1e12)) return -distrib::distrib_infinity;
      }
      for (int a = 0; a < m; ++a) {
        for (int b = 0; b < a; ++b) step[a] -= L[a * (a + 1) / 2 + b] * step[b];
        step[a] /= L[a * (a + 1) / 2 + a];
      }
      double decrease = 0.0;
      for (int a = 0; a < m; ++a) decrease += step[a] * step[a];
      if (decrease < 1e-8) break;
      for (int a = m - 1; a >= 0; --a) {
        for (int b = a + 1; b < m; ++b) step[a] -= L[b * (b + 1) / 2 + a] * step[b];
        step[a] /= L[a * (a + 1) / 2 + a];
      }
      double t = 1.0, vn = v;
      bool moved = false;
      for (int h = 0; h < 30; ++h, t *= 0.5) {
        for (int a = 0; a < m; ++a) xn[a] = x[a] + t * step[a];
        vn = density(xn, u);
        if (vn > v) {
          moved = true;
          break;
        }
      }
      if (!moved) break;
      for (int a = 0; a < m; ++a) x[a] = xn[a];
      v = vn;
      ridge = ridge > 1e-3 ? 0.25 * ridge : 0.0;
    }
    double log_det = 0.0;
    for (int a = 0; a < m; ++a) log_det += Kokkos::log(L[a * (a + 1) / 2 + a]);
    return v - log_det + 0.5 * m * Kokkos::log(2.0 * Kokkos::numbers::pi);
  }
};

}  // namespace detail

/// \ingroup engine_break_point
/// \return Doubles of `work` needed by break_point_place_points().
LAPLACE_BREAK_POINT_NO_EXEC_CHECK
template <class P>
LAPLACE_HD std::size_t break_point_place_work_size(const break_point_design& s, const P& law,
                                                   const weighted_points_options& o) {
  const int D = s.dim(), K = s.n_positions();
  return weighted_points_fit_work_size(o, K) + static_cast<std::size_t>(weighted_points_component_size(K)) +
         static_cast<std::size_t>(break_point_effects_work_size(s, law) + 5 * D + D * (D + 1) / 2 +
                                  detail::break_point_conditional_work_size(s));
}

/**
 * \ingroup engine_break_point
 * \brief Chooses the points of one subject for break_point_points_log_density().
 *
 * The positions \f$\psi\f$ come from a mixture of Student t densities fitted by weighted_points_fit() to their
 * density given the rows, in which the other effects are integrated by a second-order expansion at their maximum
 * given \f$\psi\f$. At each point the other effects are drawn from a Student t centred at that maximum, with
 * the curvature found there. The expansion only decides where the points fall: `log_g` is the exact density of the
 * draws, so the value they give is not affected by it. A coordinate with `positive` true is drawn on the
 * logarithmic scale.
 *
 * \param s Design of the subject.
 * \param rows Log-density of a row, as in break_point_effects_log_density().
 * \param law Penalty of the effects, with derivatives of orders 1 and 2 in the effects.
 * \param st State of `law` from `theta_state()`.
 * \param positive Length `s.dim()`: whether the total effect is positive.
 * \param centre Length `s.dim()`, in the working coordinates: centre of the starting density of the positions, and
 *   first value of the search of the maximum for the other effects.
 * \param sd Length `s.dim()`, in the working coordinates: scales of the starting density of the positions, and of
 *   the draws of the other effects where the search of the maximum fails.
 * \param o Settings of the fit.
 * \param seed Seed of the draws.
 * \param n_warm Components already in `mixture`, from a fit at nearby parameters; 0 for none.
 * \param mixture weighted_points_mixture_capacity() components of dimension `s.n_positions()`.
 * \param n_points Number of points to draw.
 * \param u Output, `n_points * s.dim()` doubles.
 * \param log_g Output, length `n_points`.
 * \param work Scratch, break_point_place_work_size() doubles.
 */
LAPLACE_BREAK_POINT_NO_EXEC_CHECK
template <class Rows, class P>
LAPLACE_HD weighted_points_fit_result break_point_place_points(const break_point_design& s, const Rows& rows,
                                                               const P& law, const typename P::state_type& st,
                                                               const bool* positive, const double* centre,
                                                               const double* sd, const weighted_points_options& o,
                                                               std::uint64_t seed, int n_warm, double* mixture,
                                                               int n_points, double* u, double* log_g, double* work) {
  namespace d = detail_weighted_points;
  const int D = s.dim(), K = s.n_positions();
  double* start = work;
  double* cm = start + weighted_points_component_size(K);
  double* cs = cm + D;
  double* x = cs + D;
  double* ux = x + D;
  double* e = ux + D;
  double* L = e + D;
  double* cw = L + D * (D + 1) / 2;
  const detail::break_point_conditional<Rows, P> given{s, rows, law, st, positive, centre, cw};
  const int m = given.n_smooth();
  double* fit_work = cw + break_point_effects_work_size(s, law) + detail::break_point_conditional_work_size(s);
  for (int k = 0; k < K; ++k) {
    cm[k] = centre[s.position(k)];
    cs[k] = sd[s.position(k)];
  }
  weighted_points_start(K, cm, cs, o.dof, start);
  const auto positions = [&](const double* p, double* full) {
    double lj = 0.0;
    for (int k = 0; k < K; ++k) {
      const int i = s.position(k);
      full[i] = detail::break_point_effect(positive[i], p[k]);
      if (positive[i]) lj += p[k];
    }
    return lj;
  };
  const auto log_f = [&](const double* p) {
    const double lj = positions(p, ux);
    if (!break_point_in_order(s, ux)) return -distrib::distrib_infinity;
    return lj + given.maximum(ux, x, L);
  };
  const weighted_points_fit_result fit = weighted_points_fit(o, K, log_f, start, seed, n_warm, mixture, fit_work);
  // One recurrence for the K + 2 numbers of the positions and the m + 1 of the other effects: two of the same
  // dimension would be the same sequence, and the two parts of a point would not be independent.
  const double ratio = d::recurrence_ratio(K + m + 3), first = Kokkos::pow(ratio, K + 2);
  const double la = Kokkos::log(o.start_share), lb = Kokkos::log1p(-o.start_share);
  const double constant = math::lgamma(0.5 * (o.dof + m)) - math::lgamma(0.5 * o.dof) -
                          0.5 * m * Kokkos::log(o.dof * Kokkos::numbers::pi);
  for (int r = 0; r < n_points; ++r) {
    double* ur = u + static_cast<std::size_t>(r) * static_cast<std::size_t>(D);
    d::draw_point(start, mixture, fit.n_components, o.start_share, K, o.dof, seed + 1000, r, ratio, cm, e);
    const double l0 = d::component_log_density(start, K, o.dof, cm, e);
    double lg = fit.n_components == 0
                    ? l0
                    : d::log_add(la + l0, lb + d::sum_log_density(mixture, fit.n_components, K, o.dof, cm, e));
    lg -= positions(cm, ur);
    for (int i = 0; i < D; ++i)
      if (s.fixed != nullptr && s.fixed[i]) ur[i] = s.shift[i];
    // A point out of order has weight zero, but it is drawn like the others: a move of the points may put it in order.
    if (!d::finite(given.maximum(ur, x, L))) {  // no maximum found: drawn around `centre`, so that no mass is lost
      for (int a = 0, t = 0; a < m; ++a) {
        x[a] = centre[given.smooth(a)];
        for (int b = 0; b <= a; ++b, ++t) L[t] = a == b ? 1.0 / sd[given.smooth(a)] : 0.0;
      }
    }
    distrib::counter_uniform_source src{seed + 2000, 0};
    double step = first;
    const auto next = [&]() {
      step *= ratio;
      double q = distrib::open_unit_uniform(src) + static_cast<double>(r + 1) * step;
      q -= Kokkos::floor(q);
      return q < 0x1.0p-53 ? 0x1.0p-53 : (q > 1.0 - 0x1.0p-53 ? 1.0 - 0x1.0p-53 : q);
    };
    double r2 = 0.0, log_det = 0.0;
    for (int a = 0; a < m; ++a) e[a] = math::Phi_inv(next());
    const double scale = Kokkos::sqrt(0.5 * o.dof / math::gamma_p_inv(0.5 * o.dof, next()));
    for (int a = 0; a < m; ++a) {
      e[a] *= scale;
      r2 += e[a] * e[a];
      log_det += Kokkos::log(L[a * (a + 1) / 2 + a]);
    }
    for (int a = m - 1; a >= 0; --a) {
      for (int b = a + 1; b < m; ++b) e[a] -= L[b * (b + 1) / 2 + a] * e[b];
      e[a] /= L[a * (a + 1) / 2 + a];
    }
    for (int a = 0; a < m; ++a) {
      const int i = given.smooth(a);
      const double q = x[a] + e[a];
      ur[i] = detail::break_point_effect(positive[i], q);
      if (positive[i]) lg -= q;
    }
    log_g[r] = lg + constant + log_det - 0.5 * (o.dof + m) * Kokkos::log1p(r2 / o.dof);
  }
  return fit;
}

}  // namespace laplace::engine
