#pragma once

// Log-density of one subject with random break-points whose effects have any
// law, by weighted points held fixed, with its gradient (laplace::engine).

#include <laplace/core/config.hpp>
#include <laplace/engine/break_point_histories.hpp>
#include <laplace/engine/weighted_points.hpp>

#include <Kokkos_Core.hpp>

#include <cstddef>

namespace laplace::engine {

/**
 * \ingroup engine_break_point
 * \brief Rows and design of one subject with random break-points and effects of any law.
 *
 * The effects are \f$u = (b_1, \dots, b_q, \mathrm{block}_1, \dots, \mathrm{block}_K)\f$, block \f$k\f$ being
 * \f$(d_k, \psi_k)\f$ for `slope`, \f$(g_k, \psi_k)\f$ for `jump` and \f$(d_k, g_k, \psi_k)\f$ for
 * `slope_and_jump`. The predictor of row \f$j\f$ is
 * \f[
 *   \eta_j = o_j + \sum_{l} x_{jl} b_l + \sum_k d_k (z_j - \psi_k)_+ + \sum_k g_k 1(z_j > \psi_k).
 * \f]
 * The effects are totals: the constant part of each one is `shift`, and their law is that of \f$u - \f$ `shift`.
 *
 * \see break_point_kind, break_point_points_log_density()
 */
struct break_point_design {
  /// Kind of break-point effect.
  break_point_kind kind = break_point_kind::slope;
  /// Number of break-points \f$K\f$.
  int n_break_points = 0;
  /// Number \f$q\f$ of the other effects of the subject.
  int n_effects = 0;
  /// Number of rows.
  int n_rows = 0;
  /// Explanatory variable of the break-points, length `n_rows`, in any order.
  const double* z = nullptr;
  /// Design of the other effects, `n_rows` rows of `n_effects` entries.
  const double* x = nullptr;
  /// Part \f$o_j\f$ of the predictor that holds no effect of the subject, length `n_rows`.
  const double* offset = nullptr;
  /// Constant part of the effects, length dim().
  const double* shift = nullptr;

  /// \return The number of effects \f$q + (n_d + 1) K\f$.
  LAPLACE_HD int dim() const { return n_effects + (break_point_effect_count(kind) + 1) * n_break_points; }
};

/// \ingroup engine_break_point
/// \return Predictor of row `j` at the effects `u`.
LAPLACE_HD double break_point_predictor(const break_point_design& s, const double* u, int j) {
  double eta = s.offset[j];
  for (int l = 0; l < s.n_effects; ++l) eta += s.x[j * s.n_effects + l] * u[l];
  const int nd = break_point_effect_count(s.kind);
  const double* b = u + s.n_effects;
  for (int k = 0; k < s.n_break_points; ++k, b += nd + 1) {
    const double h = s.z[j] - b[nd];
    if (h > 0.0) {
      if (s.kind == break_point_kind::jump) eta += b[0];
      else eta += b[0] * h + (nd == 2 ? b[1] : 0.0);
    }
  }
  return eta;
}

/// \ingroup engine_break_point
/// \return Whether \f$\psi_1 \le \dots \le \psi_K\f$ at the effects `u`.
LAPLACE_HD bool break_point_in_order(const break_point_design& s, const double* u) {
  const int nd = break_point_effect_count(s.kind);
  const double* psi = u + s.n_effects + nd;
  for (int k = 1; k < s.n_break_points; ++k)
    if (!(psi[k * (nd + 1)] >= psi[(k - 1) * (nd + 1)])) return false;
  return true;
}

namespace detail {

// Minus the log-density of the effects: the penalty, with its criterion term where it has one (a penalty written
// on the normal scores is the density of the scores; the term is the logarithm of the change of variables).
template <class P>
LAPLACE_HD double break_point_minus_log_law(const P& law, const typename P::state_type& st, const double* b, double* w) {
  double v = law.value(st, b, w);
  if constexpr (requires { law.criterion_term(st, b, w); }) v += law.criterion_term(st, b, w);
  return v;
}

}  // namespace detail

/// \ingroup engine_break_point
/// \return Doubles of `work` needed by break_point_effects_log_density().
template <class P>
LAPLACE_HD int break_point_effects_work_size(const P& law) {
  return law.dim() + law.scratch_size();
}

/**
 * \ingroup engine_break_point
 * \brief Log of the joint density of the rows and the effects of one subject.
 *
 * Minus infinity when the break-points are not in order.
 *
 * \param s Design of the subject.
 * \param rows Callable `double(int j, double eta, double* d)`: the log-density of row `j` at the predictor `eta`,
 *   with its first and second derivatives in `eta` in `d[0]` and `d[1]` when `d` is not null.
 * \param law A penalty: minus the log-density of the effects, `criterion_term()` included when it has one, at the
 *   current hyperparameters.
 * \param st State of `law` from `theta_state()`.
 * \param u Total effects, length `s.dim()`.
 * \param work Scratch, break_point_effects_work_size() doubles.
 */
template <class Rows, class P>
LAPLACE_HD double break_point_effects_log_density(const break_point_design& s, const Rows& rows, const P& law,
                                                  const typename P::state_type& st, const double* u, double* work) {
  const double none = -distrib::distrib_infinity;
  if (!break_point_in_order(s, u)) return none;
  const int D = s.dim();
  for (int i = 0; i < D; ++i) work[i] = u[i] - s.shift[i];
  double v = -detail::break_point_minus_log_law(law, st, work, work + D);
  if (!detail_weighted_points::finite(v)) return none;
  for (int j = 0; j < s.n_rows; ++j) v += rows(j, break_point_predictor(s, u, j), static_cast<double*>(nullptr));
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

/// \ingroup engine_break_point
/// \return Doubles of `work` needed by break_point_points_log_density().
template <class P>
LAPLACE_HD std::size_t break_point_points_work_size(const break_point_design& s, const P& law, int n_points) {
  return static_cast<std::size_t>(n_points) + static_cast<std::size_t>(break_point_effects_work_size(law) + s.dim());
}

/**
 * \ingroup engine_break_point
 * \brief Log-density of the rows of one subject from points held fixed, with its gradient.
 *
 * \f[
 *   \log \frac1N \sum_{r=1}^N \frac{p(y \mid u_r)\, p(u_r - m \mid \theta)}{g(u_r)},
 * \f]
 * with \f$m\f$ = `s.shift`. The points `u` do not move with the parameters, so the value is as smooth as the
 * density of the rows in the predictor and the law of the effects, whatever the kind of the break-points. The
 * derivatives are the averages of those of the two logarithms, with weights proportional to the terms of the sum.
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
 * \param d_offset Output, length `n_rows`: derivative in the offset of each row. Null skips the gradient.
 * \param d_shift Output, length `s.dim()`: derivative in `s.shift` at fixed total effects.
 * \param d_theta Output, length `law.theta_size()`.
 * \param work Scratch, break_point_points_work_size() doubles.
 */
template <class Rows, class P>
LAPLACE_HD break_point_points_result break_point_points_log_density(
    const break_point_design& s, const Rows& rows, const P& law, const typename P::state_type& st, int n_points,
    const double* u, const double* log_g, double* d_offset, double* d_shift, double* d_theta, double* work) {
  const int D = s.dim(), T = law.theta_size();
  double* W = work;
  double* w1 = W + n_points;
  double* der = w1 + break_point_effects_work_size(law);
  const double inf = distrib::distrib_infinity;
  double top = -inf;
  for (int r = 0; r < n_points; ++r) {
    W[r] = break_point_effects_log_density(s, rows, law, st, u + static_cast<std::size_t>(r) * D, w1) - log_g[r];
    if (W[r] != W[r]) W[r] = -inf;
    if (W[r] > top) top = W[r];
  }
  if (d_offset != nullptr) {
    for (int j = 0; j < s.n_rows; ++j) d_offset[j] = 0.0;
    for (int i = 0; i < D; ++i) d_shift[i] = 0.0;
    for (int i = 0; i < T; ++i) d_theta[i] = 0.0;
  }
  if (!(top > -inf)) return {-inf, 0.0};
  double s1 = 0.0, s2 = 0.0;
  for (int r = 0; r < n_points; ++r) {
    W[r] = Kokkos::exp(W[r] - top);
    s1 += W[r];
    s2 += W[r] * W[r];
  }
  const break_point_points_result res{top + Kokkos::log(s1 / n_points), s1 * s1 / (n_points * s2)};
  if (d_offset == nullptr) return res;
  int idx[1] = {0};
  for (int r = 0; r < n_points; ++r) {
    const double w = W[r] / s1;
    if (!(w > 0.0)) continue;
    const double* ur = u + static_cast<std::size_t>(r) * D;
    for (int j = 0; j < s.n_rows; ++j) {
      double d[2] = {0.0, 0.0};
      (void)rows(j, break_point_predictor(s, ur, j), d);
      d_offset[j] += w * d[0];
    }
    for (int i = 0; i < D; ++i) w1[i] = ur[i] - s.shift[i];
    if (law.template value_dbeta_dk<1, 0>(st, w1, idx, der, w1 + D))
      for (int i = 0; i < D; ++i) d_shift[i] += w * der[i];
    for (idx[0] = 0; idx[0] < T; ++idx[0])
      if (law.template value_dbeta_dk<0, 1>(st, w1, idx, der, w1 + D)) d_theta[idx[0]] -= w * der[0];
    if constexpr (requires { law.criterion_term(st, w1, w1 + D); }) {
      idx[0] = 0;
      if (law.template criterion_term_dbeta_dk<1, 0>(st, w1, idx, der, w1 + D))
        for (int i = 0; i < D; ++i) d_shift[i] += w * der[i];
      for (idx[0] = 0; idx[0] < T; ++idx[0])
        if (law.template criterion_term_dbeta_dk<0, 1>(st, w1, idx, der, w1 + D)) d_theta[idx[0]] -= w * der[0];
    }
  }
  return res;
}

/**
 * \ingroup engine_break_point
 * \brief Doubles of `work` needed by break_point_place_points().
 */
template <class P>
LAPLACE_HD std::size_t break_point_place_work_size(const break_point_design& s, const P& law,
                                                   const weighted_points_options& o) {
  const int D = s.dim(), K = s.n_break_points;
  return weighted_points_fit_work_size(o, K) + static_cast<std::size_t>(weighted_points_component_size(K)) +
         static_cast<std::size_t>(break_point_effects_work_size(law) + 11 * D + 2 * D * (D + 1));
}

namespace detail {

// Effect i in its working coordinate x: exp(x) when positive, x otherwise.
LAPLACE_HD double break_point_effect(bool positive, double x) { return positive ? Kokkos::exp(x) : x; }

// The effects that are not positions, given the positions: the maximum of their density in the working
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

  LAPLACE_HD int block() const { return break_point_effect_count(s.kind) + 1; }
  LAPLACE_HD int n_smooth() const { return s.dim() - s.n_break_points; }
  LAPLACE_HD int position(int k) const { return s.n_effects + k * block() + block() - 1; }
  // Place in u of the smooth effect i.
  LAPLACE_HD int smooth(int i) const {
    return i < s.n_effects ? i : i + (i - s.n_effects) / (block() - 1);
  }
  LAPLACE_HD double jacobian(const double* x) const {
    double v = 0.0;
    for (int i = 0; i < n_smooth(); ++i)
      if (positive[smooth(i)]) v += x[i];
    return v;
  }
  LAPLACE_HD double density(const double* x, double* u) const {
    for (int i = 0; i < n_smooth(); ++i) u[smooth(i)] = break_point_effect(positive[smooth(i)], x[i]);
    return jacobian(x) + break_point_effects_log_density(s, rows, law, st, u, work);
  }

  // u holds the positions and receives the effects at the maximum; x and L (packed by rows) are outputs. Returns
  // the logarithm of the integral over the smooth effects, by the second-order expansion at the maximum.
  LAPLACE_HD double maximum(double* u, double* x, double* L) const {
    const int D = s.dim(), m = n_smooth();
    double* w1 = work + break_point_effects_work_size(law);
    double* g = w1 + D;
    double* der = g + D;
    double* row = der + D;
    double* step = row + D;
    double* xn = step + D;
    double* H = xn + D;
    double* A = H + D * (D + 1) / 2;
    for (int i = 0; i < m; ++i) x[i] = centre[smooth(i)];
    double v = density(x, u);
    if (!detail_weighted_points::finite(v)) return -distrib::distrib_infinity;
    double ridge = 0.0;
    for (int it = 0; it < 40; ++it) {
      for (int i = 0; i < m; ++i) u[smooth(i)] = break_point_effect(positive[smooth(i)], x[i]);
      for (int i = 0; i < D; ++i) {
        w1[i] = u[i] - s.shift[i];
        g[i] = 0.0;
      }
      const int none[1] = {0};
      if (!law.template value_dbeta_dk<2, 0>(st, w1, none, H, work))
        for (int i = 0; i < D * (D + 1) / 2; ++i) H[i] = 0.0;
      if (law.template value_dbeta_dk<1, 0>(st, w1, none, der, work))
        for (int i = 0; i < D; ++i) g[i] += der[i];
      if constexpr (requires { law.criterion_term(st, w1, work); }) {
        if (law.template criterion_term_dbeta_dk<1, 0>(st, w1, none, der, work))
          for (int i = 0; i < D; ++i) g[i] += der[i];
        if (law.template criterion_term_dbeta_dk<2, 0>(st, w1, none, der, work))
          for (int i = 0; i < D; ++i) H[i * (i + 1) / 2 + i] += der[i];
      }
      for (int j = 0; j < s.n_rows; ++j) {
        double d[2] = {0.0, 0.0};
        (void)rows(j, break_point_predictor(s, u, j), d);
        for (int l = 0; l < s.n_effects; ++l) row[l] = s.x[j * s.n_effects + l];
        for (int k = 0; k < s.n_break_points; ++k) {
          const int q = s.n_effects + k * block();
          const double h = s.z[j] - u[q + block() - 1];
          row[q] = h > 0.0 ? (s.kind == break_point_kind::jump ? 1.0 : h) : 0.0;
          if (block() == 3) row[q + 1] = h > 0.0 ? 1.0 : 0.0;
          row[q + block() - 1] = 0.0;
        }
        for (int a = 0, t = 0; a < D; ++a) {
          g[a] -= d[0] * row[a];
          for (int b = 0; b <= a; ++b, ++t) H[t] -= d[1] * row[a] * row[b];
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
 * \param mixture weighted_points_mixture_capacity() components of dimension \f$K\f$.
 * \param n_points Number of points to draw.
 * \param u Output, `n_points * s.dim()` doubles.
 * \param log_g Output, length `n_points`.
 * \param work Scratch, break_point_place_work_size() doubles.
 */
template <class Rows, class P>
LAPLACE_HD weighted_points_fit_result break_point_place_points(const break_point_design& s, const Rows& rows,
                                                               const P& law, const typename P::state_type& st,
                                                               const bool* positive, const double* centre,
                                                               const double* sd, const weighted_points_options& o,
                                                               std::uint64_t seed, int n_warm, double* mixture,
                                                               int n_points, double* u, double* log_g, double* work) {
  namespace d = detail_weighted_points;
  const int D = s.dim(), K = s.n_break_points, m = D - K;
  double* start = work;
  double* cm = start + weighted_points_component_size(K);
  double* cs = cm + D;
  double* x = cs + D;
  double* ux = x + D;
  double* e = ux + D;
  double* L = e + D;
  double* cw = L + D * (D + 1) / 2;
  const detail::break_point_conditional<Rows, P> given{s, rows, law, st, positive, centre, cw};
  double* fit_work = cw + break_point_effects_work_size(law) + 6 * D + D * (D + 1);
  for (int k = 0; k < K; ++k) {
    cm[k] = centre[given.position(k)];
    cs[k] = sd[given.position(k)];
  }
  weighted_points_start(K, cm, cs, o.dof, start);
  const auto positions = [&](const double* p, double* full) {
    double lj = 0.0;
    for (int k = 0; k < K; ++k) {
      const int i = given.position(k);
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
  const double ratio = d::recurrence_ratio(K + 2), inner = d::recurrence_ratio(m + 1);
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
    if (!break_point_in_order(s, ur)) {  // the point keeps its place in the sum, with weight zero
      for (int a = 0; a < m; ++a)
        ur[given.smooth(a)] = detail::break_point_effect(positive[given.smooth(a)], centre[given.smooth(a)]);
      log_g[r] = distrib::distrib_infinity;
      continue;
    }
    if (!d::finite(given.maximum(ur, x, L))) {  // no maximum found: drawn around `centre`, so that no mass is lost
      for (int a = 0, t = 0; a < m; ++a) {
        x[a] = centre[given.smooth(a)];
        for (int b = 0; b <= a; ++b, ++t) L[t] = a == b ? 1.0 / sd[given.smooth(a)] : 0.0;
      }
    }
    distrib::counter_uniform_source src{seed + 2000, 0};
    double step = 1.0;
    const auto next = [&]() {
      step *= inner;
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
