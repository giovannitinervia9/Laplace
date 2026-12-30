#pragma once

// Derivatives of the mean of the effects of one subject with random break-points
// by weighted points held fixed (laplace::engine).

#include <laplace/engine/break_point_weighted_points_second.hpp>

#include <cstddef>

namespace laplace::engine {

/// \ingroup engine_break_point
/// \return Doubles of `work` needed by break_point_points_mean_derivatives().
LAPLACE_BREAK_POINT_NO_EXEC_CHECK
template <class P>
LAPLACE_HD std::size_t break_point_points_mean_derivatives_work_size(const break_point_design& s, const P& law,
                                                                     int n_points, int n_directions) {
  const std::size_t D = static_cast<std::size_t>(s.dim());
  const std::size_t R = static_cast<std::size_t>(s.n_predictors);
  const std::size_t T = static_cast<std::size_t>(law.theta_size());
  const std::size_t m = static_cast<std::size_t>(n_directions);
  const std::size_t R2 = R * (R + 1) / 2;
  return static_cast<std::size_t>(n_points) + static_cast<std::size_t>(break_point_effects_work_size(s, law)) +
         2 * R + R2 + 5 * D + 1 + T + 2 * m;
}

/**
 * \ingroup engine_break_point
 * \brief Derivatives of the mean of the effects of one subject given its rows, less `s.shift`, from points held fixed.
 *
 * Computes the derivatives along the directions of `along` of the mean returned by break_point_points_moments() less
 * `s.shift`. The points `u` are held fixed, except that those of an effect of `s.carried` move with its constant part;
 * an effect of `s.fixed` has derivative zero. The formula holds for every law of the effects. As in
 * break_point_points_moments(), the probability of the order of the break-points does not enter.
 *
 * \param s Design of the subject.
 * \param rows Log-density of a row, as in break_point_points_log_density_second().
 * \param law Penalty of the effects, as in break_point_points_log_density_second().
 * \param st State of `law` from `theta_state()`.
 * \param n_points Number of points \f$N\f$.
 * \param u Total effects at the points, `n_points * s.dim()` doubles.
 * \param log_g Log of the density the points were drawn from, in the units of the effects.
 * \param along Directions along which the derivatives are taken; any of its three pointers may be null.
 * \param derivative Output, `s.dim()` rows of `along.n_directions` entries: derivative of effect `i` along direction `a`
 *   at `i * along.n_directions + a`. Quiet NaN when the log-density is minus infinity.
 * \param work Scratch, break_point_points_mean_derivatives_work_size() doubles.
 * \return Whether the log-density is finite.
 */
LAPLACE_BREAK_POINT_NO_EXEC_CHECK
template <class Rows, class P>
LAPLACE_HD bool break_point_points_mean_derivatives(const break_point_design& s, const Rows& rows, const P& law,
                                                    const typename P::state_type& st, int n_points, const double* u,
                                                    const double* log_g, const break_point_points_directions& along,
                                                    double* derivative, double* work) {
  const int Di = s.dim(), Ri = s.n_predictors, Ti = law.theta_size(), ni = s.n_rows, mi = along.n_directions;
  const std::size_t D = static_cast<std::size_t>(Di);
  const std::size_t R = static_cast<std::size_t>(Ri);
  const std::size_t T = static_cast<std::size_t>(Ti);
  const std::size_t n = static_cast<std::size_t>(ni);
  const std::size_t m = static_cast<std::size_t>(mi);
  const std::size_t R2 = R * (R + 1) / 2;
  const std::size_t effects_w = static_cast<std::size_t>(break_point_effects_work_size(s, law));

  double* W = work;
  double* w1 = W + static_cast<std::size_t>(n_points);
  double* eta = w1 + effects_w;
  double* d = eta + R;
  double* moved = d + R + R2;
  double* mean = moved + D;
  double* der = mean + D;
  double* phis = der + D + 1;
  double* z_val = phis + D;
  double* phit = z_val + D;
  double* phi = phit + T;
  double* phi0 = phi + m;

  const double inf = distrib::distrib_infinity;
  const auto [top, s1, s2] = detail::break_point_point_weights(s, rows, law, st, n_points, u, log_g, W, moved, w1);
  (void)s2;
  if (!(top > -inf)) {
    const double nan = Kokkos::Experimental::quiet_NaN_v<double>;
    for (std::size_t q = 0; q < D * m; ++q) derivative[q] = nan;
    return false;
  }

  for (int i = 0; i < Di; ++i) mean[i] = 0.0;
  for (int r = 0; r < n_points; ++r) {
    const double w = W[r] / s1;
    if (!(w > 0.0)) continue;
    const double* ur = s.at_point(u + static_cast<std::size_t>(r) * D, moved);
    for (int i = 0; i < Di; ++i) mean[i] += w * ur[i];
  }

  for (std::size_t q = 0; q < D * m; ++q) derivative[q] = 0.0;
  for (int a = 0; a < mi; ++a) phi0[a] = 0.0;
  const bool has_through = (s.fixed != nullptr || s.carried != nullptr);

  bool first_point = true;
  int idx1[1] = {0};
  for (int r = 0; r < n_points; ++r) {
    const double w = W[r] / s1;
    if (!(w > 0.0)) continue;
    const double* ur = s.at_point(u + static_cast<std::size_t>(r) * D, moved);

    for (int e = 0; e < Di; ++e) phis[e] = 0.0;
    for (int t = 0; t < Ti; ++t) phit[t] = 0.0;
    for (int a = 0; a < mi; ++a) phi[a] = 0.0;

    for (int j = 0; j < ni; ++j) {
      break_point_predictors(s, ur, j, eta);
      (void)rows(j, static_cast<const double*>(eta), d);

      if (along.offset != nullptr) {
        for (int a = 0; a < mi; ++a) {
          const double* off = along.offset + (static_cast<std::size_t>(a) * n + static_cast<std::size_t>(j)) * R;
          double acc = 0.0;
          for (int p = 0; p < Ri; ++p) acc += off[p] * d[p];
          phi[a] += acc;
        }
      }

      if (!has_through) continue;

      for (int e = 0; e < Di; ++e) z_val[e] = 0.0;
      for (int l = 0; l < s.n_effects; ++l)
        if (s.through_rows(l))
          z_val[l] = s.x[static_cast<std::size_t>(j) * static_cast<std::size_t>(s.n_effects) + static_cast<std::size_t>(l)];
      for (int e_set = 0, q = s.n_effects; e_set < s.n_sets; ++e_set) {
        const break_point_set& c = s.sets[e_set];
        for (int k = 0; k < c.n_break_points; ++k, q += c.block()) {
          const double h = c.z[j] - ur[q + c.block() - 1];
          if (!(h > 0.0)) continue;
          if (s.through_rows(q)) z_val[q] = (c.kind == break_point_kind::jump ? 1.0 : h);
          if (c.block() == 3 && s.through_rows(q + 1)) z_val[q + 1] = 1.0;
          const int at = q + c.block() - 1;
          if (s.through_rows(at)) z_val[at] = -s.effect(ur, q);
        }
      }

      for (int e = 0; e < Di; ++e) {
        if (!s.through_rows(e)) continue;
        const double ze = z_val[e];
        if (ze == 0.0) continue;
        const int pe = detail::break_point_effect_predictor(s, e);
        phis[e] += d[pe] * ze;
      }
    }

    if (s.carried != nullptr) {
      for (int e_set = 0, q = s.n_effects; e_set < s.n_sets; q += s.sets[e_set].dim(), ++e_set) {
        const int b = s.sets[e_set].block();
        for (int k = 1; k < s.sets[e_set].n_break_points; ++k) {
          const int hi = q + (k + 1) * b - 1, lo = hi - b;
          const double t = (ur[hi] - ur[lo]) / s.gap;
          if (!(t < 1.0)) continue;
          const double v = (4.0 - 6.0 * t) / s.gap;
          if (s.carried[hi]) phis[hi] += v;
          if (s.carried[lo]) phis[lo] -= v;
        }
      }
    }

    s.law_argument(ur, w1);
    const auto add_law_d1 = [&]() {
      for (int e = 0, a = 0; e < Di; ++e)
        if (s.fixed == nullptr || !s.fixed[e]) {
          if (s.carried == nullptr || !s.carried[e]) phis[e] += der[a];
          ++a;
        }
    };
    idx1[0] = 0;
    if (law.template value_dbeta_dk<1, 0>(st, w1, idx1, der, w1 + D)) add_law_d1();
    for (idx1[0] = 0; idx1[0] < Ti; ++idx1[0])
      if (law.template value_dbeta_dk<0, 1>(st, w1, idx1, der, w1 + D)) phit[idx1[0]] -= der[0];
    if constexpr (detail::break_point_has_criterion_term<P>) {
      idx1[0] = 0;
      if (law.template criterion_term_dbeta_dk<1, 0>(st, w1, idx1, der, w1 + D)) add_law_d1();
      for (idx1[0] = 0; idx1[0] < Ti; ++idx1[0])
        if (law.template criterion_term_dbeta_dk<0, 1>(st, w1, idx1, der, w1 + D)) phit[idx1[0]] -= der[0];
    }

    for (int a = 0; a < mi; ++a) {
      double pi = phi[a];
      if (along.theta != nullptr) {
        const double* th = along.theta + static_cast<std::size_t>(a) * T;
        for (int t = 0; t < Ti; ++t) pi += th[t] * phit[t];
      }
      if (along.shift != nullptr) {
        const double* sh = along.shift + static_cast<std::size_t>(a) * D;
        for (int e = 0; e < Di; ++e) pi += sh[e] * phis[e];
      }
      phi[a] = pi;
    }

    if (first_point) {
      for (int a = 0; a < mi; ++a) phi0[a] = phi[a];
      first_point = false;
    }
    for (int i = 0; i < Di; ++i) {
      if (s.fixed != nullptr && s.fixed[i]) continue;
      const double wd = w * (ur[i] - mean[i]);
      double* di = derivative + static_cast<std::size_t>(i) * m;
      for (int a = 0; a < mi; ++a) di[a] += wd * (phi[a] - phi0[a]);
    }
  }

  if (along.shift != nullptr) {
    for (int i = 0; i < Di; ++i) {
      if (s.fixed != nullptr && s.fixed[i]) continue;
      if (s.carried != nullptr && s.carried[i]) continue;
      double* di = derivative + static_cast<std::size_t>(i) * m;
      for (int a = 0; a < mi; ++a) di[a] -= along.shift[static_cast<std::size_t>(a) * D + static_cast<std::size_t>(i)];
    }
  }
  return true;
}

}  // namespace laplace::engine
