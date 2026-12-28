#pragma once

// Exact second derivatives of the log-density of one subject with random break-points
// by weighted points held fixed (laplace::engine).

#include <laplace/engine/break_point_weighted_points.hpp>

#include <cstddef>

namespace laplace::engine {

/**
 * \ingroup engine_break_point
 * \brief Directions along which break_point_points_log_density_second() differentiates.
 *
 * Each direction \f$i \in \{0, \dots, m - 1\}\f$ gives linear changes of `s.offset`, `s.shift` and the
 * hyperparameters \f$\theta\f$ of the law of the effects, laid out one direction after another. Any of the three
 * pointers may be null when that part does not change.
 *
 * \see break_point_design, break_point_points_log_density_second()
 */
struct break_point_points_directions {
  /// Number of directions \f$m\f$.
  int n_directions = 0;
  /// Changes of `s.offset`, `n_directions` blocks of `n_rows * n_predictors` entries.
  const double* offset = nullptr;
  /// Changes of `s.shift`, `n_directions` blocks of `s.dim()` entries.
  const double* shift = nullptr;
  /// Changes of the parameters of the law, `n_directions` blocks of `law.theta_size()` entries.
  const double* theta = nullptr;
};

namespace detail {

template <class P>
concept break_point_has_criterion_term = requires(const P& law, const typename P::state_type& st, const double* b, double* w) {
  law.criterion_term(st, b, w);
};

// Predictor that effect `e` enters, matching break_point_predictors().
LAPLACE_HD int break_point_effect_predictor(const break_point_design& s, int e) {
  if (e < s.n_effects) return s.effect_predictor == nullptr ? 0 : s.effect_predictor[e];
  int q = s.n_effects;
  for (int m = 0; m < s.n_sets; ++m) {
    const int d = s.sets[m].dim();
    if (e < q + d) return s.sets[m].predictor;
    q += d;
  }
  return 0;
}

}  // namespace detail

/// \ingroup engine_break_point
/// \return Doubles of `work` needed by break_point_points_log_density_second().
LAPLACE_BREAK_POINT_NO_EXEC_CHECK
template <class P>
LAPLACE_HD std::size_t break_point_points_second_work_size(const break_point_design& s, const P& law, int n_points,
                                                           int n_directions) {
  const std::size_t D = static_cast<std::size_t>(s.dim());
  const std::size_t R = static_cast<std::size_t>(s.n_predictors);
  const std::size_t T = static_cast<std::size_t>(law.theta_size());
  const std::size_t n = static_cast<std::size_t>(s.n_rows);
  const std::size_t m = static_cast<std::size_t>(n_directions);
  const std::size_t R2 = R * (R + 1) / 2;
  const std::size_t D2 = D * (D + 1) / 2;
  const std::size_t T2 = T * (T + 1) / 2;
  return static_cast<std::size_t>(n_points) + static_cast<std::size_t>(break_point_effects_work_size(s, law)) +
         2 * R + R2 + 5 * D + 1 + 2 * D2 + T + T2 + T * D + 6 * m + m * m + n * R2 + D * n * R + D * D;
}

/**
 * \ingroup engine_break_point
 * \brief Exact second derivatives of the log-density of one subject from points held fixed, along given directions.
 *
 * The points `u` do not move, and the value and the weights are those of break_point_points_log_density(). An effect
 * of `s.carried` has its first derivative through the rows and the other through the law, matching the differences of
 * that gradient with `s.carry` zero; the resulting matrix is symmetrized. Where the parameters of the caller move
 * \f$\theta\f$ in a curved way, the caller adds `d_theta` times their second derivatives.
 *
 * \param s Design of the subject.
 * \param rows Log-density of a row, as in break_point_effects_log_density().
 * \param law Penalty of the effects, with derivatives of orders 1 and 2 in the effects and in \f$\theta\f$.
 * \param st State of `law` from `theta_state()`.
 * \param n_points Number of points \f$N\f$.
 * \param u Total effects at the points, `n_points * s.dim()` doubles.
 * \param log_g Log of the density the points were drawn from, in the units of the effects.
 * \param along Directions along which the second derivatives are taken.
 * \param d_theta Output, length `law.theta_size()`: gradient in \f$\theta\f$, as in break_point_points_log_density().
 *   Zero when the log-density is minus infinity.
 * \param second Output, lower triangle by rows (`i >= j` at `i * (i + 1) / 2 + j`), length `m * (m + 1) / 2`. Quiet
 *   NaN when the log-density is minus infinity.
 * \param work Scratch, break_point_points_second_work_size() doubles.
 * \return The log-density and the effective share, as break_point_points_log_density().
 */
LAPLACE_BREAK_POINT_NO_EXEC_CHECK
template <class Rows, class P>
LAPLACE_HD break_point_points_result break_point_points_log_density_second(
    const break_point_design& s, const Rows& rows, const P& law, const typename P::state_type& st, int n_points,
    const double* u, const double* log_g, const break_point_points_directions& along,
    double* d_theta, double* second, double* work) {
  const int Di = s.dim(), Ri = s.n_predictors, Ti = law.theta_size(), ni = s.n_rows, mi = along.n_directions;
  const std::size_t D = static_cast<std::size_t>(Di);
  const std::size_t R = static_cast<std::size_t>(Ri);
  const std::size_t T = static_cast<std::size_t>(Ti);
  const std::size_t n = static_cast<std::size_t>(ni);
  const std::size_t m = static_cast<std::size_t>(mi);
  const std::size_t R2 = R * (R + 1) / 2;
  const std::size_t D2 = D * (D + 1) / 2;
  const std::size_t T2 = T * (T + 1) / 2;
  const std::size_t effects_w = static_cast<std::size_t>(break_point_effects_work_size(s, law));

  double* W = work;
  double* w1 = W + static_cast<std::size_t>(n_points);
  double* eta = w1 + effects_w;
  double* d = eta + R;
  double* moved = d + R + R2;
  double* der = moved + D;
  double* der2 = der + D + 1;
  double* phis = der2 + D2;
  double* qs = phis + D;
  double* z_val = qs + D;
  double* phit = z_val + D;
  double* phi = phit + T;
  double* qv = phi + m;
  double* phi0 = qv + m;
  double* q0 = phi0 + m;
  double* mean_phi = q0 + m;
  double* mean_q = mean_phi + m;
  double* M2 = mean_q + m;
  double* A = M2 + m * m;
  double* B = A + n * R2;
  double* C = B + D * n * R;
  double* Lbb = C + D * D;
  double* Lbt = Lbb + D2;
  double* Ltt = Lbt + T * D;

  const double inf = distrib::distrib_infinity;
  const auto [top, s1, s2] = detail::break_point_point_weights(s, rows, law, st, n_points, u, log_g, W, moved, w1);
  if (d_theta != nullptr)
    for (int t = 0; t < Ti; ++t) d_theta[t] = 0.0;
  if (!(top > -inf)) {
    const double nan = Kokkos::Experimental::quiet_NaN_v<double>;
    for (std::size_t q = 0; q < m * (m + 1) / 2; ++q) second[q] = nan;
    return {-inf, 0.0};
  }
  const break_point_points_result res{top + Kokkos::log(s1 / n_points), s1 * s1 / (n_points * s2)};

  int Li = 0;
  for (int e = 0; e < Di; ++e)
    if (s.fixed == nullptr || !s.fixed[e]) ++Li;
  const std::size_t L = static_cast<std::size_t>(Li);
  const std::size_t L2 = L * (L + 1) / 2;
  const bool has_through = (s.fixed != nullptr || s.carried != nullptr);

  for (std::size_t i = 0; i < m; ++i) {
    mean_phi[i] = 0.0;
    mean_q[i] = 0.0;
    phi0[i] = 0.0;
    q0[i] = 0.0;
  }
  for (std::size_t q = 0; q < m * m; ++q) M2[q] = 0.0;
  for (std::size_t q = 0; q < n * R2; ++q) A[q] = 0.0;
  if (has_through) {
    for (std::size_t q = 0; q < D * n * R; ++q) B[q] = 0.0;
    for (std::size_t q = 0; q < D * D; ++q) C[q] = 0.0;
  }
  for (std::size_t q = 0; q < L2; ++q) Lbb[q] = 0.0;
  for (std::size_t q = 0; q < T * L; ++q) Lbt[q] = 0.0;
  for (std::size_t q = 0; q < T2; ++q) Ltt[q] = 0.0;

  const auto D2_at = [&](int a, int b) {
    return d[Ri + (a >= b ? a * (a + 1) / 2 + b : b * (b + 1) / 2 + a)];
  };

  bool first_point = true;
  int idx1[1] = {0};
  for (int r = 0; r < n_points; ++r) {
    const double w = W[r] / s1;
    if (!(w > 0.0)) continue;
    const double* ur = s.at_point(u + static_cast<std::size_t>(r) * D, moved);

    for (int e = 0; e < Di; ++e) {
      phis[e] = 0.0;
      qs[e] = 0.0;
    }
    for (int t = 0; t < Ti; ++t) phit[t] = 0.0;
    for (int i = 0; i < mi; ++i) phi[i] = 0.0;

    for (int j = 0; j < ni; ++j) {
      break_point_predictors(s, ur, j, eta);
      (void)rows(j, static_cast<const double*>(eta), d);

      if (along.offset != nullptr) {
        for (int i = 0; i < mi; ++i) {
          const double* off = along.offset + (static_cast<std::size_t>(i) * n + static_cast<std::size_t>(j)) * R;
          double acc = 0.0;
          for (int a = 0; a < Ri; ++a) acc += off[a] * d[a];
          phi[i] += acc;
        }
      }

      double* Aj = A + static_cast<std::size_t>(j) * R2;
      for (std::size_t q = 0; q < R2; ++q) Aj[q] += w * d[R + q];

      if (!has_through) continue;

      for (int e = 0; e < Di; ++e) z_val[e] = 0.0;
      for (int l = 0; l < s.n_effects; ++l)
        if (s.through_rows(l)) z_val[l] = s.x[static_cast<std::size_t>(j) * static_cast<std::size_t>(s.n_effects) + static_cast<std::size_t>(l)];
      for (int e_set = 0, q = s.n_effects; e_set < s.n_sets; ++e_set) {
        const break_point_set& c = s.sets[e_set];
        for (int k = 0; k < c.n_break_points; ++k, q += c.block()) {
          const double h = c.z[j] - ur[q + c.block() - 1];
          if (!(h > 0.0)) continue;
          if (s.through_rows(q)) z_val[q] = (c.kind == break_point_kind::jump ? 1.0 : h);
          if (c.block() == 3 && s.through_rows(q + 1)) z_val[q + 1] = 1.0;
          const int at = q + c.block() - 1;
          if (s.through_rows(at)) z_val[at] = -s.effect(ur, q);
          if (s.carried != nullptr && s.carried[at] && s.fixed != nullptr && s.fixed[q])
            C[static_cast<std::size_t>(at) * D + static_cast<std::size_t>(q)] -= w * d[c.predictor];
        }
      }

      for (int e = 0; e < Di; ++e) {
        if (!s.through_rows(e)) continue;
        const double ze = z_val[e];
        if (ze == 0.0) continue;
        const int pe = detail::break_point_effect_predictor(s, e);
        phis[e] += d[pe] * ze;
        double* Bej = B + (static_cast<std::size_t>(e) * n + static_cast<std::size_t>(j)) * R;
        for (int a = 0; a < Ri; ++a) Bej[a] += w * D2_at(a, pe) * ze;
        if (s.fixed != nullptr) {
          for (int f = 0; f < Di; ++f) {
            if (!s.fixed[f]) continue;
            const double zf = z_val[f];
            if (zf == 0.0) continue;
            const int pf = detail::break_point_effect_predictor(s, f);
            C[static_cast<std::size_t>(e) * D + static_cast<std::size_t>(f)] += w * ze * D2_at(pe, pf) * zf;
          }
        }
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

    if (s.fixed != nullptr)
      for (int e = 0; e < Di; ++e)
        if (s.fixed[e]) qs[e] = phis[e];

    s.law_argument(ur, w1);
    const auto add_law_d1 = [&]() {
      for (int e = 0, a = 0; e < Di; ++e)
        if (s.fixed == nullptr || !s.fixed[e]) {
          if (s.carried == nullptr || !s.carried[e]) phis[e] += der[a];
          qs[e] += der[a];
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

    for (int i = 0; i < mi; ++i) {
      double base = phi[i];
      if (along.theta != nullptr) {
        const double* th = along.theta + static_cast<std::size_t>(i) * T;
        for (int t = 0; t < Ti; ++t) base += th[t] * phit[t];
      }
      double pi = base, qi = base;
      if (along.shift != nullptr) {
        const double* sh = along.shift + static_cast<std::size_t>(i) * D;
        for (int e = 0; e < Di; ++e) {
          pi += sh[e] * phis[e];
          qi += sh[e] * qs[e];
        }
      }
      phi[i] = pi;
      qv[i] = qi;
    }

    if (first_point) {
      for (int i = 0; i < mi; ++i) {
        phi0[i] = phi[i];
        q0[i] = qv[i];
      }
      first_point = false;
    }
    for (int i = 0; i < mi; ++i) {
      const double dp = phi[i] - phi0[i];
      const double dq = qv[i] - q0[i];
      phi[i] = dp;
      qv[i] = dq;
      mean_phi[i] += w * dp;
      mean_q[i] += w * dq;
    }
    if (d_theta != nullptr)
      for (int t = 0; t < Ti; ++t) d_theta[t] += w * phit[t];
    for (int i = 0; i < mi; ++i) {
      const double wdp = w * phi[i];
      double* M2i = M2 + static_cast<std::size_t>(i) * m;
      for (int k = 0; k < mi; ++k) M2i[k] += wdp * qv[k];
    }

    idx1[0] = 0;
    if (law.template value_dbeta_dk<2, 0>(st, w1, idx1, der2, w1 + D))
      for (std::size_t q = 0; q < L2; ++q) Lbb[q] += w * der2[q];
    for (int t = 0; t < Ti; ++t) {
      idx1[0] = t;
      if (law.template value_dbeta_dk<1, 1>(st, w1, idx1, der, w1 + D)) {
        double* Lbt_t = Lbt + static_cast<std::size_t>(t) * L;
        for (int a = 0; a < Li; ++a) Lbt_t[a] += w * der[a];
      }
    }
    for (int t = 0; t < Ti; ++t)
      for (int v = 0; v <= t; ++v) {
        int idx2[2] = {v, t};
        if (law.template value_dbeta_dk<0, 2>(st, w1, idx2, der, w1 + D)) Ltt[t * (t + 1) / 2 + v] += w * der[0];
      }
    if constexpr (detail::break_point_has_criterion_term<P>) {
      idx1[0] = 0;
      if (law.template criterion_term_dbeta_dk<2, 0>(st, w1, idx1, der, w1 + D))
        for (int a = 0; a < Li; ++a) Lbb[a * (a + 1) / 2 + a] += w * der[a];
      for (int t = 0; t < Ti; ++t) {
        idx1[0] = t;
        if (law.template criterion_term_dbeta_dk<1, 1>(st, w1, idx1, der, w1 + D)) {
          double* Lbt_t = Lbt + static_cast<std::size_t>(t) * L;
          for (int a = 0; a < Li; ++a) Lbt_t[a] += w * der[a];
        }
      }
      for (int t = 0; t < Ti; ++t)
        for (int v = 0; v <= t; ++v) {
          int idx2[2] = {v, t};
          if (law.template criterion_term_dbeta_dk<0, 2>(st, w1, idx2, der, w1 + D)) Ltt[t * (t + 1) / 2 + v] += w * der[0];
        }
    }
  }

  const auto eval_K = [&](int i, int k) {
    double S = 0.0;
    if (along.offset != nullptr) {
      for (int j = 0; j < ni; ++j) {
        const double* off_i = along.offset + (static_cast<std::size_t>(i) * n + static_cast<std::size_t>(j)) * R;
        const double* off_k = along.offset + (static_cast<std::size_t>(k) * n + static_cast<std::size_t>(j)) * R;
        const double* Aj = A + static_cast<std::size_t>(j) * R2;
        for (int a = 0; a < Ri; ++a)
          for (int b = 0; b < Ri; ++b)
            S += off_i[a] * Aj[a >= b ? a * (a + 1) / 2 + b : b * (b + 1) / 2 + a] * off_k[b];
      }
    }
    if (has_through && along.shift != nullptr && along.offset != nullptr) {
      const double* sh_i = along.shift + static_cast<std::size_t>(i) * D;
      for (int e = 0; e < Di; ++e) {
        if (!s.through_rows(e)) continue;
        const double si = sh_i[e];
        if (si == 0.0) continue;
        for (int j = 0; j < ni; ++j) {
          const double* Bej = B + (static_cast<std::size_t>(e) * n + static_cast<std::size_t>(j)) * R;
          const double* off_k = along.offset + (static_cast<std::size_t>(k) * n + static_cast<std::size_t>(j)) * R;
          double dot = 0.0;
          for (int a = 0; a < Ri; ++a) dot += Bej[a] * off_k[a];
          S += si * dot;
        }
      }
    }
    if (s.fixed != nullptr && along.shift != nullptr && along.offset != nullptr) {
      const double* sh_k = along.shift + static_cast<std::size_t>(k) * D;
      for (int f = 0; f < Di; ++f) {
        if (!s.fixed[f]) continue;
        const double sk = sh_k[f];
        if (sk == 0.0) continue;
        for (int j = 0; j < ni; ++j) {
          const double* Bfj = B + (static_cast<std::size_t>(f) * n + static_cast<std::size_t>(j)) * R;
          const double* off_i = along.offset + (static_cast<std::size_t>(i) * n + static_cast<std::size_t>(j)) * R;
          double dot = 0.0;
          for (int a = 0; a < Ri; ++a) dot += Bfj[a] * off_i[a];
          S += sk * dot;
        }
      }
    }
    if (s.fixed != nullptr && along.shift != nullptr) {
      const double* sh_i = along.shift + static_cast<std::size_t>(i) * D;
      const double* sh_k = along.shift + static_cast<std::size_t>(k) * D;
      for (int e = 0; e < Di; ++e) {
        if (!s.through_rows(e)) continue;
        const double si = sh_i[e];
        if (si == 0.0) continue;
        for (int f = 0; f < Di; ++f) {
          if (!s.fixed[f]) continue;
          S += si * C[static_cast<std::size_t>(e) * D + static_cast<std::size_t>(f)] * sh_k[f];
        }
      }
    }
    if (along.shift != nullptr) {
      const double* sh_i = along.shift + static_cast<std::size_t>(i) * D;
      const double* sh_k = along.shift + static_cast<std::size_t>(k) * D;
      for (int e = 0, ae = 0; e < Di; ++e) {
        if (s.fixed != nullptr && s.fixed[e]) continue;
        if (s.carried == nullptr || !s.carried[e]) {
          const double si = sh_i[e];
          if (si != 0.0) {
            for (int f = 0, af = 0; f < Di; ++f) {
              if (s.fixed != nullptr && s.fixed[f]) continue;
              const double v = Lbb[ae >= af ? ae * (ae + 1) / 2 + af : af * (af + 1) / 2 + ae];
              S -= si * v * sh_k[f];
              ++af;
            }
          }
        }
        ++ae;
      }
    }
    if (along.shift != nullptr && along.theta != nullptr) {
      const double* sh_i = along.shift + static_cast<std::size_t>(i) * D;
      const double* th_k = along.theta + static_cast<std::size_t>(k) * T;
      for (int e = 0, ae = 0; e < Di; ++e) {
        if (s.fixed != nullptr && s.fixed[e]) continue;
        if (s.carried == nullptr || !s.carried[e]) {
          const double si = sh_i[e];
          if (si != 0.0)
            for (int t = 0; t < Ti; ++t) S += si * Lbt[static_cast<std::size_t>(t) * L + static_cast<std::size_t>(ae)] * th_k[t];
        }
        ++ae;
      }
      const double* th_i = along.theta + static_cast<std::size_t>(i) * T;
      const double* sh_k = along.shift + static_cast<std::size_t>(k) * D;
      for (int f = 0, af = 0; f < Di; ++f) {
        if (s.fixed != nullptr && s.fixed[f]) continue;
        const double sk = sh_k[f];
        if (sk != 0.0)
          for (int t = 0; t < Ti; ++t) S += th_i[t] * Lbt[static_cast<std::size_t>(t) * L + static_cast<std::size_t>(af)] * sk;
        ++af;
      }
    }
    if (along.theta != nullptr) {
      const double* th_i = along.theta + static_cast<std::size_t>(i) * T;
      const double* th_k = along.theta + static_cast<std::size_t>(k) * T;
      for (int t = 0; t < Ti; ++t)
        for (int v = 0; v < Ti; ++v)
          S -= th_i[t] * Ltt[t >= v ? t * (t + 1) / 2 + v : v * (v + 1) / 2 + t] * th_k[v];
    }
    return M2[static_cast<std::size_t>(i) * m + static_cast<std::size_t>(k)] - mean_phi[i] * mean_q[k] + S;
  };

  for (int i = 0; i < mi; ++i) {
    for (int k = 0; k < i; ++k) second[i * (i + 1) / 2 + k] = 0.5 * (eval_K(i, k) + eval_K(k, i));
    second[i * (i + 1) / 2 + i] = eval_K(i, i);
  }
  return res;
}

}  // namespace laplace::engine
