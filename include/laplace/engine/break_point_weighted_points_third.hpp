#pragma once

// Exact third derivatives of the log-density of one subject with random break-points
// by weighted points held fixed, contracted twice along given directions (laplace::engine).

#include <laplace/engine/break_point_weighted_points_second.hpp>

#include <cstddef>

namespace laplace::engine {

/// \ingroup engine_break_point
/// \return Doubles of `work` needed by break_point_points_log_density_third().
LAPLACE_BREAK_POINT_NO_EXEC_CHECK
template <class P>
LAPLACE_HD std::size_t break_point_points_third_work_size(const break_point_design& s, const P& law, int n_points,
                                                          int n_directions) {
  const int Di = s.dim();
  std::size_t L = 0;
  for (int e = 0; e < Di; ++e)
    if (s.fixed == nullptr || !s.fixed[e]) ++L;
  const std::size_t N = static_cast<std::size_t>(n_points);
  const std::size_t D = static_cast<std::size_t>(Di);
  const std::size_t R = static_cast<std::size_t>(s.n_predictors);
  const std::size_t p = static_cast<std::size_t>(n_directions);
  const std::size_t R2 = R * (R + 1) / 2;
  const std::size_t L2 = L * (L + 1) / 2;
  const std::size_t L3 = L * (L + 1) * (L + 2) / 6;
  return N * (2 * p + 2) + static_cast<std::size_t>(break_point_effects_work_size(s, law)) +
         6 * R + R2 + R * R + R * R * R + 2 * D + 3 * L + 2 + 2 * L2 + 2 * L3 + 4 * p;
}

namespace detail {

// Derivative <J, K> of minus the log-density of the law, its criterion term included, packed as value_dbeta_dk() packs
// it; `extra` has L + 1 doubles. False, and `out` not to be read, where it is zero.
LAPLACE_BREAK_POINT_NO_EXEC_CHECK
template <int J, int K, class P>
LAPLACE_HD bool break_point_law_derivative(const P& law, const typename P::state_type& st, const double* b, const int* idx,
                                           int L, double* out, double* extra, double* w) {
  bool any = law.template value_dbeta_dk<J, K>(st, b, idx, out, w);
  if constexpr (break_point_has_criterion_term<P>) {
    if (law.template criterion_term_dbeta_dk<J, K>(st, b, idx, extra, w)) {
      const auto tuples = [](int l) { return l < 1 ? 0 : distrib::sym_tensor_size(l, J); };  // sorted J-tuples of l
      if (!any)
        for (int q = 0; q < (J == 0 ? 1 : tuples(L)); ++q) out[q] = 0.0;
      if (J == 0) out[0] += extra[0];
      for (int a = 0; a < (J == 0 ? 0 : L); ++a) out[J == 1 ? a : J == 2 ? tuples(a) + a : tuples(L) - tuples(L - a)] += extra[a];
      any = true;
    }
  }
  return any;
}

}  // namespace detail

/**
 * \ingroup engine_break_point
 * \brief Exact derivatives of the trace of the second derivatives along given directions, from points held fixed.
 *
 * Differentiates \f$\sum_{k=0}^{p-1} K_{kk}\f$ in `s.offset`, `s.shift` and the parameters \f$\theta\f$ of the law,
 * where \f$K_{kk}\f$ is the second derivative along direction \f$k\f$ given by
 * break_point_points_log_density_second(), with the points `u` held fixed. `along.theta` is not read: each direction
 * moves only `s.offset` and `s.shift`.
 *
 * \param s Design of the subject.
 * \param rows Log-density of a row, with `operator()(j, eta, d)` as in break_point_effects_log_density() and
 *   `third(j, eta, d, d3)` writing `d` as `operator()` does and the dense \f$R \times R \times R\f$ third derivatives
 *   into `d3`.
 * \param law Penalty of the effects, with `value_dbeta_dk` up to orders `<3, 0>` (packed sorted tuples
 *   \f$i \le j \le l\f$ in lexicographic order) and `<2, 1>` (packed lower triangle by rows), and, where it has a
 *   criterion term, `criterion_term_dbeta_dk` up to the same orders.
 * \param st State of `law` from `theta_state()`.
 * \param n_points Number of points \f$N\f$.
 * \param u Total effects at the points, `n_points * s.dim()` doubles.
 * \param log_g Log of the density the points were drawn from, in the units of the effects.
 * \param along Directions along which the second derivatives are contracted; only `offset` and `shift` are read.
 * \param d_offset Output, `n_rows * n_predictors` doubles: derivative in `s.offset`. Quiet NaN when the log-density
 *   is minus infinity.
 * \param d_shift Output, length `s.dim()`: derivative in `s.shift`. Quiet NaN when the log-density is minus infinity.
 * \param d_theta Output, length `law.theta_size()`: derivative in \f$\theta\f$. Quiet NaN when the log-density is
 *   minus infinity.
 * \param work Scratch, break_point_points_third_work_size() doubles.
 * \return The log-density and the effective share, as break_point_points_log_density().
 */
LAPLACE_BREAK_POINT_NO_EXEC_CHECK
template <class Rows, class P>
LAPLACE_HD break_point_points_result break_point_points_log_density_third(
    const break_point_design& s, const Rows& rows, const P& law, const typename P::state_type& st, int n_points,
    const double* u, const double* log_g, const break_point_points_directions& along,
    double* d_offset, double* d_shift, double* d_theta, double* work) {
  const int Di = s.dim(), Ri = s.n_predictors, Ti = law.theta_size(), ni = s.n_rows, pi = along.n_directions;
  int Li = 0;
  for (int e = 0; e < Di; ++e)
    if (s.fixed == nullptr || !s.fixed[e]) ++Li;
  const std::size_t N = static_cast<std::size_t>(n_points);
  const std::size_t D = static_cast<std::size_t>(Di);
  const std::size_t R = static_cast<std::size_t>(Ri);
  const std::size_t T = static_cast<std::size_t>(Ti);
  const std::size_t n = static_cast<std::size_t>(ni);
  const std::size_t p = static_cast<std::size_t>(pi);
  const std::size_t L = static_cast<std::size_t>(Li);
  const std::size_t R2 = R * (R + 1) / 2;
  const std::size_t L2 = L * (L + 1) / 2;
  const std::size_t L3 = L * (L + 1) * (L + 2) / 6;
  const std::size_t effects_w = static_cast<std::size_t>(break_point_effects_work_size(s, law));

  double* W = work;
  double* w1 = W + N;
  double* eta = w1 + effects_w;
  double* d = eta + R;
  double* d3 = d + R + R2;
  double* vk = d3 + R * R * R;
  double* yk = vk + R;
  double* u_vec = yk + R;
  double* Gj = u_vec + R;
  double* vy = Gj + R;
  double* moved = vy + R * R;
  double* z_val = moved + D;
  double* der = z_val + D;
  double* der2 = der + L + 1;
  double* der3 = der2 + L2;
  double* Tbbb = der3 + L3;
  double* Q = Tbbb + L3;
  double* mvec = Q + L2;
  double* bk = mvec + L;
  double* phi_store = bk + L + 1;
  double* q_store = phi_store + N * p;
  double* c_store = q_store + N * p;
  double* phi0 = c_store + N;
  double* q0 = phi0 + p;
  double* mean_phi = q0 + p;
  double* mean_q = mean_phi + p;

  const double inf = distrib::distrib_infinity;
  const auto [top, s1, s2] = detail::break_point_point_weights(s, rows, law, st, n_points, u, log_g, W, moved, w1);
  if (!(top > -inf)) {
    const double nan = Kokkos::Experimental::quiet_NaN_v<double>;
    if (d_offset != nullptr)
      for (std::size_t q = 0; q < n * R; ++q) d_offset[q] = nan;
    if (d_shift != nullptr)
      for (std::size_t q = 0; q < D; ++q) d_shift[q] = nan;
    if (d_theta != nullptr)
      for (std::size_t q = 0; q < T; ++q) d_theta[q] = nan;
    return {-inf, 0.0};
  }
  const break_point_points_result res{top + Kokkos::log(s1 / n_points), s1 * s1 / (n_points * s2)};
  if (d_offset != nullptr)
    for (std::size_t q = 0; q < n * R; ++q) d_offset[q] = 0.0;
  if (d_shift != nullptr)
    for (std::size_t q = 0; q < D; ++q) d_shift[q] = 0.0;
  if (d_theta != nullptr)
    for (std::size_t q = 0; q < T; ++q) d_theta[q] = 0.0;
  if (pi == 0) return res;

  const bool has_through = (s.fixed != nullptr || s.carried != nullptr);

  const auto D2_at = [&](int a, int b) {
    const std::size_t ia = static_cast<std::size_t>(a);
    const std::size_t ib = static_cast<std::size_t>(b);
    return d[R + (ia >= ib ? ia * (ia + 1) / 2 + ib : ib * (ib + 1) / 2 + ia)];
  };
  const auto Q_at = [&](int a, int b) {
    const std::size_t ia = static_cast<std::size_t>(a);
    const std::size_t ib = static_cast<std::size_t>(b);
    return Q[ia >= ib ? ia * (ia + 1) / 2 + ib : ib * (ib + 1) / 2 + ia];
  };
  const auto fill_z_val = [&](const double* ur, int j) {
    for (int e = 0; e < Di; ++e) z_val[e] = 0.0;
    for (int l = 0; l < s.n_effects; ++l)
      if (s.through_rows(l))
        z_val[l] = s.x[static_cast<std::size_t>(j) * static_cast<std::size_t>(s.n_effects) + static_cast<std::size_t>(l)];
    for (int e_set = 0, q = s.n_effects; e_set < s.n_sets; ++e_set) {
      const break_point_set& c = s.sets[e_set];
      for (int k_bp = 0; k_bp < c.n_break_points; ++k_bp, q += c.block()) {
        const double h = c.z[j] - ur[q + c.block() - 1];
        if (!(h > 0.0)) continue;
        if (s.through_rows(q)) z_val[q] = (c.kind == break_point_kind::jump ? 1.0 : h);
        if (c.block() == 3 && s.through_rows(q + 1)) z_val[q + 1] = 1.0;
        const int at = q + c.block() - 1;
        if (s.through_rows(at)) z_val[at] = -s.effect(ur, q);
      }
    }
  };
  const auto fill_vy_dir = [&](int k, int j) {
    if (along.offset != nullptr) {
      const double* off = along.offset + (static_cast<std::size_t>(k) * n + static_cast<std::size_t>(j)) * R;
      for (int a = 0; a < Ri; ++a) {
        vk[a] = off[a];
        yk[a] = off[a];
      }
    } else {
      for (int a = 0; a < Ri; ++a) {
        vk[a] = 0.0;
        yk[a] = 0.0;
      }
    }
    if (has_through && along.shift != nullptr) {
      const double* sh_k = along.shift + static_cast<std::size_t>(k) * D;
      for (int e = 0; e < Di; ++e) {
        if (!s.through_rows(e)) continue;
        const double ze = z_val[e];
        if (ze == 0.0) continue;
        const double term = sh_k[e] * ze;
        if (term == 0.0) continue;
        const int pe = detail::break_point_effect_predictor(s, e);
        vk[pe] += term;
        if (s.fixed != nullptr && s.fixed[e]) yk[pe] += term;
      }
    }
  };

  for (std::size_t q = 0; q < L2; ++q) Q[q] = 0.0;
  if (along.shift != nullptr && Li > 0) {
    for (int k = 0; k < pi; ++k) {
      const double* sh_k = along.shift + static_cast<std::size_t>(k) * D;
      for (int e = 0, a = 0; e < Di; ++e) {
        if (s.fixed != nullptr && s.fixed[e]) continue;
        bk[a] = sh_k[e];
        mvec[a] = (s.carried != nullptr && s.carried[e]) ? 0.0 : sh_k[e];
        ++a;
      }
      std::size_t q = 0;
      for (int x = 0; x < Li; ++x)
        for (int y = 0; y <= x; ++y, ++q)
          Q[q] += 0.5 * (mvec[x] * bk[y] + mvec[y] * bk[x]);
    }
  }

  for (std::size_t k = 0; k < p; ++k) {
    phi0[k] = 0.0;
    q0[k] = 0.0;
    mean_phi[k] = 0.0;
    mean_q[k] = 0.0;
  }

  // Pass 1: per-point phi_k, q_k and c0, and weighted means of phi_k and q_k.
  bool first_point = true;
  int idx1[1] = {0};
  for (int r = 0; r < n_points; ++r) {
    const double w = W[r] / s1;
    if (!(w > 0.0)) continue;
    const double* ur = s.at_point(u + static_cast<std::size_t>(r) * D, moved);
    double* phi_r = phi_store + static_cast<std::size_t>(r) * p;
    double* q_r = q_store + static_cast<std::size_t>(r) * p;
    for (int k = 0; k < pi; ++k) {
      phi_r[k] = 0.0;
      q_r[k] = 0.0;
    }
    double c0 = 0.0;

    for (int j = 0; j < ni; ++j) {
      break_point_predictors(s, ur, j, eta);
      (void)rows(j, static_cast<const double*>(eta), d);
      if (has_through && along.shift != nullptr) {
        fill_z_val(ur, j);
        if (s.carried != nullptr && s.fixed != nullptr) {
          for (int e_set = 0, q = s.n_effects; e_set < s.n_sets; ++e_set) {
            const break_point_set& c = s.sets[e_set];
            for (int k_bp = 0; k_bp < c.n_break_points; ++k_bp, q += c.block()) {
              const int at = q + c.block() - 1;
              if (!s.carried[at] || !s.fixed[q]) continue;
              if (!(c.z[j] - ur[at] > 0.0)) continue;
              double hh = 0.0;
              for (int k = 0; k < pi; ++k) {
                const double* sh_k = along.shift + static_cast<std::size_t>(k) * D;
                hh += sh_k[at] * sh_k[q];
              }
              c0 -= d[c.predictor] * hh;
            }
          }
        }
      }
      for (int k = 0; k < pi; ++k) {
        fill_vy_dir(k, j);
        double dv = 0.0, dy = 0.0;
        for (int a = 0; a < Ri; ++a) {
          dv += d[a] * vk[a];
          dy += d[a] * yk[a];
          double row_y = 0.0;
          for (int b = 0; b < Ri; ++b) row_y += D2_at(a, b) * yk[b];
          c0 += vk[a] * row_y;
        }
        phi_r[k] += dv;
        q_r[k] += dy;
      }
    }

    if (s.carried != nullptr && along.shift != nullptr) {
      for (int e_set = 0, q = s.n_effects; e_set < s.n_sets; q += s.sets[e_set].dim(), ++e_set) {
        const int b = s.sets[e_set].block();
        for (int k_bp = 1; k_bp < s.sets[e_set].n_break_points; ++k_bp) {
          const int hi = q + (k_bp + 1) * b - 1, lo = hi - b;
          const double t = (ur[hi] - ur[lo]) / s.gap;
          if (!(t < 1.0)) continue;
          const double v = (4.0 - 6.0 * t) / s.gap;
          for (int k = 0; k < pi; ++k) {
            const double* sh_k = along.shift + static_cast<std::size_t>(k) * D;
            if (s.carried[hi]) phi_r[k] += sh_k[hi] * v;
            if (s.carried[lo]) phi_r[k] -= sh_k[lo] * v;
          }
        }
      }
    }

    if (along.shift != nullptr && Li > 0) {
      s.law_argument(ur, w1);
      idx1[0] = 0;
      if (detail::break_point_law_derivative<1, 0>(law, st, w1, idx1, Li, der, bk, w1 + D)) {
        for (int k = 0; k < pi; ++k) {
          const double* sh_k = along.shift + static_cast<std::size_t>(k) * D;
          double ap = 0.0, bp = 0.0;
          for (int e = 0, a = 0; e < Di; ++e) {
            if (s.fixed != nullptr && s.fixed[e]) continue;
            const double term = sh_k[e] * der[a++];
            if (s.carried == nullptr || !s.carried[e]) ap += term;
            bp += term;
          }
          phi_r[k] += ap;
          q_r[k] += bp;
        }
      }
      idx1[0] = 0;
      if (detail::break_point_law_derivative<2, 0>(law, st, w1, idx1, Li, der2, bk, w1 + D)) {
        double quad = 0.0;
        std::size_t q = 0;
        for (int x = 0; x < Li; ++x) {
          for (int y = 0; y < x; ++y, ++q) quad += 2.0 * der2[q] * Q[q];
          quad += der2[q] * Q[q];
          ++q;
        }
        c0 -= quad;
      }
    }

    c_store[r] = c0;
    if (first_point) {
      for (int k = 0; k < pi; ++k) {
        phi0[k] = phi_r[k];
        q0[k] = q_r[k];
      }
      first_point = false;
    }
    for (int k = 0; k < pi; ++k) {
      mean_phi[k] += w * (phi_r[k] - phi0[k]);
      mean_q[k] += w * (q_r[k] - q0[k]);
    }
  }

  // Center phi and q, form c = c0 + sum_k phi~_k q~_k, and center c.
  bool first_c = true;
  double c_first = 0.0, mean_c = 0.0;
  for (int r = 0; r < n_points; ++r) {
    const double w = W[r] / s1;
    if (!(w > 0.0)) continue;
    double* phi_r = phi_store + static_cast<std::size_t>(r) * p;
    double* q_r = q_store + static_cast<std::size_t>(r) * p;
    double sum_pq = 0.0;
    for (int k = 0; k < pi; ++k) {
      const double pt = (phi_r[k] - phi0[k]) - mean_phi[k];
      const double qt = (q_r[k] - q0[k]) - mean_q[k];
      phi_r[k] = pt;
      q_r[k] = qt;
      sum_pq += pt * qt;
    }
    const double cr = c_store[r] + sum_pq;
    c_store[r] = cr;
    if (first_c) {
      c_first = cr;
      first_c = false;
    }
    mean_c += w * (cr - c_first);
  }
  for (int r = 0; r < n_points; ++r) {
    if (!(W[r] / s1 > 0.0)) continue;
    c_store[r] = (c_store[r] - c_first) - mean_c;
  }

  // Pass 2: accumulate derivatives in offset, shift and theta, and average Tbbb.
  for (std::size_t q = 0; q < L3; ++q) Tbbb[q] = 0.0;

  for (int r = 0; r < n_points; ++r) {
    const double w = W[r] / s1;
    if (!(w > 0.0)) continue;
    const double* ur = s.at_point(u + static_cast<std::size_t>(r) * D, moved);
    const double* phi_r = phi_store + static_cast<std::size_t>(r) * p;
    const double* q_r = q_store + static_cast<std::size_t>(r) * p;
    const double ct = c_store[r];

    for (int j = 0; j < ni; ++j) {
      break_point_predictors(s, ur, j, eta);
      (void)rows.third(j, static_cast<const double*>(eta), d, d3);
      if (has_through) fill_z_val(ur, j);

      for (int a = 0; a < Ri; ++a) u_vec[a] = 0.0;
      for (std::size_t q = 0; q < R * R; ++q) vy[q] = 0.0;

      for (int k = 0; k < pi; ++k) {
        fill_vy_dir(k, j);
        const double pk = phi_r[k], qk = q_r[k];
        for (int a = 0; a < Ri; ++a) {
          u_vec[a] += qk * vk[a] + pk * yk[a];
          double* vya = vy + static_cast<std::size_t>(a) * R;
          for (int b = 0; b < Ri; ++b) vya[b] += vk[a] * yk[b];
        }
        if (s.carried != nullptr && s.fixed != nullptr && along.shift != nullptr) {
          const double* sh_k = along.shift + static_cast<std::size_t>(k) * D;
          for (int e_set = 0, q = s.n_effects; e_set < s.n_sets; ++e_set) {
            const break_point_set& c = s.sets[e_set];
            for (int k_bp = 0; k_bp < c.n_break_points; ++k_bp, q += c.block()) {
              const int at = q + c.block() - 1;
              if (!s.carried[at] || !s.fixed[q]) continue;
              if (!(c.z[j] - ur[at] > 0.0)) continue;
              const double hat = sh_k[at];
              if (hat == 0.0) continue;
              const int pred = c.predictor;
              u_vec[pred] -= hat * sh_k[q];
              if (d_shift != nullptr) {
                double d2y = 0.0;
                for (int b = 0; b < Ri; ++b) d2y += D2_at(pred, b) * yk[b];
                d_shift[q] -= w * hat * (qk * d[pred] + d2y);
              }
            }
          }
        }
      }

      for (int a = 0; a < Ri; ++a) {
        double g = ct * d[a];
        for (int b = 0; b < Ri; ++b) g += D2_at(a, b) * u_vec[b];
        Gj[a] = g;
      }
      for (int a = 0; a < Ri; ++a) {
        for (int b = 0; b < Ri; ++b) {
          const double vab = vy[static_cast<std::size_t>(a) * R + static_cast<std::size_t>(b)];
          if (vab == 0.0) continue;
          const double* d3ab = d3 + (static_cast<std::size_t>(a) * R + static_cast<std::size_t>(b)) * R;
          for (int c = 0; c < Ri; ++c) Gj[c] += vab * d3ab[c];
        }
      }

      if (d_offset != nullptr) {
        double* doff = d_offset + static_cast<std::size_t>(j) * R;
        for (int a = 0; a < Ri; ++a) doff[a] += w * Gj[a];
      }
      if (s.fixed != nullptr && d_shift != nullptr) {
        for (int f = 0; f < Di; ++f) {
          if (!s.fixed[f]) continue;
          const double zf = z_val[f];
          if (zf == 0.0) continue;
          d_shift[f] += w * Gj[detail::break_point_effect_predictor(s, f)] * zf;
        }
      }
    }

    s.law_argument(ur, w1);
    if (along.shift != nullptr && Li > 0) {
      for (int a = 0; a < Li; ++a) mvec[a] = 0.0;
      for (int k = 0; k < pi; ++k) {
        const double* sh_k = along.shift + static_cast<std::size_t>(k) * D;
        const double pk = phi_r[k], qk = q_r[k];
        for (int e = 0, a = 0; e < Di; ++e) {
          if (s.fixed != nullptr && s.fixed[e]) continue;
          const double av = (s.carried != nullptr && s.carried[e]) ? 0.0 : sh_k[e];
          mvec[a++] += qk * av + pk * sh_k[e];
        }
      }
    }

    if (d_shift != nullptr && Li > 0) {
      idx1[0] = 0;
      if (detail::break_point_law_derivative<1, 0>(law, st, w1, idx1, Li, der, bk, w1 + D)) {
        for (int e = 0, a = 0; e < Di; ++e)
          if (s.fixed == nullptr || !s.fixed[e]) d_shift[e] += w * ct * der[a++];
      }
      if (along.shift != nullptr) {
        idx1[0] = 0;
        if (detail::break_point_law_derivative<2, 0>(law, st, w1, idx1, Li, der2, bk, w1 + D)) {
          for (int e = 0, a = 0; e < Di; ++e) {
            if (s.fixed != nullptr && s.fixed[e]) continue;
            double pm = 0.0;
            const std::size_t ia = static_cast<std::size_t>(a);
            for (int b = 0; b < Li; ++b) {
              const std::size_t ib = static_cast<std::size_t>(b);
              pm += der2[ia >= ib ? ia * (ia + 1) / 2 + ib : ib * (ib + 1) / 2 + ia] * mvec[b];
            }
            d_shift[e] -= w * pm;
            ++a;
          }
        }
        idx1[0] = 0;
        if (detail::break_point_law_derivative<3, 0>(law, st, w1, idx1, Li, der3, bk, w1 + D))
          for (std::size_t q = 0; q < L3; ++q) Tbbb[q] += w * der3[q];
      }
    }

    if (d_theta != nullptr && Ti > 0) {
      for (int t = 0; t < Ti; ++t) {
        idx1[0] = t;
        if (detail::break_point_law_derivative<0, 1>(law, st, w1, idx1, Li, der, bk, w1 + D))
          d_theta[t] -= w * ct * der[0];
        if (along.shift != nullptr && Li > 0) {
          if (detail::break_point_law_derivative<1, 1>(law, st, w1, idx1, Li, der, bk, w1 + D)) {
            double dot = 0.0;
            for (int a = 0; a < Li; ++a) dot += der[a] * mvec[a];
            d_theta[t] += w * dot;
          }
          if (detail::break_point_law_derivative<2, 1>(law, st, w1, idx1, Li, der2, bk, w1 + D)) {
            double quad = 0.0;
            std::size_t q = 0;
            for (int x = 0; x < Li; ++x) {
              for (int y = 0; y < x; ++y, ++q) quad += 2.0 * der2[q] * Q[q];
              quad += der2[q] * Q[q];
              ++q;
            }
            d_theta[t] -= w * quad;
          }
        }
      }
    }
  }

  if (d_shift != nullptr && along.shift != nullptr && Li > 0) {
    for (int a = 0; a < Li; ++a) mvec[a] = 0.0;
    std::size_t q = 0;
    for (int i = 0; i < Li; ++i) {
      for (int j = i; j < Li; ++j) {
        for (int l = j; l < Li; ++l, ++q) {
          const double v = Tbbb[q];
          if (v == 0.0) continue;
          if (i == j && j == l) {
            mvec[i] += v * Q_at(i, i);
          } else if (i == j) {
            mvec[l] += v * Q_at(i, i);
            mvec[i] += 2.0 * v * Q_at(l, i);
          } else if (j == l) {
            mvec[i] += v * Q_at(j, j);
            mvec[j] += 2.0 * v * Q_at(j, i);
          } else {
            mvec[i] += 2.0 * v * Q_at(l, j);
            mvec[j] += 2.0 * v * Q_at(l, i);
            mvec[l] += 2.0 * v * Q_at(j, i);
          }
        }
      }
    }
    for (int e = 0, a = 0; e < Di; ++e)
      if (s.fixed == nullptr || !s.fixed[e]) d_shift[e] += mvec[a++];
  }

  return res;
}

}  // namespace laplace::engine
