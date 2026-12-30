#pragma once

// Exact fourth-order directional derivatives of the log-density of one subject with
// random break-points by weighted points held fixed (laplace::engine).

#include <laplace/engine/break_point_weighted_points_third.hpp>

#include <cstddef>

namespace laplace::engine {

/**
 * \ingroup engine_break_point
 * \brief Outputs of break_point_points_log_density_fourth().
 *
 * With \f$m\f$ entries and \f$p\f$ directions, each pointer may be null to skip writing that output.
 *
 * \see break_point_points_log_density_fourth()
 */
struct break_point_points_fourth_output {
  /// First derivative along each entry of \f$F = \sum_k (K_{kk} - t_k G_k)\f$, length \f$m\f$.
  double* first = nullptr;
  /// Derivative along entry \f$a\f$ of \f$(K_{kl} + K_{lk})/2\f$ for \f$k \ge l\f$ at `a * p * (p + 1) / 2 + k * (k + 1) / 2 + l`.
  double* third = nullptr;
  /// Second derivative along entries \f$a\f$ and \f$b\f$ of \f$F\f$ for \f$a \ge b\f$ at `a * (a + 1) / 2 + b`, length \f$m(m + 1)/2\f$.
  double* pair = nullptr;
};

namespace detail {

// Sorts `c` in place and returns its position among the sorted K-tuples of 0..n-1 in lexicographic order.
template <int K>
LAPLACE_HD std::size_t break_point_tuple_position(int n, int (&c)[K]) {
  for (int i = 1; i < K; ++i) {
    const int v = c[i];
    int j = i;
    while (j > 0 && c[j - 1] > v) {
      c[j] = c[j - 1];
      --j;
    }
    c[j] = v;
  }
  std::size_t pos = 0;
  int low = 0;
  for (int r = 0; r < K; ++r) {
    const int rest = n - low;
    const int step = c[r] - low;
    if (step > 0) {
      const int k = K - r;
      pos += static_cast<std::size_t>(distrib::sym_tensor_size(rest, k) -
                                      distrib::sym_tensor_size(rest - step, k));
    }
    low = c[r];
  }
  return pos;
}

}  // namespace detail

/// \ingroup engine_break_point
/// \return Doubles of `work` needed by break_point_points_log_density_fourth().
LAPLACE_BREAK_POINT_NO_EXEC_CHECK
template <class P>
LAPLACE_HD std::size_t break_point_points_fourth_work_size(const break_point_design& s, const P& law, int n_points,
                                                           int n_entries, int n_directions) {
  const int Di = s.dim();
  int Li = 0;
  for (int e = 0; e < Di; ++e)
    if (s.fixed == nullptr || !s.fixed[e]) ++Li;
  const std::size_t N = static_cast<std::size_t>(n_points);
  const std::size_t D = static_cast<std::size_t>(Di);
  const std::size_t R = static_cast<std::size_t>(s.n_predictors);
  const std::size_t T = static_cast<std::size_t>(law.theta_size());
  const std::size_t m = static_cast<std::size_t>(n_entries);
  const std::size_t p = static_cast<std::size_t>(n_directions);
  const std::size_t L = static_cast<std::size_t>(Li);
  const std::size_t R2 = R * (R + 1) / 2;
  const std::size_t L2 = L * (L + 1) / 2;
  const std::size_t L3 = static_cast<std::size_t>(distrib::sym_tensor_size(Li, 3));
  const std::size_t L4 = static_cast<std::size_t>(distrib::sym_tensor_size(Li, 4));
  const std::size_t T2 = T * (T + 1) / 2;
  const std::size_t p2 = p * (p + 1) / 2;
  return N * (2 * p + m + 2) + static_cast<std::size_t>(break_point_effects_work_size(s, law)) +
         (3 * p + m + 4) * R + 2 * R2 + R * R + R * R * R + R * R * R * R +
         2 * D + 5 * L + 2 + 3 * L2 + 2 * L3 + 2 * L4 + T * L2 + T * L + T2 +
         4 * p + p2 + 4 * m + 8 * p * m;
}

/**
 * \ingroup engine_break_point
 * \brief Exact third and fourth directional derivatives of the log-density of one subject from points held fixed.
 *
 * With \f$G_k\f$ the first derivative along direction \f$r_k\f$ of `along` (as break_point_points_log_density() gives
 * it) and \f$K_{kl}\f$ the second derivative along \f$r_k\f$ and \f$r_l\f$ (as break_point_points_log_density_second()
 * gives it before symmetrization), this computes, with the points `u` held fixed:
 * - in `out.third`, the derivative along each entry \f$a\f$ of `entries` of \f$(K_{kl} + K_{lk})/2\f$ for \f$k \ge l\f$;
 * - in `out.first`, the derivative along each entry \f$a\f$ of \f$F = \sum_{k=0}^{p-1} (K_{kk} - t_k G_k)\f$;
 * - in `out.pair`, the second derivative along entries \f$a\f$ and \f$b\f$ of \f$F\f$ for \f$a \ge b\f$.
 *
 * An effect of `s.carried` has its first derivative through the rows and the others through the law; `along.theta` is
 * not read.
 *
 * \param s Design of the subject.
 * \param rows Log-density of a row, with `operator()(j, eta, d)` as in break_point_effects_log_density() and
 *   `fourth(j, eta, d, d3, d4)` writing `d` as `operator()` does, the dense \f$R \times R \times R\f$ third derivatives
 *   into `d3`, and the dense \f$R \times R \times R \times R\f$ fourth derivatives into `d4`.
 * \param law Penalty of the effects, with `value_dbeta_dk` at orders `<1, 0>`, `<2, 0>`, `<3, 0>`, `<4, 0>`, `<0, 1>`,
 *   `<1, 1>`, `<2, 1>`, `<3, 1>`, `<0, 2>`, `<1, 2>`, `<2, 2>` (orders 3 and 4 in the effects packed as sorted tuples
 *   in lexicographic order, order 2 as lower triangle by rows), and, where it has a criterion term,
 *   `criterion_term_dbeta_dk` at the same orders.
 * \param st State of `law` from `theta_state()`.
 * \param n_points Number of points \f$N\f$.
 * \param u Total effects at the points, `n_points * s.dim()` doubles.
 * \param log_g Log of the density the points were drawn from, in the units of the effects.
 * \param entries Entry directions along which \f$(K_{kl} + K_{lk})/2\f$ and \f$F\f$ are differentiated; any of `offset`,
 *   `shift`, `theta` may be null.
 * \param along Inner directions \f$r_k\f$; only `offset` and `shift` are read.
 * \param star Weights \f$t_k\f$ in \f$F = \sum_k (K_{kk} - t_k G_k)\f$, length `along.n_directions` (null means zeros).
 * \param out Output pointers (`first`, `third`, `pair`). All three are quiet NaN when the log-density is minus infinity.
 * \param work Scratch, break_point_points_fourth_work_size() doubles.
 * \return The log-density and the effective share, as break_point_points_log_density().
 */
LAPLACE_BREAK_POINT_NO_EXEC_CHECK
template <class Rows, class P>
LAPLACE_HD break_point_points_result break_point_points_log_density_fourth(
    const break_point_design& s, const Rows& rows, const P& law, const typename P::state_type& st, int n_points,
    const double* u, const double* log_g, const break_point_points_directions& entries,
    const break_point_points_directions& along, const double* star,
    const break_point_points_fourth_output& out, double* work) {
  const int Di = s.dim(), Ri = s.n_predictors, Ti = law.theta_size(), ni = s.n_rows;
  const int mi = entries.n_directions, pi = along.n_directions;
  int Li = 0;
  for (int e = 0; e < Di; ++e)
    if (s.fixed == nullptr || !s.fixed[e]) ++Li;
  const std::size_t N = static_cast<std::size_t>(n_points);
  const std::size_t D = static_cast<std::size_t>(Di);
  const std::size_t R = static_cast<std::size_t>(Ri);
  const std::size_t T = static_cast<std::size_t>(Ti);
  const std::size_t n = static_cast<std::size_t>(ni);
  const std::size_t m = static_cast<std::size_t>(mi);
  const std::size_t p = static_cast<std::size_t>(pi);
  const std::size_t L = static_cast<std::size_t>(Li);
  const std::size_t R2 = R * (R + 1) / 2;
  const std::size_t L2 = L * (L + 1) / 2;
  const std::size_t L3 = static_cast<std::size_t>(distrib::sym_tensor_size(Li, 3));
  const std::size_t L4 = static_cast<std::size_t>(distrib::sym_tensor_size(Li, 4));
  const std::size_t T2 = T * (T + 1) / 2;
  const std::size_t p2 = p * (p + 1) / 2;
  const std::size_t m2 = m * (m + 1) / 2;
  const std::size_t effects_w = static_cast<std::size_t>(break_point_effects_work_size(s, law));

  double* W = work;
  double* w1 = W + N;
  double* eta = w1 + effects_w;
  double* d = eta + R;
  double* d3 = d + R + R2;
  double* d4 = d3 + R * R * R;
  double* vk_row = d4 + R * R * R * R;
  double* yk_row = vk_row + p * R;
  double* ya_row = yk_row + p * R;
  double* d2_yk = ya_row + m * R;
  double* u_vec = d2_yk + p * R;
  double* g_vec = u_vec + R;
  double* vy_sum = g_vec + R;
  double* Mj = vy_sum + R * R;
  double* moved = Mj + R2;
  double* z_val = moved + D;
  double* der = z_val + D;
  double* extra = der + L + 1;
  double* der2 = extra + L + 1;
  double* der3 = der2 + L2;
  double* der4 = der3 + L3;
  double* Q = der4 + L4;
  double* omega = Q + L2;
  double* mvec = omega + L;
  double* bvec = mvec + L;
  double* E_Pbbb = bvec + L;
  double* E_Pbbbb = E_Pbbb + L3;
  double* E_Pbbt = E_Pbbbb + L4;
  double* U = E_Pbbt + T * L2;
  double* V = U + L2;
  double* Z = V + T * L;
  double* phi_store = Z + T2;
  double* q_store = phi_store + N * p;
  double* qe_store = q_store + N * p;
  double* c_store = qe_store + N * m;
  double* phi0 = c_store + N;
  double* q0 = phi0 + p;
  double* mean_phi = q0 + p;
  double* mean_q = mean_phi + p;
  double* qe0 = mean_q + p;
  double* mean_qe = qe0 + m;
  double* PQ = mean_qe + m;
  double* QQ = PQ + p * m;
  double* phi_ka = QQ + p * m;
  double* q_ka = phi_ka + p * m;
  double* phi_ka0 = q_ka + p * m;
  double* q_ka0 = phi_ka0 + p * m;
  double* mphi_ka = q_ka0 + p * m;
  double* mq_ka = mphi_ka + p * m;
  double* phi_kl = mq_ka + p * m;
  double* c0_a = phi_kl + p2;
  double* tmp_m = c0_a + m;

  const double inf = distrib::distrib_infinity;
  const auto [top, s1, s2] = detail::break_point_point_weights(s, rows, law, st, n_points, u, log_g, W, moved, w1);
  if (!(top > -inf)) {
    const double nan = Kokkos::Experimental::quiet_NaN_v<double>;
    if (out.first != nullptr)
      for (std::size_t q = 0; q < m; ++q) out.first[q] = nan;
    if (out.third != nullptr)
      for (std::size_t q = 0; q < m * p2; ++q) out.third[q] = nan;
    if (out.pair != nullptr)
      for (std::size_t q = 0; q < m2; ++q) out.pair[q] = nan;
    return {-inf, 0.0};
  }
  const break_point_points_result res{top + Kokkos::log(s1 / n_points), s1 * s1 / (n_points * s2)};
  if (out.first != nullptr)
    for (std::size_t q = 0; q < m; ++q) out.first[q] = 0.0;
  if (out.third != nullptr)
    for (std::size_t q = 0; q < m * p2; ++q) out.third[q] = 0.0;
  if (out.pair != nullptr)
    for (std::size_t q = 0; q < m2; ++q) out.pair[q] = 0.0;
  if (mi == 0 || pi == 0) return res;

  const bool has_through = (s.fixed != nullptr || s.carried != nullptr);
  const bool has_s_kl = (s.carried != nullptr && s.fixed != nullptr && along.shift != nullptr);
  const bool has_s_ka = (has_s_kl && entries.shift != nullptr);

  const auto pack2 = [](int a, int b) -> std::size_t {
    const std::size_t ia = static_cast<std::size_t>(a);
    const std::size_t ib = static_cast<std::size_t>(b);
    return ia >= ib ? ia * (ia + 1) / 2 + ib : ib * (ib + 1) / 2 + ia;
  };
  const auto D2_at = [&](int a, int b) { return d[R + pack2(a, b)]; };
  const auto Q_at = [&](int a, int b) { return Q[pack2(a, b)]; };
  const auto tk_val = [&](int k) { return star != nullptr ? star[k] : 0.0; };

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
  const auto fill_vy_all = [&](int j) {
    for (int k = 0; k < pi; ++k) {
      double* vk = vk_row + static_cast<std::size_t>(k) * R;
      double* yk = yk_row + static_cast<std::size_t>(k) * R;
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
    }
  };
  const auto fill_ya_all = [&](int j) {
    for (int a = 0; a < mi; ++a) {
      double* ya = ya_row + static_cast<std::size_t>(a) * R;
      if (entries.offset != nullptr) {
        const double* off = entries.offset + (static_cast<std::size_t>(a) * n + static_cast<std::size_t>(j)) * R;
        for (int r1 = 0; r1 < Ri; ++r1) ya[r1] = off[r1];
      } else {
        for (int r1 = 0; r1 < Ri; ++r1) ya[r1] = 0.0;
      }
      if (s.fixed != nullptr && entries.shift != nullptr) {
        const double* sh_a = entries.shift + static_cast<std::size_t>(a) * D;
        for (int f = 0; f < Di; ++f) {
          if (!s.fixed[f]) continue;
          const double zf = z_val[f];
          if (zf == 0.0) continue;
          const double term = sh_a[f] * zf;
          if (term == 0.0) continue;
          ya[detail::break_point_effect_predictor(s, f)] += term;
        }
      }
    }
  };

  const auto contract_sym2_Q = [&](const double* sym2) {
    double quad = 0.0;
    std::size_t q = 0;
    for (int x = 0; x < Li; ++x) {
      for (int y = 0; y < x; ++y, ++q) quad += 2.0 * sym2[q] * Q[q];
      quad += sym2[q] * Q[q];
      ++q;
    }
    return quad;
  };
  const auto contract_sym3_Q = [&](const double* sym3, double* dst) {
    for (int x = 0; x < Li; ++x) dst[x] = 0.0;
    std::size_t q = 0;
    for (int i = 0; i < Li; ++i) {
      for (int j = i; j < Li; ++j) {
        for (int l = j; l < Li; ++l, ++q) {
          const double v = sym3[q];
          if (v == 0.0) continue;
          if (i == j && j == l) {
            dst[i] += v * Q_at(i, i);
          } else if (i == j) {
            dst[l] += v * Q_at(i, i);
            dst[i] += 2.0 * v * Q_at(l, i);
          } else if (j == l) {
            dst[i] += v * Q_at(j, j);
            dst[j] += 2.0 * v * Q_at(j, i);
          } else {
            dst[i] += 2.0 * v * Q_at(l, j);
            dst[j] += 2.0 * v * Q_at(l, i);
            dst[l] += 2.0 * v * Q_at(j, i);
          }
        }
      }
    }
  };

  for (std::size_t q = 0; q < L2; ++q) Q[q] = 0.0;
  if (along.shift != nullptr && Li > 0) {
    for (int k = 0; k < pi; ++k) {
      const double* sh_k = along.shift + static_cast<std::size_t>(k) * D;
      for (int e = 0, a = 0; e < Di; ++e) {
        if (s.fixed != nullptr && s.fixed[e]) continue;
        bvec[a] = sh_k[e];
        mvec[a] = (s.carried != nullptr && s.carried[e]) ? 0.0 : sh_k[e];
        ++a;
      }
      std::size_t q = 0;
      for (int x = 0; x < Li; ++x)
        for (int y = 0; y <= x; ++y, ++q)
          Q[q] += 0.5 * (mvec[x] * bvec[y] + mvec[y] * bvec[x]);
    }
  }

  for (std::size_t k = 0; k < p; ++k) {
    phi0[k] = 0.0;
    q0[k] = 0.0;
    mean_phi[k] = 0.0;
    mean_q[k] = 0.0;
  }
  for (std::size_t a = 0; a < m; ++a) {
    qe0[a] = 0.0;
    mean_qe[a] = 0.0;
  }

  // Pass 1: per-point phi_k, q_k, qe_a and c0, and weighted means of phi_k, q_k and qe_a.
  bool first_point = true;
  int idx1[1] = {0};
  for (int r = 0; r < n_points; ++r) {
    const double w = W[r] / s1;
    if (!(w > 0.0)) continue;
    const double* ur = s.at_point(u + static_cast<std::size_t>(r) * D, moved);
    double* phi_r = phi_store + static_cast<std::size_t>(r) * p;
    double* q_r = q_store + static_cast<std::size_t>(r) * p;
    double* qe_r = qe_store + static_cast<std::size_t>(r) * m;
    for (int k = 0; k < pi; ++k) {
      phi_r[k] = 0.0;
      q_r[k] = 0.0;
    }
    for (int a = 0; a < mi; ++a) qe_r[a] = 0.0;
    double c0 = 0.0;

    for (int j = 0; j < ni; ++j) {
      break_point_predictors(s, ur, j, eta);
      (void)rows(j, static_cast<const double*>(eta), d);
      if (has_through && (along.shift != nullptr || entries.shift != nullptr)) fill_z_val(ur, j);
      if (has_s_kl) {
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
      fill_vy_all(j);
      for (int k = 0; k < pi; ++k) {
        const double* vk = vk_row + static_cast<std::size_t>(k) * R;
        const double* yk = yk_row + static_cast<std::size_t>(k) * R;
        double dv = 0.0, dy = 0.0;
        for (int r1 = 0; r1 < Ri; ++r1) {
          dv += d[r1] * vk[r1];
          dy += d[r1] * yk[r1];
          double row_y = 0.0;
          for (int r2 = 0; r2 < Ri; ++r2) row_y += D2_at(r1, r2) * yk[r2];
          c0 += vk[r1] * row_y;
        }
        phi_r[k] += dv;
        q_r[k] += dy;
      }
      fill_ya_all(j);
      for (int a = 0; a < mi; ++a) {
        const double* ya = ya_row + static_cast<std::size_t>(a) * R;
        double dy = 0.0;
        for (int r1 = 0; r1 < Ri; ++r1) dy += d[r1] * ya[r1];
        qe_r[a] += dy;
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

    const bool need_law_p1 = (Li > 0 && (along.shift != nullptr || entries.shift != nullptr)) ||
                             (Ti > 0 && entries.theta != nullptr);
    if (need_law_p1) {
      s.law_argument(ur, w1);
      if (Li > 0 && (along.shift != nullptr || entries.shift != nullptr)) {
        idx1[0] = 0;
        if (detail::break_point_law_derivative<1, 0>(law, st, w1, idx1, Li, der, extra, w1 + D)) {
          if (along.shift != nullptr) {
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
          if (entries.shift != nullptr) {
            for (int a = 0; a < mi; ++a) {
              const double* sh_a = entries.shift + static_cast<std::size_t>(a) * D;
              double bp = 0.0;
              for (int e = 0, x = 0; e < Di; ++e) {
                if (s.fixed != nullptr && s.fixed[e]) continue;
                bp += sh_a[e] * der[x++];
              }
              qe_r[a] += bp;
            }
          }
        }
      }
      if (Li > 0 && along.shift != nullptr) {
        idx1[0] = 0;
        if (detail::break_point_law_derivative<2, 0>(law, st, w1, idx1, Li, der2, extra, w1 + D))
          c0 -= contract_sym2_Q(der2);
      }
      if (Ti > 0 && entries.theta != nullptr) {
        for (int t = 0; t < Ti; ++t) {
          idx1[0] = t;
          if (detail::break_point_law_derivative<0, 1>(law, st, w1, idx1, Li, der, extra, w1 + D)) {
            const double pt = der[0];
            for (int a = 0; a < mi; ++a)
              qe_r[a] -= entries.theta[static_cast<std::size_t>(a) * T + static_cast<std::size_t>(t)] * pt;
          }
        }
      }
    }

    c_store[r] = c0;
    if (first_point) {
      for (int k = 0; k < pi; ++k) {
        phi0[k] = phi_r[k];
        q0[k] = q_r[k];
      }
      for (int a = 0; a < mi; ++a) qe0[a] = qe_r[a];
      first_point = false;
    }
    for (int k = 0; k < pi; ++k) {
      mean_phi[k] += w * (phi_r[k] - phi0[k]);
      mean_q[k] += w * (q_r[k] - q0[k]);
    }
    for (int a = 0; a < mi; ++a) mean_qe[a] += w * (qe_r[a] - qe0[a]);
  }

  // Center phi, q and qe, form ct = c0 + sum_k (phi_k q_k - t_k phi_k), center ct, and accumulate PQ, QQ.
  for (std::size_t i = 0; i < p * m; ++i) {
    PQ[i] = 0.0;
    QQ[i] = 0.0;
  }
  bool first_c = true;
  double c_first = 0.0, mean_c = 0.0;
  for (int r = 0; r < n_points; ++r) {
    const double w = W[r] / s1;
    if (!(w > 0.0)) continue;
    double* phi_r = phi_store + static_cast<std::size_t>(r) * p;
    double* q_r = q_store + static_cast<std::size_t>(r) * p;
    double* qe_r = qe_store + static_cast<std::size_t>(r) * m;
    double sum_pq = 0.0;
    for (int k = 0; k < pi; ++k) {
      const double pt = (phi_r[k] - phi0[k]) - mean_phi[k];
      const double qt = (q_r[k] - q0[k]) - mean_q[k];
      phi_r[k] = pt;
      q_r[k] = qt;
      sum_pq += pt * qt - tk_val(k) * pt;
    }
    for (int a = 0; a < mi; ++a) qe_r[a] = (qe_r[a] - qe0[a]) - mean_qe[a];
    for (int k = 0; k < pi; ++k) {
      const double wpk = w * phi_r[k];
      const double wqk = w * q_r[k];
      double* pqk = PQ + static_cast<std::size_t>(k) * m;
      double* qqk = QQ + static_cast<std::size_t>(k) * m;
      for (int a = 0; a < mi; ++a) {
        pqk[a] += wpk * qe_r[a];
        qqk[a] += wqk * qe_r[a];
      }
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

  // Pass 2: accumulate rows, scores and law averages.
  for (std::size_t q = 0; q < L3; ++q) E_Pbbb[q] = 0.0;
  for (std::size_t q = 0; q < L4; ++q) E_Pbbbb[q] = 0.0;
  for (std::size_t q = 0; q < T * L2; ++q) E_Pbbt[q] = 0.0;
  for (std::size_t q = 0; q < L2; ++q) U[q] = 0.0;
  for (std::size_t q = 0; q < T * L; ++q) V[q] = 0.0;
  for (std::size_t q = 0; q < T2; ++q) Z[q] = 0.0;
  for (std::size_t q = 0; q < p * m; ++q) {
    mphi_ka[q] = 0.0;
    mq_ka[q] = 0.0;
  }

  bool first_p2 = true;
  for (int r = 0; r < n_points; ++r) {
    const double w = W[r] / s1;
    if (!(w > 0.0)) continue;
    const double* ur = s.at_point(u + static_cast<std::size_t>(r) * D, moved);
    const double* phi_r = phi_store + static_cast<std::size_t>(r) * p;
    const double* q_r = q_store + static_cast<std::size_t>(r) * p;
    const double* qe_r = qe_store + static_cast<std::size_t>(r) * m;
    const double ct = c_store[r];

    for (std::size_t q = 0; q < p * m; ++q) {
      phi_ka[q] = 0.0;
      q_ka[q] = 0.0;
    }
    for (std::size_t q = 0; q < p2; ++q) phi_kl[q] = 0.0;
    for (std::size_t a = 0; a < m; ++a) c0_a[a] = 0.0;

    for (int j = 0; j < ni; ++j) {
      break_point_predictors(s, ur, j, eta);
      (void)rows.fourth(j, static_cast<const double*>(eta), d, d3, d4);
      if (has_through) fill_z_val(ur, j);
      fill_vy_all(j);
      fill_ya_all(j);

      for (int k = 0; k < pi; ++k) {
        const double* yk = yk_row + static_cast<std::size_t>(k) * R;
        double* d2y = d2_yk + static_cast<std::size_t>(k) * R;
        for (int r1 = 0; r1 < Ri; ++r1) {
          double acc = 0.0;
          for (int r2 = 0; r2 < Ri; ++r2) acc += D2_at(r1, r2) * yk[r2];
          d2y[r1] = acc;
        }
      }

      // Row D2 parts of phi_ka, q_ka and symmetrized phi_kl.
      for (int k = 0; k < pi; ++k) {
        const double* vk = vk_row + static_cast<std::size_t>(k) * R;
        const double* d2yk = d2_yk + static_cast<std::size_t>(k) * R;
        for (int r1 = 0; r1 < Ri; ++r1) {
          double acc = 0.0;
          for (int r2 = 0; r2 < Ri; ++r2) acc += D2_at(r1, r2) * vk[r2];
          g_vec[r1] = acc;
        }
        double* pka = phi_ka + static_cast<std::size_t>(k) * m;
        double* qka = q_ka + static_cast<std::size_t>(k) * m;
        for (int a = 0; a < mi; ++a) {
          const double* ya = ya_row + static_cast<std::size_t>(a) * R;
          double pv = 0.0, qv = 0.0;
          for (int r1 = 0; r1 < Ri; ++r1) {
            pv += g_vec[r1] * ya[r1];
            qv += d2yk[r1] * ya[r1];
          }
          pka[a] += pv;
          qka[a] += qv;
        }
        if (out.third != nullptr) {
          for (int l = 0; l <= k; ++l) {
            const double* vl = vk_row + static_cast<std::size_t>(l) * R;
            const double* d2yl = d2_yk + static_cast<std::size_t>(l) * R;
            double acc = 0.0;
            for (int r1 = 0; r1 < Ri; ++r1) acc += vk[r1] * d2yl[r1] + vl[r1] * d2yk[r1];
            phi_kl[static_cast<std::size_t>(k) * (static_cast<std::size_t>(k) + 1) / 2 + static_cast<std::size_t>(l)] +=
                0.5 * acc;
          }
        }
      }

      // Row D1.s_ka and D1.s_kl parts.
      if (has_s_kl) {
        for (int e_set = 0, q = s.n_effects; e_set < s.n_sets; ++e_set) {
          const break_point_set& c = s.sets[e_set];
          for (int k_bp = 0; k_bp < c.n_break_points; ++k_bp, q += c.block()) {
            const int at = q + c.block() - 1;
            if (!s.carried[at] || !s.fixed[q]) continue;
            if (!(c.z[j] - ur[at] > 0.0)) continue;
            const double dp = d[c.predictor];
            if (has_s_ka) {
              for (int k = 0; k < pi; ++k) {
                const double hat = along.shift[static_cast<std::size_t>(k) * D + static_cast<std::size_t>(at)];
                if (hat == 0.0) continue;
                const double dh = dp * hat;
                double* pka = phi_ka + static_cast<std::size_t>(k) * m;
                for (int a = 0; a < mi; ++a)
                  pka[a] -= dh * entries.shift[static_cast<std::size_t>(a) * D + static_cast<std::size_t>(q)];
              }
            }
            if (out.third != nullptr) {
              for (int k = 0; k < pi; ++k) {
                const double* sh_k = along.shift + static_cast<std::size_t>(k) * D;
                for (int l = 0; l <= k; ++l) {
                  const double* sh_l = along.shift + static_cast<std::size_t>(l) * D;
                  phi_kl[static_cast<std::size_t>(k) * (static_cast<std::size_t>(k) + 1) / 2 + static_cast<std::size_t>(l)] -=
                      0.5 * dp * (sh_k[at] * sh_l[q] + sh_l[at] * sh_k[q]);
                }
              }
            }
          }
        }
      }

      // vy_sum = sum_k v_k y_k' and u_vec = sum_k s_kk (later extended for Mj).
      for (std::size_t q = 0; q < R * R; ++q) vy_sum[q] = 0.0;
      for (int r1 = 0; r1 < Ri; ++r1) u_vec[r1] = 0.0;
      for (int k = 0; k < pi; ++k) {
        const double* vk = vk_row + static_cast<std::size_t>(k) * R;
        const double* yk = yk_row + static_cast<std::size_t>(k) * R;
        for (int r1 = 0; r1 < Ri; ++r1) {
          double* v1 = vy_sum + static_cast<std::size_t>(r1) * R;
          for (int r2 = 0; r2 < Ri; ++r2) v1[r2] += vk[r1] * yk[r2];
        }
      }
      if (has_s_kl) {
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
            u_vec[c.predictor] -= hh;
          }
        }
      }

      // Row part of c0_a.
      for (int r3 = 0; r3 < Ri; ++r3) {
        double acc = 0.0;
        for (int r1 = 0; r1 < Ri; ++r1) acc += u_vec[r1] * D2_at(r1, r3);
        g_vec[r3] = acc;
      }
      for (int r1 = 0; r1 < Ri; ++r1) {
        for (int r2 = 0; r2 < Ri; ++r2) {
          const double v12 = vy_sum[static_cast<std::size_t>(r1) * R + static_cast<std::size_t>(r2)];
          if (v12 == 0.0) continue;
          const double* d3_12 = d3 + (static_cast<std::size_t>(r1) * R + static_cast<std::size_t>(r2)) * R;
          for (int r3 = 0; r3 < Ri; ++r3) g_vec[r3] += v12 * d3_12[r3];
        }
      }
      for (int a = 0; a < mi; ++a) {
        const double* ya = ya_row + static_cast<std::size_t>(a) * R;
        double acc = 0.0;
        for (int r3 = 0; r3 < Ri; ++r3) acc += g_vec[r3] * ya[r3];
        c0_a[a] += acc;
      }
      if (has_s_ka) {
        for (int e_set = 0, q = s.n_effects; e_set < s.n_sets; ++e_set) {
          const break_point_set& c = s.sets[e_set];
          for (int k_bp = 0; k_bp < c.n_break_points; ++k_bp, q += c.block()) {
            const int at = q + c.block() - 1;
            if (!s.carried[at] || !s.fixed[q]) continue;
            if (!(c.z[j] - ur[at] > 0.0)) continue;
            double s_d2y = 0.0;
            for (int k = 0; k < pi; ++k)
              s_d2y += along.shift[static_cast<std::size_t>(k) * D + static_cast<std::size_t>(at)] *
                       d2_yk[static_cast<std::size_t>(k) * R + static_cast<std::size_t>(c.predictor)];
            if (s_d2y == 0.0) continue;
            for (int a = 0; a < mi; ++a)
              c0_a[a] -= entries.shift[static_cast<std::size_t>(a) * D + static_cast<std::size_t>(q)] * s_d2y;
          }
        }
      }

      // Row part of third (symmetrized in k, l).
      if (out.third != nullptr) {
        for (int k = 0; k < pi; ++k) {
          const double* vk = vk_row + static_cast<std::size_t>(k) * R;
          const double* yk = yk_row + static_cast<std::size_t>(k) * R;
          for (int l = 0; l <= k; ++l) {
            const double* vl = vk_row + static_cast<std::size_t>(l) * R;
            const double* yl = yk_row + static_cast<std::size_t>(l) * R;
            const std::size_t kl = static_cast<std::size_t>(k) * (static_cast<std::size_t>(k) + 1) / 2 +
                                   static_cast<std::size_t>(l);
            for (int r3 = 0; r3 < Ri; ++r3) g_vec[r3] = 0.0;
            for (int r1 = 0; r1 < Ri; ++r1) {
              for (int r2 = 0; r2 < Ri; ++r2) {
                const double v12 = 0.5 * (vk[r1] * yl[r2] + vl[r1] * yk[r2]);
                if (v12 == 0.0) continue;
                const double* d3_12 = d3 + (static_cast<std::size_t>(r1) * R + static_cast<std::size_t>(r2)) * R;
                for (int r3 = 0; r3 < Ri; ++r3) g_vec[r3] += v12 * d3_12[r3];
              }
            }
            if (has_s_kl) {
              const double* sh_k = along.shift + static_cast<std::size_t>(k) * D;
              const double* sh_l = along.shift + static_cast<std::size_t>(l) * D;
              for (int e_set = 0, q = s.n_effects; e_set < s.n_sets; ++e_set) {
                const break_point_set& c = s.sets[e_set];
                for (int k_bp = 0; k_bp < c.n_break_points; ++k_bp, q += c.block()) {
                  const int at = q + c.block() - 1;
                  if (!s.carried[at] || !s.fixed[q]) continue;
                  if (!(c.z[j] - ur[at] > 0.0)) continue;
                  const double skl = -0.5 * (sh_k[at] * sh_l[q] + sh_l[at] * sh_k[q]);
                  if (skl != 0.0)
                    for (int r3 = 0; r3 < Ri; ++r3) g_vec[r3] += skl * D2_at(c.predictor, r3);
                  if (has_s_ka) {
                    const double term = 0.5 * (sh_k[at] * d2_yk[static_cast<std::size_t>(l) * R + static_cast<std::size_t>(c.predictor)] +
                                               sh_l[at] * d2_yk[static_cast<std::size_t>(k) * R + static_cast<std::size_t>(c.predictor)]);
                    if (term != 0.0)
                      for (int a = 0; a < mi; ++a)
                        out.third[static_cast<std::size_t>(a) * p2 + kl] -=
                            w * entries.shift[static_cast<std::size_t>(a) * D + static_cast<std::size_t>(q)] * term;
                  }
                }
              }
            }
            for (int a = 0; a < mi; ++a) {
              const double* ya = ya_row + static_cast<std::size_t>(a) * R;
              double acc = 0.0;
              for (int r3 = 0; r3 < Ri; ++r3) acc += g_vec[r3] * ya[r3];
              out.third[static_cast<std::size_t>(a) * p2 + kl] += w * acc;
            }
          }
        }
      }

      // Row part of pair.
      if (out.pair != nullptr) {
        for (int k = 0; k < pi; ++k) {
          const double alk = q_r[k] - tk_val(k);
          const double bek = phi_r[k];
          const double* vk = vk_row + static_cast<std::size_t>(k) * R;
          const double* yk = yk_row + static_cast<std::size_t>(k) * R;
          for (int r1 = 0; r1 < Ri; ++r1) u_vec[r1] += alk * vk[r1] + bek * yk[r1];
        }
        std::size_t m_idx = 0;
        for (int r3 = 0; r3 < Ri; ++r3) {
          for (int r4 = 0; r4 <= r3; ++r4, ++m_idx) {
            double mv = ct * D2_at(r3, r4);
            for (int r1 = 0; r1 < Ri; ++r1) {
              if (u_vec[r1] != 0.0)
                mv += u_vec[r1] * d3[(static_cast<std::size_t>(r1) * R + static_cast<std::size_t>(r3)) * R +
                                     static_cast<std::size_t>(r4)];
            }
            for (int r1 = 0; r1 < Ri; ++r1) {
              for (int r2 = 0; r2 < Ri; ++r2) {
                const double v12 = vy_sum[static_cast<std::size_t>(r1) * R + static_cast<std::size_t>(r2)];
                if (v12 != 0.0)
                  mv += v12 * d4[((static_cast<std::size_t>(r1) * R + static_cast<std::size_t>(r2)) * R +
                                  static_cast<std::size_t>(r3)) * R + static_cast<std::size_t>(r4)];
              }
            }
            Mj[m_idx] = mv;
          }
        }
        for (int a = 0; a < mi; ++a) {
          const double* ya = ya_row + static_cast<std::size_t>(a) * R;
          for (int r3 = 0; r3 < Ri; ++r3) {
            double acc = 0.0;
            for (int r4 = 0; r4 < Ri; ++r4) acc += Mj[pack2(r3, r4)] * ya[r4];
            g_vec[r3] = acc;
          }
          for (int b = 0; b <= a; ++b) {
            const double* yb = ya_row + static_cast<std::size_t>(b) * R;
            double acc = 0.0;
            for (int r3 = 0; r3 < Ri; ++r3) acc += g_vec[r3] * yb[r3];
            out.pair[static_cast<std::size_t>(a) * (static_cast<std::size_t>(a) + 1) / 2 + static_cast<std::size_t>(b)] +=
                w * acc;
          }
        }
        if (has_s_ka) {
          for (int e_set = 0, q = s.n_effects; e_set < s.n_sets; ++e_set) {
            const break_point_set& c = s.sets[e_set];
            for (int k_bp = 0; k_bp < c.n_break_points; ++k_bp, q += c.block()) {
              const int at = q + c.block() - 1;
              if (!s.carried[at] || !s.fixed[q]) continue;
              if (!(c.z[j] - ur[at] > 0.0)) continue;
              const int pred = c.predictor;
              double s_al = 0.0;
              for (int r3 = 0; r3 < Ri; ++r3) u_vec[r3] = 0.0;
              for (int k = 0; k < pi; ++k) {
                const double hat = along.shift[static_cast<std::size_t>(k) * D + static_cast<std::size_t>(at)];
                if (hat == 0.0) continue;
                s_al += hat * (q_r[k] - tk_val(k));
                const double* yk = yk_row + static_cast<std::size_t>(k) * R;
                for (int r3 = 0; r3 < Ri; ++r3) u_vec[r3] += hat * yk[r3];
              }
              for (int r2 = 0; r2 < Ri; ++r2) {
                double h = s_al * D2_at(pred, r2);
                for (int r3 = 0; r3 < Ri; ++r3)
                  h += u_vec[r3] * d3[(static_cast<std::size_t>(r3) * R + static_cast<std::size_t>(pred)) * R +
                                      static_cast<std::size_t>(r2)];
                g_vec[r2] = h;
              }
              for (int a = 0; a < mi; ++a) {
                const double* ya = ya_row + static_cast<std::size_t>(a) * R;
                double acc = 0.0;
                for (int r2 = 0; r2 < Ri; ++r2) acc += g_vec[r2] * ya[r2];
                tmp_m[a] = acc;
              }
              for (int a = 0; a < mi; ++a) {
                const double sa = entries.shift[static_cast<std::size_t>(a) * D + static_cast<std::size_t>(q)];
                for (int b = 0; b <= a; ++b) {
                  const double sb = entries.shift[static_cast<std::size_t>(b) * D + static_cast<std::size_t>(q)];
                  out.pair[static_cast<std::size_t>(a) * (static_cast<std::size_t>(a) + 1) / 2 + static_cast<std::size_t>(b)] -=
                      w * (sa * tmp_m[b] + sb * tmp_m[a]);
                }
              }
            }
          }
        }
      }
    }

    // Law part of Pass 2.
    if (Li > 0 || (Ti > 0 && entries.theta != nullptr)) {
      s.law_argument(ur, w1);
      if (Li > 0) {
        for (int x = 0; x < Li; ++x) omega[x] = 0.0;
        if (along.shift != nullptr) {
          for (int k = 0; k < pi; ++k) {
            const double* sh_k = along.shift + static_cast<std::size_t>(k) * D;
            const double alk = q_r[k] - tk_val(k);
            const double bek = phi_r[k];
            for (int e = 0, x = 0; e < Di; ++e) {
              if (s.fixed != nullptr && s.fixed[e]) continue;
              const double av = (s.carried != nullptr && s.carried[e]) ? 0.0 : sh_k[e];
              omega[x++] += alk * av + bek * sh_k[e];
            }
          }
        }
      }

      if (Li > 0 && (along.shift != nullptr || (entries.shift != nullptr && out.pair != nullptr))) {
        idx1[0] = 0;
        if (detail::break_point_law_derivative<2, 0>(law, st, w1, idx1, Li, der2, extra, w1 + D)) {
          if (entries.shift != nullptr && out.pair != nullptr)
            for (std::size_t q = 0; q < L2; ++q) U[q] -= w * ct * der2[q];
          if (along.shift != nullptr && entries.shift != nullptr) {
            for (int a = 0; a < mi; ++a) {
              const double* sh_a = entries.shift + static_cast<std::size_t>(a) * D;
              for (int e = 0, x = 0; e < Di; ++e)
                if (s.fixed == nullptr || !s.fixed[e]) bvec[x++] = sh_a[e];
              for (int x = 0; x < Li; ++x) {
                double acc = 0.0;
                for (int y = 0; y < Li; ++y) acc += der2[pack2(x, y)] * bvec[y];
                mvec[x] = acc;
              }
              for (int k = 0; k < pi; ++k) {
                const double* sh_k = along.shift + static_cast<std::size_t>(k) * D;
                double ap = 0.0, bp = 0.0;
                for (int e = 0, x = 0; e < Di; ++e) {
                  if (s.fixed != nullptr && s.fixed[e]) continue;
                  const double term = sh_k[e] * mvec[x++];
                  if (s.carried == nullptr || !s.carried[e]) ap += term;
                  bp += term;
                }
                const std::size_t ka = static_cast<std::size_t>(k) * m + static_cast<std::size_t>(a);
                phi_ka[ka] -= ap;
                q_ka[ka] -= bp;
              }
            }
          }
          if (along.shift != nullptr && out.third != nullptr) {
            for (int k = 0; k < pi; ++k) {
              const double* sh_k = along.shift + static_cast<std::size_t>(k) * D;
              for (int e = 0, x = 0; e < Di; ++e) {
                if (s.fixed != nullptr && s.fixed[e]) continue;
                bvec[x++] = (s.carried != nullptr && s.carried[e]) ? 0.0 : sh_k[e];
              }
              for (int x = 0; x < Li; ++x) {
                double acc = 0.0;
                for (int y = 0; y < Li; ++y) acc += der2[pack2(x, y)] * bvec[y];
                mvec[x] = acc;
              }
              for (int l = 0; l < pi; ++l) {
                const double* sh_l = along.shift + static_cast<std::size_t>(l) * D;
                double val = 0.0;
                for (int e = 0, x = 0; e < Di; ++e)
                  if (s.fixed == nullptr || !s.fixed[e]) val += mvec[x++] * sh_l[e];
                if (k >= l)
                  phi_kl[static_cast<std::size_t>(k) * (static_cast<std::size_t>(k) + 1) / 2 + static_cast<std::size_t>(l)] -=
                      0.5 * val;
                if (l >= k)
                  phi_kl[static_cast<std::size_t>(l) * (static_cast<std::size_t>(l) + 1) / 2 + static_cast<std::size_t>(k)] -=
                      0.5 * val;
              }
            }
          }
        }
      }

      if (Li > 0 && along.shift != nullptr && entries.shift != nullptr) {
        idx1[0] = 0;
        if (detail::break_point_law_derivative<3, 0>(law, st, w1, idx1, Li, der3, extra, w1 + D)) {
          if (out.third != nullptr)
            for (std::size_t q = 0; q < L3; ++q) E_Pbbb[q] += w * der3[q];
          for (int x = 0; x < Li; ++x) mvec[x] = 0.0;
          std::size_t q = 0;
          for (int i = 0; i < Li; ++i) {
            for (int j = i; j < Li; ++j) {
              for (int l = j; l < Li; ++l, ++q) {
                const double v = der3[q];
                if (v == 0.0) continue;
                const double wv = w * v;
                if (i == j && j == l) {
                  mvec[i] += v * Q_at(i, i);
                  if (out.pair != nullptr) U[pack2(i, i)] += wv * omega[i];
                } else if (i == j) {
                  mvec[l] += v * Q_at(i, i);
                  mvec[i] += 2.0 * v * Q_at(l, i);
                  if (out.pair != nullptr) {
                    U[pack2(i, i)] += wv * omega[l];
                    U[pack2(l, i)] += wv * omega[i];
                  }
                } else if (j == l) {
                  mvec[i] += v * Q_at(j, j);
                  mvec[j] += 2.0 * v * Q_at(j, i);
                  if (out.pair != nullptr) {
                    U[pack2(j, j)] += wv * omega[i];
                    U[pack2(j, i)] += wv * omega[j];
                  }
                } else {
                  mvec[i] += 2.0 * v * Q_at(l, j);
                  mvec[j] += 2.0 * v * Q_at(l, i);
                  mvec[l] += 2.0 * v * Q_at(j, i);
                  if (out.pair != nullptr) {
                    U[pack2(j, i)] += wv * omega[l];
                    U[pack2(l, i)] += wv * omega[j];
                    U[pack2(l, j)] += wv * omega[i];
                  }
                }
              }
            }
          }
          for (int a = 0; a < mi; ++a) {
            const double* sh_a = entries.shift + static_cast<std::size_t>(a) * D;
            double acc = 0.0;
            for (int e = 0, x = 0; e < Di; ++e)
              if (s.fixed == nullptr || !s.fixed[e]) acc += mvec[x++] * sh_a[e];
            c0_a[a] += acc;
          }
        }
        if (out.pair != nullptr) {
          idx1[0] = 0;
          if (detail::break_point_law_derivative<4, 0>(law, st, w1, idx1, Li, der4, extra, w1 + D))
            for (std::size_t q = 0; q < L4; ++q) E_Pbbbb[q] += w * der4[q];
        }
      }

      if (Ti > 0 && entries.theta != nullptr && Li > 0) {
        for (int t = 0; t < Ti; ++t) {
          idx1[0] = t;
          if (along.shift != nullptr || (entries.shift != nullptr && out.pair != nullptr)) {
            if (detail::break_point_law_derivative<1, 1>(law, st, w1, idx1, Li, der, extra, w1 + D)) {
              if (entries.shift != nullptr && out.pair != nullptr) {
                double* Vt = V + static_cast<std::size_t>(t) * L;
                for (int x = 0; x < Li; ++x) Vt[x] += w * ct * der[x];
              }
              if (along.shift != nullptr) {
                for (int k = 0; k < pi; ++k) {
                  const double* sh_k = along.shift + static_cast<std::size_t>(k) * D;
                  double ap = 0.0, bp = 0.0;
                  for (int e = 0, x = 0; e < Di; ++e) {
                    if (s.fixed != nullptr && s.fixed[e]) continue;
                    const double term = sh_k[e] * der[x++];
                    if (s.carried == nullptr || !s.carried[e]) ap += term;
                    bp += term;
                  }
                  double* pka = phi_ka + static_cast<std::size_t>(k) * m;
                  double* qka = q_ka + static_cast<std::size_t>(k) * m;
                  for (int a = 0; a < mi; ++a) {
                    const double tau = entries.theta[static_cast<std::size_t>(a) * T + static_cast<std::size_t>(t)];
                    pka[a] += ap * tau;
                    qka[a] += bp * tau;
                  }
                }
              }
            }
          }
          if (along.shift != nullptr) {
            if (detail::break_point_law_derivative<2, 1>(law, st, w1, idx1, Li, der2, extra, w1 + D)) {
              const double quad = contract_sym2_Q(der2);
              for (int a = 0; a < mi; ++a)
                c0_a[a] -= entries.theta[static_cast<std::size_t>(a) * T + static_cast<std::size_t>(t)] * quad;
              if (out.third != nullptr) {
                double* ep = E_Pbbt + static_cast<std::size_t>(t) * L2;
                for (std::size_t q = 0; q < L2; ++q) ep[q] += w * der2[q];
              }
              if (entries.shift != nullptr && out.pair != nullptr) {
                double* Vt = V + static_cast<std::size_t>(t) * L;
                for (int x = 0; x < Li; ++x) {
                  double dot = 0.0;
                  for (int y = 0; y < Li; ++y) dot += der2[pack2(x, y)] * omega[y];
                  Vt[x] -= w * dot;
                }
              }
            }
            if (entries.shift != nullptr && out.pair != nullptr) {
              if (detail::break_point_law_derivative<3, 1>(law, st, w1, idx1, Li, der3, extra, w1 + D)) {
                contract_sym3_Q(der3, mvec);
                double* Vt = V + static_cast<std::size_t>(t) * L;
                for (int x = 0; x < Li; ++x) Vt[x] += w * mvec[x];
              }
            }
          }
        }
      }

      if (Ti > 0 && entries.theta != nullptr && out.pair != nullptr) {
        for (int t = 0; t < Ti; ++t) {
          for (int v = 0; v <= t; ++v) {
            int idx2[2] = {v, t};
            const std::size_t tv = static_cast<std::size_t>(t) * (static_cast<std::size_t>(t) + 1) / 2 +
                                   static_cast<std::size_t>(v);
            if (detail::break_point_law_derivative<0, 2>(law, st, w1, idx2, Li, der, extra, w1 + D))
              Z[tv] -= w * ct * der[0];
            if (Li > 0 && along.shift != nullptr) {
              if (detail::break_point_law_derivative<1, 2>(law, st, w1, idx2, Li, der, extra, w1 + D)) {
                double dot = 0.0;
                for (int x = 0; x < Li; ++x) dot += der[x] * omega[x];
                Z[tv] += w * dot;
              }
              if (detail::break_point_law_derivative<2, 2>(law, st, w1, idx2, Li, der2, extra, w1 + D))
                Z[tv] -= w * contract_sym2_Q(der2);
            }
          }
        }
      }
    }

    // Scores parts of first, third and pair.
    if (out.first != nullptr) {
      for (int a = 0; a < mi; ++a) {
        double val = c0_a[a] + ct * qe_r[a];
        for (int k = 0; k < pi; ++k) {
          const double alk = q_r[k] - tk_val(k);
          const std::size_t ka = static_cast<std::size_t>(k) * m + static_cast<std::size_t>(a);
          val += alk * phi_ka[ka] + phi_r[k] * q_ka[ka];
        }
        out.first[a] += w * val;
      }
    }
    if (out.third != nullptr) {
      for (int k = 0; k < pi; ++k) {
        for (int l = 0; l <= k; ++l) {
          const std::size_t kl = static_cast<std::size_t>(k) * (static_cast<std::size_t>(k) + 1) / 2 +
                                 static_cast<std::size_t>(l);
          const double pkl = phi_kl[kl] + 0.5 * (phi_r[k] * q_r[l] + phi_r[l] * q_r[k]);
          for (int a = 0; a < mi; ++a) {
            const std::size_t ka = static_cast<std::size_t>(k) * m + static_cast<std::size_t>(a);
            const std::size_t la = static_cast<std::size_t>(l) * m + static_cast<std::size_t>(a);
            out.third[static_cast<std::size_t>(a) * p2 + kl] +=
                w * (0.5 * (q_r[l] * phi_ka[ka] + q_r[k] * phi_ka[la] + phi_r[k] * q_ka[la] + phi_r[l] * q_ka[ka]) +
                     pkl * qe_r[a]);
          }
        }
      }
    }
    if (out.pair != nullptr) {
      if (first_p2) {
        for (std::size_t i = 0; i < p * m; ++i) {
          phi_ka0[i] = phi_ka[i];
          q_ka0[i] = q_ka[i];
        }
        first_p2 = false;
      }
      for (std::size_t i = 0; i < p * m; ++i) {
        phi_ka[i] -= phi_ka0[i];
        q_ka[i] -= q_ka0[i];
        mphi_ka[i] += w * phi_ka[i];
        mq_ka[i] += w * q_ka[i];
      }
      for (int a = 0; a < mi; ++a) {
        double xa = c0_a[a];
        for (int k = 0; k < pi; ++k) {
          const double alk = q_r[k] - tk_val(k);
          const std::size_t ka = static_cast<std::size_t>(k) * m + static_cast<std::size_t>(a);
          xa += alk * phi_ka[ka] + phi_r[k] * q_ka[ka];
        }
        tmp_m[a] = xa;
      }
      for (int a = 0; a < mi; ++a) {
        const double xa = tmp_m[a], qa = qe_r[a];
        for (int b = 0; b <= a; ++b) {
          double sc = xa * qe_r[b] + tmp_m[b] * qa + ct * qa * qe_r[b];
          for (int k = 0; k < pi; ++k) {
            const std::size_t ka = static_cast<std::size_t>(k) * m + static_cast<std::size_t>(a);
            const std::size_t kb = static_cast<std::size_t>(k) * m + static_cast<std::size_t>(b);
            sc += phi_ka[ka] * q_ka[kb] + phi_ka[kb] * q_ka[ka];
          }
          out.pair[static_cast<std::size_t>(a) * (static_cast<std::size_t>(a) + 1) / 2 + static_cast<std::size_t>(b)] +=
              w * sc;
        }
      }
    }
  }

  // Law part of third, after the points.
  if (out.third != nullptr && Li > 0 && along.shift != nullptr) {
    if (entries.shift != nullptr) {
      for (int k = 0; k < pi; ++k) {
        const double* sh_k = along.shift + static_cast<std::size_t>(k) * D;
        for (int l = 0; l <= k; ++l) {
          const double* sh_l = along.shift + static_cast<std::size_t>(l) * D;
          const std::size_t kl = static_cast<std::size_t>(k) * (static_cast<std::size_t>(k) + 1) / 2 +
                                 static_cast<std::size_t>(l);
          for (int z = 0; z < Li; ++z) mvec[z] = 0.0;
          for (int ex = 0, x = 0; ex < Di; ++ex) {
            if (s.fixed != nullptr && s.fixed[ex]) continue;
            const double akx = (s.carried != nullptr && s.carried[ex]) ? 0.0 : sh_k[ex];
            const double alx = (s.carried != nullptr && s.carried[ex]) ? 0.0 : sh_l[ex];
            for (int ey = 0, y = 0; ey < Di; ++ey) {
              if (s.fixed != nullptr && s.fixed[ey]) continue;
              const double ab = 0.5 * (akx * sh_l[ey] + alx * sh_k[ey]);
              if (ab != 0.0) {
                for (int z = 0; z < Li; ++z) {
                  int c3[3] = {x, y, z};
                  mvec[z] += ab * E_Pbbb[detail::break_point_tuple_position<3>(Li, c3)];
                }
              }
              ++y;
            }
            ++x;
          }
          for (int a = 0; a < mi; ++a) {
            const double* sh_a = entries.shift + static_cast<std::size_t>(a) * D;
            double acc = 0.0;
            for (int e = 0, z = 0; e < Di; ++e)
              if (s.fixed == nullptr || !s.fixed[e]) acc += mvec[z++] * sh_a[e];
            out.third[static_cast<std::size_t>(a) * p2 + kl] += acc;
          }
        }
      }
    }
    if (entries.theta != nullptr && Ti > 0) {
      for (int t = 0; t < Ti; ++t) {
        const double* ep = E_Pbbt + static_cast<std::size_t>(t) * L2;
        for (int k = 0; k < pi; ++k) {
          const double* sh_k = along.shift + static_cast<std::size_t>(k) * D;
          for (int l = 0; l <= k; ++l) {
            const double* sh_l = along.shift + static_cast<std::size_t>(l) * D;
            const std::size_t kl = static_cast<std::size_t>(k) * (static_cast<std::size_t>(k) + 1) / 2 +
                                   static_cast<std::size_t>(l);
            double quad = 0.0;
            for (int ex = 0, x = 0; ex < Di; ++ex) {
              if (s.fixed != nullptr && s.fixed[ex]) continue;
              const double akx = (s.carried != nullptr && s.carried[ex]) ? 0.0 : sh_k[ex];
              const double alx = (s.carried != nullptr && s.carried[ex]) ? 0.0 : sh_l[ex];
              for (int ey = 0, y = 0; ey < Di; ++ey) {
                if (s.fixed != nullptr && s.fixed[ey]) continue;
                const double ab = 0.5 * (akx * sh_l[ey] + alx * sh_k[ey]);
                if (ab != 0.0) quad += ab * ep[pack2(x, y)];
                ++y;
              }
              ++x;
            }
            for (int a = 0; a < mi; ++a)
              out.third[static_cast<std::size_t>(a) * p2 + kl] -=
                  entries.theta[static_cast<std::size_t>(a) * T + static_cast<std::size_t>(t)] * quad;
          }
        }
      }
    }
  }

  // Score mean terms and law part of pair, after the points.
  if (out.pair != nullptr) {
    for (int a = 0; a < mi; ++a) {
      for (int b = 0; b <= a; ++b) {
        double sub = 0.0;
        for (int k = 0; k < pi; ++k) {
          const std::size_t ka = static_cast<std::size_t>(k) * m + static_cast<std::size_t>(a);
          const std::size_t kb = static_cast<std::size_t>(k) * m + static_cast<std::size_t>(b);
          sub += mphi_ka[ka] * QQ[kb] + mphi_ka[kb] * QQ[ka] +
                 mq_ka[ka] * PQ[kb] + mq_ka[kb] * PQ[ka] +
                 PQ[ka] * QQ[kb] + PQ[kb] * QQ[ka] +
                 mphi_ka[ka] * mq_ka[kb] + mphi_ka[kb] * mq_ka[ka];
        }
        out.pair[static_cast<std::size_t>(a) * (static_cast<std::size_t>(a) + 1) / 2 + static_cast<std::size_t>(b)] -=
            sub;
      }
    }

    if (Li > 0 && entries.shift != nullptr) {
      if (along.shift != nullptr) {
        std::size_t u_idx = 0;
        for (int x = 0; x < Li; ++x) {
          for (int y = 0; y <= x; ++y, ++u_idx) {
            double sum = 0.0;
            for (int z = 0; z < Li; ++z) {
              for (int ww = 0; ww < z; ++ww) {
                int c4[4] = {x, y, z, ww};
                sum += 2.0 * E_Pbbbb[detail::break_point_tuple_position<4>(Li, c4)] * Q_at(z, ww);
              }
              int c4[4] = {x, y, z, z};
              sum += E_Pbbbb[detail::break_point_tuple_position<4>(Li, c4)] * Q_at(z, z);
            }
            U[u_idx] -= sum;
          }
        }
      }
      for (int a = 0; a < mi; ++a) {
        const double* sh_a = entries.shift + static_cast<std::size_t>(a) * D;
        for (int e = 0, x = 0; e < Di; ++e)
          if (s.fixed == nullptr || !s.fixed[e]) bvec[x++] = sh_a[e];
        for (int x = 0; x < Li; ++x) {
          double acc = 0.0;
          for (int y = 0; y < Li; ++y) acc += U[pack2(x, y)] * bvec[y];
          mvec[x] = acc;
        }
        for (int b = 0; b <= a; ++b) {
          const double* sh_b = entries.shift + static_cast<std::size_t>(b) * D;
          double acc = 0.0;
          for (int e = 0, x = 0; e < Di; ++e)
            if (s.fixed == nullptr || !s.fixed[e]) acc += mvec[x++] * sh_b[e];
          out.pair[static_cast<std::size_t>(a) * (static_cast<std::size_t>(a) + 1) / 2 + static_cast<std::size_t>(b)] +=
              acc;
        }
      }
    }

    if (Ti > 0 && Li > 0 && entries.theta != nullptr && entries.shift != nullptr) {
      for (int t = 0; t < Ti; ++t) {
        const double* Vt = V + static_cast<std::size_t>(t) * L;
        for (int a = 0; a < mi; ++a) {
          const double* sh_a = entries.shift + static_cast<std::size_t>(a) * D;
          double acc = 0.0;
          for (int e = 0, x = 0; e < Di; ++e)
            if (s.fixed == nullptr || !s.fixed[e]) acc += Vt[x++] * sh_a[e];
          tmp_m[a] = acc;
        }
        for (int a = 0; a < mi; ++a) {
          const double ta = entries.theta[static_cast<std::size_t>(a) * T + static_cast<std::size_t>(t)];
          for (int b = 0; b <= a; ++b) {
            const double tb = entries.theta[static_cast<std::size_t>(b) * T + static_cast<std::size_t>(t)];
            out.pair[static_cast<std::size_t>(a) * (static_cast<std::size_t>(a) + 1) / 2 + static_cast<std::size_t>(b)] +=
                ta * tmp_m[b] + tb * tmp_m[a];
          }
        }
      }
    }

    if (Ti > 0 && entries.theta != nullptr) {
      for (int a = 0; a < mi; ++a) {
        const double* ta = entries.theta + static_cast<std::size_t>(a) * T;
        for (int b = 0; b <= a; ++b) {
          const double* tb = entries.theta + static_cast<std::size_t>(b) * T;
          double acc = 0.0;
          for (int t = 0; t < Ti; ++t) {
            for (int v = 0; v < t; ++v)
              acc += Z[static_cast<std::size_t>(t) * (static_cast<std::size_t>(t) + 1) / 2 + static_cast<std::size_t>(v)] *
                     (ta[t] * tb[v] + ta[v] * tb[t]);
            acc += Z[static_cast<std::size_t>(t) * (static_cast<std::size_t>(t) + 1) / 2 + static_cast<std::size_t>(t)] *
                   ta[t] * tb[t];
          }
          out.pair[static_cast<std::size_t>(a) * (static_cast<std::size_t>(a) + 1) / 2 + static_cast<std::size_t>(b)] +=
              acc;
        }
      }
    }
  }

  return res;
}

}  // namespace laplace::engine
