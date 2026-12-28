#pragma once

// Fourth derivatives, twice along the same directions and summed over them, and third derivatives, of the log-density and
// of the order probability of one subject with Gaussian rows and up to two random break-points, the nodes held
// (laplace::engine).

#include <laplace/core/config.hpp>
#include <laplace/engine/break_point_positions_third.hpp>

#include <Kokkos_Core.hpp>

#include <cstddef>

namespace laplace::engine {

/**
 * \ingroup engine_break_point
 * \brief What break_point_positions_log_density_fourth() reads along its directions.
 *
 * With \f$n\f$ the number of free directions \f$c\f$ and \f$m\f$ that of the repeated directions \f$r_k\f$. The derivatives
 * are those of the log-density at the same nodes.
 */
struct break_point_fourth_input {
  /// The free directions \f$c\f$: changes of every quantity of the subject.
  break_point_directions free;
  /// The repeated directions \f$r_k\f$: `mean` and `y` only.
  break_point_directions repeated;
  /// The log-density.
  double value = 0.0;
  /// Its derivative along each \f$c\f$ (length \f$n\f$).
  const double* first_free = nullptr;
  /// Its derivative along each \f$r_k\f$ (length \f$m\f$).
  const double* first = nullptr;
  /// Its second derivatives along \f$c\f$ and \f$r_k\f$, by rows, a row for each \f$c\f$ (length \f$n m\f$).
  const double* second_free = nullptr;
  /// Its second derivatives along \f$r_k\f$ and \f$r_l\f$, \f$k \ge l\f$, at \f$k(k+1)/2 + l\f$.
  const double* second = nullptr;
  /// The coefficients \f$t_k\f$ of the direction \f$s = \sum_k t_k r_k\f$ (length \f$m\f$).
  const double* star = nullptr;
};

/**
 * \ingroup engine_break_point
 * \brief Where break_point_positions_log_density_fourth() writes.
 */
struct break_point_fourth_output {
  /// \f$\ell[c, r_k, r_l]\f$, \f$k \ge l\f$, at \f$c\, m(m+1)/2 + k(k+1)/2 + l\f$.
  double* third = nullptr;
  /// \f$\ell[c, d, s]\f$, \f$c \ge d\f$, at \f$c(c+1)/2 + d\f$.
  double* third_star = nullptr;
  /// \f$\sum_k \ell[c, d, r_k, r_k]\f$, in the same order.
  double* fourth = nullptr;
};

namespace detail {

// The logarithm q of the term of a choice of the positions is, but for a part that is the same at every choice, the one of
// a Gaussian integral. Stack h = (prior mean m; sums xi of the rows against the responses) and N = diag(Sigma, -Lambda),
// Sigma the prior covariance matrix and Lambda the information of the rows, and let u = (dq/dm; dq/dxi). Then, for moves in
// which h and N change linearly,
//   dq = u' dh + u' dN u / 2 + tr(Q dN) / 2,   du = Q (dh + dN u),   dQ = Q dN Q,
// with Q the matrix below. Along a repeated direction N does not move, so q is quadratic along these. With h_k the move
// of h along r_k, h_ck that of h_k along c (the weights of the rows change), g_k = Q h_k and y_ck = h_ck + N_c g_k:
//   q_k = u' h_k,  q_kl = h_k' g_l,  q_ck = y_ck' u + h_c' g_k,  q_ckl = y_ck' g_l + h_cl' g_k,
//   q_cdk = y_ck' u_d + y_dk' u_c,   q_cdkk = 2 y_ck' Q y_dk,    q_cd = z_c' Q z_d + tr(Q N_c Q N_d) / 2,  z_c = h_c + N_c u.
constexpr int break_point_stack_max = 14;  // 6 effects, 2 positions, 6 sums of the rows

struct break_point_stack {
  int n = 0, top = 0;  // length, and that of the prior part
  double u[break_point_stack_max] = {};
  double q[break_point_stack_max * break_point_stack_max] = {};
};

struct break_point_free_direction {
  double h[break_point_stack_max], covariance[64], lambda[36];
  double z[break_point_stack_max], u[break_point_stack_max], qn[break_point_stack_max * break_point_stack_max];
  double constant, first, w;  // w: derivative of the W of the choice
  int rows;                   // whether a variance or a response moves
};

struct break_point_repeated_direction {
  double h[break_point_stack_max], g[break_point_stack_max];
  double all0, all1, constant, first;
};

struct break_point_mixed_direction {
  double h[6], y[break_point_stack_max], qy[break_point_stack_max];
  double all0, all1, constant, second;
};

template <bool WithRows>
LAPLACE_HD void break_point_stack_set(const break_point_positions_prior& p, const double* t, const break_point_rows_term& w,
                                      const break_point_positions_solution& r, break_point_stack& s) {
  const int q = p.q, K = p.K;
  s.top = q + K;
  s.n = WithRows ? 2 * q + K : q + K;
  const int n = s.n;
  for (int i = 0; i < n * n; ++i) s.q[i] = 0.0;
  for (int i = 0; i < n; ++i) s.u[i] = 0.0;
  for (int k = 0; k < K; ++k) {
    s.u[q + k] = t[k];
    for (int l = 0; l < K; ++l) s.q[(q + k) * n + q + l] = -p.precision[break_point_sym_index(k, l)];
  }
  if constexpr (WithRows) {
    const int top = s.top;
    double gk[12], pk[12];  // G kappa, kappa' P
    for (int e = 0; e < q; ++e) {
      s.u[e] = w.v[e];
      s.u[top + e] = r.e[e];
      for (int f = 0; f < q; ++f) {
        s.q[e * n + f] = -r.g[e * q + f];
        s.q[e * n + top + f] = s.q[(top + f) * n + e] = r.inverse[e * q + f];
        s.q[(top + e) * n + top + f] = r.a[e * q + f];
      }
      for (int k = 0; k < K; ++k) {
        s.u[q + k] -= p.kappa[e * K + k] * w.v[e];
        double a = 0.0, b = 0.0;
        for (int f = 0; f < q; ++f) {
          a += r.g[e * q + f] * p.kappa[f * K + k];
          b += r.inverse[f * q + e] * p.kappa[f * K + k];
        }
        gk[e * K + k] = a;
        pk[e * K + k] = b;
        s.q[e * n + q + k] = s.q[(q + k) * n + e] = a;
        s.q[(top + e) * n + q + k] = s.q[(q + k) * n + top + e] = -b;
      }
    }
    for (int k = 0; k < K; ++k)
      for (int l = 0; l < K; ++l)
        for (int e = 0; e < q; ++e) s.q[(q + k) * n + q + l] -= p.kappa[e * K + k] * gk[e * K + l];
  }
}

LAPLACE_HD double break_point_dot(const double* a, const double* b, int n) {
  double t = 0.0;
  for (int i = 0; i < n; ++i) t += a[i] * b[i];
  return t;
}

// out = N_c x + what is in out.
LAPLACE_HD void break_point_stack_move(const break_point_stack& s, const break_point_free_direction& c, const double* x, double* out) {
  const int top = s.top, q = s.n - top;
  for (int i = 0; i < top; ++i) out[i] += break_point_dot(c.covariance + i * top, x, top);
  if (c.rows)
    for (int i = 0; i < q; ++i) out[top + i] -= break_point_dot(c.lambda + i * q, x + top, q);
}

// Every array of the pass, in one scratch.
struct break_point_fourth_work {
  double *base, *free_sums, *repeated_sums, *mixed_sums;
  break_point_free_direction* c;
  break_point_repeated_direction* r;
  break_point_mixed_direction* cr;
};

template <bool WithRows>
LAPLACE_HD void break_point_positions_fourth(const break_point_subject& u, const break_point_nodes* nodes, int per_panel,
                                             const break_point_fourth_input& in, const break_point_fourth_work& at,
                                             const break_point_fourth_output& out) {
  const int nc = in.free.n_directions, m = in.repeated.n_directions, n = u.n_rows, K = u.n_break_points, stride = n + 1;
  const int cc = nc * (nc + 1) / 2, mm = m * (m + 1) / 2;
  break_point_positions_prior p;
  break_point_row_sums s;
  bool usable = in.value - in.value == 0.0 && break_point_positions_set(u, p);
  if constexpr (WithRows) usable = usable && break_point_row_sums_set(u, at.base, s);
  const double fill = usable || in.value < 0.0 ? 0.0 : break_point_quiet_nan();
  for (int i = 0; i < nc * mm; ++i) out.third[i] = fill;
  for (int i = 0; i < cc; ++i) out.third_star[i] = out.fourth[i] = fill;
  if (!usable) return;
  const int q = p.q, p0 = q + K, packed = break_point_packed_size(p0), five = 5 * stride;
  const auto place = [&](int i) { return i < q ? p.effect[i] : p.position[i - q]; };  // of an entry of the stack in the prior

  for (int i = 0; i < nc; ++i) {
    break_point_free_direction& c = at.c[i];
    for (int e = 0; e < p0; ++e) {
      c.h[e] = in.free.mean[i * p0 + place(e)];
      for (int f = 0; f < p0; ++f) c.covariance[e * p0 + f] = in.free.covariance[i * packed + break_point_sym_index(place(e), place(f))];
    }
    c.constant = -in.first_free[i];
    c.rows = 0;
    if constexpr (WithRows) {
      break_point_positions_direction d;
      break_point_row_sums t;
      double* a = at.free_sums + i * (five + 5);
      break_point_direction_rows_set(u, s, in.free.y + i * n, in.free.variance + i * n, a, d, t);
      a[five] = t.all0, a[five + 1] = t.all1, a[five + 2] = t.all2, a[five + 3] = t.ally0, a[five + 4] = t.ally1;
      c.rows = d.rows;
      c.constant += d.constant;
    }
  }
  // Sums from each row on of a weight times what a repeated direction does to the responses.
  const auto response = [&](const auto& weight, const double* dy, double* a, double& all0, double& all1) {
    double *b0 = a, *b1 = a + stride;
    b0[n] = b1[n] = all0 = all1 = 0.0;
    for (int i = n - 1; i >= 0; --i) {
      const double g = i + 1 < n ? u.z[i + 1] - u.z[i] : 0.0, w = weight(i) * dy[i];
      b1[i] = b1[i + 1] + g * b0[i + 1];
      b0[i] = b0[i + 1] + w;
      all0 += w;
      all1 += w * (u.z[i] - u.z0);
    }
  };
  for (int k = 0; k < m; ++k) {
    break_point_repeated_direction& r = at.r[k];
    for (int e = 0; e < p0; ++e) r.h[e] = in.repeated.mean[k * p0 + place(e)];
    r.constant = -in.first[k];
    if constexpr (WithRows) {
      const double* dy = in.repeated.y + k * n;
      response([&](int i) { return 1.0 / u.variance[i]; }, dy, at.repeated_sums + k * 2 * stride, r.all0, r.all1);
      for (int i = 0; i < n; ++i) r.constant -= s.residual[i] / u.variance[i] * dy[i];
    }
  }
  for (int i = 0; i < nc; ++i)
    for (int k = 0; k < m; ++k) {
      break_point_mixed_direction& a = at.cr[i * m + k];
      a.constant = -in.second_free[i * m + k];
      if constexpr (WithRows) {
        const double *dy = in.repeated.y + k * n, *dv = in.free.variance + i * n, *y = in.free.y + i * n;
        const auto weight = [&](int j) { return -dv[j] / (u.variance[j] * u.variance[j]); };
        response(weight, dy, at.mixed_sums + (i * m + k) * 2 * stride, a.all0, a.all1);
        for (int j = 0; j < n; ++j) a.constant -= (weight(j) * s.residual[j] + y[j] / u.variance[j]) * dy[j];
        for (int l = 0; l <= k; ++l)
          for (int j = 0; j < n; ++j) out.third[i * mm + k * (k + 1) / 2 + l] -= weight(j) * dy[j] * in.repeated.y[l * n + j];
      }
    }
  double same = 0.0;  // the part of W that is the same at every choice
  for (int k = 0; k < m; ++k) {
    same -= in.second[k * (k + 1) / 2 + k];
    if constexpr (WithRows)
      for (int i = 0; i < n; ++i) same -= in.repeated.y[k * n + i] * in.repeated.y[k * n + i] / u.variance[i];
  }

  break_point_visit_positions(u, p, nodes, per_panel, [&](const double* x, const int* from, double log_weight, double sign) {
    double t[2];
    break_point_rows_term w;
    double l = log_weight + break_point_positions_density(p, x, t);
    if constexpr (WithRows) l += break_point_rows_given_positions(u, p, s, x, from, t, w);
    if (!(l > in.value - break_point_negligible)) return;
    const double weight = sign * Kokkos::exp(l - in.value);
    break_point_positions_solution solved;
    if constexpr (WithRows) break_point_positions_solve(p, w, solved);
    break_point_stack b;
    break_point_stack_set<WithRows>(p, t, w, solved, b);
    const int N = b.n;

    double W = same, star = 0.0;
    for (int k = 0; k < m; ++k) {
      break_point_repeated_direction& r = at.r[k];
      if constexpr (WithRows) {
        const double* a = at.repeated_sums + k * 2 * stride;
        break_point_rows_response(u, p, a, a + stride, r.all0, r.all1, x, from, r.h + p0);
      }
      break_point_matrix_vector(b.q, r.h, N, r.g);
      r.first = r.constant + break_point_dot(b.u, r.h, N);
      W += r.first * r.first + break_point_dot(r.h, r.g, N);
      star += in.star[k] * r.first;
    }
    for (int i = 0; i < nc; ++i) {
      break_point_free_direction& c = at.c[i];
      if constexpr (WithRows) {
        for (int e = 0; e < q; ++e) c.h[p0 + e] = 0.0;
        if (c.rows) {
          double* a = at.free_sums + i * (five + 5);
          break_point_row_sums r;
          r.s0 = a, r.s1 = a + stride, r.s2 = a + 2 * stride, r.y0 = a + 3 * stride, r.y1 = a + 4 * stride;
          r.residual = nullptr;
          r.all0 = a[five], r.all1 = a[five + 1], r.all2 = a[five + 2], r.ally0 = a[five + 3], r.ally1 = a[five + 4];
          break_point_rows_information(u, p, r, x, from, c.lambda, c.h + p0);
        }
      }
      for (int e = 0; e < N; ++e) c.z[e] = c.h[e];
      break_point_stack_move(b, c, b.u, c.z);
      break_point_matrix_vector(b.q, c.z, N, c.u);
      c.first = c.constant + 0.5 * (break_point_dot(b.u, c.h, N) + break_point_dot(b.u, c.z, N));
      for (int e = 0; e < N; ++e) {  // Q N_c, by rows: N_c and Q are symmetric
        double* row = c.qn + e * N;
        for (int f = 0; f < N; ++f) row[f] = 0.0;
        break_point_stack_move(b, c, b.q + e * N, row);
        c.first += 0.5 * row[e];
      }
      c.w = 0.0;
      for (int k = 0; k < m; ++k) {
        break_point_mixed_direction& a = at.cr[i * m + k];
        const break_point_repeated_direction& r = at.r[k];
        for (int e = 0; e < N; ++e) a.y[e] = 0.0;
        if constexpr (WithRows) {
          const double* sums = at.mixed_sums + (i * m + k) * 2 * stride;
          break_point_rows_response(u, p, sums, sums + stride, a.all0, a.all1, x, from, a.h);
          for (int e = 0; e < q; ++e) a.y[p0 + e] = a.h[e];
        }
        break_point_stack_move(b, c, r.g, a.y);
        break_point_matrix_vector(b.q, a.y, N, a.qy);
        a.second = a.constant + break_point_dot(a.y, b.u, N) + break_point_dot(c.h, r.g, N);
        for (int j = 0; j <= k; ++j) {
          const break_point_repeated_direction& o = at.r[j];
          double three = break_point_dot(a.y, o.g, N);
          if constexpr (WithRows) three += break_point_dot(at.cr[i * m + j].h, r.g + p0, q);
          const double pair = break_point_dot(r.h, o.g, N);
          out.third[i * mm + k * (k + 1) / 2 + j] +=
              weight * (c.first * (r.first * o.first + pair) + a.second * o.first + at.cr[i * m + j].second * r.first + three);
          if (j == k) c.w += three + 2.0 * r.first * a.second;
        }
      }
    }
    for (int i = 0, a = 0; i < nc; ++i)
      for (int j = 0; j <= i; ++j, ++a) {
        const break_point_free_direction &c = at.c[i], &d = at.c[j];
        double both = c.first * d.first + break_point_dot(c.z, d.u, N), four = 0.0, three = 0.0;
        for (int e = 0; e < N; ++e)
          for (int f = 0; f < N; ++f) both += 0.5 * c.qn[e * N + f] * d.qn[f * N + e];
        for (int k = 0; k < m; ++k) {
          const break_point_mixed_direction &g = at.cr[i * m + k], &h = at.cr[j * m + k];
          const double cdk = break_point_dot(g.y, d.u, N) + break_point_dot(h.y, c.u, N);
          four += 2.0 * (g.second * h.second + at.r[k].first * cdk + break_point_dot(g.y, h.qy, N));
          three += in.star[k] * (c.first * h.second + d.first * g.second + cdk);
        }
        out.fourth[a] += weight * (both * W + d.first * c.w + c.first * d.w + four);
        out.third_star[a] += weight * (both * star + three);
      }
  });
}

LAPLACE_HD break_point_fourth_work break_point_fourth_place(double* work, int n_rows, int nc, int m) {
  const std::size_t stride = static_cast<std::size_t>(n_rows) + 1, c = static_cast<std::size_t>(nc), r = static_cast<std::size_t>(m);
  break_point_fourth_work w;
  w.base = work;
  w.free_sums = w.base + 11 * stride;
  w.repeated_sums = w.free_sums + c * (5 * stride + 5);
  w.mixed_sums = w.repeated_sums + 2 * r * stride;
  w.c = reinterpret_cast<break_point_free_direction*>(w.mixed_sums + 2 * c * r * stride);
  w.r = reinterpret_cast<break_point_repeated_direction*>(w.c + c);
  w.cr = reinterpret_cast<break_point_mixed_direction*>(w.r + r);
  return w;
}

}  // namespace detail

/**
 * \ingroup engine_break_point
 * \brief Length in `double` elements of the scratch of break_point_positions_log_density_fourth().
 * \param n_rows Number of rows.
 * \param n_free Number of free directions.
 * \param n_repeated Number of repeated directions.
 * \return The length; 0 for a negative argument.
 */
LAPLACE_HD std::size_t break_point_positions_fourth_work_size(int n_rows, int n_free, int n_repeated) {
  if (n_rows < 0 || n_free < 0 || n_repeated < 0) return 0;
  const std::size_t stride = static_cast<std::size_t>(n_rows) + 1, c = static_cast<std::size_t>(n_free), r = static_cast<std::size_t>(n_repeated);
  const std::size_t bytes = c * sizeof(detail::break_point_free_direction) + r * sizeof(detail::break_point_repeated_direction) +
                            c * r * sizeof(detail::break_point_mixed_direction);
  return 11 * stride + c * (5 * stride + 5) + 2 * r * stride + 2 * c * r * stride + bytes / sizeof(double) + 1;
}

/**
 * \ingroup engine_break_point
 * \brief Third and fourth derivatives of break_point_positions_log_density() that have at least one repeated direction.
 *
 * Along the free directions the prior mean, the prior covariance matrix, the inverse \f$w\f$ of the variances and the
 * products \f$w y\f$ move linearly, with the first changes of the variances and of the responses that the directions give.
 * The repeated directions move the prior mean and the responses linearly, whatever the variances. Where the parameters of the
 * caller move these quantities in a curved way, the caller adds the lower order times their second derivatives.
 *
 * \param u Subject data and Gaussian prior, with 0, 1 or 2 break-points.
 * \param nodes One set of nodes for each position, held.
 * \param per_panel Gauss-Legendre points of a panel.
 * \param in The directions and the derivatives of lower order along them.
 * \param work Scratch of length break_point_positions_fourth_work_size().
 * \param out Where the derivatives go; NaN where the value is NaN, 0 where it is minus infinity.
 */
LAPLACE_HD void break_point_positions_log_density_fourth(const break_point_subject& u, const break_point_nodes* nodes, int per_panel,
                                                         const break_point_fourth_input& in, double* work,
                                                         const break_point_fourth_output& out) {
  detail::break_point_positions_fourth<true>(
      u, nodes, per_panel, in, detail::break_point_fourth_place(work, u.n_rows, in.free.n_directions, in.repeated.n_directions), out);
}

/**
 * \ingroup engine_break_point
 * \brief As break_point_positions_log_density_fourth(), for break_point_positions_log_order_probability().
 * \param u Gaussian prior of the subject; its rows are not read.
 * \param nodes One set of nodes for each position, held.
 * \param per_panel Gauss-Legendre points of a panel.
 * \param in The directions, of which only `mean` and `covariance` are read, and the derivatives of lower order along them.
 * \param work Scratch of length break_point_positions_fourth_work_size() with no rows.
 * \param out Where the derivatives go.
 */
LAPLACE_HD void break_point_positions_log_order_probability_fourth(const break_point_subject& u, const break_point_nodes* nodes,
                                                                   int per_panel, const break_point_fourth_input& in, double* work,
                                                                   const break_point_fourth_output& out) {
  detail::break_point_positions_fourth<false>(
      u, nodes, per_panel, in, detail::break_point_fourth_place(work, 0, in.free.n_directions, in.repeated.n_directions), out);
}

}  // namespace laplace::engine
