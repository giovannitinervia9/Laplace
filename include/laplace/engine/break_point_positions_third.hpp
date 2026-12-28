#pragma once

// Third derivatives, twice along the same directions and summed over them, of the log-density and of the order
// probability of one subject with Gaussian rows and up to two random break-points, the nodes held (laplace::engine).

#include <laplace/core/config.hpp>
#include <laplace/engine/break_point_positions_second.hpp>

#include <Kokkos_Core.hpp>

#include <cstddef>

namespace laplace::engine {

namespace detail {

// A direction that moves the prior mean and the responses, and the means over the choices of the positions that it needs.
struct break_point_mean_direction {
  double shift[6];         // of the mean of the effects given the positions
  double position[2];      // of the means of the positions
  double p_position[2];    // the precision matrix of the positions times it
  double all0, all1;       // changes of the sums of the responses over all the rows
  double constant;         // what its second derivative has at every choice
  double offset;           // what its first derivative, less the mean, has at every choice
  double first, v[6], e[6];  // at one choice: derivative of the logarithm of the term, and movements of v and of e
  double cross[6];         // means of 2 (first v + v moved)
  double t[2];             // means of 2 first t
};

// The sums of the responses against the columns of the rows at the positions x, passed from the rows `from` on, from
// the sums y0 and y1 over the rows from each on (break_point_row_sums).
LAPLACE_HD void break_point_rows_response(const break_point_subject& u, const break_point_positions_prior& p, const double* y0,
                                          const double* y1, double all0, double all1, const double* x, const int* from, double* xi) {
  xi[0] = all0;
  xi[1] = all1;
  for (int l = 0; l < p.K; ++l) {
    const int i = from[l];
    for (int d = 0; d < p.nd; ++d) {
      const bool slope = u.kind == break_point_kind::slope || (u.kind == break_point_kind::slope_and_jump && d == 0);
      xi[2 + l * p.nd + d] = i < u.n_rows ? (slope ? y1[i] + (u.z[i] - x[l]) * y0[i] : y0[i]) : 0.0;
    }
  }
}

// Calls add(at, row0, row1) for the rows before every position and for those from each position on: the line of a row
// at z is (row0 + row1 (z - z0))' times the effects.
template <class Add>
LAPLACE_HD void break_point_visit_regions(const break_point_subject& u, const break_point_positions_prior& p, const double* x,
                                          const int* from, const Add& add) {
  double row0[6] = {1.0}, row1[6] = {0.0, 1.0};
  for (int r = 0; r <= p.K; ++r) {
    if (r > 0)
      for (int d = 0; d < p.nd; ++d) {
        const int c = 2 + (r - 1) * p.nd + d;
        const bool slope = u.kind == break_point_kind::slope || (u.kind == break_point_kind::slope_and_jump && d == 0);
        row0[c] = slope ? u.z0 - x[r - 1] : 1.0;
        row1[c] = slope ? 1.0 : 0.0;
      }
    add(r == 0 ? 0 : from[r - 1], row0, row1);
  }
}

// With q the logarithm of the term of a choice, w its share of the total, and a_k and s_k the first and second
// derivatives of q along direction k, the derivative wanted along any c is the mean, over the choices, of
//   W q_c + sum_k (s_k + 2 h_k a_k)_c,   h_k = a_k - mean of a_k,   W = sum_k (s_k + h_k^2 - second derivative along k),
// the h_k held. It is the gradient of a function of the choice, written from v, e, P = (I + Lambda Omega)^-1,
// G = P Lambda and A = Omega P. Along k, v moves by v_k = P b_k - G f_k and e by e_k = P' f_k + A b_k, with f_k the
// change of the mean of the effects given the positions and b_k that of the sums of the responses. The derivatives are:
//   in the mean of the effects       W v + 2 sum_k h_k v_k
//   in Omega                         (W (v v' - G) + sum_k (2 h_k (v_k v' + v v_k') + 2 v_k v_k')) / 2
//   in the sums of the responses     W e + 2 sum_k h_k e_k
//   in Lambda                       -(W (e e' + A) + sum_k (2 h_k (e_k e' + e e_k') + 2 e_k e_k')) / 2
//   in f_k and in b_k                2 (h_k v + v_k) and 2 (h_k e + e_k).
// The means of W and of h_k are 0, and the terms that they multiply are left out. With numbers t_k the function has also
// the sum of t_k times the derivative along k: W gets t_k h_k more, 2 h_k becomes 2 h_k + t_k, and the terms that the mean
// of the latter multiplies, t_k, are added at the end.
template <bool WithRows>
LAPLACE_HD void break_point_positions_third(const break_point_subject& u, const break_point_nodes* nodes, int per_panel,
                                            const break_point_directions& along, double value, const double* first,
                                            const double* second, double* work, break_point_mean_direction* d,
                                            const break_point_gradient& out, const double* linear) {
  const auto part = [&](int k) { return linear == nullptr ? 0.0 : linear[k]; };
  const int m = along.n_directions, n = u.n_rows, K = u.n_break_points, stride = n + 1;
  const double nan = break_point_quiet_nan();
  const int p0 = 2 + (break_point_effect_count(u.kind) + 1) * K;
  if (!(value - value == 0.0)) {
    (void)break_point_gradient_fill(out, p0, n, WithRows, value, value == value ? 0.0 : nan);
    return;
  }
  break_point_positions_prior p;
  break_point_row_sums s;
  bool usable = break_point_positions_set(u, p);
  double *line = nullptr, *y0 = nullptr, *y1 = nullptr, *line0 = nullptr, *line1 = nullptr;
  if constexpr (WithRows) {
    usable = usable && break_point_row_sums_set(u, work, s);
    line = work + 6 * stride;
    y0 = line + 5 * stride;
    y1 = y0 + m * stride;
    line0 = y1 + m * stride;
    line1 = line0 + m * stride;
    for (int i = 0; i < 5 * stride; ++i) line[i] = 0.0;
    for (int i = 0; i < 2 * m * stride; ++i) line0[i] = 0.0;
  }
  if (!usable) {
    (void)break_point_gradient_fill(out, p0, n, WithRows, nan, nan);
    return;
  }
  const int q = p.q;
  double every = 0.0;  // the part of W that is the same at every choice
  for (int k = 0; k < m; ++k) {
    const double* mean = along.mean + k * p0;
    break_point_mean_direction& c = d[k];
    c.constant = 0.0;
    c.offset = -first[k];
    for (int a = 0; a < K; ++a) c.position[a] = mean[p.position[a]];
    for (int a = 0; a < K; ++a) {
      c.t[a] = c.p_position[a] = 0.0;
      for (int b = 0; b < K; ++b) c.p_position[a] += p.precision[break_point_sym_index(a, b)] * c.position[b];
      c.constant -= c.position[a] * c.p_position[a];
    }
    for (int e = 0; e < q; ++e) {
      c.shift[e] = mean[p.effect[e]];
      for (int a = 0; a < K; ++a) c.shift[e] -= p.kappa[e * K + a] * c.position[a];
      c.cross[e] = 0.0;
    }
    if constexpr (WithRows) {
      const double* dy = along.y + k * n;
      double *a = y0 + k * stride, *b = y1 + k * stride;
      a[n] = b[n] = c.all0 = c.all1 = 0.0;
      for (int i = n - 1; i >= 0; --i) {
        const double w = 1.0 / u.variance[i], g = i + 1 < n ? u.z[i + 1] - u.z[i] : 0.0;
        b[i] = b[i + 1] + g * a[i + 1];
        a[i] = a[i + 1] + w * dy[i];
        c.all0 += w * dy[i];
        c.all1 += w * dy[i] * (u.z[i] - u.z0);
        c.constant -= w * dy[i] * dy[i];
        c.offset -= w * dy[i] * s.residual[i];
      }
    }
    every += c.constant - second[k];
  }

  break_point_positions_sums sum;
  break_point_visit_positions(u, p, nodes, per_panel, [&](const double* x, const int* from, double log_weight, double sign) {
    double t[2];
    break_point_rows_term w;
    double l = log_weight + break_point_positions_density(p, x, t);
    if constexpr (WithRows) l += break_point_rows_given_positions(u, p, s, x, from, t, w);
    if (!(l > value - break_point_negligible)) return;
    const double weight = sign * Kokkos::exp(l - value);
    double W = every;
    if constexpr (WithRows) {
      break_point_positions_solution r;
      break_point_positions_solve(p, w, r);
      double v1[6] = {}, e1[6] = {}, v2[36] = {}, e2[36] = {};  // sums over the directions: 2 h_k v_k, 2 v_k v_k', and so for e
      for (int k = 0; k < m; ++k) {
        break_point_mean_direction& c = d[k];
        double b[6], h = c.offset;
        break_point_rows_response(u, p, y0 + k * stride, y1 + k * stride, c.all0, c.all1, x, from, b);
        for (int a = 0; a < K; ++a) h += t[a] * c.position[a];
        for (int e = 0; e < q; ++e) {
          double v = 0.0, g = 0.0;
          for (int f = 0; f < q; ++f) {
            v += r.inverse[e * q + f] * b[f] - r.g[e * q + f] * c.shift[f];
            g += r.inverse[f * q + e] * c.shift[f] + r.a[e * q + f] * b[f];
          }
          c.v[e] = v;
          c.e[e] = g;
          h += c.shift[e] * w.v[e] + b[e] * r.e[e];
          W += c.shift[e] * v + b[e] * g;
        }
        W += h * (h + part(k));
        h += 0.5 * part(k);  // from here on half of what multiplies the derivative of a_k
        c.first = h;
        for (int e = 0; e < q; ++e) {
          v1[e] += 2.0 * h * c.v[e];
          e1[e] += 2.0 * h * c.e[e];
          c.cross[e] += weight * 2.0 * (h * w.v[e] + c.v[e]);
          for (int f = 0; f < q; ++f) {
            v2[e * q + f] += 2.0 * c.v[e] * c.v[f];
            e2[e * q + f] += 2.0 * c.e[e] * c.e[f];
          }
        }
        for (int a = 0; a < K; ++a) c.t[a] += weight * 2.0 * h * t[a];
      }
      for (int e = 0; e < q; ++e) {
        const double v = weight * (W * w.v[e] + v1[e]);
        sum.v[e] += v;
        for (int a = 0; a < K; ++a) sum.vt[e * K + a] += v * t[a];
        for (int f = 0; f < q; ++f) {
          sum.n[e * q + f] += weight * (W * (w.v[e] * w.v[f] - r.g[e * q + f]) + v1[e] * w.v[f] + w.v[e] * v1[f] + v2[e * q + f]);
          e2[e * q + f] += W * (r.e[e] * r.e[f] + r.a[e * q + f]) + e1[e] * r.e[f] + r.e[e] * e1[f];
        }
      }
      for (int e = 0; e < q; ++e) e1[e] += W * r.e[e];
      double before[5] = {};
      break_point_visit_regions(u, p, x, from, [&](int at, const double* row0, const double* row1) {
        double now[5] = {};
        for (int e = 0; e < q; ++e) {
          now[0] += row0[e] * e1[e];
          now[1] += row1[e] * e1[e];
          double s0 = 0.0, s1 = 0.0;
          for (int f = 0; f < q; ++f) {
            s0 += e2[e * q + f] * row0[f];
            s1 += e2[e * q + f] * row1[f];
          }
          now[2] += row0[e] * s0;
          now[3] += row0[e] * s1;
          now[4] += row1[e] * s1;
        }
        for (int h = 0; h < 5; ++h) {
          line[h * stride + at] += weight * (now[h] - before[h]);
          before[h] = now[h];
        }
      });
      for (int k = 0; k < m; ++k) {
        double before0 = 0.0, before1 = 0.0;
        break_point_visit_regions(u, p, x, from, [&](int at, const double* row0, const double* row1) {
          double now0 = 0.0, now1 = 0.0;
          for (int e = 0; e < q; ++e) {
            const double b = 2.0 * (d[k].first * r.e[e] + d[k].e[e]);
            now0 += row0[e] * b;
            now1 += row1[e] * b;
          }
          line0[k * stride + at] += weight * (now0 - before0);
          line1[k * stride + at] += weight * (now1 - before1);
          before0 = now0;
          before1 = now1;
        });
      }
    } else {
      for (int k = 0; k < m; ++k) {
        double h = d[k].offset;
        for (int a = 0; a < K; ++a) h += t[a] * d[k].position[a];
        W += h * (h + part(k));
        h += 0.5 * part(k);
        for (int a = 0; a < K; ++a) d[k].t[a] += weight * 2.0 * h * t[a];
      }
    }
    for (int a = 0; a < K; ++a) {
      sum.t[a] += weight * W * t[a];
      for (int b = 0; b <= a; ++b) sum.tt[break_point_sym_index(a, b)] += weight * W * t[a] * t[b];
    }
  });

  // To the prior: as in break_point_positions_gradient(), with what the changes of kappa and of the precision matrix of
  // the positions do to the directions.
  (void)break_point_gradient_fill(out, p0, 0, false, 0.0, 0.0);
  double turn[12] = {}, nk[12];
  for (int e = 0; e < q; ++e)
    for (int a = 0; a < K; ++a) {
      double c = 0.0;
      for (int k = 0; k < m; ++k) c -= d[k].cross[e] * d[k].p_position[a];
      turn[e * K + a] = WithRows ? c : 0.0;
    }
  for (int e = 0; e < q; ++e) {
    out.mean[p.effect[e]] = sum.v[e];
    for (int f = 0; f <= e; ++f)
      out.covariance[break_point_sym_index(p.effect[e], p.effect[f])] = (e == f ? 0.5 : 1.0) * sum.n[e * q + f];
    for (int a = 0; a < K; ++a) {
      double c = 0.0;
      for (int f = 0; f < q; ++f) c += sum.n[e * q + f] * p.kappa[f * K + a];
      nk[e * K + a] = c;
      out.covariance[break_point_sym_index(p.effect[e], p.position[a])] = sum.vt[e * K + a] - c + turn[e * K + a];
    }
  }
  for (int a = 0; a < K; ++a) {
    double c = sum.t[a];
    for (int e = 0; e < q; ++e) c -= p.kappa[e * K + a] * sum.v[e];
    for (int k = 0; k < m; ++k) c -= part(k) * d[k].p_position[a];
    out.mean[p.position[a]] = c;
    for (int b = 0; b <= a; ++b) {
      c = sum.tt[break_point_sym_index(a, b)];
      for (int k = 0; k < m; ++k)
        c += 2.0 * d[k].p_position[a] * d[k].p_position[b] - d[k].t[a] * d[k].p_position[b] - d[k].t[b] * d[k].p_position[a];
      for (int e = 0; e < q; ++e)
        c += p.kappa[e * K + a] * (nk[e * K + b] - sum.vt[e * K + b] - turn[e * K + b]) - p.kappa[e * K + b] * (sum.vt[e * K + a] + turn[e * K + a]);
      out.covariance[break_point_sym_index(p.position[a], p.position[b])] = (a == b ? 0.5 : 1.0) * c;
    }
  }
  if constexpr (WithRows) {
    double e[5] = {};
    for (int k = 0; k < m; ++k) d[k].v[0] = d[k].v[1] = 0.0;
    for (int j = 0; j < n; ++j) {
      for (int h = 0; h < 5; ++h) e[h] += line[h * stride + j];
      const double w = 1.0 / u.variance[j], zeta = u.z[j] - u.z0;
      const double mean = e[0] + e[1] * zeta;
      double in_w = s.residual[j] * mean - 0.5 * (e[2] + zeta * (2.0 * e[3] + zeta * e[4]));
      double moved = 0.0;
      for (int k = 0; k < m; ++k) {
        d[k].v[0] += line0[k * stride + j];
        d[k].v[1] += line1[k * stride + j];
        const double dy = along.y[k * n + j];
        in_w += dy * (d[k].v[0] + d[k].v[1] * zeta - dy - part(k) * s.residual[j]);
        moved += part(k) * dy;
      }
      out.y[j] = w * (mean - moved);
      out.variance[j] = -w * w * in_w;
    }
  }
}

}  // namespace detail

/**
 * \ingroup engine_break_point
 * \brief Length in `double` elements of the scratch of break_point_positions_log_density_third().
 * \param n_rows Number of rows.
 * \param n_directions Number of directions.
 * \return The length; 0 for a negative argument.
 */
LAPLACE_HD std::size_t break_point_positions_third_work_size(int n_rows, int n_directions) {
  if (n_rows < 0 || n_directions < 0) return 0;
  constexpr std::size_t direction = (sizeof(detail::break_point_mean_direction) + sizeof(double) - 1) / sizeof(double);
  return 11 * (static_cast<std::size_t>(n_rows) + 1) + static_cast<std::size_t>(n_directions) * (4 * (static_cast<std::size_t>(n_rows) + 1) + direction);
}

/**
 * \ingroup engine_break_point
 * \brief Gradient of the sum over \f$k\f$ of the second derivatives of break_point_positions_log_density() along the
 *        directions \f$r_k\f$, held: the third derivatives \f$\sum_k \partial^3 \ell[\,\cdot\,, r_k, r_k]\f$.
 *
 * The directions move the prior mean and the responses only. The derivative that is left free is in every quantity of
 * the subject, so the caller contracts it with what its parameters change, as with the gradient.
 *
 * \param u Subject data and Gaussian prior, with 0, 1 or 2 break-points.
 * \param nodes One set of nodes for each position, held.
 * \param per_panel Gauss-Legendre points of a panel.
 * \param along The directions; `covariance` and `variance` are not read.
 * \param value The log-density at the same nodes.
 * \param first Its derivative along each direction.
 * \param second Its second derivative twice along each direction (break_point_positions_log_density_second()).
 * \param work Scratch of length break_point_positions_third_work_size().
 * \param out Where the derivatives go; NaN where `value` is NaN, 0 where it is minus infinity.
 * \param linear Numbers \f$t_k\f$, one for each direction: the function is then \f$\sum_k (\ell[r_k, r_k] + t_k\,\ell[r_k])\f$;
 *   null for none.
 */
LAPLACE_HD void break_point_positions_log_density_third(const break_point_subject& u, const break_point_nodes* nodes, int per_panel,
                                                        const break_point_directions& along, double value, const double* first,
                                                        const double* second, double* work, const break_point_gradient& out,
                                                        const double* linear = nullptr) {
  auto* d = reinterpret_cast<detail::break_point_mean_direction*>(
      work + (11 + 4 * static_cast<std::size_t>(along.n_directions)) * (static_cast<std::size_t>(u.n_rows) + 1));
  detail::break_point_positions_third<true>(u, nodes, per_panel, along, value, first, second, work, d, out, linear);
}

/**
 * \ingroup engine_break_point
 * \brief As break_point_positions_log_density_third(), for break_point_positions_log_order_probability().
 * \param u Gaussian prior of the subject; its rows are not read.
 * \param nodes One set of nodes for each position, held.
 * \param per_panel Gauss-Legendre points of a panel.
 * \param along The directions; only `mean` is read.
 * \param value The log-probability at the same nodes.
 * \param first Its derivative along each direction.
 * \param second Its second derivative twice along each direction.
 * \param work Scratch of length break_point_positions_third_work_size() with no rows.
 * \param out Where the derivatives go; `y` and `variance` are not written.
 * \param linear As in break_point_positions_log_density_third().
 */
LAPLACE_HD void break_point_positions_log_order_probability_third(const break_point_subject& u, const break_point_nodes* nodes,
                                                                  int per_panel, const break_point_directions& along, double value,
                                                                  const double* first, const double* second, double* work,
                                                                  const break_point_gradient& out, const double* linear = nullptr) {
  auto* d = reinterpret_cast<detail::break_point_mean_direction*>(work);
  detail::break_point_positions_third<false>(u, nodes, per_panel, along, value, first, second, work, d, out, linear);
}

}  // namespace laplace::engine
