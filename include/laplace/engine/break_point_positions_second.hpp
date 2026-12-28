#pragma once

// Second derivatives along given directions of the log-density and of the order probability of one subject with
// Gaussian rows and up to two random break-points, the nodes of the positions held (laplace::engine).

#include <laplace/core/config.hpp>
#include <laplace/engine/break_point_positions.hpp>

#include <Kokkos_Core.hpp>

#include <cstddef>

namespace laplace::engine {

/**
 * \ingroup engine_break_point
 * \brief Directions in the quantities of a break_point_subject, one after another in each array.
 *
 * With \f$p_0 = 2 + (n_d + 1) K\f$ the dimension of the effects, \f$n\f$ the number of rows and \f$m\f$ the number of
 * directions. An entry of `covariance` off the diagonal moves the two symmetric entries of the matrix together.
 *
 * \see break_point_positions_log_density_second()
 */
struct break_point_directions {
  /// Number of directions \f$m\f$.
  int n_directions = 0;
  /// Changes of `break_point_subject::mean` (length \f$m p_0\f$).
  const double* mean = nullptr;
  /// Changes of the packed `break_point_subject::covariance` (length \f$m p_0 (p_0 + 1) / 2\f$).
  const double* covariance = nullptr;
  /// Changes of the responses (length \f$m n\f$); not read for the order probability.
  const double* y = nullptr;
  /// Changes of the observation variances (length \f$m n\f$); not read for the order probability.
  const double* variance = nullptr;
};

namespace detail {

// What one direction changes, the same at every choice of the positions, then what it changes at one choice.
struct break_point_positions_direction {
  double shift[6];     // of the mean of the effects given the positions, the part without t
  double turn[12];     // q x K: and the part in t
  double omega[36];    // of the covariance of the effects given the positions
  double position[2];  // of the means of the positions
  double spread[4];    // K x K: of their covariance T
  double trace;        // of T^-1 times that change
  double constant;     // of the part of the log-density of the rows without the effects
  double mean;         // derivative of the log-density
  int rows;            // whether a response or a variance moves
  double alpha[6], beta[6], g_alpha[6], p_beta[6], a_beta[6];
  double g_omega[36], a_lambda[36], b[36];
  double first;        // derivative of the logarithm of the term, less `mean`
};

// Sums over the rows of what direction d changes: as break_point_row_sums_set(), with w and w r replaced by their
// changes.
LAPLACE_HD void break_point_direction_rows_set(const break_point_subject& u, const break_point_row_sums& s, const double* dy,
                                               const double* dv, double* work, break_point_positions_direction& d,
                                               break_point_row_sums& t) {
  const int n = u.n_rows, stride = n + 1;
  t = break_point_row_sums{};
  t.s0 = work;
  t.s1 = work + stride;
  t.s2 = work + 2 * stride;
  t.y0 = work + 3 * stride;
  t.y1 = work + 4 * stride;
  t.residual = nullptr;
  t.s0[n] = t.s1[n] = t.s2[n] = t.y0[n] = t.y1[n] = 0.0;
  d.constant = 0.0;
  d.rows = 0;
  for (int i = n - 1; i >= 0; --i) {
    if (dy[i] != 0.0 || dv[i] != 0.0) d.rows = 1;
    const double w = 1.0 / u.variance[i], zeta = u.z[i] - u.z0, r = s.residual[i];
    const double dw = -w * w * dv[i], dr = dw * r + w * dy[i];
    const double g = i + 1 < n ? u.z[i + 1] - u.z[i] : 0.0;
    t.s2[i] = t.s2[i + 1] + 2.0 * g * t.s1[i + 1] + g * g * t.s0[i + 1];
    t.s1[i] = t.s1[i + 1] + g * t.s0[i + 1];
    t.y1[i] = t.y1[i + 1] + g * t.y0[i + 1];
    t.s0[i] = t.s0[i + 1] + dw;
    t.y0[i] = t.y0[i + 1] + dr;
    t.all0 += dw;
    t.all1 += dw * zeta;
    t.all2 += dw * zeta * zeta;
    t.ally0 += dr;
    t.ally1 += dr * zeta;
    d.constant -= 0.5 * (w * dv[i] + r * (dw * r + 2.0 * w * dy[i]));
  }
}

// The changes of the Gaussian law of the effects given the positions.
LAPLACE_HD void break_point_direction_law_set(const break_point_positions_prior& p, const double* mean, const double* covariance,
                                              break_point_positions_direction& d) {
  const int q = p.q, K = p.K;
  double cross[12];
  d.trace = 0.0;
  for (int k = 0; k < K; ++k) {
    d.position[k] = mean[p.position[k]];
    for (int l = 0; l < K; ++l) {
      d.spread[k * K + l] = covariance[break_point_sym_index(p.position[k], p.position[l])];
      d.trace += p.precision[break_point_sym_index(k, l)] * d.spread[k * K + l];
    }
  }
  for (int e = 0; e < q; ++e) {
    d.shift[e] = mean[p.effect[e]];
    for (int k = 0; k < K; ++k) {
      cross[e * K + k] = covariance[break_point_sym_index(p.effect[e], p.position[k])];
      d.shift[e] -= p.kappa[e * K + k] * d.position[k];
      d.turn[e * K + k] = cross[e * K + k];
      for (int l = 0; l < K; ++l) d.turn[e * K + k] -= p.kappa[e * K + l] * d.spread[l * K + k];
    }
  }
  // turn = dC - kappa dT, and dOmega = dV - kappa dC' - turn kappa'.
  for (int e = 0; e < q; ++e)
    for (int f = 0; f <= e; ++f) {
      double c = covariance[break_point_sym_index(p.effect[e], p.effect[f])];
      for (int k = 0; k < K; ++k)
        c -= 0.5 * (p.kappa[e * K + k] * cross[f * K + k] + d.turn[e * K + k] * p.kappa[f * K + k] + p.kappa[f * K + k] * cross[e * K + k] +
                    d.turn[f * K + k] * p.kappa[e * K + k]);
      d.omega[e * q + f] = d.omega[f * q + e] = c;
    }
}

// Derivative of the log-density of the positions along direction d.
LAPLACE_HD double break_point_direction_density(const break_point_positions_prior& p, const double* t,
                                                const break_point_positions_direction& d) {
  double value = -0.5 * d.trace;
  for (int k = 0; k < p.K; ++k) {
    value += t[k] * d.position[k];
    for (int l = 0; l < p.K; ++l) value += 0.5 * t[k] * d.spread[k * p.K + l] * t[l];
  }
  return value;
}

// inverse = (I + Lambda Omega)^-1, g = inverse Lambda, a = Omega inverse, e the mean of the effects given the rows.
struct break_point_positions_solution {
  double inverse[36], g[36], a[36], e[6];
};

LAPLACE_HD void break_point_positions_solve(const break_point_positions_prior& p, const break_point_rows_term& w,
                                            break_point_positions_solution& s) {
  const int q = p.q;
  for (int c = 0; c < q; ++c) {
    double e[6];
    for (int r = 0; r < q; ++r) e[r] = r == c ? 1.0 : 0.0;
    break_point_lu_solve(w.factor, q, w.pivot, e);
    for (int r = 0; r < q; ++r) s.inverse[r * q + c] = e[r];
  }
  double g[36], a[36];
  for (int r = 0; r < q; ++r) {
    s.e[r] = w.mu[r];
    for (int c = 0; c < q; ++c) {
      s.e[r] += p.omega[r * q + c] * w.v[c];
      double gg = 0.0, aa = 0.0;
      for (int h = 0; h < q; ++h) {
        gg += s.inverse[r * q + h] * w.lambda[h * q + c];
        aa += p.omega[r * q + h] * s.inverse[h * q + c];
      }
      g[r * q + c] = gg;
      a[r * q + c] = aa;
    }
  }
  for (int r = 0; r < q; ++r)
    for (int c = 0; c < q; ++c) {
      s.g[r * q + c] = 0.5 * (g[r * q + c] + g[c * q + r]);
      s.a[r * q + c] = 0.5 * (a[r * q + c] + a[c * q + r]);
    }
}

LAPLACE_HD void break_point_matrix_product(const double* a, const double* b, int q, double* c) {
  for (int i = 0; i < q; ++i)
    for (int j = 0; j < q; ++j) {
      double t = 0.0;
      for (int h = 0; h < q; ++h) t += a[i * q + h] * b[h * q + j];
      c[i * q + j] = t;
    }
}

LAPLACE_HD void break_point_matrix_vector(const double* a, const double* x, int q, double* y) {
  for (int i = 0; i < q; ++i) {
    double t = 0.0;
    for (int h = 0; h < q; ++h) t += a[i * q + h] * x[h];
    y[i] = t;
  }
}

// What direction d changes at one choice of the positions: the derivative of the logarithm of the term, and the
// factors of its second derivatives.
LAPLACE_HD void break_point_direction_at(const break_point_subject& u, const break_point_positions_prior& p,
                                         const break_point_row_sums& rows, const double* x, const int* from, const double* t,
                                         const break_point_rows_term& w, const break_point_positions_solution& s,
                                         break_point_positions_direction& d) {
  const int q = p.q, K = p.K;
  double first = 0.0;
  for (int e = 0; e < q; ++e) {
    double mu = d.shift[e], turned = 0.0;
    for (int k = 0; k < K; ++k) mu += d.turn[e * K + k] * t[k];
    for (int f = 0; f < q; ++f) {
      turned += d.omega[e * q + f] * w.v[f];
      first -= 0.5 * s.g[e * q + f] * d.omega[e * q + f];
    }
    d.alpha[e] = mu + turned;
    first += w.v[e] * (mu + 0.5 * turned);
  }
  break_point_matrix_vector(s.g, d.alpha, q, d.g_alpha);
  break_point_matrix_product(s.g, d.omega, q, d.g_omega);
  if (d.rows) {
    double lambda[36], xi[6], half[36];
    break_point_rows_information(u, p, rows, x, from, lambda, xi);
    for (int e = 0; e < q; ++e) {
      double l = 0.0;
      for (int f = 0; f < q; ++f) {
        l += lambda[e * q + f] * s.e[f];
        first -= 0.5 * s.a[e * q + f] * lambda[e * q + f];
      }
      d.beta[e] = xi[e] - l;
      first += s.e[e] * (xi[e] - 0.5 * l);
    }
    break_point_matrix_vector(s.inverse, d.beta, q, d.p_beta);
    break_point_matrix_vector(s.a, d.beta, q, d.a_beta);
    break_point_matrix_product(s.a, lambda, q, d.a_lambda);
    break_point_matrix_product(s.inverse, lambda, q, half);
    for (int i = 0; i < q; ++i)
      for (int j = 0; j < q; ++j) {
        double c = 0.0;
        for (int h = 0; h < q; ++h) c += half[i * q + h] * s.inverse[j * q + h];
        d.b[i * q + j] = c;
      }
    first += d.constant;
  }
  d.first += first;
}

// Second derivative of the logarithm of the term along directions c and d, the law and the rows moving linearly.
LAPLACE_HD double break_point_direction_pair(int q, const break_point_positions_direction& c, const break_point_positions_direction& d) {
  double value = 0.0;
  for (int e = 0; e < q; ++e) {
    value -= c.alpha[e] * d.g_alpha[e];
    for (int f = 0; f < q; ++f) value += 0.5 * c.g_omega[e * q + f] * d.g_omega[f * q + e];
  }
  if (d.rows)
    for (int e = 0; e < q; ++e) {
      value += c.alpha[e] * d.p_beta[e];
      for (int f = 0; f < q; ++f) value -= 0.5 * d.b[e * q + f] * c.omega[e * q + f];
    }
  if (c.rows)
    for (int e = 0; e < q; ++e) {
      value += d.alpha[e] * c.p_beta[e];
      for (int f = 0; f < q; ++f) value -= 0.5 * c.b[e * q + f] * d.omega[e * q + f];
    }
  if (c.rows && d.rows)
    for (int e = 0; e < q; ++e) {
      value += c.beta[e] * d.a_beta[e];
      for (int f = 0; f < q; ++f) value += 0.5 * c.a_lambda[e * q + f] * d.a_lambda[f * q + e];
    }
  return value;
}

// The part of the second derivative that comes from the curvature of the law of the effects given the positions, and
// of the law of the positions, in the prior: a mean over the choices of the positions, so it needs only the sums.
template <bool WithRows>
LAPLACE_HD double break_point_direction_curvature(const break_point_positions_prior& p, const break_point_positions_sums& m,
                                                  const break_point_positions_direction& c, const break_point_positions_direction& d) {
  const int q = p.q, K = p.K;
  const auto precision = [&](int k, int l) { return p.precision[break_point_sym_index(k, l)]; };
  double value = 0.0;
  // Precision times the change of T, of both.
  double pc[4], pd[4];
  for (int k = 0; k < K; ++k)
    for (int l = 0; l < K; ++l) {
      double a = 0.0, b = 0.0;
      for (int h = 0; h < K; ++h) {
        a += precision(k, h) * c.spread[h * K + l];
        b += precision(k, h) * d.spread[h * K + l];
      }
      pc[k * K + l] = a;
      pd[k * K + l] = b;
    }
  for (int k = 0; k < K; ++k)
    for (int l = 0; l < K; ++l) {
      value += 0.5 * pc[k * K + l] * pd[l * K + k] - c.position[k] * precision(k, l) * d.position[l];
      value -= (c.position[k] * pd[k * K + l] + d.position[k] * pc[k * K + l]) * m.t[l];
      double s = 0.0;
      for (int h = 0; h < K; ++h) s += c.spread[k * K + h] * pd[h * K + l];
      value -= s * m.tt[break_point_sym_index(k, l)];
    }
  if constexpr (WithRows) {
    for (int e = 0; e < q; ++e)
      for (int l = 0; l < K; ++l) {
        double tc = 0.0, td = 0.0;  // changes of kappa
        for (int h = 0; h < K; ++h) {
          tc += c.turn[e * K + h] * precision(h, l);
          td += d.turn[e * K + h] * precision(h, l);
        }
        value -= (tc * d.position[l] + td * c.position[l]) * m.v[e];
        for (int h = 0; h < K; ++h) value -= (tc * d.spread[l * K + h] + td * c.spread[l * K + h]) * m.vt[e * K + h];
        for (int f = 0; f < q; ++f) value -= m.n[e * q + f] * tc * d.turn[f * K + l];
      }
  }
  return value;
}

template <bool WithRows>
LAPLACE_HD double break_point_positions_second(const break_point_subject& u, const break_point_nodes* nodes, int per_panel,
                                               const break_point_directions& along, double* work,
                                               break_point_positions_direction* d, const break_point_gradient& out, double* second) {
  const int m = along.n_directions, pairs = m * (m + 1) / 2, n = u.n_rows, K = u.n_break_points;
  break_point_positions_sums sum;
  const double value = break_point_positions_gradient<WithRows>(u, nodes, per_panel, work, out, sum);
  const bool usable = value - value == 0.0;
  for (int i = 0; i < pairs; ++i) second[i] = usable ? 0.0 : value == value ? 0.0 : break_point_quiet_nan();
  if (!usable) return value;

  break_point_positions_prior p;
  (void)break_point_positions_set(u, p);
  const int p0 = p.q + K, packed = break_point_packed_size(p0), stride = n + 1;
  break_point_row_sums s;
  if constexpr (WithRows) (void)break_point_row_sums_set(u, work, s);
  const auto direction_rows = [&](int i) {  // the sums that break_point_direction_rows_set() left in `work`
    break_point_row_sums r;
    double* at = work + 11 * stride + i * (5 * stride + 5);
    r.s0 = at;
    r.s1 = at + stride;
    r.s2 = at + 2 * stride;
    r.y0 = at + 3 * stride;
    r.y1 = at + 4 * stride;
    r.residual = nullptr;
    const double* all = at + 5 * stride;
    r.all0 = all[0];
    r.all1 = all[1];
    r.all2 = all[2];
    r.ally0 = all[3];
    r.ally1 = all[4];
    return r;
  };
  for (int i = 0; i < m; ++i) {
    break_point_direction_law_set(p, along.mean + i * p0, along.covariance + i * packed, d[i]);
    d[i].rows = 0;
    d[i].mean = 0.0;
    for (int e = 0; e < p0; ++e) d[i].mean += out.mean[e] * along.mean[i * p0 + e];
    for (int e = 0; e < packed; ++e) d[i].mean += out.covariance[e] * along.covariance[i * packed + e];
    if constexpr (WithRows) {
      const double *dy = along.y + i * n, *dv = along.variance + i * n;
      double* at = work + 11 * stride + i * (5 * stride + 5);
      break_point_row_sums r;
      break_point_direction_rows_set(u, s, dy, dv, at, d[i], r);
      double* all = at + 5 * stride;
      all[0] = r.all0;
      all[1] = r.all1;
      all[2] = r.all2;
      all[3] = r.ally0;
      all[4] = r.ally1;
      for (int j = 0; j < n; ++j) d[i].mean += out.y[j] * dy[j] + out.variance[j] * dv[j];
    }
  }

  break_point_visit_positions(u, p, nodes, per_panel, [&](const double* x, const int* from, double log_weight, double sign) {
    double t[2];
    break_point_rows_term w;
    double l = log_weight + break_point_positions_density(p, x, t);
    if constexpr (WithRows) l += break_point_rows_given_positions(u, p, s, x, from, t, w);
    if (!(l > value - break_point_negligible)) return;
    const double weight = sign * Kokkos::exp(l - value);
    if constexpr (WithRows) {
      break_point_positions_solution solved;
      break_point_positions_solve(p, w, solved);
      for (int i = 0; i < m; ++i) {
        d[i].first = break_point_direction_density(p, t, d[i]) - d[i].mean;
        break_point_direction_at(u, p, direction_rows(i), x, from, t, w, solved, d[i]);
      }
    } else {
      for (int i = 0; i < m; ++i) d[i].first = break_point_direction_density(p, t, d[i]) - d[i].mean;
    }
    for (int i = 0, a = 0; i < m; ++i)
      for (int j = 0; j <= i; ++j, ++a) {
        double c = d[i].first * d[j].first;
        if constexpr (WithRows) c += break_point_direction_pair(p.q, d[i], d[j]);
        second[a] += weight * c;
      }
  });

  for (int i = 0, a = 0; i < m; ++i)
    for (int j = 0; j <= i; ++j, ++a) {
      second[a] += break_point_direction_curvature<WithRows>(p, sum, d[i], d[j]);
      if constexpr (WithRows) {
        if (!d[i].rows || !d[j].rows) continue;
        // The curvature of the rows in their responses and variances, from the gradient in both.
        for (int k = 0; k < n; ++k) {
          const double w = 1.0 / u.variance[k], ei = w * along.variance[i * n + k], ej = w * along.variance[j * n + k];
          const double yi = along.y[i * n + k], yj = along.y[j * n + k];
          second[a] -= (0.5 + 2.0 * out.variance[k] * u.variance[k]) * ei * ej + w * yi * yj + out.y[k] * (ei * yj + ej * yi);
        }
      }
    }
  return value;
}

}  // namespace detail

/**
 * \ingroup engine_break_point
 * \brief Length in `double` elements of the scratch of break_point_positions_log_density_second().
 * \param n_rows Number of rows.
 * \param n_directions Number of directions.
 * \return The length; 0 for a negative argument.
 */
LAPLACE_HD std::size_t break_point_positions_second_work_size(int n_rows, int n_directions) {
  if (n_rows < 0 || n_directions < 0) return 0;
  const std::size_t stride = static_cast<std::size_t>(n_rows) + 1;
  constexpr std::size_t direction = (sizeof(detail::break_point_positions_direction) + sizeof(double) - 1) / sizeof(double);
  return 11 * stride + static_cast<std::size_t>(n_directions) * (5 * stride + 5 + direction);
}

/**
 * \ingroup engine_break_point
 * \brief As break_point_positions_log_density_gradient(), with the second derivatives along pairs of directions.
 *
 * The derivatives are those of a straight move of the prior mean, the prior covariance, the responses and the
 * variances. Where these depend on parameters in a curved way, the caller adds the gradient times their second derivatives.
 *
 * \param u Subject data and Gaussian prior, with 0, 1 or 2 break-points.
 * \param nodes One set of nodes for each position, held.
 * \param per_panel Gauss-Legendre points of a panel.
 * \param along The directions.
 * \param work Scratch of length break_point_positions_second_work_size().
 * \param out Where the gradient goes.
 * \param second Where the second derivatives go: directions \f$(i, j)\f$, \f$i \ge j\f$, at \f$i(i+1)/2 + j\f$; NaN where
 *   the value is NaN, 0 where it is minus infinity.
 * \return The log-density.
 */
LAPLACE_HD double break_point_positions_log_density_second(const break_point_subject& u, const break_point_nodes* nodes, int per_panel,
                                                           const break_point_directions& along, double* work,
                                                           const break_point_gradient& out, double* second) {
  auto* d = reinterpret_cast<detail::break_point_positions_direction*>(
      work + (11 + 5 * static_cast<std::size_t>(along.n_directions)) * (static_cast<std::size_t>(u.n_rows) + 1) +
      5 * static_cast<std::size_t>(along.n_directions));
  return detail::break_point_positions_second<true>(u, nodes, per_panel, along, work, d, out, second);
}

/**
 * \ingroup engine_break_point
 * \brief As break_point_positions_log_order_probability_gradient(), with the second derivatives along pairs of directions.
 * \param u Gaussian prior of the subject; its rows are not read.
 * \param nodes One set of nodes for each position, held.
 * \param per_panel Gauss-Legendre points of a panel.
 * \param along The directions; `y` and `variance` are not read.
 * \param work Scratch of length break_point_positions_second_work_size() with no rows.
 * \param out Where the gradient goes; `y` and `variance` are not written.
 * \param second Where the second derivatives go, as in break_point_positions_log_density_second().
 * \return The log-probability.
 */
LAPLACE_HD double break_point_positions_log_order_probability_second(const break_point_subject& u, const break_point_nodes* nodes,
                                                                     int per_panel, const break_point_directions& along, double* work,
                                                                     const break_point_gradient& out, double* second) {
  auto* d = reinterpret_cast<detail::break_point_positions_direction*>(work + 11 + 10 * static_cast<std::size_t>(along.n_directions));
  return detail::break_point_positions_second<false>(u, nodes, per_panel, along, work, d, out, second);
}

}  // namespace laplace::engine
