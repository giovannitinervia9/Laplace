#pragma once

// Log-density, order probability and their gradients of one subject with Gaussian rows and up to two random
// break-points: the rows and the linear effects are integrated in closed form given the positions, and the
// positions by a sum over quadrature nodes, a set for each one (laplace::engine).

#include <laplace/core/config.hpp>
#include <laplace/engine/break_point_histories_gradient.hpp>
#include <laplace/engine/break_point_nodes.hpp>

#include <Kokkos_Core.hpp>

#include <cstddef>

namespace laplace::engine {

namespace detail {

// Terms this far below the largest logarithm seen add nothing beyond rounding to a derivative.
inline constexpr double break_point_negligible = 45.0;

// The Gaussian law of the effects given the positions, once for each subject. The q effects are the entries of the
// prior that are not positions, in their order; the K positions are the others.
struct break_point_positions_prior {
  int K, nd, q;
  int effect[6];        // entry of the prior of each effect
  int position[2];      // and of each position
  double mean[2];       // prior means of the positions
  double precision[3];  // inverse covariance of the positions, packed
  double log_constant;  // -(K log 2 pi + log det T) / 2
  double kappa[12];     // q x K: derivative of the mean of the effects in the positions
  double omega[36];     // q x q: covariance of the effects given the positions
  double cross[12];     // q x K: prior covariance of effects and positions
  double base_mean[6];  // prior means of the changes; 0 for the level and the slope, which are taken off the responses
};

// False when the covariance of the positions is not positive definite.
LAPLACE_HD bool break_point_positions_set(const break_point_subject& u, break_point_positions_prior& p) {
  constexpr double log_2pi = 1.837877066409345483560659472811235279;
  p.K = u.n_break_points;
  p.nd = break_point_effect_count(u.kind);
  p.q = 2 + p.nd * p.K;
  p.effect[0] = 0;
  p.effect[1] = 1;
  for (int k = 0; k < p.K; ++k) {
    const int block = 2 + k * (p.nd + 1);
    for (int d = 0; d < p.nd; ++d) p.effect[2 + k * p.nd + d] = block + d;
    p.position[k] = block + p.nd;
    p.mean[k] = u.mean[p.position[k]];
  }
  for (int e = 0; e < p.q; ++e) p.base_mean[e] = e < 2 ? 0.0 : u.mean[p.effect[e]];
  double log_det = 0.0;
  if (p.K > 0) {
    const double a = u.covariance[break_point_sym_index(p.position[0], p.position[0])];
    if (!(a > 0.0)) return false;
    if (p.K == 1) {
      p.precision[0] = 1.0 / a;
      log_det = Kokkos::log(a);
    } else {
      const double b = u.covariance[break_point_sym_index(p.position[1], p.position[0])];
      const double c = u.covariance[break_point_sym_index(p.position[1], p.position[1])];
      const double rest = c - b * (b / a);
      if (!(c > 0.0) || !(rest > 0.0)) return false;
      p.precision[2] = 1.0 / rest;
      p.precision[1] = -(b / a) / rest;
      p.precision[0] = 1.0 / a + (b / a) * (b / a) / rest;
      log_det = Kokkos::log(a) + Kokkos::log(rest);
    }
  }
  p.log_constant = -0.5 * (p.K * log_2pi + log_det);
  for (int e = 0; e < p.q; ++e) {
    for (int k = 0; k < p.K; ++k) p.cross[e * p.K + k] = u.covariance[break_point_sym_index(p.effect[e], p.position[k])];
    for (int k = 0; k < p.K; ++k) {
      double t = 0.0;
      for (int l = 0; l < p.K; ++l) t += p.cross[e * p.K + l] * p.precision[break_point_sym_index(l, k)];
      p.kappa[e * p.K + k] = t;
    }
  }
  for (int e = 0; e < p.q; ++e)
    for (int f = 0; f <= e; ++f) {
      double t = u.covariance[break_point_sym_index(p.effect[e], p.effect[f])];
      for (int k = 0; k < p.K; ++k) t -= 0.5 * (p.kappa[e * p.K + k] * p.cross[f * p.K + k] + p.kappa[f * p.K + k] * p.cross[e * p.K + k]);
      p.omega[e * p.q + f] = p.omega[f * p.q + e] = t;
    }
  return true;
}

// Weighted sums over the rows, and over the rows from i on with z less z_i, for i = 0..n.
struct break_point_row_sums {
  double *s0, *s1, *s2, *y0, *y1, *residual;
  double all0 = 0.0, all1 = 0.0, all2 = 0.0, ally0 = 0.0, ally1 = 0.0, constant = 0.0;
  double log_peak = 0.0;  // the largest that the log-density of the rows can be
};

// False when a variance is not positive.
LAPLACE_HD bool break_point_row_sums_set(const break_point_subject& u, double* work, break_point_row_sums& s) {
  constexpr double log_2pi = 1.837877066409345483560659472811235279;
  const int n = u.n_rows, stride = n + 1;
  s.s0 = work;
  s.s1 = work + stride;
  s.s2 = work + 2 * stride;
  s.y0 = work + 3 * stride;
  s.y1 = work + 4 * stride;
  s.residual = work + 5 * stride;
  s.s0[n] = s.s1[n] = s.s2[n] = s.y0[n] = s.y1[n] = 0.0;
  for (int i = n - 1; i >= 0; --i) {
    if (!(u.variance[i] > 0.0)) return false;
    const double w = 1.0 / u.variance[i], zeta = u.z[i] - u.z0, r = u.y[i] - u.mean[0] - u.mean[1] * zeta;
    const double g = i + 1 < n ? u.z[i + 1] - u.z[i] : 0.0;
    s.residual[i] = r;
    s.s2[i] = s.s2[i + 1] + 2.0 * g * s.s1[i + 1] + g * g * s.s0[i + 1];
    s.s1[i] = s.s1[i + 1] + g * s.s0[i + 1];
    s.y1[i] = s.y1[i + 1] + g * s.y0[i + 1];
    s.s0[i] = s.s0[i + 1] + w;
    s.y0[i] = s.y0[i + 1] + w * r;
    s.all0 += w;
    s.all1 += w * zeta;
    s.all2 += w * zeta * zeta;
    s.ally0 += w * r;
    s.ally1 += w * r * zeta;
    s.log_peak -= 0.5 * (log_2pi + Kokkos::log(u.variance[i]));
    s.constant -= 0.5 * (log_2pi + Kokkos::log(u.variance[i]) + w * r * r);
  }
  return true;
}

// The precision matrix of the rows for the effects, sum of a a' / variance, and the sum of a r / variance, with a the
// columns of a row at the positions x, passed from the rows `from` on.
LAPLACE_HD void break_point_rows_information(const break_point_subject& u, const break_point_positions_prior& p,
                                             const break_point_row_sums& s, const double* x, const int* from,
                                             double* lambda, double* xi) {
  const int q = p.q;
  lambda[0] = s.all0;
  lambda[1] = lambda[q] = s.all1;
  lambda[q + 1] = s.all2;
  xi[0] = s.ally0;
  xi[1] = s.ally1;
  for (int l = 0; l < p.K; ++l) {
    const int i = from[l];
    const bool rows = i < u.n_rows;
    const double z = rows ? u.z[i] : 0.0, e = z - u.z0, h = z - x[l];
    const double s0 = s.s0[i], s1 = s.s1[i], s2 = s.s2[i];
    for (int d = 0; d < p.nd; ++d) {
      const int c = 2 + l * p.nd + d;
      const bool slope = u.kind == break_point_kind::slope || (u.kind == break_point_kind::slope_and_jump && d == 0);
      double level = 0.0, line = 0.0, y = 0.0;
      if (rows) {
        level = slope ? s1 + h * s0 : s0;
        line = slope ? s2 + (h + e) * s1 + h * e * s0 : s1 + e * s0;
        y = slope ? s.y1[i] + h * s.y0[i] : s.y0[i];
      }
      lambda[c] = lambda[c * q] = level;
      lambda[q + c] = lambda[c * q + 1] = line;
      xi[c] = y;
      for (int k = 0; k <= l; ++k) {
        const double f = z - x[k];
        for (int b = 0; b < p.nd; ++b) {
          const int o = 2 + k * p.nd + b;
          if (o > c) continue;
          const bool other = u.kind == break_point_kind::slope || (u.kind == break_point_kind::slope_and_jump && b == 0);
          double t = 0.0;
          if (rows)
            t = slope ? (other ? s2 + (f + h) * s1 + f * h * s0 : s1 + h * s0) : (other ? s1 + f * s0 : s0);
          lambda[c * q + o] = lambda[o * q + c] = t;
        }
      }
    }
  }
}

// LU factors of the q x q matrix `a` in place, with partial pivoting. Returns the logarithm of the determinant, NaN
// when it is not positive; `pivot` is then complete too, since the callers solve without a look at the determinant.
LAPLACE_HD double break_point_lu(double* a, int q, int* pivot) {
  double log_det = 0.0;
  bool positive = true;
  for (int c = 0; c < q; ++c) pivot[c] = c;
  for (int c = 0; c < q; ++c) {
    int best = c;
    for (int r = c + 1; r < q; ++r)
      if (Kokkos::fabs(a[r * q + c]) > Kokkos::fabs(a[best * q + c])) best = r;
    pivot[c] = best;
    if (best != c) {
      positive = !positive;
      for (int j = 0; j < q; ++j) {
        const double t = a[c * q + j];
        a[c * q + j] = a[best * q + j];
        a[best * q + j] = t;
      }
    }
    const double d = a[c * q + c];
    if (!(Kokkos::fabs(d) > 0.0)) return break_point_quiet_nan();
    if (d < 0.0) positive = !positive;
    log_det += Kokkos::log(Kokkos::fabs(d));
    for (int r = c + 1; r < q; ++r) {
      const double f = a[r * q + c] /= d;
      for (int j = c + 1; j < q; ++j) a[r * q + j] -= f * a[c * q + j];
    }
  }
  return positive ? log_det : break_point_quiet_nan();
}

LAPLACE_HD void break_point_lu_solve(const double* a, int q, const int* pivot, double* b) {
  for (int c = 0; c < q; ++c)
    if (pivot[c] != c) {
      const double t = b[c];
      b[c] = b[pivot[c]];
      b[pivot[c]] = t;
    }
  for (int r = 1; r < q; ++r)
    for (int j = 0; j < r; ++j) b[r] -= a[r * q + j] * b[j];
  for (int r = q - 1; r >= 0; --r) {
    for (int j = r + 1; j < q; ++j) b[r] -= a[r * q + j] * b[j];
    b[r] /= a[r * q + r];
  }
}

// The rows at one choice of the positions.
struct break_point_rows_term {
  double lambda[36], factor[36], mu[6], v[6];
  int pivot[6];
};

// Log-density of the rows given the positions x, with t the precision matrix of the positions times x less its mean.
LAPLACE_HD double break_point_rows_given_positions(const break_point_subject& u, const break_point_positions_prior& p,
                                                   const break_point_row_sums& s, const double* x, const int* from,
                                                   const double* t, break_point_rows_term& w) {
  const int q = p.q;
  double xi[6], c[6];
  break_point_rows_information(u, p, s, x, from, w.lambda, xi);
  for (int e = 0; e < q; ++e) {
    w.mu[e] = p.base_mean[e];
    for (int k = 0; k < p.K; ++k) w.mu[e] += p.cross[e * p.K + k] * t[k];
  }
  double value = s.constant;
  for (int e = 0; e < q; ++e) {
    c[e] = xi[e];
    for (int f = 0; f < q; ++f) c[e] -= w.lambda[e * q + f] * w.mu[f];
    value += 0.5 * w.mu[e] * (xi[e] + c[e]);
    for (int f = 0; f < q; ++f) {
      double a = e == f ? 1.0 : 0.0;
      for (int h = 0; h < q; ++h) a += w.lambda[e * q + h] * p.omega[h * q + f];
      w.factor[e * q + f] = a;
    }
  }
  value -= 0.5 * break_point_lu(w.factor, q, w.pivot);
  for (int e = 0; e < q; ++e) w.v[e] = c[e];
  break_point_lu_solve(w.factor, q, w.pivot, w.v);
  for (int e = 0; e < q; ++e)
    for (int f = 0; f < q; ++f) value += 0.5 * c[e] * p.omega[e * q + f] * w.v[f];
  return value;
}

LAPLACE_HD double break_point_positions_density(const break_point_positions_prior& p, const double* x, double* t);

// A panel of each position: its middle, half its width and the rows before it.
struct break_point_panel_pair {
  double x[2] = {0.0, 0.0}, half[2] = {0.0, 0.0};
  int from[2] = {0, 0};
};

// The panel of the m nodes from `first` on, as entry k of the pair.
LAPLACE_HD void break_point_panel_set(const break_point_nodes& n, int first, int m, int k, break_point_panel_pair& q) {
  double width = 0.0;
  for (int b = 0; b < m; ++b) width += Kokkos::exp(n.log_weight[first + b]);
  q.x[k] = 0.5 * (n.x[first] + n.x[first + m - 1]);
  q.half[k] = 0.5 * width;
  q.from[k] = n.interval[first];
}

// With two positions the outer sum is over the one that varies less under the law.
LAPLACE_HD int break_point_outer_position(const break_point_subject& u, const break_point_positions_prior& p) {
  return u.covariance[break_point_sym_index(p.position[0], p.position[0])] <
                 u.covariance[break_point_sym_index(p.position[1], p.position[1])]
             ? 0
             : 1;
}

// Whether no choice of the pair is on the right side of the order.
LAPLACE_HD bool break_point_panels_crossed(const break_point_positions_prior& p, const break_point_panel_pair& q) {
  return p.K == 2 && q.x[0] - q.half[0] >= q.x[1] + q.half[1];
}

// The logarithm of the term at the middle of a pair of panels, an upper bound of it over the pair, and how many
// standard deviations of its peak half a panel is, for each position. Where the order cuts the pair, the integral over the
// inner position ends at the outer one, so that as a function of the outer position it also bends as the term does along
// psi_1 = psi_2: the panel of the outer position is measured there too.
struct break_point_panel_look {
  double value, bound, half[2] = {0.0, 0.0};
};

// At the middle the logarithm of the term is `top` less half the square of `length`, that of the standardized residuals
// of the positions, the effects and the rows. Away from it the length loses at most `shift`, and `part` bounds how much
// the metric of the residuals and the determinant change. With the bound below `least` the rest is not computed, and
// value is the bound.
template <bool WithRows>
LAPLACE_HD break_point_panel_look break_point_look_at_panels(const break_point_subject& u, const break_point_positions_prior& p,
                                                             const break_point_row_sums& s, const break_point_panel_pair& q, double least) {
  const int K = p.K, Q = p.q;
  double t[2];
  break_point_panel_look r;
  r.value = break_point_positions_density(p, q.x, t);
  // The prior alone, with the rows at the largest that they can be.
  double shift = 0.0;
  for (int k = 0; k < K; ++k) shift += r.half[k] = q.half[k] * Kokkos::sqrt(p.precision[break_point_sym_index(k, k)]);
  double rest = Kokkos::fmax(0.0, Kokkos::sqrt(Kokkos::fmax(0.0, 2.0 * (p.log_constant - r.value))) - shift);
  r.bound = p.log_constant - 0.5 * rest * rest;
  const auto along_order = [&](double rows_0, double rows_1) {
    if (K < 2 || q.x[0] + q.half[0] <= q.x[1] - q.half[1]) return;
    const int k = break_point_outer_position(u, p);
    const double rows = Kokkos::sqrt(rows_0) + Kokkos::sqrt(rows_1);
    const double bend = p.precision[0] + 2.0 * p.precision[1] + p.precision[2] + rows * rows;
    r.half[k] = Kokkos::fmax(r.half[k], q.half[k] * Kokkos::sqrt(Kokkos::fmax(0.0, bend)));
  };
  if constexpr (WithRows) {
    r.bound += s.log_peak;
    if (r.bound < least) {
      r.value = r.bound;
      return r;
    }
    break_point_rows_term w;
    r.value += break_point_rows_given_positions(u, p, s, q.x, q.from, t, w);
    double top = p.log_constant + s.log_peak;
    for (int i = 0; i < Q; ++i) top -= 0.5 * Kokkos::log(Kokkos::fabs(w.factor[i * Q + i]));
    const bool jump = u.kind == break_point_kind::jump;
    double part = 0.0, change[2] = {0.0, 0.0};
    shift = 0.0;
    for (int k = 0; k < K; ++k) {
      const int g = 2 + k * p.nd;  // the change of slope
      const double rows = jump ? 0.0 : s.s0[q.from[k]], prior = p.precision[break_point_sym_index(k, k)];
      double along = 0.0, e[6] = {}, variance = 0.0, mean = w.mu[g], extra = 0.0;
      for (int i = 0; i < Q; ++i)
        for (int o = 0; o < Q; ++o) along += p.kappa[i * K + k] * w.lambda[i * Q + o] * p.kappa[o * K + k];
      e[g] = 1.0;
      break_point_lu_solve(w.factor, Q, w.pivot, e);
      for (int o = 0; o < Q; ++o) {
        variance += p.omega[g * Q + o] * e[o];
        mean += p.omega[g * Q + o] * w.v[o];
      }
      variance = Kokkos::fmax(variance, 0.0);
      for (int o = 0; o < K; ++o) extra += Kokkos::fabs(p.kappa[g * K + o]) * q.half[o];
      const double move = Kokkos::sqrt(Kokkos::fmax(along, 0.0)) + Kokkos::sqrt(rows) * (Kokkos::fabs(mean) + extra);
      shift += q.half[k] * Kokkos::sqrt(prior + move * move);
      part += q.half[k] * Kokkos::sqrt(rows * variance);
      change[k] = mean * mean + variance;
    }
    const double length = Kokkos::sqrt(Kokkos::fmax(0.0, 2.0 * (top - r.value)));
    rest = part < 1.0 ? Kokkos::fmax(0.0, length * Kokkos::sqrt(1.0 - part * part) - shift) : 0.0;
    r.bound = part < 1.0 ? top - K * Kokkos::log(1.0 - part) - 0.5 * rest * rest : Kokkos::Experimental::infinity_v<double>;
    if (r.bound < least) return r;
    if (jump) {
      along_order(0.0, 0.0);
      return r;
    }
    double rows[2] = {0.0, 0.0};
    // The information of the rows on each position that the other effects do not take up.
    const auto after = [&](int i, double& a0, double& a1) {
      a0 = s.s0[i];
      a1 = i < u.n_rows ? s.s1[i] + (u.z[i] - u.z0) * s.s0[i] : 0.0;
    };
    for (int k = 0; k < K; ++k) {
      double c[6], f[6], left = s.s0[q.from[k]];
      after(q.from[k], c[0], c[1]);
      for (int l = 0; l < K; ++l) {
        double b0, b1;
        after(q.from[k] > q.from[l] ? q.from[k] : q.from[l], b0, b1);
        for (int d = 0; d < p.nd; ++d) c[2 + l * p.nd + d] = d == 0 ? b1 - (q.x[l] - u.z0) * b0 : b0;
      }
      for (int i = 0; i < Q; ++i) f[i] = c[i];
      break_point_lu_solve(w.factor, Q, w.pivot, f);
      for (int i = 0; i < Q; ++i)
        for (int o = 0; o < Q; ++o) left -= c[i] * p.omega[i * Q + o] * f[o];
      rows[k] = Kokkos::fmax(left, 0.0) * change[k];
      r.half[k] = q.half[k] * Kokkos::sqrt(p.precision[break_point_sym_index(k, k)] + rows[k]);
    }
    along_order(rows[0], rows[1]);
  } else {
    along_order(0.0, 0.0);
  }
  return r;
}

// Looks once at every pair of panels. Writes in kept (an entry for each pair, as break_point_nodes::kept) whether its
// bound is at most `cut` below the largest term at the middle of a pair, and returns whether half a panel is at most
// `limit` standard deviations of the peak in every pair at most `within` below it. wide: for each position, null or an
// entry for each panel, 1 where that fails; a pair without a bound is then too wide in its wider panel. bound: scratch, an entry
// for each pair. False, with every pair kept, where the subject has no density.
template <bool WithRows>
LAPLACE_HD bool break_point_choose_panels(const break_point_subject& u, const break_point_nodes* nodes, int per_panel, double limit,
                                          double within, double cut, double* work, double* bound, unsigned char* kept, unsigned char* const* wide) {
  const int m = per_panel, na = nodes[0].n_nodes / m, nb = u.n_break_points == 2 ? nodes[1].n_nodes / m : 1;
  for (int i = 0; i < na * nb; ++i) kept[i] = 1;
  break_point_positions_prior p;
  break_point_row_sums s{};
  if (!break_point_positions_set(u, p)) return false;
  if constexpr (WithRows) {
    if (!break_point_row_sums_set(u, work, s)) return false;
  }
  break_point_panel_pair q;
  const auto set = [&](int a, int b) {
    break_point_panel_set(nodes[0], a * m, m, 0, q);
    if (p.K == 2) break_point_panel_set(nodes[1], b * m, m, 1, q);
  };
  // The term at the prior mean gives a first peak, so that most looks stop early.
  int start[2] = {0, 0};
  for (int k = 0; k < p.K; ++k)
    for (int a = 1; a < nodes[k].n_nodes / m; ++a)
      if (Kokkos::fabs(nodes[k].x[a * m] - p.mean[k]) < Kokkos::fabs(nodes[k].x[start[k] * m] - p.mean[k])) start[k] = a;
  const double none = break_point_neg_inf();
  double peak = none;
  const auto higher = [&](double v) {
    if ((p.K == 1 || q.x[0] <= q.x[1]) && v > peak && Kokkos::isfinite(v)) peak = v;
  };
  set(start[0], start[1]);
  higher(break_point_look_at_panels<WithRows>(u, p, s, q, none).value);
  for (int a = 0, i = 0; a < na; ++a)
    for (int b = 0; b < nb; ++b, ++i) {
      set(a, b);
      bound[i] = none;
      kept[i] = 0;
      if (break_point_panels_crossed(p, q)) continue;
      const auto r = break_point_look_at_panels<WithRows>(u, p, s, q, peak - (within > cut ? within : cut));
      bound[i] = r.bound;
      higher(r.value);
      const bool first = wide && r.bound > 1e300 && (p.K == 1 || r.half[0] >= r.half[1]), second = wide && r.bound > 1e300 && !first;
      kept[i] = static_cast<unsigned char>(1 + (!(r.half[0] <= limit) || first ? 2 : 0) + (!(r.half[1] <= limit) || second ? 4 : 0));
    }
  bool narrow = true;
  for (int a = 0, i = 0; a < na; ++a)
    for (int b = 0; b < nb; ++b, ++i) {
      if (kept[i] > 1 && !(bound[i] < peak - within)) {
        narrow = false;
        if (wide && (kept[i] & 2)) wide[0][a] = 1;
        if (wide && (kept[i] & 4)) wide[1][b] = 1;
      }
      kept[i] = kept[i] != 0 && !(bound[i] < peak - cut);
    }
  return narrow;
}

// Calls visit(x, from, log_weight, sign) at every choice of the nodes in a pair of panels that is kept. With two
// positions the outer sum is over the narrower one. In the panel of the other that contains the outer node, the nodes
// are those of the rule on the part on the right side of the order: a change of side inside a panel then costs no
// accuracy.
template <class Visit>
LAPLACE_HD void break_point_visit_positions(const break_point_subject& u, const break_point_positions_prior& p,
                                            const break_point_nodes* nodes, int per_panel, const Visit& visit) {
  double x[2] = {0.0, 0.0};
  int from[2] = {0, 0};
  const int m = per_panel;
  const unsigned char* kept = nodes[0].kept;
  if (p.K == 0) {
    visit(x, from, 0.0, 1.0);
    return;
  }
  if (p.K == 1) {
    for (int a = 0; a < nodes[0].n_nodes; ++a) {
      if (kept && !kept[a / m]) continue;
      x[0] = nodes[0].x[a];
      from[0] = nodes[0].interval[a];
      visit(x, from, nodes[0].log_weight[a], 1.0);
    }
    return;
  }
  const int outer = break_point_outer_position(u, p);
  const int inner = 1 - outer;
  const break_point_nodes& O = nodes[outer];
  const break_point_nodes& I = nodes[inner];
  double xi[16], w[16];
  break_point_gauss_legendre_rule(m, xi, w);
  break_point_panel_pair q;
  for (int first = 0; first < I.n_nodes; first += m) {
    break_point_panel_set(I, first, m, inner, q);
    const double lo = q.x[inner] - q.half[inner], hi = q.x[inner] + q.half[inner];
    from[inner] = q.from[inner];
    for (int a = 0; a < O.n_nodes; ++a) {
      const int i = first / m, o = a / m;
      if (kept && !kept[outer == 0 ? o * (I.n_nodes / m) + i : i * (O.n_nodes / m) + o]) continue;
      // The part below the outer node when the inner position is the first, above it when it is the second.
      const double at = O.x[a], low = inner == 0 || at <= lo ? lo : at, high = inner == 1 || at >= hi ? hi : at;
      if (!(low < high)) continue;
      const bool whole = low == lo && high == hi;
      const double half = 0.5 * (high - low);
      x[outer] = at;
      from[outer] = O.interval[a];
      for (int b = 0; b < m; ++b) {
        x[inner] = whole ? I.x[first + b] : low + half * (1.0 + xi[b]);
        visit(x, from, O.log_weight[a] + (whole ? I.log_weight[first + b] : Kokkos::log(half * w[b])), 1.0);
      }
    }
  }
}

LAPLACE_HD bool break_point_positions_usable(const break_point_nodes* nodes, int K, int per_panel) {
  if (K > 0 && (per_panel < 1 || per_panel > 16)) return false;
  for (int k = 0; k < K; ++k)
    if (nodes[k].n_nodes < 1 || nodes[k].n_nodes % per_panel != 0) return false;
  return true;
}

// Log-density of the positions x, and t.
LAPLACE_HD double break_point_positions_density(const break_point_positions_prior& p, const double* x, double* t) {
  double value = p.log_constant;
  for (int k = 0; k < p.K; ++k) {
    t[k] = 0.0;
    for (int l = 0; l < p.K; ++l) t[k] += p.precision[break_point_sym_index(k, l)] * (x[l] - p.mean[l]);
    value -= 0.5 * t[k] * (x[k] - p.mean[k]);
  }
  return value;
}

// Lagrange basis values L_i(x) at the Gauss-Legendre points on [centre - half, centre + half].
template <int Degree>
LAPLACE_HD void break_point_lagrange_basis(double x, double centre, double half, const double* xi, const double* scale,
                                           double* out) {
  if constexpr (Degree == 0) {
    (void)x;
    (void)centre;
    (void)half;
    (void)xi;
    (void)scale;
    out[0] = 1.0;
  } else {
    constexpr int points = Degree + 1;
    const double y = (x - centre) / half;
    double prefix[points];
    prefix[0] = 1.0;
    for (int i = 1; i < points; ++i) prefix[i] = prefix[i - 1] * (y - xi[i - 1]);
    double suffix = 1.0;
    for (int i = points - 1; i >= 0; --i) {
      out[i] = scale[i] * prefix[i] * suffix;
      suffix *= y - xi[i];
    }
  }
}

// Visits one cell of nodes sharing the intervals `from`, summing the node weights onto the Lagrange basis and calling
// `body` at each interpolation point of the cell.
template <bool WithRows, int Degree, class Body>
LAPLACE_HD void break_point_visit_cell(const break_point_subject& u, const break_point_positions_prior& p,
                                       [[maybe_unused]] const break_point_row_sums& s, const break_point_nodes* part,
                                       const int* from, int per_panel, const double* xi, const double* scale,
                                       const Body& body) {
  constexpr int points = Degree + 1;
  const int K = p.K;
  [[maybe_unused]] const int q = p.q;
  const double x_first[2] = {part[0].x[0], K == 2 ? part[1].x[0] : 0.0};
  const double zero[2] = {0.0, 0.0};
  break_point_rows_term w;
  [[maybe_unused]] double base = 0.0;
  [[maybe_unused]] double mu0[6] = {}, v0[6] = {}, V[2][6] = {}, linear[2] = {}, bend[2][2] = {};
  if constexpr (WithRows) {
    base = break_point_rows_given_positions(u, p, s, x_first, from, zero, w);
    for (int e = 0; e < q; ++e) {
      mu0[e] = w.mu[e];
      v0[e] = w.v[e];
    }
    if (base == base) {
      for (int k = 0; k < K; ++k) {
        for (int e = 0; e < q; ++e) {
          double rhs = 0.0;
          for (int f = 0; f < q; ++f) rhs -= w.lambda[e * q + f] * p.cross[f * K + k];
          V[k][e] = rhs;
        }
        break_point_lu_solve(w.factor, q, w.pivot, V[k]);
        double lin = 0.0;
        for (int e = 0; e < q; ++e) lin += v0[e] * p.cross[e * K + k];
        linear[k] = lin;
      }
      for (int k = 0; k < K; ++k)
        for (int l = 0; l < K; ++l) {
          double c_kl = 0.0, c_lk = 0.0;
          for (int e = 0; e < q; ++e) {
            c_kl += p.cross[e * K + k] * V[l][e];
            c_lk += p.cross[e * K + l] * V[k][e];
          }
          bend[k][l] = 0.5 * (c_kl + c_lk);
        }
    }
  }

  double centre[2] = {}, half[2] = {};
  for (int k = 0; k < K; ++k) {
    double lo = part[k].x[0];
    double hi = part[k].x[part[k].n_nodes - 1];
    const double m = p.mean[k];
    const double sd = Kokkos::sqrt(u.covariance[break_point_sym_index(p.position[k], p.position[k])]);
    const double c = Kokkos::fmin(Kokkos::fmax(m, lo), hi);
    lo = Kokkos::fmax(lo, c - 3.0 * sd);
    hi = Kokkos::fmin(hi, c + 3.0 * sd);
    centre[k] = 0.5 * (lo + hi);
    half[k] = 0.5 * (hi - lo);
    if (!(half[k] > 0.0)) half[k] = sd;
  }

  double top = break_point_neg_inf(), largest = top;
  double weight[points * points] = {};
  const int count = K == 1 ? points : points * points;
  bool failed = false;
  break_point_visit_positions(
      u, p, part, per_panel, [&](const double* x, [[maybe_unused]] const int* node_from, double log_weight, double sign) {
        double t[2];
        double l = log_weight + break_point_positions_density(p, x, t);
        if constexpr (WithRows) {
          l += base;
          for (int k = 0; k < K; ++k) {
            l += t[k] * linear[k];
            for (int h = 0; h < K; ++h) l += 0.5 * t[k] * t[h] * bend[k][h];
          }
        }
        if (!(l == l)) {
          failed = true;
          return;
        }
        if (l > top + 300.0) {
          const double f = Kokkos::exp(top - l);
          for (int i = 0; i < count; ++i) weight[i] *= f;
          top = l;
        }
        largest = Kokkos::fmax(largest, l);
        const double term = sign * Kokkos::exp(l - top);
        double l0[points];
        break_point_lagrange_basis<Degree>(x[0], centre[0], half[0], xi, scale, l0);
        if (K == 1) {
          for (int i = 0; i < points; ++i) weight[i] += term * l0[i];
        } else {
          double l1[points];
          break_point_lagrange_basis<Degree>(x[1], centre[1], half[1], xi, scale, l1);
          for (int i = 0; i < points; ++i) {
            const double t0 = term * l0[i];
            for (int j = 0; j < points; ++j) weight[i * points + j] += t0 * l1[j];
          }
        }
      });

  if (failed) {
    body(x_first, from, zero, w, break_point_quiet_nan(), 1.0);
    return;
  }
  if (top == break_point_neg_inf()) return;
  // The caller leaves out the choices far below the largest, so `l` is the largest logarithm of the cell.
  const double f = Kokkos::exp(top - largest);
  for (int i = 0; i < count; ++i) weight[i] *= f;

  if (K == 1) {
    for (int i = 0; i < points; ++i) {
      double x[2] = {centre[0] + half[0] * xi[i], 0.0};
      double t[2];
      (void)break_point_positions_density(p, x, t);
      if constexpr (WithRows) {
        for (int e = 0; e < q; ++e) {
          w.mu[e] = mu0[e] + t[0] * p.cross[e * K];
          w.v[e] = v0[e] + t[0] * V[0][e];
        }
      }
      body(x, from, t, w, largest, weight[i]);
    }
  } else {
    for (int i = 0; i < points; ++i)
      for (int j = 0; j < points; ++j) {
        double x[2] = {centre[0] + half[0] * xi[i], centre[1] + half[1] * xi[j]};
        double t[2];
        (void)break_point_positions_density(p, x, t);
        if constexpr (WithRows) {
          for (int e = 0; e < q; ++e) {
            w.mu[e] = mu0[e] + t[0] * p.cross[e * K] + t[1] * p.cross[e * K + 1];
            w.v[e] = v0[e] + t[0] * V[0][e] + t[1] * V[1][e];
          }
        }
        body(x, from, t, w, largest, weight[i * points + j]);
      }
  }
}

// The sum over the nodes, choice by choice: calls body(x, from, t, w, l, factor) so that the total is the sum of
// factor exp(l) over the calls, and the same with what the body computes at each choice, when that is a polynomial of
// degree at most Degree in each position. For a jump the rows depend on the positions only through their intervals, so
// over a cell of nodes sharing an interval the term is summed onto Degree + 1 Gauss-Legendre points per position by
// Lagrange interpolation, and the body is called only at those points. Without rows a node costs little up to the third
// derivatives, and every node is visited.
template <bool WithRows, int Degree, bool ByCells, class Body>
LAPLACE_HD void break_point_visit_choices(const break_point_subject& u, const break_point_positions_prior& p,
                                          [[maybe_unused]] const break_point_row_sums& s, const break_point_nodes* nodes,
                                          int per_panel, const Body& body) {
  constexpr bool cells = ByCells && (WithRows || Degree > 4);
  if (!cells || u.kind != break_point_kind::jump || p.K == 0) {
    break_point_visit_positions(u, p, nodes, per_panel, [&](const double* x, const int* from, double log_weight, double sign) {
      double t[2];
      break_point_rows_term w;
      double l = log_weight + break_point_positions_density(p, x, t);
      if constexpr (WithRows) {
        l += break_point_rows_given_positions(u, p, s, x, from, t, w);
      }
      body(x, from, t, w, l, sign);
    });
    return;
  }
  if constexpr (cells) {
    constexpr int points = Degree + 1;
    double xi[points], scale[points];
    if constexpr (Degree == 0) {
      xi[0] = 0.0;
      scale[0] = 1.0;
    } else {
      double unused[points];
      break_point_gauss_legendre_rule(points, xi, unused);
      for (int i = 0; i < points; ++i) {
        double denom = 1.0;
        for (int j = 0; j < points; ++j)
          if (j != i) denom *= xi[i] - xi[j];
        scale[i] = 1.0 / denom;
      }
    }
    const auto run_end = [&](int k, [[maybe_unused]] int start) {
      if constexpr (!WithRows) {
        return nodes[k].n_nodes;
      } else {
        const int iv = nodes[k].interval[start];
        int end = start + 1;
        while (end < nodes[k].n_nodes && nodes[k].interval[end] == iv) ++end;
        return end;
      }
    };
    int from[2] = {0, 0};
    break_point_nodes part[2];
    for (int s0 = 0; s0 < nodes[0].n_nodes;) {
      const int e0 = run_end(0, s0);
      if constexpr (WithRows) from[0] = nodes[0].interval[s0];
      part[0] = {e0 - s0, nodes[0].x + s0, nodes[0].log_weight + s0, nodes[0].interval + s0};
      if (p.K == 1) {
        break_point_visit_cell<WithRows, Degree>(u, p, s, part, from, per_panel, xi, scale, body);
      } else {
        for (int s1 = 0; s1 < nodes[1].n_nodes;) {
          const int e1 = run_end(1, s1);
          if constexpr (WithRows) from[1] = nodes[1].interval[s1];
          if (!WithRows || from[0] <= from[1]) {
            part[1] = {e1 - s1, nodes[1].x + s1, nodes[1].log_weight + s1, nodes[1].interval + s1};
            break_point_visit_cell<WithRows, Degree>(u, p, s, part, from, per_panel, xi, scale, body);
          }
          s1 = e1;
        }
      }
      s0 = e0;
    }
  }
}

template <bool WithRows, bool ByCells = true>
LAPLACE_HD double break_point_positions_value(const break_point_subject& u, const break_point_nodes* nodes, int per_panel,
                                              double* work) {
  if (u.n_break_points < 0 || u.n_break_points > 2 || u.n_rows < 0 ||
      !break_point_positions_usable(nodes, u.n_break_points, per_panel))
    return break_point_quiet_nan();
  break_point_positions_prior p;
  if (!break_point_positions_set(u, p)) return break_point_quiet_nan();
  break_point_row_sums s;
  if constexpr (WithRows) {
    if (!break_point_row_sums_set(u, work, s)) return break_point_quiet_nan();
  }
  double top = break_point_neg_inf(), total = 0.0;
  bool failed = false;
  break_point_visit_choices<WithRows, 0, ByCells>(u, p, s, nodes, per_panel,
      [&]([[maybe_unused]] const double* x, [[maybe_unused]] const int* from, [[maybe_unused]] const double* t,
          [[maybe_unused]] const break_point_rows_term& w, double l, double sign) {
    if (!(l == l)) failed = true;
    if (l > top + 300.0) {
      total *= Kokkos::exp(top - l);
      top = l;
    }
    total += sign * Kokkos::exp(l - top);
  });
  if (failed) return break_point_quiet_nan();
  return total > 0.0 ? top + Kokkos::log(total) : break_point_neg_inf();
}

// Sums over the choices of the positions, all with the weight of the choice.
struct break_point_positions_sums {
  double total = 0.0;
  double v[6] = {};    // v
  double t[2] = {};    // t
  double n[36] = {};   // v v' - G
  double vt[12] = {};  // v t'
  double tt[3] = {};   // t t', packed
  LAPLACE_HD void scale(double f) {
    total *= f;
    for (double& a : v) a *= f;
    for (double& a : t) a *= f;
    for (double& a : n) a *= f;
    for (double& a : vt) a *= f;
    for (double& a : tt) a *= f;
  }
};

// Adds the effects given the rows at one choice of the positions: to the sums, and to `line` the mean line of each
// row and its second moments, as what they change by at the rows where a position is passed.
LAPLACE_HD void break_point_positions_add(const break_point_subject& u, const break_point_positions_prior& p, const double* x,
                                          const int* from, const double* t, double weight, const break_point_rows_term& w,
                                          break_point_positions_sums& sum, double* line) {
  const int q = p.q, K = p.K, stride = u.n_rows + 1;
  double inverse[36], g[36], a[36], b[6], second[36];
  for (int c = 0; c < q; ++c) {
    double e[6];
    for (int r = 0; r < q; ++r) e[r] = r == c ? 1.0 : 0.0;
    break_point_lu_solve(w.factor, q, w.pivot, e);
    for (int r = 0; r < q; ++r) inverse[r * q + c] = e[r];
  }
  for (int r = 0; r < q; ++r) {
    b[r] = w.mu[r];
    for (int c = 0; c < q; ++c) {
      b[r] += p.omega[r * q + c] * w.v[c];
      double gg = 0.0, aa = 0.0;
      for (int h = 0; h < q; ++h) {
        gg += inverse[r * q + h] * w.lambda[h * q + c];
        aa += p.omega[r * q + h] * inverse[h * q + c];
      }
      g[r * q + c] = gg;
      a[r * q + c] = aa;
    }
  }
  for (int r = 0; r < q; ++r)
    for (int c = 0; c < q; ++c) {
      sum.n[r * q + c] += weight * (w.v[r] * w.v[c] - 0.5 * (g[r * q + c] + g[c * q + r]));
      second[r * q + c] = b[r] * b[c] + 0.5 * (a[r * q + c] + a[c * q + r]);
    }
  for (int e = 0; e < q; ++e) {
    sum.v[e] += weight * w.v[e];
    for (int k = 0; k < K; ++k) sum.vt[e * K + k] += weight * w.v[e] * t[k];
  }
  double before[5] = {};
  double row0[6] = {1.0}, row1[6] = {0.0, 1.0};  // the line of the rows of a region, from the effects
  for (int r = 0; r <= K; ++r) {
    if (r > 0)
      for (int d = 0; d < p.nd; ++d) {
        const int c = 2 + (r - 1) * p.nd + d;
        const bool slope = u.kind == break_point_kind::slope || (u.kind == break_point_kind::slope_and_jump && d == 0);
        row0[c] = slope ? u.z0 - x[r - 1] : 1.0;
        row1[c] = slope ? 1.0 : 0.0;
      }
    double now[5] = {};
    for (int c = 0; c < q; ++c) {
      now[0] += row0[c] * b[c];
      now[1] += row1[c] * b[c];
      double s0 = 0.0, s1 = 0.0;
      for (int h = 0; h < q; ++h) {
        s0 += second[c * q + h] * row0[h];
        s1 += second[c * q + h] * row1[h];
      }
      now[2] += row0[c] * s0;
      now[3] += row0[c] * s1;
      now[4] += row1[c] * s1;
    }
    const int at = r == 0 ? 0 : from[r - 1];
    for (int h = 0; h < 5; ++h) {
      line[h * stride + at] += weight * (now[h] - before[h]);
      before[h] = now[h];
    }
  }
}

// Leaves in `sum`, zero on entry, the means of the sums over the choices of the positions.
template <bool WithRows, bool ByCells = true>
LAPLACE_HD double break_point_positions_gradient(const break_point_subject& u, const break_point_nodes* nodes, int per_panel,
                                                 double* work, const break_point_gradient& out,
                                                 break_point_positions_sums& sum) {
  const int K = u.n_break_points, n = u.n_rows;
  if (K < 0 || K > 2 || n < 0) return break_point_quiet_nan();
  const int p0 = 2 + (break_point_effect_count(u.kind) + 1) * K, stride = n + 1;
  const double nan = break_point_quiet_nan();
  break_point_positions_prior p;
  break_point_row_sums s;
  bool usable = break_point_positions_usable(nodes, K, per_panel) && break_point_positions_set(u, p);
  double* line = nullptr;
  if constexpr (WithRows) {
    usable = usable && break_point_row_sums_set(u, work, s);
    line = work + 6 * stride;
    for (int i = 0; i < 5 * stride; ++i) line[i] = 0.0;
  }
  if (!usable) return break_point_gradient_fill(out, p0, n, WithRows, nan, nan);

  double top = break_point_neg_inf(), largest = top;
  bool failed = false;
  break_point_visit_choices<WithRows, 2, ByCells>(u, p, s, nodes, per_panel,
      [&]([[maybe_unused]] const double* x, [[maybe_unused]] const int* from, const double* t,
          [[maybe_unused]] const break_point_rows_term& w, double l, double sign) {
    if (!(l == l)) failed = true;
    if (l > top + 300.0) {
      const double f = Kokkos::exp(top - l);
      sum.scale(f);
      if constexpr (WithRows) {
        for (int i = 0; i < 5 * stride; ++i) line[i] *= f;
      }
      top = l;
    }
    const double weight = sign * Kokkos::exp(l - top);
    sum.total += weight;
    if (l > largest) largest = l;
    if (!(l > largest - break_point_negligible)) return;
    for (int k = 0; k < K; ++k) {
      sum.t[k] += weight * t[k];
      for (int h = 0; h <= k; ++h) sum.tt[break_point_sym_index(k, h)] += weight * t[k] * t[h];
    }
    if constexpr (WithRows) break_point_positions_add(u, p, x, from, t, weight, w, sum, line);
  });
  if (failed) return break_point_gradient_fill(out, p0, n, WithRows, nan, nan);
  if (!(sum.total > 0.0)) return break_point_gradient_fill(out, p0, n, WithRows, break_point_neg_inf(), 0.0);
  const double value = top + Kokkos::log(sum.total), per_total = 1.0 / sum.total;
  sum.scale(per_total);

  break_point_gradient_fill(out, p0, 0, false, 0.0, 0.0);
  const int q = p.q;
  for (int e = 0; e < q; ++e) {
    out.mean[p.effect[e]] = sum.v[e];
    for (int f = 0; f <= e; ++f)
      out.covariance[break_point_sym_index(p.effect[e], p.effect[f])] = (e == f ? 0.5 : 1.0) * sum.n[e * q + f];
  }
  double nk[12];  // E[v v' - G] kappa
  for (int e = 0; e < q; ++e)
    for (int k = 0; k < K; ++k) {
      double c = 0.0;
      for (int f = 0; f < q; ++f) c += sum.n[e * q + f] * p.kappa[f * K + k];
      nk[e * K + k] = c;
      out.covariance[break_point_sym_index(p.effect[e], p.position[k])] = sum.vt[e * K + k] - c;
    }
  for (int k = 0; k < K; ++k) {
    double m = sum.t[k];
    for (int e = 0; e < q; ++e) m -= p.kappa[e * K + k] * sum.v[e];
    out.mean[p.position[k]] = m;
    for (int l = 0; l <= k; ++l) {
      double c = sum.tt[break_point_sym_index(k, l)] - p.precision[break_point_sym_index(k, l)];
      for (int e = 0; e < q; ++e)
        c += p.kappa[e * K + k] * nk[e * K + l] - p.kappa[e * K + k] * sum.vt[e * K + l] - p.kappa[e * K + l] * sum.vt[e * K + k];
      out.covariance[break_point_sym_index(p.position[k], p.position[l])] = (k == l ? 0.5 : 1.0) * c;
    }
  }
  if constexpr (WithRows) {
    double e[5] = {};
    for (int j = 0; j < n; ++j) {
      for (int h = 0; h < 5; ++h) e[h] += per_total * line[h * stride + j];
      const double w = 1.0 / u.variance[j], zeta = u.z[j] - u.z0, r = s.residual[j], mean = e[0] + e[1] * zeta;
      out.y[j] = -w * (r - mean);
      out.variance[j] =
          0.5 * w * (w * (r * r - 2.0 * r * mean + e[2] + zeta * (2.0 * e[3] + zeta * e[4])) - 1.0);
    }
  }
  return value;
}

}  // namespace detail

/**
 * \ingroup engine_break_point
 * \brief Length in `double` elements of the scratch of break_point_positions_log_density() and of its gradient.
 * \param n_rows Number of rows.
 * \return The length; 0 for a negative number of rows.
 */
LAPLACE_HD std::size_t break_point_positions_work_size(int n_rows) {
  return n_rows < 0 ? 0 : 11 * (static_cast<std::size_t>(n_rows) + 1);
}

/**
 * \ingroup engine_break_point
 * \brief Log-density of the rows of one subject with up to two random break-points,
 *        \f$\psi_1 < \psi_2\f$, by a sum over nodes of the positions.
 *
 * Given the positions the rows and the effects are jointly Gaussian, and their density has a closed form that costs the
 * same for any number of rows. Every position has nodes of its own, so its panels follow its own standard deviation. In
 * a panel of one position that a node of the other cuts, the part on the wrong side of the order is left out by the
 * integral of the interpolating polynomial. No normal is merged, and with fixed nodes the value has all its derivatives.
 *
 * \param u Subject data and Gaussian prior, with 0, 1 or 2 break-points.
 * \param nodes One set of nodes for each position, each from break_point_make_nodes().
 * \param per_panel Gauss-Legendre points of a panel, the same for all the sets (1 to 16).
 * \param work Scratch of length break_point_positions_work_size().
 * \return The log-density; quiet NaN for more than two break-points, sets of nodes that do not match `per_panel`, a
 *   variance that is not positive or a covariance of the positions that is not positive definite.
 */
LAPLACE_HD double break_point_positions_log_density(const break_point_subject& u, const break_point_nodes* nodes, int per_panel,
                                                    double* work) {
  return detail::break_point_positions_value<true>(u, nodes, per_panel, work);
}

/**
 * \ingroup engine_break_point
 * \brief As break_point_positions_log_density(), with the gradient in the prior, in the responses and in the variances of
 *        the rows, the nodes held.
 * \param u Subject data and Gaussian prior, with 0, 1 or 2 break-points.
 * \param nodes One set of nodes for each position.
 * \param per_panel Gauss-Legendre points of a panel.
 * \param work Scratch of length break_point_positions_work_size().
 * \param out Where the derivatives go: NaN where the value is NaN, 0 where it is minus infinity.
 * \return The log-density.
 */
LAPLACE_HD double break_point_positions_log_density_gradient(const break_point_subject& u, const break_point_nodes* nodes,
                                                             int per_panel, double* work, const break_point_gradient& out) {
  detail::break_point_positions_sums sum;
  return detail::break_point_positions_gradient<true>(u, nodes, per_panel, work, out, sum);
}

/**
 * \ingroup engine_break_point
 * \brief Log-probability that \f$\psi_1 < \psi_2\f$ on the range of the nodes, by the same sum without the rows.
 * \param u Gaussian prior of the subject; its rows are not read.
 * \param nodes One set of nodes for each position.
 * \param per_panel Gauss-Legendre points of a panel.
 * \return The log-probability.
 */
LAPLACE_HD double break_point_positions_log_order_probability(const break_point_subject& u, const break_point_nodes* nodes,
                                                              int per_panel) {
  return detail::break_point_positions_value<false>(u, nodes, per_panel, nullptr);
}

/**
 * \ingroup engine_break_point
 * \brief As break_point_positions_log_order_probability(), with the gradient in the prior.
 * \param u Gaussian prior of the subject; its rows are not read.
 * \param nodes One set of nodes for each position.
 * \param per_panel Gauss-Legendre points of a panel.
 * \param out Where the derivatives go; `y` and `variance` are not written.
 * \return The log-probability.
 */
LAPLACE_HD double break_point_positions_log_order_probability_gradient(const break_point_subject& u, const break_point_nodes* nodes,
                                                                       int per_panel, const break_point_gradient& out) {
  detail::break_point_positions_sums sum;
  return detail::break_point_positions_gradient<false>(u, nodes, per_panel, nullptr, out, sum);
}

}  // namespace laplace::engine
