#pragma once

// Quadrature nodes for break-point integration (laplace::engine): piecewise
// Gauss-Legendre panels cut at the subject's sorted values of the explanatory variable.

#include <laplace/core/config.hpp>

#include <Kokkos_Core.hpp>

#include <cfloat>

namespace laplace::engine {

/**
 * \ingroup engine_break_point
 * \brief Quadrature nodes, log weights, and interval counts for break-point integration.
 *
 * Holds `n_nodes` quadrature nodes in strictly increasing order on an integration range
 * \f$[\mathrm{lo}, \mathrm{hi}]\f$. For each node \f$q\f$, `x[q]` is the node coordinate,
 * `log_weight[q]` is \f$\log w_q\f$, and `interval[q]` is the number of rows with \f$z_j < x_q\f$.
 *
 * \see break_point_node_count(), break_point_make_nodes()
 */
struct break_point_nodes {
  /// Number of quadrature nodes.
  int n_nodes = 0;
  /// Node coordinates in strictly increasing order (length `n_nodes`).
  const double* x = nullptr;
  /// Natural logarithms of the quadrature weights (length `n_nodes`).
  const double* log_weight = nullptr;
  /// Number of values of the explanatory variable strictly less than each node (length `n_nodes`).
  const int* interval = nullptr;
  /// Which pairs of panels of the two positions the sum takes, read from the nodes of the first one: an entry for each
  /// pair, 0 to leave it out, the panels of the second position moving fastest (one entry a panel with one position).
  /// Null for all of them.
  const unsigned char* kept = nullptr;
};

namespace detail {

// Computes the m-point Gauss-Legendre rule on [-1, 1] with nodes in increasing order.
LAPLACE_HD void break_point_gauss_legendre_rule(int m, double* x, double* w) {
  constexpr double pi = 3.141592653589793238462643383279502884;
  const int half = m / 2;

  for (int i = 0; i < half; ++i) {
    double t = Kokkos::cos(pi * (static_cast<double>(i) + 0.75) / (static_cast<double>(m) + 0.5));
    for (int iter = 0; iter < 20; ++iter) {
      double p0 = 1.0;
      double p1 = t;
      for (int k = 2; k <= m; ++k) {
        const double pk = ((2 * k - 1) * t * p1 - (k - 1) * p0) / static_cast<double>(k);
        p0 = p1;
        p1 = pk;
      }
      const double dp = static_cast<double>(m) * (t * p1 - p0) / ((t - 1.0) * (t + 1.0));
      const double step = p1 / dp;
      t -= step;
      if (Kokkos::fabs(step) <= 4.0 * DBL_EPSILON) break;
    }
    double p0 = 1.0;
    double p1 = t;
    for (int k = 2; k <= m; ++k) {
      const double pk = ((2 * k - 1) * t * p1 - (k - 1) * p0) / static_cast<double>(k);
      p0 = p1;
      p1 = pk;
    }
    const double one_minus_t2 = (1.0 - t) * (1.0 + t);
    const double dp = static_cast<double>(m) * (p0 - t * p1) / one_minus_t2;
    const double weight = 2.0 / (one_minus_t2 * dp * dp);
    x[i] = -t;
    x[m - 1 - i] = t;
    w[i] = weight;
    w[m - 1 - i] = weight;
  }

  if (m % 2 == 1) {
    double p0 = 1.0;
    double p1 = 0.0;
    for (int k = 2; k <= m; ++k) {
      const double pk = -static_cast<double>(k - 1) * p0 / static_cast<double>(k);
      p0 = p1;
      p1 = pk;
    }
    const double dp = static_cast<double>(m) * p0;
    x[half] = 0.0;
    w[half] = 2.0 / (dp * dp);
  }
}

// Emits quadrature nodes for one stretch [a, b] with interval count left_count.
template <bool Fill>
LAPLACE_HD void break_point_emit_stretch(double a, double b, int left_count, double max_width, int m,
                                         const double* gl_x, const double* gl_w, double* x, double* log_weight,
                                         int* interval, int& count) {
  const double length = b - a;
  int panels = static_cast<int>(Kokkos::ceil(length / max_width));
  if (panels < 1) panels = 1;
  if constexpr (Fill) {
    const double h = length / static_cast<double>(panels);
    const double half = 0.5 * h;
    for (int p = 0; p < panels; ++p) {
      const double mid = a + (static_cast<double>(p) + 0.5) * h;
      for (int s = 0; s < m; ++s) {
        x[count] = mid + half * gl_x[s];
        log_weight[count] = Kokkos::log(gl_w[s] * half);
        interval[count] = left_count;
        ++count;
      }
    }
  } else {
    count += panels * m;
  }
}

// Traverses stretches between cuts in [lo, hi]; fills node arrays when Fill is true.
template <bool Fill>
LAPLACE_HD int break_point_traverse_nodes(const double* z, int n, double lo, double hi, double max_width, int m,
                                          double* x, double* log_weight, int* interval) {
  if (!(lo < hi) || m < 1 || m > 16 || !(max_width > 0.0)) return 0;

  double gl_x[16];
  double gl_w[16];
  if constexpr (Fill) {
    break_point_gauss_legendre_rule(m, gl_x, gl_w);
  }

  int idx = 0;
  while (idx < n && z[idx] <= lo) ++idx;

  double cur = lo;
  int count = 0;

  while (idx < n && z[idx] < hi) {
    const double next = z[idx];
    break_point_emit_stretch<Fill>(cur, next, idx, max_width, m, gl_x, gl_w, x, log_weight, interval, count);
    cur = next;
    while (idx < n && z[idx] <= cur) ++idx;
  }
  break_point_emit_stretch<Fill>(cur, hi, idx, max_width, m, gl_x, gl_w, x, log_weight, interval, count);

  return count;
}

}  // namespace detail

/**
 * \ingroup engine_break_point
 * \brief Counts the quadrature nodes produced for sorted values of the explanatory variable `z[0..n-1]` on `[lo, hi]`.
 *
 * Cuts `[lo, hi]` at the distinct values of `z` strictly inside `(lo, hi)`, divides each stretch of
 * length \f$L\f$ into \f$\lceil L / \mathrm{max\_width} \rceil\f$ equal panels, and assigns `m`
 * Gauss-Legendre nodes per panel (`1 <= m <= 16`). Returns `0` when `lo >= hi`, `m` is outside
 * `[1, 16]`, or `max_width <= 0`.
 *
 * \param z Sorted values of the explanatory variable (ties allowed), length `n`.
 * \param n Number of rows.
 * \param lo Lower integration bound.
 * \param hi Upper integration bound.
 * \param max_width Maximum panel width.
 * \param m Number of Gauss-Legendre points per panel (`1 <= m <= 16`).
 * \return Total number of quadrature nodes.
 */
LAPLACE_HD int break_point_node_count(const double* z, int n, double lo, double hi, double max_width, int m) {
  return detail::break_point_traverse_nodes<false>(z, n, lo, hi, max_width, m, nullptr, nullptr, nullptr);
}

/**
 * \ingroup engine_break_point
 * \brief Builds the quadrature nodes, log weights, and interval counts on `[lo, hi]`.
 *
 * Uses the same stretch and panel subdivision as break_point_node_count(). Writes node coordinates
 * in strictly increasing order into `x`, their log weights into `log_weight`, and the count of
 * rows with \f$z_j \le\f$ the left cut of each stretch into `interval`. Returns `0` when `lo >= hi`,
 * `m` is outside `[1, 16]`, or `max_width <= 0`.
 *
 * \param z Sorted values of the explanatory variable (ties allowed), length `n`.
 * \param n Number of rows.
 * \param lo Lower integration bound.
 * \param hi Upper integration bound.
 * \param max_width Maximum panel width.
 * \param m Number of Gauss-Legendre points per panel (`1 <= m <= 16`).
 * \param x Output array of node coordinates.
 * \param log_weight Output array of log quadrature weights.
 * \param interval Output array of interval counts.
 * \return Total number of quadrature nodes written.
 */
LAPLACE_HD int break_point_make_nodes(const double* z, int n, double lo, double hi, double max_width, int m,
                                      double* x, double* log_weight, int* interval) {
  return detail::break_point_traverse_nodes<true>(z, n, lo, hi, max_width, m, x, log_weight, interval);
}

}  // namespace laplace::engine
