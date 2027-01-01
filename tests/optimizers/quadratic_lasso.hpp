#pragma once

// Host-only quadratic objective with an l1 penalty on a chosen subset of
// coordinates, for testing proximal_newton_optimizer:
//   s(x) = (x - c)' H (x - c) / 2,   r(x) = sum_{j penalized} lam_j |x_j|.
// Includes an exact minimizer over the 3^(number of penalized) sign patterns in
// long double, the exact quadratic decrement (1/2) (x* - x)' H (x* - x), and
// two ill-conditioned problem families (rotated spectrum and equicorrelated).

#include <laplace/optimizers/proximal_newton.hpp>

#include <cmath>
#include <cstddef>
#include <limits>
#include <random>
#include <utility>
#include <vector>

namespace quadratic_lasso_test {

namespace lo = laplace::optimizers;

// Portable uniform and standard normal draws from std::mt19937 so that all
// compilers and standard libraries produce the exact same test problems.
inline double uniform_draw(std::mt19937& e) {
  return (static_cast<double>(e()) + 0.5) / 4294967296.0;
}

inline double normal_draw(std::mt19937& e) {
  const double u1 = uniform_draw(e);
  const double u2 = uniform_draw(e);
  return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.28318530717958647692 * u2);
}

// Quadratic objective with dense curvature and per-coordinate l1 penalties.
struct problem {
  using curvature_type = lo::dense_curvature_matrix;

  int n = 0;
  std::vector<double> H;      // n x n row-major symmetric curvature
  std::vector<double> c;      // length n, centre of the quadratic
  std::vector<double> lam;    // length n, 0 for unpenalized coordinates
  std::vector<bool> penalized;  // length n, true where coordinate j is penalized
  long coordinate_proxes = 0;

  static double soft(double v, double a) {
    return v > a ? v - a : (v < -a ? v + a : 0.0);
  }

  int block_coordinate(int b) const {
    int count = 0;
    for (int j = 0; j < n; ++j) {
      if (penalized[static_cast<std::size_t>(j)]) {
        if (count == b) return j;
        ++count;
      }
    }
    return -1;
  }

  double value(const lo::optimizer_point& x) const {
    double s = 0.0;
    for (int i = 0; i < n; ++i) {
      double r = 0.0;
      for (int j = 0; j < n; ++j)
        r += H[static_cast<std::size_t>(i * n + j)] * (x(j) - c[static_cast<std::size_t>(j)]);
      s += 0.5 * r * (x(i) - c[static_cast<std::size_t>(i)]);
    }
    return s;
  }

  double value_gradient(const lo::optimizer_point& x, const lo::optimizer_vector& g) const {
    double s = 0.0;
    for (int i = 0; i < n; ++i) {
      double r = 0.0;
      for (int j = 0; j < n; ++j)
        r += H[static_cast<std::size_t>(i * n + j)] * (x(j) - c[static_cast<std::size_t>(j)]);
      g(i) = r;
      s += 0.5 * r * (x(i) - c[static_cast<std::size_t>(i)]);
    }
    return s;
  }

  double value_gradient_curvature(const lo::optimizer_point& x, const lo::optimizer_vector& g,
                                  curvature_type& M) const {
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < n; ++j) M(i, j) = H[static_cast<std::size_t>(i * n + j)];
    return value_gradient(x, g);
  }

  double nonsmooth_value(const lo::optimizer_point& x) const {
    double s = 0.0;
    for (int j = 0; j < n; ++j)
      if (penalized[static_cast<std::size_t>(j)]) s += lam[static_cast<std::size_t>(j)] * std::abs(x(j));
    return s;
  }

  void nonsmooth_prox(const lo::optimizer_point& v, double t, const lo::optimizer_vector& o) const {
    for (int j = 0; j < n; ++j)
      o(j) = penalized[static_cast<std::size_t>(j)] ? soft(v(j), t * lam[static_cast<std::size_t>(j)]) : v(j);
  }

  int nonsmooth_block_count() const {
    int count = 0;
    for (int j = 0; j < n; ++j)
      if (penalized[static_cast<std::size_t>(j)]) ++count;
    return count;
  }

  double weak_convexity_constant(int) const { return 0.0; }

  std::pair<int, int> nonsmooth_block_range(int b) const { return {block_coordinate(b), 1}; }

  bool nonsmooth_block_separable(int) const { return true; }

  double nonsmooth_coordinate_prox(int b, int, double v, double t) {
    ++coordinate_proxes;
    const int j = block_coordinate(b);
    return soft(v, t * lam[static_cast<std::size_t>(j)]);
  }
};

// The same quadratic lasso problem exposing the lower triangle of H in
// compressed sparse columns (diagonal first, all lower-triangle entries kept).
struct sparse_problem : problem {
  using curvature_type = lo::sparse_curvature_matrix;

  sparse_problem() = default;
  explicit sparse_problem(const problem& p) : problem(p) {}

  double value_gradient_curvature(const lo::optimizer_point& x, const lo::optimizer_vector& g,
                                  curvature_type& M) const {
    if (M.row_idx.empty()) {
      M.n = n;
      M.col_ptr.assign(static_cast<std::size_t>(n) + 1, 0);
      M.row_idx.reserve(static_cast<std::size_t>(n) * static_cast<std::size_t>(n + 1) / 2);
      for (int col = 0; col < n; ++col) {
        for (int row = col; row < n; ++row) M.row_idx.push_back(row);
        M.col_ptr[static_cast<std::size_t>(col) + 1] = static_cast<int>(M.row_idx.size());
      }
      M.values.resize(M.row_idx.size());
    }
    std::size_t pos = 0;
    for (int col = 0; col < n; ++col)
      for (int row = col; row < n; ++row) M.values[pos++] = H[static_cast<std::size_t>(row * n + col)];
    return value_gradient(x, g);
  }
};

static_assert(lo::coordinate_composite_objective<problem>);
static_assert(lo::curvature_objective<problem>);
static_assert(lo::coordinate_composite_objective<sparse_problem>);
static_assert(lo::curvature_objective<sparse_problem>);

// Dense Gaussian elimination with partial pivoting in long double.
// Returns false when a zero pivot is encountered.
inline bool solve_linear(std::vector<long double> A, std::vector<long double> b, int m,
                         std::vector<long double>& x) {
  const std::vector<long double> original = A;
  for (int k = 0; k < m; ++k) {
    int p = k;
    for (int i = k + 1; i < m; ++i)
      if (std::fabs(A[static_cast<std::size_t>(i * m + k)]) >
          std::fabs(A[static_cast<std::size_t>(p * m + k)]))
        p = i;
    // a pivot of the size of rounding beside its own diagonal entry: the matrix is singular
    if (std::fabs(A[static_cast<std::size_t>(p * m + k)]) <=
        1e-15L * std::fabs(original[static_cast<std::size_t>(k * m + k)]))
      return false;
    for (int j = 0; j < m; ++j)
      std::swap(A[static_cast<std::size_t>(k * m + j)], A[static_cast<std::size_t>(p * m + j)]);
    std::swap(b[static_cast<std::size_t>(k)], b[static_cast<std::size_t>(p)]);
    for (int i = k + 1; i < m; ++i) {
      const long double f = A[static_cast<std::size_t>(i * m + k)] / A[static_cast<std::size_t>(k * m + k)];
      for (int j = k; j < m; ++j)
        A[static_cast<std::size_t>(i * m + j)] -= f * A[static_cast<std::size_t>(k * m + j)];
      b[static_cast<std::size_t>(i)] -= f * b[static_cast<std::size_t>(k)];
    }
  }
  x.assign(static_cast<std::size_t>(m), 0.0L);
  for (int k = m - 1; k >= 0; --k) {
    long double s = b[static_cast<std::size_t>(k)];
    for (int j = k + 1; j < m; ++j) s -= A[static_cast<std::size_t>(k * m + j)] * x[static_cast<std::size_t>(j)];
    x[static_cast<std::size_t>(k)] = s / A[static_cast<std::size_t>(k * m + k)];
  }
  return true;
}

// Exact minimizer of s(x) + r(x) by enumerating all 3^(number of penalized)
// sign patterns in long double; patterns whose linear system is singular
// are skipped.
inline std::vector<long double> exact_minimum(const problem& o) {
  const int n = o.n;
  int q = 0;
  for (int j = 0; j < n; ++j)
    if (o.penalized[static_cast<std::size_t>(j)]) ++q;
  int all = 1;
  for (int j = 0; j < q; ++j) all *= 3;

  std::vector<long double> best;
  long double fb = std::numeric_limits<long double>::infinity();
  for (int code = 0; code < all; ++code) {
    std::vector<int> sg(static_cast<std::size_t>(n), 0);
    std::vector<int> id;
    int rem = code;
    for (int j = 0; j < n; ++j) {
      if (!o.penalized[static_cast<std::size_t>(j)]) {
        id.push_back(j);
        continue;
      }
      sg[static_cast<std::size_t>(j)] = rem % 3 - 1;
      rem /= 3;
      if (sg[static_cast<std::size_t>(j)] != 0) id.push_back(j);
    }
    const int m = static_cast<int>(id.size());
    std::vector<long double> A(static_cast<std::size_t>(m * m)), b(static_cast<std::size_t>(m)), z;
    for (int r = 0; r < m; ++r) {
      long double s = 0.0L;
      for (int j = 0; j < n; ++j)
        s += static_cast<long double>(o.H[static_cast<std::size_t>(id[static_cast<std::size_t>(r)] * n + j)]) *
             static_cast<long double>(o.c[static_cast<std::size_t>(j)]);
      const int idx = id[static_cast<std::size_t>(r)];
      b[static_cast<std::size_t>(r)] =
          s - static_cast<long double>(sg[static_cast<std::size_t>(idx)]) *
                  static_cast<long double>(o.lam[static_cast<std::size_t>(idx)]);
      for (int k = 0; k < m; ++k)
        A[static_cast<std::size_t>(r * m + k)] = static_cast<long double>(
            o.H[static_cast<std::size_t>(idx * n + id[static_cast<std::size_t>(k)])]);
    }
    if (!solve_linear(A, b, m, z)) continue;
    bool ok = true;
    std::vector<long double> x(static_cast<std::size_t>(n), 0.0L);
    for (int r = 0; r < m; ++r) {
      const int idx = id[static_cast<std::size_t>(r)];
      x[static_cast<std::size_t>(idx)] = z[static_cast<std::size_t>(r)];
      if (static_cast<long double>(sg[static_cast<std::size_t>(idx)]) * z[static_cast<std::size_t>(r)] < 0.0L)
        ok = false;
    }
    if (!ok) continue;
    long double f = 0.0L;
    for (int i = 0; i < n; ++i) {
      long double r = 0.0L;
      for (int j = 0; j < n; ++j)
        r += static_cast<long double>(o.H[static_cast<std::size_t>(i * n + j)]) *
             (x[static_cast<std::size_t>(j)] - static_cast<long double>(o.c[static_cast<std::size_t>(j)]));
      f += 0.5L * r * (x[static_cast<std::size_t>(i)] - static_cast<long double>(o.c[static_cast<std::size_t>(i)]));
      if (o.penalized[static_cast<std::size_t>(i)])
        f += static_cast<long double>(o.lam[static_cast<std::size_t>(i)]) *
             std::fabs(x[static_cast<std::size_t>(i)]);
    }
    if (f < fb) {
      fb = f;
      best = std::move(x);
    }
  }
  return best;
}

// Quadratic form d' H d / 2 in long double.
inline long double half_form(const problem& o, const std::vector<long double>& d) {
  long double s = 0.0L;
  for (int i = 0; i < o.n; ++i)
    for (int j = 0; j < o.n; ++j)
      s += 0.5L * d[static_cast<std::size_t>(i)] *
           static_cast<long double>(o.H[static_cast<std::size_t>(i * o.n + j)]) *
           d[static_cast<std::size_t>(j)];
  return s;
}

// Exact quadratic decrement d' H d / 2 with d = minimum - point.
inline long double exact_decrement(const problem& o, const lo::optimizer_point& point,
                                   const std::vector<long double>& minimum) {
  std::vector<long double> d(static_cast<std::size_t>(o.n));
  for (int j = 0; j < o.n; ++j)
    d[static_cast<std::size_t>(j)] = minimum[static_cast<std::size_t>(j)] - static_cast<long double>(point(j));
  return half_form(o, d);
}

// Rotated-spectrum design: H = 100 V diag(condition^(-k/(n-1))) V' with V a
// random orthogonal matrix, the first n_free coordinates unpenalized.
inline problem rotated(int n, int n_free, double condition, std::mt19937& e) {
  problem o;
  o.n = n;
  o.H.assign(static_cast<std::size_t>(n * n), 0.0);
  o.c.resize(static_cast<std::size_t>(n));
  o.lam.assign(static_cast<std::size_t>(n), 0.0);
  o.penalized.resize(static_cast<std::size_t>(n));
  for (int j = 0; j < n; ++j) o.penalized[static_cast<std::size_t>(j)] = j >= n_free;

  std::vector<long double> V(static_cast<std::size_t>(n * n));
  for (int j = 0; j < n; ++j) {
    for (int i = 0; i < n; ++i) V[static_cast<std::size_t>(i * n + j)] = static_cast<long double>(normal_draw(e));
    for (int k = 0; k < j; ++k) {
      long double s = 0.0L;
      for (int i = 0; i < n; ++i)
        s += V[static_cast<std::size_t>(i * n + j)] * V[static_cast<std::size_t>(i * n + k)];
      for (int i = 0; i < n; ++i)
        V[static_cast<std::size_t>(i * n + j)] -= s * V[static_cast<std::size_t>(i * n + k)];
    }
    long double s = 0.0L;
    for (int i = 0; i < n; ++i)
      s += V[static_cast<std::size_t>(i * n + j)] * V[static_cast<std::size_t>(i * n + j)];
    const long double inv = 1.0L / std::sqrt(s);
    for (int i = 0; i < n; ++i) V[static_cast<std::size_t>(i * n + j)] *= inv;
  }

  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j) {
      long double s = 0.0L;
      for (int k = 0; k < n; ++k)
        s += V[static_cast<std::size_t>(i * n + k)] * V[static_cast<std::size_t>(j * n + k)] *
             std::pow(static_cast<long double>(condition),
                      -static_cast<long double>(k) / static_cast<long double>(n - 1));
      o.H[static_cast<std::size_t>(i * n + j)] = static_cast<double>(100.0L * s);
    }
  }

  for (int j = 0; j < n; ++j) {
    o.c[static_cast<std::size_t>(j)] = normal_draw(e);
    const double rate = std::pow(10.0, -3.0 + 5.0 * uniform_draw(e));
    o.lam[static_cast<std::size_t>(j)] = o.penalized[static_cast<std::size_t>(j)] ? rate : 0.0;
  }
  return o;
}

// Equicorrelated design: H_ij = 100 sc_i sc_j (1 if i == j else correlation),
// with optional per-column scales (all 1 when empty), the first n_free
// coordinates unpenalized.
inline problem equicorrelated(int n, int n_free, double correlation, std::mt19937& e,
                              const std::vector<double>& scales = {}) {
  problem o;
  o.n = n;
  o.H.assign(static_cast<std::size_t>(n * n), 0.0);
  o.c.resize(static_cast<std::size_t>(n));
  o.lam.assign(static_cast<std::size_t>(n), 0.0);
  o.penalized.resize(static_cast<std::size_t>(n));
  for (int j = 0; j < n; ++j) o.penalized[static_cast<std::size_t>(j)] = j >= n_free;

  std::vector<double> sc(static_cast<std::size_t>(n), 1.0);
  if (!scales.empty()) sc = scales;

  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
      o.H[static_cast<std::size_t>(i * n + j)] =
          100.0 * sc[static_cast<std::size_t>(i)] * sc[static_cast<std::size_t>(j)] * (i == j ? 1.0 : correlation);

  for (int j = 0; j < n; ++j) {
    o.c[static_cast<std::size_t>(j)] = normal_draw(e) / sc[static_cast<std::size_t>(j)];
    const double rate = sc[static_cast<std::size_t>(j)] * std::pow(10.0, -3.0 + 5.0 * uniform_draw(e));
    o.lam[static_cast<std::size_t>(j)] = o.penalized[static_cast<std::size_t>(j)] ? rate : 0.0;
  }
  return o;
}

}  // namespace quadratic_lasso_test
