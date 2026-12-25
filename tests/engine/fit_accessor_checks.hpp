#pragma once

// Shared by the tests of what is read after a fit: dense references formed from the entries that the accessors of
// laplace_marginal_criterion return, and the comparison of each accessor with them.

#include <doctest/doctest.h>

#include <laplace/engine/marginal_criterion.hpp>

#include <algorithm>
#include <cmath>
#include <string>
#include <utility>
#include <vector>

namespace fit_accessor_test {

namespace le = laplace::engine;
namespace lo = laplace::optimizers;
using matrix = std::vector<double>;  // N x N by columns

inline lo::newton_optimizer<> tight() {
  lo::newton_optimizer<> nt;
  nt.stop_rule.tolerance = 1e-15;
  return nt;
}
inline lo::optimizer_vector vec(const std::vector<double>& v) {
  lo::optimizer_vector x("u", v.size());
  for (std::size_t j = 0; j < v.size(); ++j) x(j) = v[j];
  return x;
}

inline matrix dense(const le::symmetric_entries& e) {
  matrix m(static_cast<std::size_t>(e.n) * e.n, 0.0);
  for (std::size_t q = 0; q < e.value.size(); ++q) {
    m[e.row[q] + static_cast<std::size_t>(e.n) * e.column[q]] += e.value[q];
    if (e.row[q] != e.column[q]) m[e.column[q] + static_cast<std::size_t>(e.n) * e.row[q]] += e.value[q];
  }
  return m;
}
inline double largest(const std::vector<double>& a) {
  double m = 0.0;
  for (double v : a) m = std::max(m, std::abs(v));
  return m;
}
inline double difference(const std::vector<double>& a, const std::vector<double>& b) {
  REQUIRE(a.size() == b.size());
  double m = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) m = std::max(m, std::abs(a[i] - b[i]));
  return m;
}

// the inverse of A on the coordinates with keep[j], zero elsewhere (Gauss-Jordan with partial pivoting)
inline matrix inverse_on(const matrix& A, const std::vector<char>& keep) {
  const int n = static_cast<int>(keep.size());
  std::vector<int> id;
  for (int j = 0; j < n; ++j)
    if (keep[j]) id.push_back(j);
  const int m = static_cast<int>(id.size());
  std::vector<double> w(static_cast<std::size_t>(m) * 2 * m, 0.0);
  auto at = [&](int r, int c) -> double& { return w[r * static_cast<std::size_t>(2 * m) + c]; };
  for (int r = 0; r < m; ++r) {
    for (int c = 0; c < m; ++c) at(r, c) = A[id[r] + static_cast<std::size_t>(n) * id[c]];
    at(r, m + r) = 1.0;
  }
  for (int c = 0; c < m; ++c) {
    int p = c;
    for (int r = c + 1; r < m; ++r)
      if (std::abs(at(r, c)) > std::abs(at(p, c))) p = r;
    for (int q = 0; q < 2 * m; ++q) std::swap(at(c, q), at(p, q));
    const double d = at(c, c);
    for (int q = 0; q < 2 * m; ++q) at(c, q) /= d;
    for (int r = 0; r < m; ++r) {
      const double f = at(r, c);
      if (r == c || f == 0.0) continue;
      for (int q = 0; q < 2 * m; ++q) at(r, q) -= f * at(c, q);
    }
  }
  matrix o(static_cast<std::size_t>(n) * n, 0.0);
  for (int r = 0; r < m; ++r)
    for (int c = 0; c < m; ++c) o[id[r] + static_cast<std::size_t>(n) * id[c]] = at(r, m + c);
  return o;
}

inline std::vector<double> times(const matrix& A, const std::vector<double>& w) {
  const std::size_t n = w.size();
  std::vector<double> o(n, 0.0);
  for (std::size_t c = 0; c < n; ++c)
    for (std::size_t r = 0; r < n; ++r) o[r] += A[r + n * c] * w[c];
  return o;
}

// a vector without structure
inline std::vector<double> wave(int n, double a) {
  std::vector<double> w(n);
  for (int j = 0; j < n; ++j) w[j] = std::sin(a * (j + 1) + 0.4);
  return w;
}

struct accessor_errors {
  double solve = 0.0, entry = 0.0, freedom = 0.0, products = 0.0, split = 0.0;  // relative to the largest reference value
};

// solves, entries, degrees of freedom and the products with J at the last point against P, the dense inverse on `keep`
template <class Criterion>
accessor_errors check_against_dense(Criterion& crit, const std::vector<char>& keep, le::inner_curvature_directions directions) {
  accessor_errors e;
  const int n = static_cast<int>(keep.size()), A = crit.n_outer();
  const matrix H = dense(crit.log_likelihood_information()), S = dense(crit.penalty_curvature());
  matrix sum = H;
  for (std::size_t q = 0; q < sum.size(); ++q) sum[q] += S[q];
  const matrix P = inverse_on(sum, keep);
  const auto w = wave(n, 0.7);
  const auto Pw = times(P, w);
  e.solve = difference(crit.inverse_curvature_times(w, directions), Pw) / largest(Pw);
  const auto info = crit.log_likelihood_information();
  for (std::size_t q = 0; q < info.value.size(); ++q) {
    const int r = info.row[q], c = info.column[q];
    const double p = crit.inverse_curvature_entry(r, c, directions);
    e.entry = std::max(e.entry, std::abs(p - P[r + static_cast<std::size_t>(n) * c]) / largest(P));
    if (!keep[r] || !keep[c]) CHECK(p == 0.0);
  }
  std::vector<double> d(n, 0.0);
  for (int j = 0; j < n; ++j)
    for (int k = 0; k < n; ++k) d[j] += P[j + static_cast<std::size_t>(n) * k] * H[k + static_cast<std::size_t>(n) * j];
  const auto got = crit.degrees_of_freedom();
  e.freedom = difference(got, d) / std::max(1.0, largest(d));
  double total = 0.0, trace_ps = 0.0, kept = 0.0;
  for (int j = 0; j < n; ++j) {
    total += got[j], kept += keep[j];
    for (int k = 0; k < n; ++k) trace_ps += P[j + static_cast<std::size_t>(n) * k] * S[k + static_cast<std::size_t>(n) * j];
  }
  e.split = std::abs(total - (kept - trace_ps)) / std::max(1.0, kept);
  // J d and J'w against the matrix
  const auto J = crit.mode_derivative_matrix();
  REQUIRE(J.size() == static_cast<std::size_t>(n) * A);
  const auto dir = wave(A, 1.3);
  std::vector<double> Jd(n, 0.0), Jw(A, 0.0);
  for (int a = 0; a < A; ++a)
    for (int j = 0; j < n; ++j) {
      Jd[j] += J[j + static_cast<std::size_t>(n) * a] * dir[a];
      Jw[a] += J[j + static_cast<std::size_t>(n) * a] * w[j];
    }
  const double scale = std::max(largest(J), 1e-300) * n;
  e.products = std::max(difference(crit.mode_derivative_times(dir), Jd), difference(crit.mode_derivative_transpose_times(w), Jw)) / scale;
  return e;
}

// J against central differences of the mode at steps h and h / 2, extrapolated; `make` builds a criterion that starts
// its inner fit at the mode of u
template <class Make>
double mode_derivative_error(const std::vector<double>& J, const std::vector<double>& u, double h, Make&& make) {
  const std::size_t A = u.size(), n = J.size() / A;
  double err = 0.0;
  for (std::size_t a = 0; a < A; ++a) {
    std::vector<double> d[2];
    for (int k = 0; k < 2; ++k) {
      const double hk = k == 0 ? h : 0.5 * h;
      auto up = u, um = u;
      up[a] += hk, um[a] -= hk;
      auto cp = make(), cm = make();
      REQUIRE(std::isfinite(cp->value(vec(up))));
      REQUIRE(std::isfinite(cm->value(vec(um))));
      const auto xp = cp->inner_point(), xm = cm->inner_point();
      d[k].resize(n);
      for (std::size_t j = 0; j < n; ++j) d[k][j] = (xp[j] - xm[j]) / (2.0 * hk);
    }
    for (std::size_t j = 0; j < n; ++j) err = std::max(err, std::abs((4.0 * d[1][j] - d[0][j]) / 3.0 - J[j + n * a]));
  }
  return err / std::max(1.0, largest(J));
}

inline void report(const std::string& what, const accessor_errors& e, double jacobian) {
  MESSAGE(what, ": solve ", e.solve, ", entry ", e.entry, ", degrees of freedom ", e.freedom, ", their sum ", e.split,
          ", products with J ", e.products, ", J against differences ", jacobian);
}

}  // namespace fit_accessor_test
