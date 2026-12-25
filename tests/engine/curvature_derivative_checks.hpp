#pragma once

// Shared by the tests of laplace_marginal_criterion::curvature_derivative(): the entries and the derivatives of a variance
// w'Pw against differences over refits, and a criterion that was asked for the entries against one that was not.

#include "fit_accessor_checks.hpp"

#include <Kokkos_Core.hpp>

#include <memory>

namespace curvature_derivative_test {

using namespace fit_accessor_test;

constexpr double bound_entries = 2e-9;
constexpr double bound_forms = 5e-9;

// matrix a of the entries, dense
inline matrix dense(const le::curvature_derivative_entries& d, int a) {
  le::symmetric_entries e{d.n, d.row, d.column, {}};
  const auto first = d.value.begin() + static_cast<std::ptrdiff_t>(a * d.row.size());
  e.value.assign(first, first + static_cast<std::ptrdiff_t>(d.row.size()));
  return fit_accessor_test::dense(e);
}
template <class Criterion>
matrix curvature(const Criterion& c) {
  matrix m = fit_accessor_test::dense(c.log_likelihood_information());
  const matrix S = fit_accessor_test::dense(c.penalty_curvature());
  for (std::size_t q = 0; q < m.size(); ++q) m[q] += S[q];
  return m;
}
inline double dot(const std::vector<double>& a, const std::vector<double>& b) {
  double s = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
  return s;
}

// `crit` holds the point u; `make(x)` builds a criterion whose inner fit starts at x. Central differences at steps h and
// h / 2, extrapolated; the same indices must be at their kink at the four points.
template <class Criterion, class Make>
void check_differences(const std::string& what, Criterion& crit, const std::vector<double>& u, double h, Make&& make) {
  constexpr auto off = le::inner_curvature_directions::off_kinks;
  const auto xhat = crit.inner_point();
  const int n = static_cast<int>(xhat.size()), A = static_cast<int>(u.size());
  const auto kinks = crit.coordinates_at_kinks();
  const auto d = crit.curvature_derivative();
  REQUIRE(d.n == n);
  REQUIRE(d.n_outer == A);
  REQUIRE(d.row.size() == d.column.size());
  REQUIRE(d.value.size() == d.row.size() * static_cast<std::size_t>(A));
  for (std::size_t q = 0; q < d.row.size(); ++q) CHECK(d.row[q] >= d.column[q]);
  const auto w = wave(n, 0.7);
  const auto forms = d.quadratic_forms(crit.inverse_curvature_times(w, off));
  std::vector<double> entry(A, 0.0);
  double entry_scale = 0.0, form_error = 0.0, form_scale = 0.0;
  for (int a = 0; a < A; ++a) {
    matrix dH[2];
    double dv[2];
    for (int k = 0; k < 2; ++k) {
      const double hk = k == 0 ? h : 0.5 * h;
      auto up = u, um = u;
      up[a] += hk, um[a] -= hk;
      auto cp = make(xhat), cm = make(xhat);
      REQUIRE(std::isfinite(cp->value(vec(up))));
      REQUIRE(std::isfinite(cm->value(vec(um))));
      REQUIRE(cp->coordinates_at_kinks() == kinks);
      REQUIRE(cm->coordinates_at_kinks() == kinks);
      dH[k] = curvature(*cp);
      const matrix m = curvature(*cm);
      for (std::size_t q = 0; q < m.size(); ++q) dH[k][q] = (dH[k][q] - m[q]) / (2.0 * hk);
      dv[k] = (dot(w, cp->inverse_curvature_times(w, off)) - dot(w, cm->inverse_curvature_times(w, off))) / (2.0 * hk);
    }
    const matrix got = dense(d, a);
    entry_scale = std::max(entry_scale, largest(got));
    for (std::size_t q = 0; q < got.size(); ++q)
      entry[a] = std::max(entry[a], std::abs((4.0 * dH[1][q] - dH[0][q]) / 3.0 - got[q]));
    form_error = std::max(form_error, std::abs((4.0 * dv[1] - dv[0]) / 3.0 + forms[a]));
    form_scale = std::max(form_scale, std::abs(forms[a]));
  }
  REQUIRE(entry_scale > 0.0);
  REQUIRE(form_scale > 0.0);
  MESSAGE(what, ": entries against differences ", largest(entry) / entry_scale, ", w'Pw ", form_error / form_scale);
  CHECK(largest(entry) <= bound_entries * entry_scale);
  CHECK(form_error <= bound_forms * form_scale);
}

// value, gradient and Hessian at u and at u + 0.1 e_0 of a criterion asked for the entries after each evaluation, against
// those of one that is not asked: equal on one thread; with more, sums change order
template <class Make>
void check_asked_against_silent(const std::string& what, const std::vector<double>& u, Make&& make, const std::vector<double>& x0) {
  auto asked = make(x0), silent = make(x0);
  const int A = asked->n_outer();
  auto run = [&](auto& c, const std::vector<double>& at, bool ask) {
    std::vector<double> o;
    lo::optimizer_vector g("g", A);
    lo::dense_curvature_matrix H("H", A, A);
    auto read = [&] {
      if (ask) (void)c.curvature_derivative();
    };
    o.push_back(c.value(vec(at)));
    read();
    o.push_back(c.value_gradient(vec(at), g));
    for (int a = 0; a < A; ++a) o.push_back(g(a));
    read();
    o.push_back(c.value_gradient_curvature(vec(at), g, H));
    for (int a = 0; a < A; ++a)
      for (int b = 0; b < A; ++b) o.push_back(H(a, b));
    read();
    const auto x = c.inner_point();
    o.insert(o.end(), x.begin(), x.end());
    return o;
  };
  auto next = u;
  next[0] += 0.1;
  const bool one_thread = Kokkos::DefaultExecutionSpace().concurrency() == 1;
  for (const auto& at : {u, next}) {
    const auto a = run(*asked, at, true), s = run(*silent, at, false);
    MESSAGE(what, ": asked for the entries against not asked ", difference(a, s));
    if (one_thread) CHECK(a == s);
    else CHECK(difference(a, s) <= 1e-9 * std::max(1.0, largest(s)));
  }
  CHECK(asked->counts().inner_fits == silent->counts().inner_fits);
  CHECK(asked->counts().inner_kernels.calls[2] == silent->counts().inner_kernels.calls[2]);
  CHECK(asked->counts().outer_passes[1] == silent->counts().outer_passes[1] + 6);
}

}  // namespace curvature_derivative_test
