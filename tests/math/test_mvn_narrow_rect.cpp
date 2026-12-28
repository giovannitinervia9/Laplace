// The narrow multivariate normal box (include/laplace/math/mvn_narrow_rect.hpp),
// against the mpmath references of tools/reference/mvn_narrow_rect.py and
// log_mvn_rect_log_derivs, in Kokkos kernels on the default execution space.
#include <doctest/doctest.h>
#include <laplace/math/mvn_narrow_rect.hpp>
#include <Kokkos_Core.hpp>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#ifndef LAPLACE_REFERENCE_DIR
#error "LAPLACE_REFERENCE_DIR must point to tests/data/reference"
#endif

namespace mvn_narrow_rect_test {
namespace lm = laplace::math;
namespace dm = laplace::math::detail_mvnormal;
using rows_view = Kokkos::View<double**, Kokkos::LayoutRight>;
using host_rows = Kokkos::View<double**, Kokkos::LayoutRight, Kokkos::HostSpace>;
constexpr int max_order = 8, n_derivs = 165;

std::vector<std::vector<double>> read_rows(const std::string& name) {
  std::ifstream f(std::string(LAPLACE_REFERENCE_DIR) + "/" + name + ".csv");
  REQUIRE(f.good());
  std::string line, tok;
  std::getline(f, line);
  std::vector<std::vector<double>> v;
  while (std::getline(f, line)) {
    std::vector<double> x;
    std::stringstream ss(line);
    while (std::getline(ss, tok, ',')) x.push_back(std::strtod(tok.c_str(), nullptr));
    if (!x.empty()) v.push_back(x);
  }
  return v;
}

rows_view to_device(const std::vector<std::vector<double>>& v, int cols) {
  rows_view d("narrow_rows", v.size(), cols);
  auto h = Kokkos::create_mirror_view(d);
  for (std::size_t i = 0; i < v.size(); ++i) for (int j = 0; j < cols; ++j) h(i, j) = v[i][j];
  Kokkos::deep_copy(d, h);
  return d;
}

// y: [0] the rule applies, [1] narrow lF, [2] rect lF, [3] scaled lF, [4] order-0 lF,
// [5..] narrow out, [5 + n_derivs..] rect out, [5 + 2 * n_derivs..] scaled out
struct narrow_kernel {
  rows_view x, y, w;
  KOKKOS_INLINE_FUNCTION void operator()(int i) const {
    const int k = int(x(i, 0));
    const double S[6] = {1.0, x(i, 1), 1.0, x(i, 2), x(i, 3), 1.0}, *lo = &x(i, 4), *hi = &x(i, 7);
    double* ws = &w(i, 0);
    y(i, 0) = lm::mvn_narrow_rect_width(k, lo, hi, S) > 0.0 ? 1.0 : 0.0;
    y(i, 1) = lm::log_mvn_narrow_rect_log_derivs(k, max_order, lo, hi, S, &y(i, 5), ws);
    y(i, 2) = lm::log_mvn_rect_log_derivs(k, max_order, lo, hi, S, &y(i, 5 + n_derivs), ws);
    const double D[3] = {0.001, 0.25, 40.0};
    double lo_s[3], hi_s[3], S_s[6], d0 = 0.0;
    for (int a = 0; a < k; ++a) {
      lo_s[a] = lo[a] / D[a], hi_s[a] = hi[a] / D[a];
      for (int b = 0; b <= a; ++b) S_s[dm::pk(a, b)] = S[dm::pk(a, b)] / (D[a] * D[b]);
    }
    y(i, 3) = lm::log_mvn_narrow_rect_log_derivs(k, max_order, lo_s, hi_s, S_s, &y(i, 5 + 2 * n_derivs), ws);
    y(i, 4) = lm::log_mvn_narrow_rect_log_derivs(k, 0, lo, hi, S, &d0, ws);
  }
};

struct refusals_kernel {
  rows_view res;
  KOKKOS_INLINE_FUNCTION void operator()(int c) const {
    const double inf = dm::inf(), nan = dm::nan();
    int k = 2;
    double lo[4] = {-0.5, -0.5, -0.5, -0.5}, hi[4] = {0.5, 0.5, 0.5, 0.5};
    double S[10] = {1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0}, out[16], ws[80];
    if (c == 0) lo[0] = -inf, hi[0] = 0.0, lo[1] = -inf, hi[1] = 0.0;
    else if (c == 1) lo[0] = -inf, hi[0] = inf;
    else if (c == 2) lo[0] = 0.5, hi[0] = 0.5;
    else if (c == 3) lo[0] = nan;
    else if (c == 4) S[1] = 1.0;
    else if (c == 5) k = 4;
    res(c, 0) = lm::mvn_narrow_rect_width(k, lo, hi, S) > 0.0 ? 1.0 : 0.0;
    res(c, 1) = lm::log_mvn_narrow_rect_log_derivs(k, 2, lo, hi, S, out, ws);
    double all_nan = 1.0;
    for (int q = 0; q < dm::tuples_upto(k, 2); ++q) if (out[q] == out[q]) all_nan = 0.0;
    res(c, 2) = all_nan;
  }
};

double block_error(int k, int n, const double* got, const double* want) {
  double e = 0.0, scale = 0.0;
  for (int q = dm::tuples_upto(k, n - 1); q < dm::tuples_upto(k, n); ++q) {
    const double d = std::fabs(got[q] - want[q]);
    e = d == d ? std::fmax(e, d) : HUGE_VAL;
    scale = std::fmax(scale, std::fabs(want[q]));
  }
  return e / scale;
}
double value_error(double got, double hi, double lo) {
  const double e = std::fabs((got - hi) - lo) / std::fmax(1.0, std::fabs(hi));
  return e == e ? e : HUGE_VAL;
}
double strongest(const std::vector<double>& r) {
  return std::fmax(std::fabs(r[1]), std::fmax(std::fabs(r[2]), std::fabs(r[3])));
}
double row_width(const std::vector<double>& x, bool& is_open) {
  const int k = int(x[0]);
  const double S[6] = {1.0, x[1], 1.0, x[2], x[3], 1.0};
  double L[9], Q[9], ld = 0.0, w = 0.0;
  for (int a = 0; a < k; ++a) for (int b = 0; b < k; ++b) L[a * k + b] = S[dm::pk(a, b)];
  dm::chol(k, L, ld);
  dm::chol_inverse(k, L, Q);
  is_open = false;
  for (int a = 0; a < k; ++a) {
    if (!std::isfinite(x[4 + a]) || !std::isfinite(x[7 + a])) is_open = true;
    else if (w == 0.0) w = (x[7 + a] - x[4 + a]) * std::sqrt(Q[a * k + a]);
  }
  return w;
}
void raise(std::vector<double>& w, std::size_t q, double e) {
  if (w.size() <= q) w.resize(q + 1, 0.0);
  w[q] = std::fmax(w[q], e);
}
void check_vec(const std::string& label, const std::vector<double>& got, const std::vector<double>& bound) {
  REQUIRE(got.size() == bound.size());
  std::ostringstream s;
  s.precision(2);
  for (double e : got) s << " " << e;
  MESSAGE(label, ":", s.str());
  for (std::size_t q = 0; q < bound.size(); ++q) CHECK(got[q] <= bound[q]);
}
// kept in a static: plain vectors, since a View would outlive Kokkos::finalize()
struct run_data {
  std::vector<std::vector<double>> rows;
  std::vector<double> values;
  std::size_t cols = 0;
  const double& y(std::size_t i, std::size_t j) const { return values[i * cols + j]; }
};
const run_data& data() {
  static const run_data d = [] {
    run_data r{read_rows("mvn_narrow_rect"), {}, 5 + 3 * n_derivs};
    const rows_view dx = to_device(r.rows, 10);
    const int sc = std::max(lm::mvn_narrow_rect_scratch(3, max_order), lm::mvn_rect_log_derivs_scratch(3, max_order));
    rows_view dy("narrow_y", r.rows.size(), r.cols), dw("narrow_w", r.rows.size(), sc);
    Kokkos::parallel_for("mvn_narrow_rect", int(r.rows.size()), narrow_kernel{dx, dy, dw});
    const host_rows h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), dy);
    r.values.assign(h.data(), h.data() + h.size());
    return r;
  }();
  return d;
}
host_rows run_refusals() {
  rows_view d("narrow_refusals", 6, 3);
  Kokkos::parallel_for("mvn_narrow_rect_refusals", 6, refusals_kernel{d});
  return Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d);
}
}  // namespace mvn_narrow_rect_test

using namespace mvn_narrow_rect_test;

TEST_CASE("mvn narrow rect: against the references" * doctest::test_suite("slow")) {
  const auto& d = data();
  using key_t = std::tuple<int, bool, bool>;  // k, a correlation of 0.95 or more, open
  std::map<key_t, std::vector<double>> worst;
  for (std::size_t i = 0; i < d.rows.size(); ++i) {
    const auto& x = d.rows[i];
    bool is_open = false;
    const double H = row_width(x, is_open);
    if (H > lm::mvn_narrow_max_width) continue;
    const int k = int(x[0]);
    CHECK(d.y(i, 0) == 1.0);
    auto& w = worst[{k, strongest(x) > 0.9, is_open}];
    raise(w, 0, value_error(d.y(i, 1), x[10], x[11]));
    std::vector<double> want(1, 0.0);
    want.insert(want.end(), x.begin() + 12, x.end());
    for (int n = 1; n <= max_order; ++n) raise(w, n, block_error(k, n, &d.y(i, 5), want.data()));
  }
  // Where the errors on the card are larger, 1.5 times those.
  // bounds: twice the errors measured with gcc
  const std::vector<std::pair<key_t, std::vector<double>>> bounds = {
      {{1, false, false}, {5e-16, 5e-16, 5e-16, 4e-11, 9e-15, 4e-11, 1e-14, 5e-11, 2e-13}},
      {{2, false, false}, {2e-15, 3e-15, 2e-15, 5e-12, 3e-13, 2e-11, 2e-11, 5e-11, 5e-10}},
      {{2, false, true}, {5e-16, 2e-15, 2e-15, 4e-12, 4e-11, 2e-10, 6e-10, 2e-9, 5e-10}},
      {{2, true, false}, {2e-14, 8e-15, 6e-15, 2e-12, 4e-13, 6e-12, 1e-12, 2e-11, 2e-12}},
      {{2, true, true}, {6e-16, 3e-14, 3e-14, 6e-14, 8e-13, 3e-13, 3e-12, 5e-13, 2e-11}},
      {{3, false, false}, {2e-15, 2e-14, 1e-14, 8e-12, 2e-13, 3e-11, 6e-13, 7e-11, 2e-12}},
      {{3, false, true}, {8e-16, 3e-15, 6e-15, 2e-12, 1e-12, 2e-12, 3e-12, 5e-12, 2e-11}},
      {{3, true, false}, {1.4e-14, 8e-15, 8e-15, 8e-12, 2e-13, 2e-11, 2e-12, 3e-11, 4e-12}},
      {{3, true, true}, {4e-14, 5e-14, 5e-14, 2e-13, 3e-13, 9e-13, 2e-12, 8e-13, 2e-12}}};
  CHECK(worst.size() == bounds.size());
  for (const auto& [key, b] : bounds) {
    const auto it = worst.find(key);
    REQUIRE(it != worst.end());
    std::ostringstream lbl;
    lbl << "k = " << std::get<0>(key) << ", strong = " << std::get<1>(key) << ", open = " << std::get<2>(key);
    check_vec(lbl.str(), it->second, b);
  }
}

TEST_CASE("mvn narrow rect: the switch") {
  const auto& d = data();
  std::map<double, std::vector<double>> worst;
  std::vector<double> general;  // errors of log_mvn_rect_log_derivs at the same points
  int n_refused = 0;
  for (std::size_t i = 0; i < d.rows.size(); ++i) {
    const auto& x = d.rows[i];
    const int k = int(x[0]);
    bool is_open = false;
    const double H = row_width(x, is_open);
    if (H > lm::mvn_narrow_max_width) {
      ++n_refused;
      CHECK(d.y(i, 0) == 0.0);
      CHECK(d.y(i, 1) != d.y(i, 1));
      for (int q = 0; q < dm::tuples_upto(k, max_order); ++q) CHECK(d.y(i, 5 + q) != d.y(i, 5 + q));
    } else if (std::fabs(H - 2.9) < 0.05) {
      auto& w = worst[strongest(x)];
      std::vector<double> want(1, 0.0);
      want.insert(want.end(), x.begin() + 12, x.end());
      raise(general, 0, value_error(d.y(i, 2), x[10], x[11]));
      for (int n = 1; n <= max_order; ++n) raise(general, n, block_error(k, n, &d.y(i, 5 + n_derivs), want.data()));
      raise(w, 0, value_error(d.y(i, 1), d.y(i, 2), 0.0));
      for (int n = 1; n <= max_order; ++n) raise(w, n, block_error(k, n, &d.y(i, 5), &d.y(i, 5 + n_derivs)));
    }
  }
  CHECK(n_refused > 0);
  std::ostringstream g;
  for (double e : general) g << " " << e;
  MESSAGE("log_mvn_rect_log_derivs against the references:", g.str());
  // Where the errors on the card are larger, 1.5 times those.
  // bounds: twice the errors measured with gcc
  const std::vector<std::pair<double, std::vector<double>>> bounds = {
      {0.0, {3e-16, 6e-16, 2e-15, 2e-14, 1.4e-13, 2e-14, 4e-14, 3e-13, 5e-13}},
      {0.4, {9e-15, 2e-14, 2e-14, 2e-13, 4e-13, 7e-13, 6e-12, 8e-13, 2e-12}},
      {0.6, {6e-15, 9e-15, 3e-14, 8e-12, 2e-11, 1e-10, 8e-10, 6e-9, 3e-8}},
      {0.95, {2e-14, 5e-14, 4e-14, 7e-13, 7e-13, 2e-12, 5e-12, 7e-12, 7e-12}},
      {0.99, {3e-14, 5e-14, 4e-14, 3e-13, 4e-13, 6e-13, 3e-12, 9e-13, 2e-11}}};
  CHECK(worst.size() == bounds.size());
  for (const auto& [r, b] : bounds) {
    const auto it = worst.find(r);
    REQUIRE(it != worst.end());
    check_vec("|r| = " + std::to_string(r), it->second, b);
  }
}

TEST_CASE("mvn narrow rect: scaled coordinates") {
  const auto& d = data();
  const double D[3] = {0.001, 0.25, 40.0};
  std::vector<double> worst(max_order + 1, 0.0);
  for (std::size_t i = 0; i < d.rows.size(); ++i) {
    if (d.y(i, 0) != 1.0) continue;
    const int k = int(d.rows[i][0]);
    raise(worst, 0, value_error(d.y(i, 3), d.y(i, 1), 0.0));
    std::vector<double> rescaled(dm::tuples_upto(k, max_order), 0.0);
    for (int n = 1; n <= max_order; ++n) {
      int t[max_order] = {}, pos = dm::tuples_upto(k, n - 1);
      do {
        double s = 1.0;
        for (int p = 0; p < n; ++p) s /= D[t[p]];
        rescaled[pos] = d.y(i, 5 + 2 * n_derivs + pos) * s;
        ++pos;
      } while (dm::next_tuple(k, n, t));
      raise(worst, n, block_error(k, n, rescaled.data(), &d.y(i, 5)));
    }
  }
  // bounds: twice the errors measured with gcc
  check_vec("scaled", worst, {2e-13, 2e-12, 4e-13, 3e-11, 2e-11, 4e-11, 4e-10, 4e-10, 9e-10});
}

TEST_CASE("mvn narrow rect: refusals") {
  const auto r = run_refusals();
  for (int c = 0; c < 6; ++c) { INFO("case ", c); CHECK(r(c, 0) == 0.0); CHECK(r(c, 1) != r(c, 1)); CHECK(r(c, 2) == 1.0); }
}

TEST_CASE("mvn narrow rect: order zero") {
  const auto& d = data();
  int count = 0;
  for (std::size_t i = 0; i < d.rows.size(); ++i) {
    if (d.y(i, 0) != 1.0) continue;
    ++count;
    CHECK(d.y(i, 4) == d.y(i, 1));
  }
  CHECK(count > 0);
}
