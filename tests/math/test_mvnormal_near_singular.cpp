// The normal rectangle and the Gaussian-Laplace integral near |correlation| = 1, where the conditional interval
// of a later coordinate opens or closes over a small part of the outer variable
// (include/laplace/math/mvnormal.hpp, gaussian_laplace.hpp), against the mpmath references of
// tools/reference/mvnormal_near_singular.py, in Kokkos kernels on the default execution space:
//   log P by log_mvn_rect; the derivatives of log P of orders 1..10, by the cumulants of the truncated law
//   (log_mvn_rect_log_derivs) where log P < -6 and by the corner densities (log_mvn_rect_derivs, turned into
//   derivatives of the logarithm on the host) above, the two routes that the laws' distribution functions use;
//   log P and the cumulants of the truncated law of orders 1..7, from the bulk to a corner far in the tail, on
//   both sides of the depth where the outer integral stops being cut;
//   log I and the cumulants of orders 1..5 of N(beta; m, S) exp(-sum lam |beta|).
// Errors: log P and log I absolute, or relative to them where they exceed one in size; an order of
// derivatives or cumulants relative to its largest entry, those of the Gaussian-Laplace law absolute where it is
// below one (the variances are near one, and far from the kinks the law is nearly normal); in the corners the
// cumulants are relative to the product of the truncated standard deviations. Bounds: the errors measured on gcc/OpenMP
// (docs/numerics.md) times three, rounded up.
#include <doctest/doctest.h>

#include <laplace/math/gaussian_laplace.hpp>
#include <laplace/math/mvnormal.hpp>

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#ifndef LAPLACE_REFERENCE_DIR
#error "LAPLACE_REFERENCE_DIR must point to tests/data/reference"
#endif

namespace mvnormal_near_singular_test {

namespace lm = laplace::math;
namespace dm = laplace::math::detail_mvnormal;
using rows_view = Kokkos::View<double**, Kokkos::LayoutRight>;
using host_rows = Kokkos::View<double**, Kokkos::LayoutRight, Kokkos::HostSpace>;

constexpr int max_order = 10, n_derivs = 286;  // positions of orders 0..10 over three coordinates
constexpr int max_cumulant_order = 5, n_cumulants = 56;
constexpr int max_corner_order = 7, n_corner = 120;

std::vector<std::vector<double>> read_rows(const std::string& name) {
  std::ifstream f(std::string(LAPLACE_REFERENCE_DIR) + "/" + name + ".csv");
  REQUIRE(f.good());
  std::string line;
  std::getline(f, line);
  std::vector<std::vector<double>> v;
  while (std::getline(f, line)) {
    std::vector<double> x;
    std::stringstream ss(line);
    std::string tok;
    while (std::getline(ss, tok, ',')) x.push_back(std::strtod(tok.c_str(), nullptr));
    if (!x.empty()) v.push_back(x);
  }
  return v;
}

rows_view to_device(const std::vector<std::vector<double>>& v, int columns) {
  rows_view d("rows", v.size(), columns);
  auto h = Kokkos::create_mirror_view(d);
  for (std::size_t i = 0; i < v.size(); ++i)
    for (int j = 0; j < columns; ++j) h(i, j) = v[i][j];
  Kokkos::deep_copy(d, h);
  return d;
}

// a row: k, r21, r31, r32, two arrays of three. y: log_mvn_rect; the log route's log P and derivatives; the
// recursion's log P and normalized derivatives
struct rectangle_kernel {
  rows_view x, y, w;
  KOKKOS_INLINE_FUNCTION void operator()(int i) const {
    const int k = int(x(i, 0));
    const double S[6] = {1.0, x(i, 1), 1.0, x(i, 2), x(i, 3), 1.0};
    const double *lo = &x(i, 4), *hi = &x(i, 7);
    y(i, 0) = lm::log_mvn_rect(k, lo, hi, S, &w(i, 0));
    y(i, 1) = lm::log_mvn_rect_log_derivs(k, max_order, lo, hi, S, &y(i, 3), &w(i, 0));
    y(i, 2) = lm::log_mvn_rect_derivs(k, max_order, lo, hi, S, &y(i, 3 + n_derivs), &w(i, 0));
  }
};

struct corner_kernel {
  rows_view x, y, w;
  KOKKOS_INLINE_FUNCTION void operator()(int i) const {
    const double S[6] = {1.0, x(i, 1), 1.0, x(i, 2), x(i, 3), 1.0};
    int m, keep[3];
    y(i, 0) = lm::log_mvn_trunc_cumulants(int(x(i, 0)), max_corner_order, &x(i, 4), &x(i, 7), S, m, keep, &y(i, 1), &w(i, 0));
  }
};
struct lasso_kernel {
  rows_view x, y, w;
  KOKKOS_INLINE_FUNCTION void operator()(int i) const {
    const int k = int(x(i, 0));
    const double S[6] = {1.0, x(i, 1), 1.0, x(i, 2), x(i, 3), 1.0};
    const double *m = &x(i, 4), *lam = &x(i, 7);
    y(i, 0) = lm::gaussian_laplace_log_integral(k, m, S, lam, &w(i, 0));
    y(i, 1) = lm::gaussian_laplace_cumulants(k, max_cumulant_order, m, S, lam, &y(i, 6), &w(i, 0));
    // the calls that ask for the mean, and for the covariance, take other nodes
    y(i, 2) = lm::gaussian_laplace_mean(k, m, S, lam, &y(i, 6 + n_cumulants), &w(i, 0));
    y(i, 3) = lm::gaussian_laplace_cov(k, m, S, lam, &y(i, 9 + n_cumulants), &w(i, 0));
  }
};

host_rows run_rectangles(const rows_view& x) {
  const int scratch = std::max(lm::mvn_rect_log_derivs_scratch(3, max_order), lm::mvn_rect_derivs_scratch(3, max_order));
  rows_view y("y", x.extent(0), 3 + 2 * n_derivs), w("w", x.extent(0), scratch);
  Kokkos::parallel_for("near_singular_rectangles", int(x.extent(0)), rectangle_kernel{x, y, w});
  return Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), y);
}
host_rows run_corners(const rows_view& x) {
  rows_view y("y", x.extent(0), 1 + n_corner), w("w", x.extent(0), lm::mvn_trunc_scratch(3, max_corner_order));
  Kokkos::parallel_for("near_singular_corners", int(x.extent(0)), corner_kernel{x, y, w});
  return Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), y);
}
host_rows run_lassos(const rows_view& x) {
  rows_view y("y", x.extent(0), 15 + n_cumulants), w("w", x.extent(0), lm::gaussian_laplace_scratch(3, max_cumulant_order));
  Kokkos::parallel_for("near_singular_lassos", int(x.extent(0)), lasso_kernel{x, y, w});
  return Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), y);
}

// the derivatives of log F from the normalized ones f = d^a F / F, by the set partitions
std::vector<double> to_log_derivatives(int k, int N, const double* f) {
  std::vector<double> c(dm::tuples_upto(k, N), 0.0);
  auto at = [&](int n, const int* t) { return dm::tuples_upto(k, n - 1) + dm::tuple_rank(k, n, t); };
  for (int n = 1; n <= N; ++n) {
    int t[max_order] = {}, a[max_order], b[max_order];
    do {
      double v = f[at(n, t)];
      for (int s = 0; s < (1 << (n - 1)) - 1; ++s) {
        int na = 0, nb = 0;
        a[na++] = t[0];
        for (int q = 1; q < n; ++q) ((s >> (q - 1)) & 1 ? a[na++] : b[nb++]) = t[q];
        v -= c[at(na, a)] * f[at(nb, b)];
      }
      c[at(n, t)] = v;
    } while (dm::next_tuple(k, n, t));
  }
  return c;
}

double block_error(int k, int n, const double* got, const double* want, double floor = 0.0) {
  double e = 0.0, scale = floor;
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
// the largest correlation in size
double strongest(const std::vector<double>& r) {
  return std::fmax(std::fabs(r[1]), std::fmax(std::fabs(r[2]), std::fabs(r[3])));
}

struct bound_row {
  int k;
  double r;
  std::vector<double> bound;
};

// Bounds: three times the errors measured with gcc, or 1.5 times those measured on a GPU where these are larger.
void check_worst(const std::map<std::pair<int, double>, std::vector<double>>& worst, const std::vector<bound_row>& bounds) {
  CHECK(worst.size() == bounds.size());
  for (const auto& b : bounds) {
    const auto it = worst.find({b.k, b.r});
    REQUIRE(it != worst.end());
    REQUIRE(it->second.size() == b.bound.size());
    std::ostringstream s;
    s.precision(2);
    for (double e : it->second) s << " " << e;
    INFO("k = ", b.k, ", |r| = ", b.r, ":", s.str());
    for (std::size_t q = 0; q < b.bound.size(); ++q) CHECK(it->second[q] <= b.bound[q]);
  }
}

void raise(std::vector<double>& w, std::size_t q, double e) {
  if (w.size() <= q) w.resize(q + 1, 0.0);
  w[q] = std::fmax(w[q], e);
}

struct rectangle_errors {
  std::map<std::pair<int, double>, std::vector<double>> value, tail, bulk;
};
const rectangle_errors& rectangles() {
  static const rectangle_errors all = [] {
    const auto rows = read_rows("mvnormal_near_singular");
    const auto y = run_rectangles(to_device(rows, 10));
    rectangle_errors w;
    for (std::size_t i = 0; i < rows.size(); ++i) {
      const auto& x = rows[i];
      const int k = int(x[0]);
      const double r = strongest(x);
      std::vector<double> want(1, 0.0);
      want.insert(want.end(), x.begin() + 12, x.end());
      raise(w.value[{k, r}], 0, value_error(y(i, 0), x[10], x[11]));
      raise(w.value[{k, r}], 1, value_error(y(i, 1), x[10], x[11]));
      const bool tail = x[10] < -6.0;
      const auto recursion = tail ? std::vector<double>() : to_log_derivatives(k, max_order, &y(i, 3 + n_derivs));
      for (int n = 1; n <= max_order; ++n)
        raise((tail ? w.tail : w.bulk)[{k, r}], n - 1, block_error(k, n, tail ? &y(i, 3) : recursion.data(), want.data()));
    }
    return w;
  }();
  return all;
}

}  // namespace mvnormal_near_singular_test

using namespace mvnormal_near_singular_test;

TEST_CASE("mvnormal near singular: log P against mpmath") {
  // log_mvn_rect, then the log route
  check_worst(rectangles().value, {
               {2, 0.9, {1e-15, 1e-15}},
               {2, 0.95, {1e-15, 2e-15}},
               {2, 0.99, {2e-15, 2e-15}},
               {2, 0.999, {3e-15, 4e-14}},
               {2, 0.9999, {9e-15, 7e-13}},
               {2, 0.99999, {4e-15, 6e-13}},
               {3, 0.9, {3e-15, 2e-14}},
               {3, 0.95, {5e-15, 8e-15}},
               {3, 0.99, {5e-14, 6e-14}},
               {3, 0.999, {5e-14, 5e-14}},
               {3, 0.9999, {2e-11, 8e-13}},
               {3, 0.99999, {6e-13, 6e-13}}});
}

TEST_CASE("mvnormal near singular: the derivatives of log P below -6, orders 1..10, against mpmath") {
  check_worst(rectangles().tail, {
               {2, 0.9, {4e-15, 2e-15, 3e-14, 2e-14, 2e-13, 3e-13, 3e-13, 1e-12, 7e-12, 5e-11}},
               {2, 0.95, {3e-15, 2e-15, 3e-14, 3e-14, 5e-13, 1e-12, 6e-12, 5e-11, 9e-11, 2e-10}},
               {2, 0.99, {2e-15, 2e-15, 5e-15, 2e-14, 1e-14, 6e-14, 3e-13, 4e-13, 2e-13, 5e-13}},
               {2, 0.999, {5e-14, 5e-14, 4e-13, 3e-13, 3e-13, 2e-13, 2e-13, 9e-14, 3e-13, 6e-13}},
               {2, 0.9999, {8e-13, 9e-13, 2e-12, 2e-12, 2e-12, 3e-12, 7e-12, 4e-12, 4e-12, 5e-12}},
               {2, 0.99999, {2e-12, 2e-12, 2e-12, 2e-12, 3e-12, 4e-12, 2e-11, 5e-12, 6e-12, 7e-12}},
               {3, 0.9, {3e-14, 2e-14, 2e-13, 2e-13, 6e-12, 2e-12, 3e-12, 2e-11, 9e-11, 4e-10}},
               {3, 0.95, {2e-14, 2e-14, 3e-13, 2e-12, 2e-12, 2e-11, 2e-10, 3e-10, 2e-9, 2e-8}},
               {3, 0.99, {7e-15, 4e-14, 4e-13, 2e-12, 5e-12, 1e-11, 3e-11, 3e-11, 4e-11, 7e-11}},
               {3, 0.999, {6e-14, 6e-14, 2e-12, 4e-13, 3e-12, 2e-12, 3e-11, 2e-11, 4e-11, 5e-11}},
               {3, 0.9999, {1e-12, 2e-12, 4e-11, 5e-11, 6e-11, 4e-11, 9e-11, 4e-11, 2e-10, 4e-11}},
               {3, 0.99999, {2e-12, 2e-12, 3e-12, 2e-12, 4e-12, 4e-12, 2e-11, 7e-12, 6e-12, 9e-12}}});
}

TEST_CASE("mvnormal near singular: the derivatives of log P above -6, orders 1..10, against mpmath") {
  check_worst(rectangles().bulk, {
               {2, 0.9, {1e-15, 2e-15, 6e-15, 2e-13, 8e-14, 2e-12, 3e-13, 3e-12, 8e-13, 3e-12}},
               {2, 0.95, {2e-15, 4e-15, 9e-15, 1e-13, 7e-14, 1.5e-12, 2e-13, 2e-12, 5e-13, 2e-12}},
               {2, 0.99, {3e-15, 8e-15, 3e-14, 4e-13, 2e-13, 3e-12, 5e-13, 4e-12, 8e-13, 2e-12}},
               {2, 0.999, {2e-14, 5e-14, 2e-13, 2e-12, 5e-13, 1e-11, 2e-12, 2e-11, 3e-12, 8e-12}},
               {2, 0.9999, {2e-13, 5e-13, 5e-13, 1e-11, 2e-11, 2e-10, 3e-11, 3e-10, 6e-11, 2e-10}},
               {2, 0.99999, {1e-15, 2e-15, 2e-15, 3e-15, 4e-15, 4e-15, 5e-15, 6e-15, 8e-15, 9e-15}},
               {3, 0.9, {2e-15, 3e-15, 2e-14, 9e-14, 2e-13, 3e-13, 1e-12, 5e-13, 9e-13, 2e-12}},
               {3, 0.95, {5e-15, 7e-15, 2e-14, 1e-13, 3e-13, 4e-13, 2e-12, 8e-13, 2e-12, 3e-12}},
               {3, 0.99, {3e-15, 7e-14, 5e-13, 3e-12, 6e-12, 2e-11, 4e-11, 4e-11, 2e-10, 6e-11}},
               {3, 0.999, {2e-14, 7e-13, 4e-12, 3e-11, 4e-11, 8e-11, 1e-10, 2e-10, 2e-10, 3e-10}},
               {3, 0.9999, {2e-13, 5e-13, 7e-13, 2e-11, 2e-11, 2e-10, 3e-10, 2e-9, 2e-9, 3e-9}},
               {3, 0.99999, {3e-15, 5e-15, 8e-15, 2e-14, 2e-14, 2e-14, 2e-14, 3e-14, 3e-14, 3e-14}}});
}

TEST_CASE("gaussian_laplace near singular: log I and the cumulants of orders 1..5 against mpmath") {
  const auto rows = read_rows("gaussian_laplace_near_singular");
  const auto y = run_lassos(to_device(rows, 10));
  // log I by gaussian_laplace_log_integral, _cumulants, _mean and _cov; orders 1..5; the mean and the
  // covariance of gaussian_laplace_mean and gaussian_laplace_cov
  std::map<std::pair<int, double>, std::vector<double>> worst;
  for (std::size_t i = 0; i < rows.size(); ++i) {
    const auto& x = rows[i];
    const int k = int(x[0]);
    auto& w = worst[{k, strongest(x)}];
    for (int q = 0; q < 4; ++q) raise(w, q, value_error(y(i, q), x[10], x[11]));
    std::vector<double> want(1, 0.0);
    want.insert(want.end(), x.begin() + 12, x.end());
    for (int n = 1; n <= max_cumulant_order; ++n) raise(w, 3 + n, block_error(k, n, &y(i, 6), want.data(), 1.0));
    std::vector<double> got(want);
    for (int p = 0; p < k; ++p) got[1 + p] = y(i, 6 + n_cumulants + p);
    raise(w, 9, block_error(k, 1, got.data(), want.data()));
    for (int p = 0; p < k; ++p)
      for (int q = 0; q <= p; ++q) {
        const int t[2] = {q, p};
        got[dm::tuples_upto(k, 1) + dm::tuple_rank(k, 2, t)] = y(i, 9 + n_cumulants + p * (p + 1) / 2 + q);
      }
    raise(w, 10, block_error(k, 2, got.data(), want.data()));
  }
  check_worst(worst, {
               {2, 0.9, {2e-15, 1e-15, 1e-15, 1e-15, 2e-15, 1e-15, 1e-15, 2e-15, 2e-15, 7e-15, 2e-14}},
               {2, 0.99, {1e-15, 2e-15, 1e-15, 1e-15, 3e-15, 1e-15, 3e-15, 2e-15, 5e-15, 4e-15, 3e-15}},
               {2, 0.999, {1e-15, 1e-15, 1e-15, 1e-15, 1e-15, 1e-15, 1e-15, 1e-15, 2e-15, 4e-15, 5e-15}},
               {2, 0.9999, {4e-14, 2e-14, 2e-14, 2e-14, 3e-14, 1e-14, 3e-14, 3e-14, 2e-13, 3e-12, 6e-13}},
               {2, 0.99999, {5e-14, 3e-14, 3e-14, 3e-14, 9e-15, 2e-15, 4e-14, 7e-15, 2e-13, 2e-12, 4e-13}},
               {3, 0.9, {1e-15, 5e-15, 3e-15, 3e-15, 3e-15, 3e-15, 3e-15, 4e-15, 5e-15, 6e-14, 7e-14}},
               {3, 0.99, {2e-15, 2e-14, 2e-14, 2e-14, 9e-15, 9e-15, 9e-15, 8e-15, 2e-14, 6e-15, 2e-14}},
               {3, 0.999, {1e-15, 2e-14, 2e-14, 2e-14, 2e-14, 9e-15, 2e-14, 2e-14, 2e-14, 2e-14, 2e-14}},
               {3, 0.9999, {2e-14, 3e-14, 2e-14, 2e-14, 2e-14, 6e-15, 3e-13, 3e-14, 2e-12, 3e-12, 2e-12}},
               {3, 0.99999, {3e-14, 2e-14, 2e-14, 2e-14, 3e-14, 2e-14, 4e-14, 6e-14, 9e-14, 3e-12, 2e-12}}});
}

TEST_CASE("mvnormal near singular: cumulants from the bulk to a corner of the tail against mpmath") {
  const auto rows = read_rows("mvnormal_corner");
  const auto y = run_corners(to_device(rows, 10));
  std::map<std::pair<int, double>, std::vector<double>> worst;
  for (std::size_t i = 0; i < rows.size(); ++i) {
    const auto& x = rows[i];
    const int k = int(x[0]);
    auto& w = worst[{k, strongest(x)}];
    raise(w, 0, value_error(y(i, 0), x[10], x[11]));
    double sd[3];
    for (int p = 0; p < k; ++p) {
      const int t[2] = {p, p};
      sd[p] = std::sqrt(x[11 + dm::tuples_upto(k, 1) + dm::tuple_rank(k, 2, t)]);
    }
    for (int n = 1; n <= max_corner_order; ++n) {
      int t[max_corner_order] = {}, q = dm::tuples_upto(k, n - 1);
      do {
        double scale = 1.0;
        for (int p = 0; p < n; ++p) scale *= sd[t[p]];
        const double e = std::fabs(y(i, 1 + q) - x[11 + q]) / scale;
        raise(w, n, e == e ? e : HUGE_VAL);
        ++q;
      } while (dm::next_tuple(k, n, t));
    }
  }
  check_worst(worst, {
               {2, 0.96, {3e-15, 4e-14, 7e-15, 2e-14, 5e-14, 3e-13, 2e-12, 5e-12}},
               {2, 0.98, {3e-15, 2e-14, 8e-15, 3e-14, 6e-14, 4e-13, 2e-12, 1e-11}},
               {2, 0.99, {2e-15, 7e-15, 5e-15, 2e-14, 7e-14, 2e-13, 2e-12, 7e-12}},
               {2, 0.999, {4e-14, 9e-14, 9e-14, 3e-13, 9e-13, 4e-12, 2e-11, 5e-10}},
               {3, 0.96, {6e-14, 1e-13, 5e-14, 3e-13, 6e-13, 6e-13, 8e-12, 4e-11}},
               {3, 0.98, {4e-14, 9e-14, 4e-14, 3e-13, 3e-13, 2e-12, 4e-12, 3e-11}},
               {3, 0.99, {6e-14, 5e-14, 6e-14, 2e-13, 4e-13, 9e-13, 4e-12, 3e-11}},
               {3, 0.999, {5e-14, 9e-14, 2e-13, 3e-13, 2e-12, 3e-11, 4e-10, 5e-9}}});
}

// far in the tail the nodes can miss log P: its derivatives are then NaN, and log P stays. An orthant of that kind
// leaves the integral that it belongs to as it is when its weight is negligible
namespace mvnormal_near_singular_test {
constexpr double refused_step = 1e-3;

struct refused_result {
  double log_P, log_P_nan, refused, log_I[4], cumulants[n_cumulants], mean[3], cov[6];
  double pulled, pair;   // log P of three coordinates, the third far inside its interval, and of the first two
  double shifted[3][3];  // log I at m + (q - 1) refused_step S e_j
};
struct refused_kernel {
  Kokkos::View<refused_result> r;
  Kokkos::View<double*> w;
  double m[3], S[6], lam[3];
  KOKKOS_INLINE_FUNCTION void operator()(int) const {
    refused_result& o = r();
    double mu[3], lo[3], hi[3], *d = &w(0), *ws = d + 60;
    lm::detail_gaussian_laplace::orthant(3, 5u, m, S, lam, mu, lo, hi);
    o.log_P = lm::log_mvn_rect(3, lo, hi, S, ws);
    o.log_P_nan = lm::log_mvn_rect_log_derivs(3, 4, lo, hi, S, d, ws);
    o.refused = 1.0;
    for (int q = 1; q < dm::tuples_upto(3, 4); ++q)
      if (d[q] == d[q]) o.refused = 0.0;
    // given the first two, X_2 is near 109: the outer coordinate, X_2 > 9, has its mass 100 from its limit
    const double inf = HUGE_VAL, a[3] = {-inf, 9.0012615475390199, 9.0100312212264395}, b[3] = {8.5570394809476777, inf, inf},
                 R[6] = {1.0, 0.99999833375310943, 1.0, 0.15750934803945357, 0.15830718104747127, 1.0};
    o.pulled = lm::log_mvn_rect(3, a, b, R, ws);
    o.pair = lm::log_mvn_rect(2, a, b, R, ws);
    o.log_I[0] = lm::gaussian_laplace_log_integral(3, m, S, lam, ws);
    o.log_I[1] = lm::gaussian_laplace_cumulants(3, 4, m, S, lam, o.cumulants, ws);
    o.log_I[2] = lm::gaussian_laplace_mean(3, m, S, lam, o.mean, ws);
    o.log_I[3] = lm::gaussian_laplace_cov(3, m, S, lam, o.cov, ws);
    for (int j = 0; j < 3; ++j)
      for (int q = 0; q < 3; ++q) {
        double at[3];
        for (int i = 0; i < 3; ++i) at[i] = m[i] + (q - 1) * refused_step * S[dm::pk(i, j)];
        o.shifted[j][q] = lm::gaussian_laplace_log_integral(3, at, S, lam, ws);
      }
  }
};
refused_result run_refused() {
  const int scratch = 60 + std::max(lm::mvn_rect_log_derivs_scratch(3, 4), lm::gaussian_laplace_scratch(3, 4));
  const refused_kernel f{Kokkos::View<refused_result>("r"), Kokkos::View<double*>("w", scratch),
                         {3.379871065, 3.576465038, 3.395492229},
                         {1.0, 0.99986202547753156, 1.0, 0.99989304277728797, 0.9999948697172345, 1.0},
                         {5.0, 5.0, 5.0}};
  Kokkos::parallel_for("near_singular_refused", Kokkos::RangePolicy<>(0, 1), f);
  return Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), f.r)();
}
}  // namespace mvnormal_near_singular_test

TEST_CASE("mvnormal near singular: a refused orthant gives NaN, and is harmless without weight") {
  const refused_result o = run_refused();
  CHECK(o.log_P_nan == doctest::Approx(o.log_P).epsilon(1e-12));
  CHECK(o.refused == 1.0);
  CHECK(o.pair == doctest::Approx(-29665.11329).epsilon(1e-9));
  CHECK(o.pulled == doctest::Approx(o.pair).epsilon(1e-9));
  // log I does not use the cumulants: its derivatives along S e_j are the mean less m and the variance less S
  const double m[3] = {3.379871065, 3.576465038, 3.395492229};
  for (double v : o.log_I) CHECK(v == doctest::Approx(o.log_I[0]).epsilon(1e-13));
  for (int j = 0; j < 3; ++j) {
    const double* f = o.shifted[j];
    const int t[2] = {j, j};
    const double mean = m[j] + (f[2] - f[0]) / (2 * refused_step),
                 variance = 1.0 + (f[2] - 2 * f[1] + f[0]) / (refused_step * refused_step),
                 got = o.cumulants[dm::tuples_upto(3, 1) + dm::tuple_rank(3, 2, t)];
    INFO("coordinate ", j, ": mean off by ", o.cumulants[1 + j] - mean, ", variance ", got - variance);
    CHECK(std::fabs(o.cumulants[1 + j] - mean) < 1e-9);
    CHECK(std::fabs(o.mean[j] - mean) < 1e-9);
    CHECK(std::fabs(got - variance) < 1e-7);
    CHECK(std::fabs(o.cov[dm::pk(j, j)] - variance) < 1e-7);
  }
  for (int q = 1; q < dm::tuples_upto(3, 4); ++q) CHECK(o.cumulants[q] == o.cumulants[q]);
  // the comparison, at order 4: weights below e^-47 do not count
  using lm::detail_gaussian_laplace::lost_weight_counts;
  CHECK(!lost_weight_counts(-HUGE_VAL, -3.0, 4));
  CHECK(!lost_weight_counts(-51.0, -3.0, 4));
  CHECK(lost_weight_counts(-49.0, -3.0, 4));
  CHECK(lost_weight_counts(-3.0, -HUGE_VAL, 4));
}
