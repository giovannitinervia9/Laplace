// The logistic growth curve of pointwise_node.hpp, its value and its partial derivatives of orders 1 to 4,
// against mpmath references from the definition (tools/reference/engine_logistic_curve.py), inside a Kokkos
// kernel. The points reach both tails (|z| up to 40) and beyond the range of the exponential (|z| = 700 and
// 750), where every value must be finite and the limits exact.
#include <doctest/doctest.h>

#include <laplace/engine/pointwise_node.hpp>

#include <Kokkos_Core.hpp>

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#ifndef LAPLACE_REFERENCE_DIR
#error "LAPLACE_REFERENCE_DIR must point to tests/data/reference"
#endif

namespace {

using curve_view = Kokkos::View<double**, Kokkos::LayoutRight>;
constexpr int n_curve_values = 35;  // order 0, then 3, 6, 10 and 15 derivatives
constexpr int curve_order_begin[6] = {0, 1, 4, 10, 20, 35};

struct curve_reference {
  std::vector<double> in;   // A, xm, s, t per point
  std::vector<double> ref;  // 35 values per point (hi + lo)
  int n = 0;
};

curve_reference read_curve_reference() {
  curve_reference r;
  std::ifstream f(std::string(LAPLACE_REFERENCE_DIR) + "/engine_logistic_curve.csv");
  REQUIRE(f.good());
  std::string line;
  std::getline(f, line);
  while (std::getline(f, line)) {
    std::stringstream ss(line);
    std::string x;
    std::vector<double> v;
    while (std::getline(ss, x, ',')) v.push_back(std::strtod(x.c_str(), nullptr));
    REQUIRE(v.size() == 4 + 2 * n_curve_values);
    for (int k = 0; k < 4; ++k) r.in.push_back(v[k]);
    for (int k = 0; k < n_curve_values; ++k) r.ref.push_back(v[4 + 2 * k] + v[5 + 2 * k]);
    ++r.n;
  }
  return r;
}

}  // namespace

// the value and the derivatives of orders 1 to 4 at each point, in the order of the reference file
void logistic_curve_kernel(const curve_view& in, const curve_view& out) {
  Kokkos::parallel_for(
      "test_logistic_curve", in.extent(0), KOKKOS_LAMBDA(const int i) {
        const double A = in(i, 0), xm = in(i, 1), s = in(i, 2), t = in(i, 3);
        double f1[3], f2[6], f3[10], f4[15];
        laplace::engine::logistic_curve_d1(A, xm, s, t, f1);
        laplace::engine::logistic_curve_d2(A, xm, s, t, f2);
        laplace::engine::logistic_curve_d3(A, xm, s, t, f3);
        laplace::engine::logistic_curve_d4(A, xm, s, t, f4);
        out(i, 0) = laplace::engine::logistic_curve_value(A, xm, s, t);
        for (int k = 0; k < 3; ++k) out(i, 1 + k) = f1[k];
        for (int k = 0; k < 6; ++k) out(i, 4 + k) = f2[k];
        for (int k = 0; k < 10; ++k) out(i, 10 + k) = f3[k];
        for (int k = 0; k < 15; ++k) out(i, 20 + k) = f4[k];
      });
}

TEST_CASE("engine: the logistic curve and its derivatives of orders 1 to 4 against mpmath on both tails") {
  const curve_reference r = read_curve_reference();
  curve_view in("in", r.n, 4), out("out", r.n, n_curve_values);
  auto hin = Kokkos::create_mirror_view(in);
  for (int i = 0; i < r.n; ++i)
    for (int k = 0; k < 4; ++k) hin(i, k) = r.in[4 * i + k];
  Kokkos::deep_copy(in, hin);
  logistic_curve_kernel(in, out);
  auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);
  // |z| <= 40: per order, the error relative to the largest reference of that order at the point. |z| = 700:
  // every value is a normal double, the error relative to the largest of its order (exp's condition number
  // |z| makes it larger). |z| = 750: e^-|z| underflows, so the absolute error, which must stay below 1e-300.
  double worst[5] = {0.0, 0.0, 0.0, 0.0, 0.0}, worst_far = 0.0, worst_underflow = 0.0;
  int finite = 0;
  for (int i = 0; i < r.n; ++i) {
    const double az = std::fabs((r.in[4 * i + 1] - r.in[4 * i + 3]) / r.in[4 * i + 2]);
    for (int o = 0; o < 5; ++o) {
      double scale = 0.0;
      for (int k = curve_order_begin[o]; k < curve_order_begin[o + 1]; ++k)
        scale = std::fmax(scale, std::fabs(r.ref[n_curve_values * i + k]));
      for (int k = curve_order_begin[o]; k < curve_order_begin[o + 1]; ++k) {
        const double v = h(i, k), ref = r.ref[n_curve_values * i + k];
        finite += std::isfinite(v) ? 1 : 0;
        if (az > 720.0) worst_underflow = std::fmax(worst_underflow, std::fabs(v - ref));
        else if (az > 100.0) worst_far = std::fmax(worst_far, std::fabs(v - ref) / scale);
        else worst[o] = std::fmax(worst[o], std::fabs(v - ref) / scale);
      }
    }
  }
  MESSAGE("logistic curve against mpmath, relative to the order's largest value at the point, |z| <= 40: order 0 ",
          worst[0], ", 1 ", worst[1], ", 2 ", worst[2], ", 3 ", worst[3], ", 4 ", worst[4], "; |z| = 700 ", worst_far,
          "; absolute at |z| = 750 ", worst_underflow);
  // bounds: the measured errors (gcc, 2026-12-08: at most 3.6e-15 for |z| <= 40, 5.9e-14 at |z| = 700) and a margin
  CHECK(finite == r.n * n_curve_values);
  CHECK(worst[0] < 8e-15);
  CHECK(worst[1] < 8e-15);
  CHECK(worst[2] < 8e-15);
  CHECK(worst[3] < 8e-15);
  CHECK(worst[4] < 8e-15);
  CHECK(worst_far < 1.5e-13);
  CHECK(worst_underflow < 1e-300);
}
