// mvpowerexp_marginal_log_ccdf() in a Kokkos kernel: against the mpmath references of tools/reference/mvpowerexp_marginal.py,
// the Gaussian law at beta = 1, the gamma tail in one dimension, and the ends of the arguments.
#include <doctest/doctest.h>

#include <laplace/distrib/mvpowerexp_marginal.hpp>

#include <Kokkos_Core.hpp>

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

#ifndef LAPLACE_REFERENCE_DIR
#error "LAPLACE_REFERENCE_DIR must point to tests/data/reference"
#endif

namespace mvpowerexp_marginal_test {

struct point {
  double t;
  int d;
  double beta;
  double reference = 0.0;
};

std::vector<double> values(const std::vector<point>& p) {
  const int n = static_cast<int>(p.size());
  Kokkos::View<point*> at("points", p.size());
  Kokkos::View<double*> out("values", p.size());
  Kokkos::deep_copy(at, Kokkos::View<const point*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(p.data(), p.size()));
  Kokkos::parallel_for(
      "mvpowerexp_marginal", Kokkos::RangePolicy<>(0, n), KOKKOS_LAMBDA(const int i) {
        out(i) = laplace::distrib::mvpowerexp_marginal_log_ccdf(at(i).t, at(i).d, at(i).beta);
      });
  std::vector<double> v(p.size());
  Kokkos::deep_copy(Kokkos::View<double*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(v.data(), v.size()), out);
  return v;
}

std::vector<point> references() {
  std::ifstream in(std::string(LAPLACE_REFERENCE_DIR) + "/mvpowerexp_marginal.csv");
  REQUIRE(in.good());
  std::string line;
  std::getline(in, line);
  std::vector<point> out;
  while (std::getline(in, line)) {
    char* at = line.data();
    point p{};
    p.t = std::strtod(at, &at);
    p.d = static_cast<int>(std::strtol(at + 1, &at, 10));
    p.beta = std::strtod(at + 1, &at);
    p.reference = std::strtod(at + 1, &at);
    out.push_back(p);
  }
  return out;
}

}  // namespace mvpowerexp_marginal_test

using namespace mvpowerexp_marginal_test;

TEST_CASE("tail of a component of the power exponential vector: references") {
  // of max(1, |log P|): the sum stops at 1e-9 of the integral, which shows where P is near 1/2 (measured 7.9e-12 and 3.0e-15)
  constexpr double near_half = 2e-11, elsewhere = 1e-14;
  const std::vector<point> p = references();
  REQUIRE(p.size() == 180);
  const std::vector<double> v = values(p);
  double worst[2] = {0.0, 0.0};
  for (std::size_t i = 0; i < p.size(); ++i) {
    CAPTURE(p[i].t);
    CAPTURE(p[i].d);
    CAPTURE(p[i].beta);
    const double error = std::fabs(v[i] - p[i].reference) / std::fmax(1.0, std::fabs(p[i].reference));
    const bool near = p[i].reference > -0.70;
    CHECK(error <= (near ? near_half : elsewhere));
    worst[near] = std::fmax(worst[near], error);
  }
  if (std::getenv("LAPLACE_PRINT_ERRORS")) std::printf("mvpowerexp_marginal_log_ccdf: %.2e, near 1/2 %.2e\n", worst[0], worst[1]);
}

TEST_CASE("tail of a component of the power exponential vector: the ends of the arguments") {
  constexpr double inf = std::numeric_limits<double>::infinity(), log_half = -0.69314718055994530942;
  const double nan = std::numeric_limits<double>::quiet_NaN();
  // around beta = 1 the quadrature joins the Gaussian value; d = 1 and beta = 1/2 is the Laplace law, P = exp(-t/2)/2
  const std::vector<double> v = values({{1.3, 5, 1.0 + 1e-13}, {1.3, 5, 1.0}, {3.0, 1, 0.5}, {0.0, 4, 0.7}, {inf, 4, 0.7},
                                        {1e-300, 3, 8.0}, {1e300, 3, 8.0}, {-1.1, 3, 0.7}, {1.1, 3, 0.7}, {-inf, 3, 0.7},
                                        {nan, 3, 0.7}, {1.0, 0, 0.7}, {1.0, 3, 0.0}, {1.0, 3, inf}, {0.5, 3, 1e-3}, {0.5, 3, 200.0}});
  CHECK(std::fabs(v[0] - v[1]) < 1e-12);
  CHECK(std::fabs(v[2] - (log_half - 1.5)) < 4e-15);
  CHECK(v[3] == log_half);
  CHECK(v[4] == -inf);
  CHECK(v[5] == log_half);
  CHECK(v[6] == -inf);
  CHECK(std::fabs(std::exp(v[7]) + std::exp(v[8]) - 1.0) < 1e-15);
  CHECK(v[9] == 0.0);
  for (const int i : {10, 11, 12, 13}) CHECK(std::isnan(v[static_cast<std::size_t>(i)]));
  // a shape near 0 puts nearly all the mass far away, and a large one gives the uniform law in the ball: P = (1 - t)^2 (2 + t) / 4
  CHECK(std::fabs(v[14] - log_half) < 1e-10);
  CHECK(std::fabs(v[15] - std::log(0.25 * 0.25 * 2.5)) < 2e-2);
}
