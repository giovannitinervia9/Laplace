// Distribution function of a weighted sum of chi-square variables (include/laplace/math/weighted_chi_square.hpp)
// against the mpmath references of tools/reference/weighted_chi_square.py, and its special values.
#include <doctest/doctest.h>

#include "weighted_chi_square_cases.hpp"

#include <laplace/math/weighted_chi_square.hpp>

#include <map>

#ifndef LAPLACE_REFERENCE_DIR
#error "LAPLACE_REFERENCE_DIR must point to tests/data/reference"
#endif

namespace lm = laplace::math;

// the function inside a kernel, on n points q
void weighted_chi_square_in_kernel(const Kokkos::View<const double*, bench::Exec::memory_space>& q,
                                   const Kokkos::View<double*, bench::Exec::memory_space>& out) {
  Kokkos::parallel_for(
      "weighted_chi_square", Kokkos::RangePolicy<bench::Exec>(0, q.extent(0)), KOKKOS_LAMBDA(const int i) {
        const double weight[3] = {1.0, 0.7, 0.1}, df[3] = {4.0, 1.0, 1.5};
        out(i) = lm::weighted_chi_square_cdf(q(i), weight, df, 3).log_ccdf;
      });
}

TEST_CASE("weighted_chi_square_cdf: both tails against the references") {
  const auto cases = bench::read_weighted_chi_square_cases(LAPLACE_REFERENCE_DIR);
  REQUIRE(cases.size() > 500);
  // Largest error per set of laws, in ulps. The larger logarithm is minus the smaller probability when that one is
  // small, and an ulp of the smaller logarithm L moves it by |L| ulps: its error is divided by max(1, |L|).
  const double bound = 30.0;
  std::map<std::string, std::pair<double, std::string>> worst;
  for (const auto& c : cases) {
    const auto r = lm::weighted_chi_square_cdf(c.q, c.weight.data(), c.df.data(), c.m());
    INFO(c.show());
    CHECK(r.converged);
    const double lower = std::fabs(bench::error_in(r.log_cdf, c.log_cdf[0], c.log_cdf[1], c.log_cdf[0]));
    const double upper = std::fabs(bench::error_in(r.log_ccdf, c.log_ccdf[0], c.log_ccdf[1], c.log_ccdf[0]));
    const double e = c.log_cdf[0] < c.log_ccdf[0] ? std::max(lower, upper / std::max(1.0, -c.log_cdf[0]))
                                                  : std::max(upper, lower / std::max(1.0, -c.log_ccdf[0]));
    auto& w = worst[c.set];
    if (!(e <= w.first)) w = {e, c.show()};
    CHECK(r.cdf == doctest::Approx(std::exp(c.log_cdf[0])).epsilon(1e-11));
    CHECK(r.ccdf == doctest::Approx(std::exp(c.log_ccdf[0])).epsilon(1e-11));
  }
  REQUIRE(worst.size() == 8);
  for (const auto& [set, w] : worst) {
    INFO(set, ": ", w.first, " ulp at ", w.second);
    CHECK(w.first <= bound);
  }
}

TEST_CASE("weighted_chi_square_cdf: equal weights are a chi-square variable") {
  const double weight[3] = {2.5, 2.5, 2.5}, df[3] = {1.0, 2.0, 4.5};
  for (const double q : {0.01, 3.0, 18.0, 90.0, 4000.0}) {
    const auto r = lm::weighted_chi_square_cdf(q, weight, df, 3);
    const auto g = lm::own::gamma_inc(3.75, q / 5.0);
    CHECK(r.log_cdf == doctest::Approx(g.log_p).epsilon(1e-14));
    CHECK(r.log_ccdf == doctest::Approx(g.log_q).epsilon(1e-14));
    // a weight away from the others by one part in 1e12 goes through the integral and stays close
    const double near[3] = {2.5, 2.5, 2.5 * (1.0 - 1e-12)};
    const auto s = lm::weighted_chi_square_cdf(q, near, df, 3);
    CHECK(s.log_cdf == doctest::Approx(g.log_p).epsilon(1e-9));
    CHECK(s.log_ccdf == doctest::Approx(g.log_q).epsilon(1e-9));
  }
}

TEST_CASE("weighted_chi_square_cdf: 100 equal weights, by the integral too") {
  int n = 0;
  for (const auto& c : bench::read_weighted_chi_square_cases(LAPLACE_REFERENCE_DIR)) {
    if (c.set != "equal") continue;
    ++n;
    REQUIRE(c.m() == 100);
    const auto g = lm::own::gamma_inc(50.0, 0.5 * c.q / c.weight[0]);
    const auto r = lm::weighted_chi_square_cdf(c.q, c.weight.data(), c.df.data(), 100);
    CHECK(r.log_cdf == doctest::Approx(g.log_p).epsilon(1e-14));
    CHECK(r.log_ccdf == doctest::Approx(g.log_q).epsilon(1e-14));
    // the function takes the incomplete gamma function for equal weights: here the integral that it skips
    using namespace lm::detail_weighted_chi_square;
    const double x = c.q / c.weight[0];
    const auto lower = contour_tail<false>(x, c.weight.data(), c.df.data(), 100, c.weight[0]);
    const auto upper = contour_tail<true>(x, c.weight.data(), c.df.data(), 100, c.weight[0]);
    CHECK((lower.converged && upper.converged));
    if (c.log_cdf[0] < -0.5) CHECK(lower.value == doctest::Approx(c.log_cdf[0]).epsilon(1e-13));
    if (c.log_ccdf[0] < -0.5) CHECK(upper.value == doctest::Approx(c.log_ccdf[0]).epsilon(1e-13));
  }
  CHECK(n > 10);
}

TEST_CASE("weighted_chi_square_cdf: special values and refused arguments") {
  const double inf = std::numeric_limits<double>::infinity(), nan = std::numeric_limits<double>::quiet_NaN();
  const double weight[2] = {1.0, 0.5}, df[2] = {1.0, 3.0};
  for (const double q : {0.0, -1.0, -inf}) {
    const auto r = lm::weighted_chi_square_cdf(q, weight, df, 2);
    CHECK((r.cdf == 0.0 && r.ccdf == 1.0 && r.log_cdf == -inf && r.log_ccdf == 0.0 && r.converged));
  }
  const auto r = lm::weighted_chi_square_cdf(inf, weight, df, 2);
  CHECK((r.cdf == 1.0 && r.ccdf == 0.0 && r.log_cdf == 0.0 && r.log_ccdf == -inf && r.converged));
  const auto refused = [](double q, std::vector<double> w, std::vector<double> d) {
    const auto v = lm::weighted_chi_square_cdf(q, w.data(), d.data(), static_cast<int>(w.size()));
    return std::isnan(v.cdf) && std::isnan(v.ccdf) && std::isnan(v.log_cdf) && std::isnan(v.log_ccdf) && !v.converged;
  };
  CHECK(refused(nan, {1.0}, {1.0}));
  CHECK(refused(1.0, {}, {}));
  for (const double bad : {0.0, -1.0, inf, nan}) {
    CHECK(refused(1.0, {1.0, bad}, {1.0, 1.0}));
    CHECK(refused(1.0, {1.0, 0.5}, {bad, 1.0}));
  }
  CHECK(refused(1.0, {1.0, 1e-300}, {1.0, 1.0}));
  CHECK(refused(1e-300, {1.0, 0.5}, {1.0, 1.0}));
  CHECK(refused(1e300, {1.0, 0.5}, {1.0, 1.0}));
}

TEST_CASE("weighted_chi_square_cdf: inside a kernel") {
  const int n = 64;
  Kokkos::View<double*, bench::Exec::memory_space> q("q", n), out("out", n);
  auto hq = Kokkos::create_mirror_view(q);
  for (int i = 0; i < n; ++i) hq(i) = 0.05 * (i + 1) * (i + 1);
  Kokkos::deep_copy(q, hq);
  weighted_chi_square_in_kernel(q, out);
  const auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);
  const double weight[3] = {1.0, 0.7, 0.1}, df[3] = {4.0, 1.0, 1.5};
  for (int i = 0; i < n; ++i)
    CHECK(h(i) == doctest::Approx(lm::weighted_chi_square_cdf(hq(i), weight, df, 3).log_ccdf).epsilon(1e-12));
}
