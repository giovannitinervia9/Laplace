// Gaussian copulas with components whose law is continuous with points of mass: references, total mass, a point at the
// upper end of the support, intervals that contain a point, records and draws.
#include "copula_unit_instances.hpp"

#include <laplace/distrib/beta.hpp>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace ld = laplace::distrib;

constexpr const char* file = "distrib_copula_mixed.csv";
using copula_unit_test::by_correlation;
using copula_unit_test::corr;
using copula_unit_test::gamma_point;
using copula_unit_test::gamma_two_points;
using copula_unit_test::gaussian_point;
using copula_unit_test::mixed_points;
using copula_unit_test::mixed_two;

const gamma_point at_0{.parent = {1.0, 1.0}, .atom_alr = {0.0}, .point = {0.0}};
const gamma_two_points at_0_3{.parent = {1.0, 1.0}, .atom_alr = {0.0, 0.0}, .point = {0.0, 3.0}};
const gaussian_point at_1{.parent = {0.0, 1.0}, .atom_alr = {0.0}, .point = {1.0}};

template <class Law, class... D>
Law law_of(std::vector<int> codes, const D&... protos) {
  const int d = static_cast<int>(codes.size());
  return Law(corr(d), codes.data(), d, protos...);
}

const mixed_two two_law = law_of<mixed_two>({0, 1}, ld::gaussian1_distrib{}, at_0);
const mixed_points points_law = law_of<mixed_points>({0, 1, 2}, at_0_3, at_1, ld::poisson_distrib{});
const ld::mv_censored_distrib<mixed_two> censored_law(law_of<mixed_two>({1, 0, 1}, ld::gaussian1_distrib{}, at_0));

// twice the errors measured with gcc
constexpr double bound_two[6] = {4, 6, 10, 170, 120, 110};
constexpr double bound_points[6] = {5, 18, 17, 80, 42, 250};
constexpr double bound_censored[6] = {2, 9, 12, 210, 42, 1600};

const double inf = std::numeric_limits<double>::infinity();
const double nan_ = std::numeric_limits<double>::quiet_NaN();

template <class Law>
double log_density(const Law& law, const std::vector<double>& y, const std::vector<double>& par, bool may_miss = false) {
  const ld::mv_unit_kernel<Law> k(law, may_miss);
  std::vector<double> w(static_cast<std::size_t>(k.scratch_size(0, 0)));
  return k.value(k.prepare(y.data(), par.data(), 0, 0, w.data()));
}

template <class Law>
std::vector<double> gradient(const Law& law, const std::vector<double>& y, const std::vector<double>& par) {
  const ld::mv_unit_kernel<Law> k(law);
  std::vector<double> w(static_cast<std::size_t>(k.scratch_size(1, 0))), g(par.size());
  k.d1(k.prepare(y.data(), par.data(), 1, 0, w.data()), g.data());
  return g;
}

double relative(double a, double b) { return std::fabs(a - b) / std::fmax(1.0, std::fabs(b)); }

}  // namespace

TEST_CASE("copula unit mixed: reference against mpmath") {
  copula_unit_test::check_copula_cases(two_law, "mixed_two", "cov", bound_two, file, true);
  copula_unit_test::check_copula_cases(points_law, "mixed_points", "cov", bound_points, file, true);
  copula_unit_test::check_copula_cases(censored_law, "mixed_censored", "cov", bound_censored, file);
}

TEST_CASE("copula unit mixed: the densities integrate to the masses") {
  using law_type = by_correlation<ld::gaussian1_distrib, gaussian_point>;
  const law_type law = law_of<law_type>({0, 1}, ld::gaussian1_distrib{}, at_1);
  const std::vector<double> par{0.3, 1.2, -0.4, 0.9, -0.8, 0.6};
  // sums on a grid of the first component; of the second, the midpoint rule on each side of the point, where the density jumps
  double at = 0.0, away = 0.0;
  for (int i = -60; i <= 60; ++i) {
    const double y0 = 0.3 + 0.2 * i;
    at += 0.2 * std::exp(log_density(law, {y0, 1.0}, par));
    for (int j = 0; j < 450; ++j)
      for (const double side : {-0.02, 0.02}) away += 0.2 * 0.02 * std::exp(log_density(law, {y0, 1.0 + side * (j + 0.5)}, par));
  }
  CHECK(relative(at, 1.0 / (1.0 + std::exp(0.8))) <= 1e-13);
  CHECK(relative(away, 1.0 / (1.0 + std::exp(-0.8))) <= 1e-5);
}

// 1 - Y of a beta law with mean mu is a beta law with mean 1 - mu, and its score changes sign
TEST_CASE("copula unit mixed: a point at the upper end of the support") {
  using beta_ends = ld::atom_mixture_distrib<ld::beta_distrib, ld::adjusted, ld::adjusted>;
  using law_type = by_correlation<ld::gaussian1_distrib, beta_ends>;
  const beta_ends ends{.parent = {0.5, 1.0}, .atom_alr = {0.0, 0.0}, .point = {0.0, 1.0}};
  const law_type law = law_of<law_type>({0, 1}, ld::gaussian1_distrib{}, ends);
  const std::vector<double> par{0.2, 1.1, 0.3, 4.0, -1.0, -2.0, 0.7}, other{0.2, 1.1, 0.7, 4.0, -2.0, -1.0, -0.7};
  for (const double y : {1.0, 0.0, 0.25}) {
    CAPTURE(y);
    const double v = log_density(law, {0.9, y}, par);
    CHECK(std::isfinite(v));
    CHECK(relative(v, log_density(law, {0.9, 1.0 - y}, other)) <= 1e-13);
    const std::vector<double> g = gradient(law, {0.9, y}, par), h = gradient(law, {0.9, 1.0 - y}, other);
    const int from[7] = {0, 1, 2, 3, 5, 4, 6};
    const double sign[7] = {1, 1, -1, 1, 1, 1, -1};
    for (int p = 0; p < 7; ++p) CHECK(relative(g[p], sign[p] * h[from[p]]) <= 1e-12);
  }
  // alone, the component has the mass of its point
  CHECK(std::fabs(log_density(law, {nan_, 1.0}, par, true) + 2.0 + std::log1p(std::exp(-1.0) + std::exp(-2.0))) <= 1e-13);
}

TEST_CASE("copula unit mixed: an interval contains its ends") {
  using law_type = by_correlation<ld::gaussian1_distrib, gaussian_point>;
  const ld::mv_censored_distrib<law_type> law(law_of<law_type>({0, 1}, ld::gaussian1_distrib{}, at_1));
  const std::vector<double> par{0.3, 1.2, -0.4, 0.9, -0.8, 0.6};
  const auto p = [&](double a, double b) { return std::exp(log_density(law, {0.5, a, 0.5, b}, par)); };
  const double before = std::nextafter(1.0, 0.0), after = std::nextafter(1.0, 2.0);
  CHECK(relative(p(1.0, 2.0) - p(after, 2.0), p(1.0, 1.0)) <= 1e-13);
  CHECK(relative(p(0.0, 1.0) - p(0.0, before), p(1.0, 1.0)) <= 1e-13);
  CHECK(relative(p(1.0, inf) + p(-inf, before), std::exp(ld::gaussian1_distrib{0.3, 1.2}.logpdf(0.5))) <= 1e-13);

  // an interval from the lower end of the support, which has mass
  const ld::mv_censored_distrib<mixed_two> zero(two_law);
  const std::vector<double> q{0.3, 1.2, 2.0, 0.5, -1.0, 0.6};
  CHECK(log_density(zero, {0.5, 0.0, 0.5, 2.0}, q) == log_density(zero, {0.5, -inf, 0.5, 2.0}, q));
  CHECK(log_density(zero, {0.5, -1.0, 0.5, 0.0}, q) == log_density(two_law, {0.5, 0.0}, q));
  CHECK(log_density(zero, {0.5, -2.0, 0.5, -1.0}, q) == -inf);
  CHECK(log_density(two_law, {0.5, -1.0}, q) == -inf);
}

TEST_CASE("copula unit mixed: the records, by the values at a point") {
  using code = ld::detail_mv_unit::component_code;
  CHECK(two_law.component_state(1, 0.0, 0.0) == code::censored);
  CHECK(two_law.component_state(1, 0.7, 0.7) == code::observed);
  CHECK(points_law.component_state(0, 3.0, 3.0) == code::censored);
  CHECK(two_law.component_state(1, 0.0, inf) == code::missing);
  CHECK(two_law.component_state(1, 0.5, inf) == code::censored);
  CHECK(two_law.component_state(1, -2.0, -1.0) == code::impossible);

  const mixed_two four = law_of<mixed_two>({1, 1, 1, 1}, ld::gaussian1_distrib{}, at_0);
  const std::vector<double> three{0.0, 0.0, 0.0, 1.0}, all{0.0, 0.0, 0.0, 0.0};
  CHECK_NOTHROW(four.check_records(1, 4, three.data(), nullptr));
  CHECK_THROWS_AS(four.check_records(1, 4, all.data(), nullptr), std::invalid_argument);
}

TEST_CASE("copula unit mixed: draws and the start") {
  const std::vector<double> par{0.3, 1.2, 2.0, 0.5, -1.0, 0.6};
  constexpr int n = 40000;
  std::vector<double> y(2 * n), w(static_cast<std::size_t>(two_law.rng_scratch_size()));
  double zeros = 0.0, both = 0.0, mean = 0.0;
  for (int i = 0; i < n; ++i) {
    two_law.rng(par.data(), 11, static_cast<std::uint64_t>(i), &y[2 * i], w.data());
    zeros += y[2 * i + 1] == 0.0;
    both += y[2 * i + 1] == 0.0 && y[2 * i] < 0.3;
    mean += y[2 * i + 1];
  }
  const double mass = 1.0 / (1.0 + std::exp(1.0));
  double joint = 0.0;  // P(Y_0 < 0.3, Y_1 = 0), by the midpoint rule
  for (int i = 0; i < 4000; ++i) joint += 0.003 * std::exp(log_density(two_law, {0.3 - 0.003 * (i + 0.5), 0.0}, par));
  CHECK(std::fabs(zeros / n - mass) < 5.0 * std::sqrt(mass * (1.0 - mass) / n));
  CHECK(std::fabs(both / n - joint) < 5.0 * std::sqrt(joint * (1.0 - joint) / n));
  CHECK(std::fabs(mean / n - 2.0 * (1.0 - mass)) < 5.0 * std::sqrt(4.0 / n));

  std::vector<double> start(6);
  two_law.start_value(y.data(), n, start.data());
  CHECK(std::fabs(start[4] + 1.0) < 0.1);
  CHECK(std::fabs(start[2] - 2.0) < 0.1);
}
