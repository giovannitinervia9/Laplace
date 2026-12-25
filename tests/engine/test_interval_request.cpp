// The four statistics of an interval (interval_statistic_value) against values from the definition by mpmath: ten group
// means with a common mean and a standard deviation of the effects, on both sides of the inflection of its profile.
#include <laplace/engine/interval_request.hpp>
#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>

namespace {
namespace le = laplace::engine;
using state = le::interval_statistic_state;

constexpr double infinite = std::numeric_limits<double>::infinity();
constexpr double not_a_number = std::numeric_limits<double>::quiet_NaN();
constexpr double known = 0.2, deviations = 3.5, groups = 10.0;  // variance of a mean, sum of squares, number; mean 1

// The numbers of the fit restricted to x = log s (quantity 0) or to the mean (quantity 1) equal to b.
le::restricted_fit_values restricted_at(int quantity, double b) {
  const double mean = quantity == 0 ? 1.0 : b;
  const double squares = deviations + groups * (mean - 1.0) * (mean - 1.0);  // around `mean`
  const double effects = quantity == 0 ? std::exp(2.0 * b) : squares / groups - known;  // s^2
  const double v = known + effects, dv = 2.0 * effects;                                 // dv = dv/dx, d2v/dx2 = 2 dv
  const double in_v = 0.5 * (groups / v - squares / (v * v)), in_vv = 0.5 * (2.0 * squares / (v * v * v) - groups / (v * v));
  const double g_mean = groups * (mean - 1.0) / v, g_x = in_v * dv;
  const double h_mean = groups / v, h_cross = -groups * (mean - 1.0) / (v * v) * dv, h_x = in_vv * dv * dv + 2.0 * in_v * dv;
  const double determinant = h_mean * h_x - h_cross * h_cross;
  const double two_pi = 6.283185307179586;
  return {.value = 0.5 * (groups * std::log(two_pi * v) + squares / v),
          .slope = quantity == 0 ? g_x : g_mean,
          .variance = (quantity == 0 ? h_mean : h_x) / determinant};
}
}  // namespace

TEST_CASE("interval statistics: the four against the definition, across the inflection of a profile") {
  std::ifstream in(std::string(LAPLACE_REFERENCE_DIR) + "/engine_interval_statistics.csv");
  REQUIRE(in.good());
  const std::array<double, 2> estimate{0.5 * std::log(deviations / groups - known), 1.0};
  const std::array<le::interval_statistic, 4> kinds{le::wald_statistic{}, le::lrt_statistic{}, le::score_statistic{},
                                                    le::gradient_statistic{}};
  std::string line, field;
  std::getline(in, line);
  int rows = 0, beyond = 0;
  double worst = 0.0;
  while (std::getline(in, line)) {
    std::stringstream s(line);
    const auto next = [&] { return std::getline(s, field, ',') ? std::strtod(field.c_str(), nullptr) : not_a_number; };
    const int quantity = static_cast<int>(next());
    const double b = next();
    const auto at = static_cast<std::size_t>(quantity);
    const le::restricted_fit_values fit = restricted_at(quantity, estimate[at]), held = restricted_at(quantity, b);
    for (const le::interval_statistic& kind : kinds) {
      const double expected = next();
      const auto [t, how] = le::interval_statistic_value(kind, b - estimate[at], fit, held);
      CAPTURE(line);
      CAPTURE(kind.index());
      if (std::isinf(expected)) {
        CHECK(held.variance < 0.0);
        CHECK(t == infinite);
        CHECK(how == state::not_convex);
        ++beyond;
      } else {
        CHECK(how == state::computed);
        CHECK(std::abs(t - expected) <= 1e-13 * expected);
        worst = std::max(worst, std::abs(t - expected) / expected);
      }
    }
    ++rows;
  }
  CHECK(rows == 12);
  CHECK(beyond == 5);
  MESSAGE("largest relative error ", worst);
}

TEST_CASE("interval statistics: never negative, and not a number only where the numbers are not") {
  const le::restricted_fit_values fit{.value = 3.0, .slope = 0.0, .variance = 0.5};
  const auto at = [&](const le::interval_statistic& kind, double distance, const le::restricted_fit_values& held) {
    return le::interval_statistic_value(kind, distance, fit, held).value;
  };
  CHECK(at(le::score_statistic{}, 1.0, {4.0, 0.3, infinite}) == infinite);
  CHECK(at(le::score_statistic{}, 1.0, {4.0, 0.0, infinite}) == infinite);
  CHECK(at(le::score_statistic{}, 1.0, {4.0, 0.3, 0.0}) == infinite);
  // a statistic too large for a double is infinite too, and its state tells it from a curvature that is not positive
  const auto large = le::interval_statistic_value(le::score_statistic{}, 1.0, fit, {4.0, 1e200, 1.0});
  CHECK(large.value == infinite);
  CHECK(large.state == state::computed);
  CHECK(le::interval_statistic_value(le::lrt_statistic{}, 1.0, fit, {4.0, 0.3, -1.0}).state == state::computed);
  CHECK(std::isnan(at(le::score_statistic{}, 1.0, {4.0, 0.3, not_a_number})));
  CHECK(at(le::lrt_statistic{}, 1.0, {2.9, 0.3, 1.0}) == 0.0);
  CHECK(std::isnan(at(le::lrt_statistic{}, 1.0, {not_a_number, 0.3, 1.0})));
  CHECK(at(le::gradient_statistic{}, 1.0, {4.0, -0.3, 1.0}) == 0.0);
  CHECK(at(le::gradient_statistic{}, -2.0, {4.0, -0.3, 1.0}) == 0.6);
  CHECK(le::interval_statistic_value(le::wald_statistic{}, 2.0, fit).value == 8.0);
  CHECK(std::isnan(le::interval_statistic_value(le::wald_statistic{}, 2.0, {3.0, 0.0, -0.5}).value));
  const le::interval_request request;
  CHECK(std::holds_alternative<le::wald_statistic>(request.statistic));
  CHECK(std::get<le::wald_statistic>(request.statistic).covariance == le::covariance_kind::conditional);
  CHECK(std::get<le::wald_statistic>(request.statistic).reference == le::wald_reference::chi_squared);
  CHECK(request.level == 0.95);
}
