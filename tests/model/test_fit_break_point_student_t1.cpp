// fit() with one random jump for the student_t1 law, against the likelihood in closed form.
#include "on_device.hpp"
#include "break_point_law_check.hpp"

#include <cmath>

using namespace break_point_exact;

TEST_CASE("fit: break-points with the law student_t1, against the likelihood in closed form" * doctest::test_suite("slow") * doctest::skip(on_device)) {
  const auto draw = [](engine_test::rng& r, double eta) {
    return eta + 0.6 * r.norm() / std::sqrt(2.0 * r.gamma(2.5) / 5.0);
  };
  const jump_data d = simulate_jumps(40, 10, 104, draw, 1.0, 2.0, 5.0, 1.0);
  const auto density = [](double y, double eta, double other) {
    const double sigma = std::exp(other);
    const double z = (y - eta) / sigma;
    return std::lgamma(3.0) - std::lgamma(2.5) - 0.5 * std::log(5.0 * std::acos(-1.0)) - other -
           3.0 * std::log1p(z * z / 5.0);
  };
  check_law("student_t1", d, jump_model(laplace::model::named_distrib("student_t1").hold("nu", 5.0)), table_of(d), density,
            "sigma");
}
