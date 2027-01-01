// fit() with one random jump for the gaussian1 law, against the likelihood in closed form.
#include "on_device.hpp"
#include "break_point_law_check.hpp"

#include <cmath>

using namespace break_point_exact;

TEST_CASE("fit: break-points with the law gaussian1, against the likelihood in closed form" * doctest::skip(on_device)) {
  const auto draw = [](engine_test::rng& r, double eta) { return eta + 0.6 * r.norm(); };
  const jump_data d = simulate_jumps(40, 10, 101, draw, 1.0, 1.5, 5.0, 1.0);
  const auto density = [](double y, double eta, double other) {
    const double sigma = std::exp(other);
    const double z = (y - eta) / sigma;
    return -other - 0.5 * std::log(2.0 * std::acos(-1.0)) - 0.5 * z * z;
  };
  check_law("gaussian1", d, jump_model(laplace::model::named_distrib("gaussian1")), table_of(d), density, "sigma");
}
