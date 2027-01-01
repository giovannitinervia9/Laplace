// fit() with one random jump for the gamma1 law, against the likelihood in closed form.
#include "on_device.hpp"
#include "break_point_law_check.hpp"

#include <cmath>

using namespace break_point_exact;

TEST_CASE("fit: break-points with the law gamma1, against the likelihood in closed form" * doctest::test_suite("slow") * doctest::skip(on_device)) {
  const auto draw = [](engine_test::rng& r, double eta) { return r.gamma(5.0) * std::exp(eta) * 0.2; };
  const jump_data d = simulate_jumps(40, 10, 103, draw, 0.5, 0.8, 5.0, 1.0);
  const auto density = [](double y, double eta, double other) {
    const double k = std::exp(-other);
    return k * (-other) - std::lgamma(k) + (k - 1.0) * std::log(y) - k * eta - k * y * std::exp(-eta);
  };
  check_law("gamma1", d, jump_model(laplace::model::named_distrib("gamma1")), table_of(d), density, "phi");
}
