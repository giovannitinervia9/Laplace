// fit() with one random jump for the poisson law, against the likelihood in closed form.
#include "on_device.hpp"
#include "break_point_law_check.hpp"

#include <cmath>

using namespace break_point_exact;

TEST_CASE("fit: break-points with the law poisson, against the likelihood in closed form" * doctest::test_suite("slow") * doctest::skip(on_device)) {
  const auto draw = [](engine_test::rng& r, double eta) {
    const double limit = std::exp(-std::exp(eta));
    int y = 0;
    for (double p = r.unif(); p > limit; p *= r.unif()) ++y;
    return static_cast<double>(y);
  };
  const jump_data d = simulate_jumps(40, 10, 102, draw, 0.5, 1.0, 5.0, 1.0);
  const auto density = [](double y, double eta, double) { return y * eta - std::exp(eta) - std::lgamma(y + 1.0); };
  check_law("poisson", d, jump_model(laplace::model::named_distrib("poisson")), table_of(d), density, "");
}
