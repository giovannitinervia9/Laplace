// fit() with one random jump for the bernoulli law, against the likelihood in closed form.
#include "on_device.hpp"
#include "break_point_law_check.hpp"

#include <cmath>

using namespace break_point_exact;

TEST_CASE("fit: break-points with the law bernoulli, against the likelihood in closed form" * doctest::test_suite("slow") * doctest::skip(on_device)) {
  const auto draw = [](engine_test::rng& r, double eta) {
    return r.unif() < 1.0 / (1.0 + std::exp(-eta)) ? 1.0 : 0.0;
  };
  const jump_data d = simulate_jumps(80, 14, 107, draw, -1.5, 3.0, 5.0, 1.0);
  const auto density = [](double y, double eta, double) {
    const double log1p_exp = eta > 0.0 ? eta + std::log1p(std::exp(-eta)) : std::log1p(std::exp(eta));
    return y * eta - log1p_exp;
  };
  check_law("bernoulli", d, jump_model(laplace::model::named_distrib("bernoulli")), table_of(d), density, "");
}
