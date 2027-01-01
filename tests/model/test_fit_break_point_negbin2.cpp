// fit() with one random jump for the negbin2 law, against the likelihood in closed form.
#include "on_device.hpp"
#include "break_point_law_check.hpp"

#include <cmath>

using namespace break_point_exact;

TEST_CASE("fit: break-points with the law negbin2, against the likelihood in closed form" * doctest::test_suite("slow") * doctest::skip(on_device)) {
  const auto draw = [](engine_test::rng& r, double eta) {
    const double rate = r.gamma(3.0) * std::exp(eta) / 3.0;
    int y = 0;
    for (double t = -std::log(r.unif()); t < rate; t -= std::log(r.unif())) ++y;
    return static_cast<double>(y);
  };
  const jump_data d = simulate_jumps(40, 10, 105, draw, 1.0, 1.0, 5.0, 1.0);
  const auto density = [](double y, double eta, double other) {
    const double mu = std::exp(eta), theta = std::exp(other);
    const double log_sum = std::log(theta + mu);
    return std::lgamma(y + theta) - std::lgamma(theta) - std::lgamma(y + 1.0) + theta * (other - log_sum) +
           y * (eta - log_sum);
  };
  check_law("negbin2", d, jump_model(laplace::model::named_distrib("negbin2")), table_of(d), density, "theta");
}
