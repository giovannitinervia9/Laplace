// fit() with one random jump for the binomial law, against the likelihood in closed form.
#include "on_device.hpp"
#include "break_point_law_check.hpp"

#include <cmath>

using namespace break_point_exact;

TEST_CASE("fit: break-points with the law binomial, against the likelihood in closed form" * doctest::test_suite("slow") * doctest::skip(on_device)) {
  const auto draw = [](engine_test::rng& r, double eta) {
    const double p = 1.0 / (1.0 + std::exp(-eta));
    int y = 0;
    for (int k = 0; k < 8; ++k)
      if (r.unif() < p) ++y;
    return static_cast<double>(y);
  };
  const jump_data d = simulate_jumps(40, 10, 106, draw, -0.8, 1.6, 5.0, 1.0);
  laplace::model::model_description m = jump_model(laplace::model::named_distrib("binomial"));
  m.response("y", laplace::model::named_distrib("binomial")).field("size", "size");
  laplace::model::data_table t = table_of(d);
  t.add_column("size", numbers(d.y.size(), 8.0));
  const auto density = [](double y, double eta, double) {
    const double log1p_exp = eta > 0.0 ? eta + std::log1p(std::exp(-eta)) : std::log1p(std::exp(eta));
    return std::lgamma(9.0) - std::lgamma(y + 1.0) - std::lgamma(9.0 - y) + y * eta - 8.0 * log1p_exp;
  };
  check_law("binomial", d, m, t, density, "");
}
