// Boundary tests of random effects with a positive law when every group has the same effect.
#include "positive_effects_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

using namespace positive_effects_test;

namespace {

struct constant_effect_data {
  numbers y, x, z;
  std::vector<int> g;
  labels groups;
  lm::data_table table;

  explicit constant_effect_data(int seed = 3) {
    et::rng r(7000 + seed);
    for (int k = 0; k < 40; ++k) {
      groups.push_back("g" + std::to_string(k));
      (void)r.unif();
      (void)r.unif();
      const double u = 3.0;
      for (int m = 0; m < 8; ++m) {
        const double xi = 2.0 * r.unif() - 1.0;
        const double zi = r.unif();
        x.push_back(xi);
        z.push_back(zi);
        g.push_back(k);
        y.push_back(1.0 + 0.5 * xi + u + 0.5 * r.norm());
      }
    }
    table.add_column("y", y);
    table.add_column("x", x);
    table.add_column("z", z);
    table.add_factor("g", g, groups);
  }

  constant_effect_data(const constant_effect_data&) = delete;
  constant_effect_data& operator=(const constant_effect_data&) = delete;
};

bool has_event(const lm::fitted_model& f, const std::string& name) {
  const auto& events = f.certificate().events;
  return std::ranges::any_of(events, [&](const auto& ev) { return ev.name == name; });
}

void check_mean_without_estimate(const lm::fitted_model& f, const std::string& first_hyper, const std::string& second_hyper) {
  REQUIRE(f.certificate().state == lm::certificate_state::boundary);
  CHECK(has_event(f, "mean_without_estimate"));

  const auto& h = f.hyper_table();
  for (const std::string& name : {first_hyper, second_hyper}) {
    const std::size_t row = row_of(h, {{"name", name}});
    CHECK(h.text("state")[row] == "boundary");
    CHECK(std::isnan(h.numbers("free_standard_error")[row]));
  }

  const auto& c = f.coefficient_table();
  const std::size_t intercept_row = row_of(c, {{"equation", "mu"}, {"label", "intercept"}});
  CHECK(c.text("state")[intercept_row] == "to_minus_infinity");
  CHECK(std::isfinite(coefficient(f, "mu", "x", "standard_error")));
}

}  // namespace

TEST_CASE("limits: gamma1 reaches the boundary without an estimate of the mean") {
  const constant_effect_data d;
  for (const bool ml : {true, false}) {
    const lm::fitted_model f = lm::fit(bare("gamma1", false, ml), d.table);
    CAPTURE(ml);
    check_mean_without_estimate(f, "mu", "phi");
  }
}

TEST_CASE("limits: exponential reaches the boundary with an estimated intercept") {
  const constant_effect_data d;
  for (const bool ml : {true, false}) {
    const lm::fitted_model f = lm::fit(bare("exponential", false, ml), d.table);
    CAPTURE(ml);
    REQUIRE(f.certificate().state == lm::certificate_state::boundary);
    CHECK(!has_event(f, "mean_without_estimate"));

    const auto& c = f.coefficient_table();
    const std::size_t row = row_of(c, {{"equation", "mu"}, {"label", "intercept"}});
    CHECK(c.text("state")[row] == "estimated");
    CHECK(std::isfinite(c.numbers("standard_error")[row]));
    CHECK(std::fabs(c.numbers("estimate")[row] - 4.0) <= 0.2);
  }
}

TEST_CASE("limits: weibull reaches the boundary without an estimate of the mean") {
  const constant_effect_data d;
  const lm::fitted_model f = lm::fit(bare("weibull", false, false), d.table);
  check_mean_without_estimate(f, "m", "sigma");
}

// The criterion falls so slowly as the mean grows that its derivatives are rounding before the tolerance is reached: with one
// thread the first search of most of these samples stalls.
TEST_CASE("limits: weibull reaches the boundary where the search over the mean stalls") {
  for (const int seed : {2, 4, 7, 10, 14}) {
    CAPTURE(seed);
    const constant_effect_data d(seed);
    const lm::fitted_model f = lm::fit(bare("weibull", false, false), d.table);
    check_mean_without_estimate(f, "m", "sigma");
  }
}

TEST_CASE("limits: gamma1 with held mean has no mean_without_estimate event") {
  const constant_effect_data d;
  lm::model_description m = with_response(false);
  m.parameter("mu") = constant(false) + slope_of_x(false) + effect(lm::named_distrib("gamma1").hold("mu", 1.0), false);
  const lm::fitted_model f = lm::fit(m, d.table);

  const auto& h = f.hyper_table();
  const std::size_t row = row_of(h, {{"name", "mu"}});
  CHECK(h.text("state")[row] == "held");
  CHECK(!has_event(f, "mean_without_estimate"));
}
