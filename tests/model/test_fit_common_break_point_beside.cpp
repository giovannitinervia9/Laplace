// fit() with a break-point at a place common to all the rows beside a smooth, an effect of a grouping and a lasso, and in
// the equation of a scale: against the ordinary fit of the same model with the columns at the estimated place given as data.
#include "common_break_point_data.hpp"

using namespace common_break_point_test;

namespace {

struct beside_data {
  numbers y, z, x;
  lm::data_table table;
  beside_data() {
    constexpr int groups = 12, rows = 10;
    et::rng r(53);
    numbers wide;
    std::vector<int> group;
    labels names;
    for (int g = 0; g < groups; ++g) {
      names.push_back("g" + std::to_string(g + 1));
      const double level = 0.6 * r.norm();
      for (int j = 0; j < rows; ++j) {
        z.push_back(10.0 * r.unif()), x.push_back(r.unif()), group.push_back(g);
        for (int k = 0; k < 2; ++k) wide.push_back(r.norm());
        (void)r.norm();  // these draws put the place between two values of z
        y.push_back(1.0 + level + 0.3 * z.back() + 0.9 * std::max(z.back() - 4.6, 0.0) + std::sin(6.0 * x.back()) +
                    0.7 * wide[wide.size() - 2] + 0.4 * r.norm());
      }
    }
    table.add_column("y", y), table.add_column("z", z), table.add_column("x", x);
    table.add_factor("g", std::move(group), names);
    table.add_matrix("X", std::move(wide), groups * rows, 2, lm::matrix_order::row_major);
  }
};

// `with` and the break-point, against `with` and its two columns at the place of the fit
void check_beside(const std::string& name, const std::function<lm::term_sum()>& with, double bound) {
  CAPTURE(name);
  const beside_data d;
  // at the ordinary tolerances the two fits stop 1e-5 apart, relative to a standard error
  const lm::fit_options o{.inner_tolerance = 1e-12, .outer_tolerance = 1e-10};
  const lm::fitted_model f = lm::fit(model_of(with() + lm::linear_term("z") + breaks()), d.table, o);
  CAPTURE(f.certificate().reason);
  CHECK(f.certificate().state == lm::certificate_state::converged);
  const double place = f.break_point_table().numbers("position")[0], change = coefficient(f, "mu.change[1]", "intercept");
  lm::data_table t = d.table;
  REQUIRE(std::ranges::find(d.z, place) == d.z.end());  // on a value the working column has a share of its rows
  numbers working = after(d.z, place);
  for (double& v : working) v *= -change;
  t.add_column("beyond", beyond(d.z, place)), t.add_column("working", working);
  const lm::fitted_model known = lm::fit(model_of(with() + lm::linear_term({"z", "beyond", "working"})), t, o);
  check_close(name + ": criterion", f.criterion().value, known.criterion().value, bound);
  check_close(name + ": change", change, coefficient(known, "mu", "beyond"), 10.0 * bound);
  check_close(name + ": step", coefficient(known, "mu", "working"), 0.0, 10.0 * bound);
  check_close(name + ": error of the place", f.break_point_table().numbers("standard_error")[0],
              coefficient(known, "mu", "working", "standard_error"), 10.0 * bound);
}

}  // namespace

TEST_CASE("fit, common break-points: beside a random intercept") {
  check_beside("random intercept", [] { return one() + lm::random_term("g"); }, 1e-6);
}

TEST_CASE("fit, common break-points: predictions for a level that the fit does not have") {
  const beside_data d;
  const lm::fitted_model f = lm::fit(model_of(one() + lm::random_term("g") + lm::linear_term("z") + breaks()), d.table);
  lm::data_table t;
  t.add_column("z", numbers{2.0, 8.0, 8.0}), t.add_factor("g", std::vector<int>{0, 0, 1}, labels{"new", "g1"});
  const lm::result_table there = f.predict(t, {.new_levels = lm::new_level_rule::at_zero});
  const lm::result_table average = f.predict(t, {.effects = lm::effect_reading::at_zero});
  for (std::size_t i = 0; i < 2; ++i) check_close("new level", there.numbers("mu")[i], average.numbers("mu")[i], 1e-14);
  CHECK(there.numbers("mu")[2] != average.numbers("mu")[2]);
}

TEST_CASE("fit, common break-points: beside a smooth") {
  check_beside("smooth", [] { return one() + lm::smooth_term("x", {.dimension = 8}); }, 1e-6);
}

TEST_CASE("fit, common break-points: beside a lasso") {
  check_beside("lasso", [] { return one() + lm::penalized_term("X", lm::lasso_law({.lambda = lm::hold_value(5.0)})); }, 1e-6);
}

TEST_CASE("fit, common break-points: in the equation of a scale") {
  et::rng r(19);
  numbers y, z;
  for (int i = 0; i < 200; ++i) {
    z.push_back(10.0 * (i + r.unif()) / 200.0);
    y.push_back(2.0 + std::exp(z.back() > 6.0 ? 0.7 : -0.6) * r.norm());
  }
  lm::data_table t;
  t.add_column("y", y), t.add_column("z", z);
  lm::model_description m = model_of(one());
  m.parameter("sigma") = one() + breaks(lm::jump_change);
  const lm::fitted_model f = lm::fit(m, t, likelihood_options());
  CAPTURE(f.certificate().reason);
  CHECK(f.certificate().state == lm::certificate_state::converged);
  const numbers v = distinct(z);
  // the fit with the step at a value of the column, as data
  const auto value_at = [&](double place) {
    lm::data_table with = t;
    with.add_column("step", after(z, place));
    lm::model_description known = model_of(one());
    known.parameter("sigma") = one() + lm::linear_term("step");
    return lm::fit(known, with, likelihood_options()).criterion().value;
  };
  const double lower = f.break_point_table().numbers("between_lower")[0];
  check_close("scale: value", f.criterion().value, value_at(lower), 1e-9);
  const auto at = std::ranges::find(v, lower) - v.begin();
  REQUIRE(at >= 10);
  REQUIRE(at + 10 < std::ssize(v));
  for (const std::ptrdiff_t k : {-10, -3, -2, -1, 1, 2, 3, 10}) {
    CAPTURE(k);
    CHECK(value_at(v[static_cast<std::size_t>(at + k)]) >= f.criterion().value - 1e-9 * std::fabs(f.criterion().value));
  }
}
