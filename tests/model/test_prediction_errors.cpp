// The standard errors of predict(): with effects, smooths and coefficients on the criterion, against differences.
#include "description_models.hpp"
#include "prediction_error_reference.hpp"

using namespace prediction_error_test;

namespace {

const lm::fit_options tight{.inner_tolerance = 1e-12, .outer_tolerance = 1e-12};

struct grouped_data {
  lm::data_table table, at;
  grouped_data() {
    et::rng r(8);
    numbers y, x;
    std::vector<int> g;
    const numbers level{0.9, -0.4, 0.2, -1.1, 0.8, -0.3}, slope{-1.2, 0.3, 1.5, -0.2, 0.9, -1.4};
    for (int i = 0; i < 180; ++i) {
      g.push_back(i % 6), x.push_back(r.unif());
      const auto k = static_cast<std::size_t>(g.back());
      y.push_back(2.0 + x.back() + level[k] + slope[k] * x.back() + 0.4 * std::exp(0.6 * x.back()) * r.norm());
    }
    table.add_column("y", std::move(y));
    table.add_column("x", std::move(x));
    table.add_factor("g", std::move(g), {"a", "b", "c", "d", "e", "f"});
    at.add_column("x", numbers{0.1, 0.8, 1.4});
    at.add_factor("g", std::vector<int>{2, 0, 1}, {"b", "nobody", "f"});
  }
};
lm::model_description grouped(lm::coordinate_role role = lm::integrated) {
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term().role(role) + lm::linear_term("x") + lm::random_term("g", {"1", "x"});
  m.parameter("sigma") = lm::intercept_term() + lm::linear_term("x");
  return m;
}

}  // namespace

TEST_CASE("prediction errors: effects of a grouping, read or at zero") {
  const grouped_data d;
  for (const auto role : {lm::integrated, lm::on_criterion}) {
    const lm::fitted_model f = lm::fit(grouped(role), d.table, tight);
    REQUIRE(f.certificate().state == lm::certificate_state::converged);
    for (const auto kind : {joint, conditional}) {
      const std::string what = std::string(role == lm::integrated ? "integrated" : "on the criterion") +
                               (kind == joint ? ", joint" : ", conditional");
      check_errors(what, f, d.table, {.quantities = both}, kind, 1e-9);
      const auto zero = check_errors(what + ", at zero", f, d.at, {.quantities = both, .effects = lm::effect_reading::at_zero},
                                     kind, 1e-9);
      // a level that the fit does not have reads no effect
      const auto fresh = f.predict(d.at, {.quantities = both, .new_levels = lm::new_level_rule::at_zero, .covariance = kind});
      CHECK(fresh.numbers("mu.standard_error")[2] == zero.numbers("mu.standard_error")[2]);
      CHECK(fresh.numbers("mu.standard_error")[0] != zero.numbers("mu.standard_error")[0]);
    }
  }
}

TEST_CASE("prediction errors: the default kind, a dropped row, and a table without rows") {
  const grouped_data d;
  const lm::fitted_model f = lm::fit(grouped(), d.table, tight);
  const lm::result_table t = f.predict(d.table, {.standard_errors = true});
  CHECK(t.columns() == f.predict(d.table, {.covariance = joint}).columns());
  CHECK(t.numbers("mu.standard_error")[0] > f.predict(d.table, {.covariance = conditional}).numbers("mu.standard_error")[0]);

  lm::data_table gap;
  gap.add_column("x", numbers{0.2, std::nan(""), 0.4});
  gap.add_factor("g", std::vector<int>{0, 0, 1}, {"a", "b"});
  const lm::result_table dropped = f.predict(gap, {.missing = lm::missing_rule::drop_rows, .standard_errors = true});
  CHECK(std::isnan(dropped.numbers("mu.standard_error")[1]));
  CHECK(dropped.numbers("mu.standard_error")[2] > 0.0);
  lm::data_table empty;
  empty.add_column("x", numbers{std::nan("")});
  empty.add_factor("g", std::vector<int>{0}, {"a"});
  const lm::result_table none = f.predict(empty, {.missing = lm::missing_rule::drop_rows, .standard_errors = true});
  CHECK(none.columns().size() == t.columns().size());
  CHECK(std::isnan(none.numbers("sigma.standard_error")[0]));
}

TEST_CASE("prediction errors: smooths, and a constant on the criterion that shares a part with a curve") {
  et::rng r(16);
  numbers y, x;
  for (int i = 0; i < 100; ++i) {
    x.push_back(10.0 * r.unif());
    y.push_back(std::exp(0.5 + std::sin(x.back()) + 0.3 * r.norm()));
  }
  lm::data_table t;
  t.add_column("accel", y);
  t.add_column("times", x);
  const lm::fitted_model f = lm::fit(model_description_test::additive(), t, tight);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  lm::data_table at;
  at.add_column("times", numbers{1.0, 5.5, 9.0});
  for (const auto kind : {joint, conditional})
    check_errors(kind == joint ? "smooth, joint" : "smooth, conditional", f, at, {.quantities = both}, kind, 1e-9);
  // the predictor of the row has the error of the constant and the curve together
  const lm::result_table links = f.predict(at, {.quantities = {lm::predicted_link_values()}, .covariance = joint});
  CHECK(links.numbers("link(mu).standard_error")[0] > 0.0);

  lm::model_description m;
  m.response("accel", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term().role(lm::on_criterion) + lm::smooth_term("times", {.dimension = 8});
  const lm::fitted_model g = lm::fit(m, t, tight);
  REQUIRE(g.certificate().state == lm::certificate_state::converged);
  // term_table() has no conditional error for the curve alone; the predictor reads the constant too, and has one
  for (const auto kind : {joint, conditional})
    check_errors(kind == joint ? "the constant on the criterion, joint" : "the constant on the criterion, conditional", g, at,
                 {.quantities = both}, kind, 1e-9);
  const auto mu = [&](lm::covariance_kind kind) { return g.predict(at, {.covariance = kind}).numbers("mu.standard_error"); };
  CHECK(mu(conditional) == mu(joint));
}

TEST_CASE("prediction errors: a fit that has not converged has none, and says so") {
  const grouped_data d;
  const lm::fitted_model f = lm::fit(grouped(), d.table, {.outer_tolerance = 1e-14, .iteration_budget = 1});
  REQUIRE(f.certificate().state == lm::certificate_state::not_converged);
  const lm::result_table t = f.predict(d.at, {.effects = lm::effect_reading::at_zero, .standard_errors = true});
  CHECK(std::isnan(t.numbers("mu.standard_error")[0]));
  CHECK(t.text("no_error_because")[0] == "the fit has not converged");
}
