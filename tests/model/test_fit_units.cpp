// A fit whose coefficients are on the marginal criterion does not depend on the units of the response and of the
// explanatory variable: the same evaluations, the same estimates after the change of units, and no boundary where the
// second derivative of the criterion is small only because a coefficient is large. A coefficient that goes to infinity is
// found in every unit.
#include "fit_common.hpp"

#include <algorithm>
#include <cmath>
#include <string>
#include <utility>
#include <vector>

using namespace fit_test;

namespace {

struct fit_in_units {
  lm::certificate_state state;
  std::size_t boundaries;
  long evaluations;
  double value;
  numbers estimate, error;  // the constant and the slope, in the units of the response and of the variable
  labels states;            // of the two
};

// 25 groups of 10 rows; y is multiplied by `y_unit` and x by `x_unit`. `separated`: y is 1 where x is positive, 0 elsewhere
fit_in_units fit_with(const std::string& law, int seed, double y_unit, double x_unit, bool separated = false) {
  et::rng r(seed);
  const int G = 25, n = 10 * G;
  numbers y, x, effect;
  std::vector<int> id;
  labels names;
  for (int g = 0; g < G; ++g) names.push_back(std::to_string(g + 1)), effect.push_back(0.6 * r.norm());
  for (int i = 0; i < n; ++i) {
    const double v = 2.0 * r.unif() - 1.0;
    id.push_back(i % G), x.push_back(v * x_unit);
    if (law == "gaussian1") y.push_back((1.0 + 2.0 * v + effect[i % G] + 0.5 * r.norm()) * y_unit);
    else if (separated) y.push_back(v > 0.0 ? 1.0 : 0.0);
    else y.push_back(r.unif() < 1.0 / (1.0 + std::exp(-0.3 - 2.0 * v - effect[i % G])) ? 1.0 : 0.0);
  }
  lm::data_table t;
  t.add_column("y", std::move(y));
  t.add_column("x", std::move(x));
  t.add_factor("id", std::move(id), std::move(names));
  lm::model_description m;
  m.response("y", lm::named_distrib(law));
  m.parameter("mu") = lm::intercept_term().role(lm::on_criterion) + lm::linear_term("x").role(lm::on_criterion) + lm::random_term("id");
  const lm::fitted_model f = lm::fit(m, t);
  const auto& c = f.certificate();
  const lm::result_table table = f.coefficient_table();
  numbers estimate = table.numbers("estimate"), error = table.numbers("standard_error");
  estimate.resize(2), error.resize(2);
  labels states = table.text("state");
  states.resize(2);
  return {c.state, c.boundary.size(), c.criterion_search->value_evaluations, f.criterion().value, estimate, error, states};
}

void check_same_fit(const std::string& law, double y_unit, double x_unit, double& worst, double& worst_value) {
  const double scale[2] = {y_unit, y_unit / x_unit};
  for (const int seed : {1, 2, 3}) {
    CAPTURE(seed);
    CAPTURE(y_unit);
    CAPTURE(x_unit);
    const fit_in_units one = fit_with(law, seed, 1.0, 1.0), other = fit_with(law, seed, y_unit, x_unit);
    CHECK(one.state == lm::certificate_state::converged);
    CHECK(other.state == lm::certificate_state::converged);
    CHECK(other.boundaries == 0);
    CHECK(other.evaluations == one.evaluations);
    worst_value = std::max(worst_value, std::abs(other.value - one.value - 250.0 * std::log(y_unit)));
    for (std::size_t j = 0; j < 2; ++j) {
      worst = std::max(worst, std::abs(other.estimate[j] / scale[j] - one.estimate[j]) / one.error[j]);
      worst = std::max(worst, std::abs(other.error[j] / scale[j] / one.error[j] - 1.0));
    }
  }
}

}  // namespace

TEST_CASE("fit: a linear mixed model by maximum likelihood does not depend on the units") {
  double worst = 0.0, worst_value = 0.0;
  for (const double unit : {1e-4, 1e2, 1e4}) {
    check_same_fit("gaussian1", unit, 1.0, worst, worst_value);
    check_same_fit("gaussian1", 1.0, unit, worst, worst_value);
  }
  MESSAGE("largest difference: coefficients and errors ", worst, " standard errors, criterion ", worst_value);
  CHECK(worst <= 1e-6);
  CHECK(worst_value <= 1e-8);
}

TEST_CASE("fit: a coefficient of a variable in small units is not a boundary") {
  double worst = 0.0, worst_value = 0.0;
  for (const double unit : {1e-4, 1e2, 1e4}) check_same_fit("bernoulli", 1.0, unit, worst, worst_value);
  MESSAGE("largest difference: coefficients and errors ", worst, " standard errors, criterion ", worst_value);
  CHECK(worst <= 1e-6);
  CHECK(worst_value <= 1e-8);
}

TEST_CASE("fit: a coefficient that goes to infinity is found in every unit") {
  for (const int seed : {1, 2, 3}) {
    CAPTURE(seed);
    const fit_in_units one = fit_with("bernoulli", seed, 1.0, 1.0, true);
    CHECK(one.states[1] == "to_plus_infinity");
    CHECK(std::isnan(one.error[1]));
    for (const double unit : {1e-4, 1e2, 1e4}) {
      CAPTURE(unit);
      const fit_in_units other = fit_with("bernoulli", seed, 1.0, unit, true);
      CHECK(other.state == one.state);
      CHECK(other.boundaries == one.boundaries);
      CHECK(other.states == one.states);
      CHECK(other.evaluations == one.evaluations);
    }
  }
}
