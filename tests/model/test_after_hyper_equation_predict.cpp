// Averaged prediction and simulation after a fit whose hyperparameters have equations.
#include "hyper_equation_fit_common.hpp"

#include <laplace/model/simulation.hpp>

#include <cmath>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

using namespace hyper_equation_test;

namespace {

const lm::fit_options tight{.inner_tolerance = 1e-12, .outer_tolerance = 1e-9};

lm::model_description two_block_twin_model(const std::string& law) {
  lm::model_description m;
  auto a = m.effects("a", {.by = "g", .size = 1});
  auto b = m.effects("b", {.by = "g", .size = 1});
  m.response("y", lm::named_distrib(law));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term("x") + a[1] * lm::column("in_A") +
                      b[1] * lm::column("in_B");
  return m;
}

}  // namespace

TEST_CASE("after an equation of a hyperparameter: averaged prediction") {
  const poisson_subjects d(12, {0.4, 0.9}, 30, 6);
  const lm::fitted_model f =
      lm::fit(model_with_sd(lm::linear_term("in_A") + lm::linear_term("in_B"), "poisson"), d.table, tight);
  const lm::fitted_model twin = lm::fit(two_block_twin_model("poisson"), d.table, tight);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  REQUIRE(twin.certificate().state == lm::certificate_state::converged);

  lm::data_table nd;
  nd.add_column("x", numbers{0.2, 0.2});
  nd.add_column("in_A", numbers{1.0, 0.0});
  nd.add_column("in_B", numbers{0.0, 1.0});
  nd.add_factor("g", std::vector<int>{0, 0}, labels{"unseen"});

  const lm::prediction_request req{.quantities = {lm::predicted_parameters(), lm::predicted_probability_at_most(2.0)},
                                   .effects = lm::effect_reading::averaged_over_law};
  const lm::result_table pf = f.predict(nd, req);
  const lm::result_table pt = twin.predict(nd, req);
  for (std::size_t i = 0; i < 2; ++i) {
    check_close("averaged mu", pf.numbers("mu")[i], pt.numbers("mu")[i], 1e-5);
    check_close("averaged probability", pf.numbers("probability(<=2)")[i], pt.numbers("probability(<=2)")[i], 1e-5);
  }
  CHECK(std::fabs(pf.numbers("mu")[0] - pf.numbers("mu")[1]) > 0.05);
}

TEST_CASE("after an equation of a hyperparameter: level without rows in the fit") {
  const poisson_subjects d(12, {0.4, 0.9}, 30, 6);
  labels names = d.subject_names;
  names.push_back("empty");
  lm::data_table t;
  t.add_column("y", numbers(d.y));
  t.add_column("x", numbers(d.x));
  t.add_column("in_B", numbers(d.indicator[1]));
  t.add_factor("g", std::vector<int>(d.g), std::move(names));

  const lm::fitted_model f =
      lm::fit(model_with_sd(lm::intercept_term() + lm::linear_term("in_B"), "poisson"), t, tight);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  lm::data_table nd;
  nd.add_column("x", numbers{0.2, 0.2});
  nd.add_column("in_B", numbers{1.0, 1.0});
  nd.add_factor("g", std::vector<int>{0, 1}, labels{"empty", "unseen"});

  const lm::prediction_request req{.quantities = {lm::predicted_parameters()},
                                   .effects = lm::effect_reading::averaged_over_law};
  const lm::result_table p = f.predict(nd, req);
  check_close("empty level as unseen", p.numbers("mu")[0], p.numbers("mu")[1], 1e-12);
}

TEST_CASE("after an equation of a hyperparameter: simulation with new effects") {
  const grouped_subjects d(11, {0.4, 0.9}, 30, 6, 0.5);
  const lm::fitted_model f = lm::fit(model_with_sd(lm::intercept_term() + lm::linear_term("in_B")), d.table, tight);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  constexpr int draws = 400;
  const lm::result_table sim = f.simulate(d.table, draws, 123, {.effects = lm::simulated_effects::drawn});
  const lm::result_table hv = f.hyper_value_table();
  const double sigma = constant(f, "sigma");
  const double target[2] = {hv.numbers("estimate")[0] * hv.numbers("estimate")[0] + sigma * sigma / 6.0,
                            hv.numbers("estimate")[30] * hv.numbers("estimate")[30] + sigma * sigma / 6.0};

  for (int grp = 0; grp < 2; ++grp) {
    const std::size_t first_subject = static_cast<std::size_t>(grp) * 30;
    numbers means;
    means.reserve(static_cast<std::size_t>(draws) * 30);
    for (int s = 1; s <= draws; ++s) {
      const numbers& col = sim.numbers("draw[" + std::to_string(s) + "]");
      for (std::size_t subj = first_subject; subj < first_subject + 30; ++subj) {
        double sum = 0.0;
        for (std::size_t m = 0; m < 6; ++m) sum += col[subj * 6 + m];
        means.push_back(sum / 6.0);
      }
    }
    double avg = 0.0;
    for (const double v : means) avg += v;
    avg /= static_cast<double>(means.size());
    double var = 0.0;
    for (const double v : means) var += (v - avg) * (v - avg);
    var /= static_cast<double>(means.size() - 1);
    check_close("group " + std::to_string(grp) + " subject mean variance", var, target[grp], 0.05);
  }
}

TEST_CASE("after an equation of a hyperparameter: variable changing within a level") {
  const grouped_subjects d(11, {0.4, 0.9}, 30, 6, 0.5);
  const lm::fitted_model f = lm::fit(model_with_sd(lm::intercept_term() + lm::linear_term("in_B")), d.table, tight);

  lm::data_table bad;
  bad.add_column("x", numbers{0.0, 0.0});
  bad.add_column("in_B", numbers{0.0, 1.0});
  bad.add_factor("g", std::vector<int>{0, 0}, labels{"s0"});

  const auto err = error_of([&] { (void)f.simulate(bad, 2, 1, {.effects = lm::simulated_effects::drawn}); });
  CHECK(err.code() == code::not_constant_in_level);
}

TEST_CASE("after an equation of a hyperparameter: simulate from description") {
  const grouped_subjects d(11, {0.4, 0.9}, 30, 6, 0.5);
  const lm::model_description m = model_with_sd(lm::intercept_term() + lm::linear_term("in_B"));

  std::vector<lm::start_value> values = {
      {"mu", "intercept", "intercept", 0.5},
      {"mu", "linear(x)", "x", 0.3},
      {"sigma", "intercept", "intercept", 0.5},
      {"", "u", "sd[1]: intercept", std::log(0.4)},
  };
  const auto err = error_of([&] { (void)lm::simulate(m, d.table, values, 2, 1); });
  CHECK(err.code() == code::missing_statement);
  CHECK(err.sentence().find("sd[1]: in_B") != std::string::npos);

  values.push_back({"", "u", "sd[1]: in_B", std::log(0.9 / 0.4)});
  const lm::result_table sim = lm::simulate(m, d.table, values, 2, 1);
  CHECK(sim.row_count() == static_cast<std::size_t>(d.table.rows()));
  CHECK(sim.columns().size() == 2);
}
