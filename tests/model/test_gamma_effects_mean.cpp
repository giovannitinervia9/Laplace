// Tests of the estimated mean of gamma random effects: fit, equations, prediction, simulation, comparison and saving.
#include "coupled_effects_common.hpp"
#include "refusal_common.hpp"

#include <laplace/model/fit_comparison.hpp>
#include <laplace/model/save_fit.hpp>

#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

using namespace coupled_effects_test;

namespace {

struct counts_of_kinds {
  static constexpr int n_groups = 80;
  static constexpr int per_group = 5;
  static constexpr int groups_per_kind = 40;
  numbers y, x, in_A, in_B;
  std::vector<int> g, kind;
  labels groups;
  lm::data_table table;

  counts_of_kinds() {
    et::rng r(707);
    for (int k = 0; k < n_groups; ++k) {
      groups.push_back("g" + std::to_string(k));
      const int kd = k < groups_per_kind ? 0 : 1;
      const double u1 = r.unif(), u2 = r.unif();
      const double u = kd == 0 ? -0.5 * (std::log(u1) + std::log(u2)) : -std::log(u1);
      for (int m = 0; m < per_group; ++m) {
        const double xi = 2.0 * r.unif() - 1.0;
        const double mean = std::exp(0.9 + 0.5 * xi) * u;
        double count = 0.0;
        for (double t = -std::log(r.unif()); t < mean; t -= std::log(r.unif())) ++count;
        y.push_back(count);
        x.push_back(xi);
        in_A.push_back(kd == 0 ? 1.0 : 0.0);
        in_B.push_back(kd == 1 ? 1.0 : 0.0);
        g.push_back(k);
        kind.push_back(kd);
      }
    }
    table.add_column("y", y);
    table.add_column("x", x);
    table.add_column("in_A", in_A);
    table.add_column("in_B", in_B);
    table.add_factor("g", g, groups);
  }

  counts_of_kinds(const counts_of_kinds&) = delete;
  counts_of_kinds& operator=(const counts_of_kinds&) = delete;
};

// The search ends within 1e-9 of the lowest criterion, which leaves an estimate free by about 5e-5 of its standard error.
constexpr double estimate_bound = 2e-5;

lm::distrib_description gamma_law() { return lm::named_distrib("gamma1").transformed(lm::log_map()); }

lm::plain_term slope(bool on_criterion) {
  lm::plain_term x = lm::linear_term("x");
  if (on_criterion) x.role(lm::on_criterion);
  return x;
}

lm::model_description with_mean(bool slope_on_criterion = true) {
  lm::model_description m;
  m.response("y", lm::named_distrib("poisson"));
  m.parameter("mu") = slope(slope_on_criterion) + lm::random_term("g", {.law = gamma_law()});
  return m;
}

lm::model_description with_constant(bool slope_on_criterion = true) {
  lm::model_description m;
  m.response("y", lm::named_distrib("poisson"));
  m.parameter("mu") = lm::intercept_term().role(lm::on_criterion) + slope(slope_on_criterion) +
                      lm::random_term("g", {.law = gamma_law().hold("mu", 1.0)});
  return m;
}

lm::model_description with_mean_equation() {
  lm::model_description m;
  m.response("y", lm::named_distrib("poisson"));
  auto u = m.effects("u", {.by = "g", .size = 1});
  u.law(gamma_law());
  u.hyper("mu") = lm::linear_term("in_A") + lm::linear_term("in_B");
  m.parameter("mu") = lm::linear_term("x").role(lm::on_criterion) + u[1];
  return m;
}

lm::model_description with_kind_constants() {
  lm::model_description m;
  m.response("y", lm::named_distrib("poisson"));
  auto u = m.effects("u", {.by = "g", .size = 1});
  u.law(gamma_law().hold("mu", 1.0));
  m.parameter("mu") = lm::linear_term("in_A").role(lm::on_criterion) + lm::linear_term("in_B").role(lm::on_criterion) +
                      lm::linear_term("x").role(lm::on_criterion) + u[1];
  return m;
}

lm::data_table new_kind_data() {
  lm::data_table more;
  more.add_column("x", numbers{-0.7, 0.2, 0.9});
  more.add_column("in_A", numbers{1.0, 1.0, 0.0});
  more.add_column("in_B", numbers{0.0, 0.0, 1.0});
  more.add_factor("g", std::vector<int>{0, 0, 1}, labels{"newA", "newB"});
  return more;
}

}  // namespace

TEST_CASE("fit: the estimated mean of a gamma effect is the constant of the same model") {
  const counts_of_kinds d;
  for (const bool slope_on_criterion : {true, false}) {
    const std::string tag = slope_on_criterion ? "on_criterion" : "integrated";
    const lm::fitted_model f_mean = lm::fit(with_mean(slope_on_criterion), d.table, tight);
    const lm::fitted_model f_const = lm::fit(with_constant(slope_on_criterion), d.table, tight);
    REQUIRE(f_mean.certificate().state == lm::certificate_state::converged);
    REQUIRE(f_const.certificate().state == lm::certificate_state::converged);

    const double c = coefficient(f_const, "mu", "intercept");
    const double c_se = coefficient(f_const, "mu", "intercept", "standard_error");
    check_close(tag + ": criterion", f_mean.criterion().value, f_const.criterion().value, 1e-9);
    check_close(tag + ": phi", hyper(f_mean, "phi"), hyper(f_const, "phi"), estimate_bound);
    check_close(tag + ": slope", coefficient(f_mean, "mu", "x"), coefficient(f_const, "mu", "x"), estimate_bound);
    check_close(tag + ": slope se", coefficient(f_mean, "mu", "x", "standard_error"),
                coefficient(f_const, "mu", "x", "standard_error"), estimate_bound);
    check_close(tag + ": free mu", hyper(f_mean, "mu", "free_estimate"), c, estimate_bound);
    check_close(tag + ": free mu se", hyper(f_mean, "mu", "free_standard_error"), c_se, estimate_bound);
    check_close(tag + ": mu", hyper(f_mean, "mu", "estimate"), std::exp(c), estimate_bound);

    const lm::result_table e_mean = f_mean.effect_table();
    const lm::result_table e_const = f_const.effect_table();
    REQUIRE(e_mean.row_count() == e_const.row_count());
    const auto& b_mean = e_mean.numbers("estimate");
    const auto& b_const = e_const.numbers("estimate");
    double max_diff = 0.0;
    for (std::size_t i = 0; i < e_mean.row_count(); ++i)
      max_diff = std::fmax(max_diff, std::fabs((b_mean[i] - b_const[i]) - c));
    check_close(tag + ": effects", max_diff, 0.0, estimate_bound);
  }
}

TEST_CASE("fit: the mean of a gamma effect with an equation") {
  const counts_of_kinds d;
  const lm::fitted_model f_eq = lm::fit(with_mean_equation(), d.table, tight);
  const lm::fitted_model f_lin = lm::fit(with_kind_constants(), d.table, tight);
  REQUIRE(f_eq.certificate().state == lm::certificate_state::converged);
  REQUIRE(f_lin.certificate().state == lm::certificate_state::converged);

  check_close("equation criterion", f_eq.criterion().value, f_lin.criterion().value, 1e-9);
  check_close("equation phi", hyper(f_eq, "phi"), hyper(f_lin, "phi"), estimate_bound);
  const auto& h = f_eq.hyper_table();
  for (const std::string& label : {"in_A", "in_B"}) {
    const std::size_t row = row_of(h, {{"name", "mu"}, {"label", label}});
    check_close("equation mu " + label, h.numbers("free_estimate")[row], coefficient(f_lin, "mu", label), estimate_bound);
  }
}

TEST_CASE("predict: a level without rows has the effect at the mean of its law") {
  const counts_of_kinds d;
  const lm::fitted_model f_mean = lm::fit(with_mean(true), d.table, tight);
  const lm::fitted_model f_const = lm::fit(with_constant(true), d.table, tight);
  REQUIRE(f_mean.certificate().state == lm::certificate_state::converged);
  REQUIRE(f_const.certificate().state == lm::certificate_state::converged);

  lm::data_table more;
  more.add_column("x", numbers{-0.7, 0.2, 0.9});
  more.add_factor("g", std::vector<int>{0, 0, 0}, labels{"new"});

  const lm::prediction_request readings[] = {
      {.quantities = {lm::predicted_parameters()},
       .effects = lm::effect_reading::conditional,
       .new_levels = lm::new_level_rule::at_zero,
       .standard_errors = true,
       .covariance = lm::covariance_kind::with_criterion_uncertainty},
      {.quantities = {lm::predicted_parameters()},
       .effects = lm::effect_reading::at_zero,
       .standard_errors = true,
       .covariance = lm::covariance_kind::with_criterion_uncertainty}};
  const char* names[] = {"conditional", "at_zero"};
  for (std::size_t k = 0; k < 2; ++k) {
    const lm::result_table p_mean = f_mean.predict(more, readings[k]);
    const lm::result_table p_const = f_const.predict(more, readings[k]);
    REQUIRE(p_mean.row_count() == p_const.row_count());
    for (std::size_t i = 0; i < p_mean.row_count(); ++i) {
      const std::string tag = std::string(names[k]) + " row " + std::to_string(i);
      check_close(tag + " mu", p_mean.numbers("mu")[i], p_const.numbers("mu")[i], estimate_bound);
      check_close(tag + " se", p_mean.numbers("mu.standard_error")[i], p_const.numbers("mu.standard_error")[i], estimate_bound);
    }
  }

  const lm::prediction_request avg{.quantities = {lm::predicted_parameters()},
                                   .effects = lm::effect_reading::averaged_over_law};
  const lm::result_table p_mean = f_mean.predict(more, avg);
  const lm::result_table p_const = f_const.predict(more, avg);
  REQUIRE(p_mean.row_count() == p_const.row_count());
  for (std::size_t i = 0; i < p_mean.row_count(); ++i)
    check_close("averaged row " + std::to_string(i), p_mean.numbers("mu")[i], p_const.numbers("mu")[i], estimate_bound);
}

TEST_CASE("predict: the mean of a gamma effect with an equation at a new level") {
  const counts_of_kinds d;
  const lm::fitted_model f_eq = lm::fit(with_mean_equation(), d.table, tight);
  const lm::fitted_model f_lin = lm::fit(with_kind_constants(), d.table, tight);
  REQUIRE(f_eq.certificate().state == lm::certificate_state::converged);
  REQUIRE(f_lin.certificate().state == lm::certificate_state::converged);

  const lm::data_table more = new_kind_data();
  const lm::prediction_request req{.quantities = {lm::predicted_parameters()}, .effects = lm::effect_reading::at_zero};
  const lm::result_table p_eq = f_eq.predict(more, req);
  const lm::result_table p_lin = f_lin.predict(more, req);
  REQUIRE(p_eq.row_count() == p_lin.row_count());
  for (std::size_t i = 0; i < p_eq.row_count(); ++i)
    check_close("equation predict row " + std::to_string(i), p_eq.numbers("mu")[i], p_lin.numbers("mu")[i], estimate_bound);
}

TEST_CASE("simulate: the mean of a gamma effect") {
  const counts_of_kinds d;
  const lm::fitted_model f_mean = lm::fit(with_mean(true), d.table, tight);
  const lm::fitted_model f_const = lm::fit(with_constant(true), d.table, tight);
  REQUIRE(f_mean.certificate().state == lm::certificate_state::converged);
  REQUIRE(f_const.certificate().state == lm::certificate_state::converged);

  constexpr int draws = 3;
  const lm::result_table s_mean = f_mean.simulate(d.table, draws, 123, {.effects = lm::simulated_effects::drawn});
  const lm::result_table s_const = f_const.simulate(d.table, draws, 123, {.effects = lm::simulated_effects::drawn});
  std::size_t equal = 0, total = 0;
  for (int s = 1; s <= draws; ++s) {
    const std::string name = "draw[" + std::to_string(s) + "]";
    const auto& a = s_mean.numbers(name);
    const auto& b = s_const.numbers(name);
    REQUIRE(a.size() == b.size());
    total += a.size();
    for (std::size_t i = 0; i < a.size(); ++i) equal += a[i] == b[i];
  }
  CAPTURE(equal);
  CAPTURE(total);
  CHECK(static_cast<double>(equal) >= 0.99 * static_cast<double>(total));
}

TEST_CASE("fit: the likelihood ratio test of an equation of the mean") {
  const counts_of_kinds d;
  lm::model_description one_mean;
  one_mean.response("y", lm::named_distrib("poisson"));
  auto u = one_mean.effects("u", {.by = "g", .size = 1});
  u.law(gamma_law());
  one_mean.parameter("mu") = lm::linear_term("x").role(lm::on_criterion) + u[1];

  const lm::fitted_model larger = lm::fit(with_mean_equation(), d.table, tight);
  const lm::fitted_model smaller = lm::fit(one_mean, d.table, tight);
  REQUIRE(larger.certificate().state == lm::certificate_state::converged);
  REQUIRE(smaller.certificate().state == lm::certificate_state::converged);

  const lm::result_table lrt = lm::likelihood_ratio_test(smaller, larger);
  REQUIRE(lrt.row_count() == 1);
  check_close("lrt statistic", lrt.numbers("statistic")[0], 2.0 * (smaller.criterion().value - larger.criterion().value),
              1e-8);
  CHECK(lrt.numbers("added_hyperparameters")[0] == 1.0);
  CHECK(lrt.numbers("added_coefficients")[0] == 0.0);
  CHECK(lrt.text("reference")[0] == "chi-squared(1)");
  CHECK(lrt.text("no_p_value_because")[0].empty());
}

TEST_CASE("save: a fit with the mean of a gamma effect") {
  const counts_of_kinds d;
  const lm::fitted_model f = lm::fit(with_mean_equation(), d.table, tight);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const lm::fitted_model again = lm::fitted_model_from_bytes(lm::fitted_model_to_bytes(f));
  const lm::data_table more = new_kind_data();
  const lm::prediction_request req{.quantities = {lm::predicted_parameters()}, .effects = lm::effect_reading::at_zero};
  const lm::result_table before = f.predict(more, req);
  const lm::result_table after = again.predict(more, req);
  CHECK(before.numbers("mu") == after.numbers("mu"));
}

TEST_CASE("fit: an estimated mean and a column that the equation has already") {
  const counts_of_kinds d;
  const auto refused = [&](lm::term_sum terms, const std::string& mean, const std::string& remedy) {
    lm::model_description m;
    m.response("y", lm::named_distrib("poisson"));
    auto u = m.effects("u", {.by = "g", .size = 1});
    u.law(gamma_law());
    if (mean != "`mu`") u.hyper("mu") = lm::linear_term("in_A") + lm::linear_term("in_B");
    m.parameter("mu") = std::move(terms) + u[1];
    check_refused(lm::model_error_code::not_identified, "",
                  "block `u`: " + mean + ", which gives the mean of the effects, is estimated, and the rest of the model gives "
                  "the same column to the predictor already: the two cannot be told apart. Hold `mu`, for example at 1, or "
                  "leave out " + remedy,
                  [&] { lm::fit(m, d.table); });
  };
  const auto a = lm::linear_term("in_A"), b = lm::linear_term("in_B"), x = lm::linear_term("x");
  refused(lm::intercept_term() + x, "`mu`", "the constant");
  refused(a + b, "`mu`", "the constant");  // whose sum is the constant
  refused(x + b, "`mu: in_B`", "the terms of the equation that give this column");
}
