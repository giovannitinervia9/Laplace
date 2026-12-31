// The likelihood ratio test for models with equations of hyperparameters of effects.
#include "hyper_equation_fit_common.hpp"

#include <laplace/model/fit_comparison.hpp>

#include <cmath>
#include <string>

using namespace hyper_equation_test;

namespace {

const lm::fit_options tight{.inner_tolerance = 1e-12, .outer_tolerance = 1e-9};

struct test_row {
  double statistic, coefficients, hyperparameters, p;
  std::string reference, reason, estimation;
};

test_row test_of(const lm::fitted_model& smaller, const lm::fitted_model& larger) {
  const lm::result_table t = lm::likelihood_ratio_test(smaller, larger);
  REQUIRE(t.row_count() == 1);
  return {t.numbers("statistic")[0], t.numbers("added_coefficients")[0], t.numbers("added_hyperparameters")[0],
          t.numbers("p_value")[0], t.text("reference")[0], t.text("no_p_value_because")[0], t.text("estimation")[0]};
}

void refused(const std::string& name, const lm::fitted_model& smaller, const lm::fitted_model& larger,
             const std::string& text) {
  CAPTURE(name);
  const lm::model_error e = error_of([&] { (void)lm::likelihood_ratio_test(smaller, larger); });
  CAPTURE(std::string(e.what()));
  CHECK(e.code() == code::not_applicable);
  CHECK(std::string(e.what()).find(text) != std::string::npos);
}

double tail_1(double v) { return std::erfc(std::sqrt(0.5 * v)); }
double tail_2(double v) { return std::exp(-0.5 * v); }

}  // namespace

TEST_CASE("likelihood ratio test: constant sd against sd with group indicator") {
  const grouped_subjects d(11, {0.4, 0.9}, 30, 6, 0.5);
  const lm::fitted_model smaller = lm::fit(model_with_sd(lm::intercept_term()), d.table, tight);
  const lm::fitted_model larger = lm::fit(model_with_sd(lm::intercept_term() + lm::linear_term("in_B")), d.table, tight);
  CHECK(smaller.certificate().state == lm::certificate_state::converged);
  CHECK(larger.certificate().state == lm::certificate_state::converged);

  const test_row t = test_of(smaller, larger);
  const double expected = 2.0 * (smaller.criterion().value - larger.criterion().value);
  check_close("statistic", t.statistic, expected, 1e-9);
  CHECK(t.reference == "chi-squared(1)");
  check_close("p_value", t.p, tail_1(t.statistic), 1e-9);
  CHECK(t.hyperparameters == 1.0);
  CHECK(t.coefficients == 0.0);
  CHECK(t.reason.empty());
}

TEST_CASE("likelihood ratio test: smaller as random term or plain block") {
  const grouped_subjects d(11, {0.4, 0.9}, 30, 6, 0.5);
  const lm::fitted_model smaller_eq = lm::fit(model_with_sd(lm::intercept_term()), d.table, tight);
  const lm::fitted_model larger = lm::fit(model_with_sd(lm::intercept_term() + lm::linear_term("in_B")), d.table, tight);
  const test_row ref = test_of(smaller_eq, larger);

  lm::model_description m_rand;
  m_rand.response("y", lm::named_distrib("gaussian1"));
  m_rand.parameter("mu") = lm::intercept_term() + lm::linear_term("x") + lm::random_term("g", {"1"});
  const lm::fitted_model smaller_rand = lm::fit(m_rand, d.table, tight);

  lm::model_description m_blk;
  auto u = m_blk.effects("u", {.by = "g", .size = 1});
  m_blk.response("y", lm::named_distrib("gaussian1"));
  m_blk.parameter("mu") = lm::intercept_term() + lm::linear_term("x") + u[1];
  const lm::fitted_model smaller_blk = lm::fit(m_blk, d.table, tight);

  for (const lm::fitted_model* sp : {&smaller_rand, &smaller_blk}) {
    const test_row t = test_of(*sp, larger);
    check_close("statistic", t.statistic, ref.statistic, 1e-6);
    CHECK(t.reference == ref.reference);
    check_close("p_value", t.p, ref.p, 1e-6);
    CHECK(t.hyperparameters == ref.hyperparameters);
    CHECK(t.reason.empty());
  }
}

TEST_CASE("likelihood ratio test: equivalent parameterizations of the larger equation") {
  const grouped_subjects d(11, {0.4, 0.9}, 30, 6, 0.5);
  const lm::fitted_model smaller = lm::fit(model_with_sd(lm::intercept_term()), d.table, tight);
  const lm::fitted_model larger_int =
      lm::fit(model_with_sd(lm::intercept_term() + lm::linear_term("in_B")), d.table, tight);
  const lm::fitted_model larger_ind =
      lm::fit(model_with_sd(lm::linear_term("in_A") + lm::linear_term("in_B")), d.table, tight);

  const test_row ref = test_of(smaller, larger_int);
  const test_row ind = test_of(smaller, larger_ind);
  check_close("statistic", ind.statistic, ref.statistic, 1e-6);
  CHECK(ind.reference == "chi-squared(1)");
  check_close("p_value", ind.p, ref.p, 1e-6);
  CHECK(ind.hyperparameters == 1.0);
  CHECK(ind.reason.empty());

  const test_row same = test_of(larger_int, larger_ind);
  CHECK(std::isnan(same.p));
  CHECK(same.reference.empty());
  CHECK(same.reason == "the two models estimate the same numbers");
}

TEST_CASE("likelihood ratio test: three groups with a factor equation") {
  const grouped_subjects d(11, {0.3, 0.8, 1.5}, 30, 6, 0.5);
  const lm::fitted_model smaller = lm::fit(model_with_sd(lm::intercept_term()), d.table, tight);
  const lm::fitted_model larger =
      lm::fit(model_with_sd(lm::intercept_term() + lm::linear_term("group")), d.table, tight);
  CHECK(smaller.certificate().state == lm::certificate_state::converged);
  CHECK(larger.certificate().state == lm::certificate_state::converged);

  const test_row t = test_of(smaller, larger);
  CHECK(t.reference == "chi-squared(2)");
  CHECK(t.hyperparameters == 2.0);
  CHECK(t.reason.empty());
  check_close("p_value", t.p, tail_2(t.statistic), 1e-9);
}

TEST_CASE("likelihood ratio test: column space without constant, nested and not nested") {
  const grouped_subjects d(11, {0.4, 0.9}, 30, 6, 0.5);
  const lm::fitted_model f_in_A = lm::fit(model_with_sd(lm::linear_term("in_A")), d.table, tight);
  const lm::fitted_model f_one = lm::fit(model_with_sd(lm::intercept_term()), d.table, tight);
  const lm::fitted_model f_both =
      lm::fit(model_with_sd(lm::intercept_term() + lm::linear_term("in_B")), d.table, tight);

  const test_row t = test_of(f_in_A, f_both);
  CHECK(t.reference == "chi-squared(1)");
  CHECK(t.hyperparameters == 1.0);
  CHECK(t.reason.empty());
  check_close("p_value", t.p, tail_1(t.statistic), 1e-9);

  refused("larger ~ in_A, smaller ~ 1", f_one, f_in_A, "is not a special case");
}

TEST_CASE("likelihood ratio test: held coefficient in a hyperparameter equation") {
  const grouped_subjects d(11, {0.4, 0.9}, 30, 6, 0.5);
  const lm::fitted_model f_held =
      lm::fit(model_with_sd(lm::intercept_term() + lm::linear_term("in_B").hold(0.5)), d.table, tight);
  const lm::fitted_model f_free =
      lm::fit(model_with_sd(lm::intercept_term() + lm::linear_term("in_B")), d.table, tight);
  const lm::fitted_model f_one = lm::fit(model_with_sd(lm::intercept_term()), d.table, tight);

  const test_row t = test_of(f_held, f_free);
  CHECK(t.reference == "chi-squared(1)");
  CHECK(t.hyperparameters == 1.0);
  CHECK(t.reason.empty());
  check_close("p_value", t.p, tail_1(t.statistic), 1e-9);

  refused("held 0.5 against ~ 1", f_held, f_one, "is not a special case");
}

TEST_CASE("likelihood ratio test: two effects per level, random term against block with equation") {
  const grouped_subjects d(11, {0.4, 0.9}, 30, 6, 0.5);
  et::rng r(5);
  numbers slope(60), y2 = d.y;
  for (double& v : slope) v = 0.5 * r.norm();
  for (std::size_t i = 0; i < y2.size(); ++i) y2[i] += slope[static_cast<std::size_t>(d.g[i])] * d.x[i];
  lm::data_table table = d.table;
  table.add_column("y2", std::move(y2));

  lm::model_description m_small;
  m_small.response("y2", lm::named_distrib("gaussian1"));
  m_small.parameter("mu") = lm::intercept_term() + lm::linear_term("x") + lm::random_term("g", {"1", "x"});

  lm::model_description m_large;
  auto u = m_large.effects("u", {.by = "g", .size = 2});
  u.hyper("sd[2]") = lm::intercept_term() + lm::linear_term("in_B");
  m_large.response("y2", lm::named_distrib("gaussian1"));
  m_large.parameter("mu") = lm::intercept_term() + lm::linear_term("x") + u[1] + u[2] * lm::column("x");

  const lm::fitted_model smaller = lm::fit(m_small, table, tight);
  const lm::fitted_model larger = lm::fit(m_large, table, tight);
  const test_row t = test_of(smaller, larger);
  CHECK(t.reference == "chi-squared(1)");
  CHECK(t.hyperparameters == 1.0);
  CHECK(t.reason.empty());
  CHECK(std::isfinite(t.p));
}

TEST_CASE("likelihood ratio test: added mean coefficient on criterion and hyperparameter equation") {
  const grouped_subjects d(11, {0.4, 0.9}, 30, 6, 0.5);

  lm::model_description m_small;
  auto us = m_small.effects("u", {.by = "g", .size = 1});
  us.hyper("sd") = lm::intercept_term();
  m_small.response("y", lm::named_distrib("gaussian1"));
  m_small.parameter("mu") =
      lm::intercept_term().role(lm::on_criterion) + lm::linear_term("x").role(lm::on_criterion) + us[1];

  lm::model_description m_large;
  auto ul = m_large.effects("u", {.by = "g", .size = 1});
  ul.hyper("sd") = lm::intercept_term() + lm::linear_term("in_B");
  m_large.response("y", lm::named_distrib("gaussian1"));
  m_large.parameter("mu") = lm::intercept_term().role(lm::on_criterion) + lm::linear_term("x").role(lm::on_criterion) +
                            lm::linear_term("z").role(lm::on_criterion) + ul[1];

  const lm::fitted_model smaller = lm::fit(m_small, d.table, tight);
  const lm::fitted_model larger = lm::fit(m_large, d.table, tight);
  const test_row t = test_of(smaller, larger);
  CHECK(t.estimation == "ml");
  CHECK(t.coefficients == 1.0);
  CHECK(t.hyperparameters == 1.0);
  CHECK(t.reference == "chi-squared(2)");
  CHECK(t.reason.empty());
  check_close("p_value", t.p, tail_2(t.statistic), 1e-9);
}

TEST_CASE("likelihood ratio test: smaller model at the end of the domain") {
  const grouped_subjects d(11, {0.0, 0.0}, 30, 6, 0.5);
  const lm::fitted_model smaller = lm::fit(model_with_sd(lm::intercept_term()), d.table, tight);
  const lm::fitted_model larger =
      lm::fit(model_with_sd(lm::intercept_term() + lm::linear_term("in_B")), d.table, tight);

  const test_row t = test_of(smaller, larger);
  CHECK(std::isfinite(t.statistic));
  CHECK(std::isnan(t.p));
  CHECK(t.reference.empty());
  CHECK(t.reason.find("end of their domain") != std::string::npos);
}
