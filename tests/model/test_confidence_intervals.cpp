// confidence_intervals(): integrated coefficients, Satterthwaite degrees of freedom, inflection, refusals, first overload.
#include "description_models.hpp"
#include "fit_common.hpp"

#include <laplace/model/confidence_intervals.hpp>

using namespace fit_test;

namespace {

const lm::fit_options tight{.inner_tolerance = 1e-12, .outer_tolerance = 1e-12};
constexpr double normal_975 = 1.959963984540054;
constexpr double chi2_95 = 3.841458820694124;

struct balanced_data {
  static constexpr int groups = 6, size = 5;
  lm::data_table table;
  explicit balanced_data(double spread) {
    numbers y;
    std::vector<int> group;
    for (int i = 0; i < groups * size; ++i) {
      const double effect = spread * (2 * (i / size) - 5), residual = 0.5 * (i % size - 2);
      group.push_back(i / size), y.push_back(2.0 + effect + residual);
    }
    table.add_column("y", std::move(y));
    table.add_factor("g", std::move(group), {"a", "b", "c", "d", "e", "f"});
  }
};

lm::model_description grouped() {
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + lm::random_term("g");
  return m;
}

}  // namespace

TEST_CASE("confidence_intervals: coefficient of a linear regression, four statistics") {
  const linear_data d(40);
  const lm::fitted_model f = lm::fit(model_description_test::linear_regression(), d.table, tight);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  const std::string term = f.coefficient_table().text("term")[row_of(f.coefficient_table(), {{"label", "x1"}})];
  const lm::fitted_quantity q{"mu", term, "x1"};
  const double est = coefficient(f, "mu", "x1"), se = coefficient(f, "mu", "x1", "standard_error");
  const double want_lo = est - normal_975 * se, want_hi = est + normal_975 * se;

  for (const lm::interval_statistic& stat :
       {lm::interval_statistic{lm::wald_statistic{}}, lm::interval_statistic{lm::lrt_statistic{}},
        lm::interval_statistic{lm::score_statistic{}}, lm::interval_statistic{lm::gradient_statistic{}}}) {
    const lm::result_table ci = lm::confidence_intervals(f, d.table, {q}, {.statistic = stat});
    REQUIRE(ci.row_count() == 1);
    CHECK(ci.text("lower_state")[0] == "found");
    CHECK(ci.text("upper_state")[0] == "found");
    check_close("lower", ci.numbers("lower")[0], want_lo, 1e-6);
    check_close("upper", ci.numbers("upper")[0], want_hi, 1e-6);
  }
}

TEST_CASE("confidence_intervals: Satterthwaite degrees of freedom") {
  const linear_data d(40);
  const lm::fitted_model f = lm::fit(model_description_test::linear_regression(), d.table, tight);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  const std::string term = f.coefficient_table().text("term")[row_of(f.coefficient_table(), {{"label", "x1"}})];
  const double se = coefficient(f, "mu", "x1", "standard_error");
  const lm::interval_request req{.statistic = lm::wald_statistic{.reference = lm::wald_reference::satterthwaite}};
  const lm::result_table ci = lm::confidence_intervals(f, d.table, {{"mu", term, "x1"}}, req);
  CHECK(ci.text("lower_state")[0] == "found");
  CHECK(ci.text("upper_state")[0] == "found");
  check_close("37 df quantile", 0.5 * (ci.numbers("upper")[0] - ci.numbers("lower")[0]) / se, 2.026192463029110, 1e-6);

  const balanced_data dg(0.5);
  const lm::fitted_model fg = lm::fit(grouped(), dg.table, tight);
  REQUIRE(fg.certificate().state == lm::certificate_state::converged);
  const double seg = coefficient(fg, "mu", "intercept", "standard_error");
  const lm::result_table cig = lm::confidence_intervals(fg, dg.table, {{"mu", "intercept", "intercept"}}, req);
  CHECK(cig.text("lower_state")[0] == "found");
  CHECK(cig.text("upper_state")[0] == "found");
  check_close("5 df quantile", 0.5 * (cig.numbers("upper")[0] - cig.numbers("lower")[0]) / seg, 2.570581835636315, 1e-5);
}

TEST_CASE("confidence_intervals: a profile with an inflection") {
  const double m = std::sqrt(3.0) / 2.0;
  lm::data_table t;
  t.add_column("y", numbers{m - 0.3, m - 0.1, m + 0.1, m + 0.3});
  lm::model_description mod;
  mod.response("y", lm::named_distrib("gaussian1"));
  mod.parameter("mu").link(lm::log_map()) = lm::intercept_term();
  mod.parameter("sigma") = lm::intercept_term().hold(0.0);
  const lm::fitted_model f =
      lm::fit(mod, t, {.method = lm::fit_method::penalized_likelihood,
                       .inner_tolerance = 1e-12,
                       .starts = {{"mu", "intercept", "intercept", std::log(m)}}});
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  const lm::fitted_quantity q{"mu", "intercept", "intercept"};

  const lm::result_table lrt = lm::confidence_intervals(f, t, {q}, {.statistic = lm::lrt_statistic{}});
  CHECK(lrt.text("lower_state")[0] == "domain_end");
  CHECK(std::isinf(lrt.numbers("lower")[0]));
  CHECK(lrt.numbers("lower")[0] < 0.0);
  CHECK(lrt.text("upper_state")[0] == "found");
  {
    const double E = std::exp(lrt.numbers("upper")[0]);
    check_close("lrt upper", 4.0 * (E - m) * (E - m), chi2_95, 1e-6);
  }

  const lm::result_table score = lm::confidence_intervals(f, t, {q}, {.statistic = lm::score_statistic{}});
  CHECK(score.text("lower_state")[0] == "from_inflection");
  {
    const double E = std::exp(score.numbers("lower")[0]);
    CHECK(E > 0.5 * m);
    check_close("score lower", 4.0 * E * (E - m) * (E - m) / (2.0 * E - m), chi2_95, 1e-6);
    check_close("score lower lr", score.numbers("lower_likelihood_ratio")[0], 4.0 * (E - m) * (E - m), 1e-6);
  }
  CHECK(score.text("upper_state")[0] == "found");
  {
    const double E = std::exp(score.numbers("upper")[0]);
    check_close("score upper", 4.0 * E * (E - m) * (E - m) / (2.0 * E - m), chi2_95, 1e-6);
  }

  const lm::result_table grad = lm::confidence_intervals(f, t, {q}, {.statistic = lm::gradient_statistic{}});
  CHECK(grad.text("upper_state")[0] == "found");
  {
    const double b = grad.numbers("upper")[0], E = std::exp(b);
    check_close("gradient upper", 4.0 * E * (E - m) * (b - std::log(m)), chi2_95, 1e-6);
  }
}

TEST_CASE("confidence_intervals: refusals") {
  const linear_data d(40);
  const lm::model_description m = model_description_test::linear_regression();
  const lm::fitted_model f = lm::fit(m, d.table);
  for (const double level : {0.0, 1.0, std::nan("")}) {
    CHECK(error_of([&] { (void)lm::confidence_intervals(f, {.level = level}); }).code() == code::invalid_number);
    CHECK(error_of([&] { (void)lm::confidence_intervals(f, d.table, {{"sigma"}}, {.level = level}); }).code() ==
          code::invalid_number);
  }
  CHECK(error_of([&] { (void)lm::confidence_intervals(f, {.iteration_budget = 0}); }).code() == code::invalid_number);
  CHECK(error_of([&] { (void)lm::confidence_intervals(f, d.table, {{"sigma"}}, {.iteration_budget = 0}); }).code() ==
        code::invalid_number);

  const lm::fitted_model stopped = lm::fit(m, d.table, {.outer_tolerance = 1e-14, .iteration_budget = 1});
  REQUIRE(stopped.certificate().state == lm::certificate_state::not_converged);
  CHECK(error_of([&] { (void)lm::confidence_intervals(stopped); }).code() == code::not_applicable);
  CHECK(error_of([&] { (void)lm::confidence_intervals(stopped, d.table, {{"sigma"}}); }).code() == code::not_applicable);

  for (const lm::interval_statistic& stat :
       {lm::interval_statistic{lm::lrt_statistic{}}, lm::interval_statistic{lm::score_statistic{}},
        lm::interval_statistic{lm::gradient_statistic{}},
        lm::interval_statistic{lm::wald_statistic{.reference = lm::wald_reference::satterthwaite}}}) {
    const lm::model_error err = error_of([&] { (void)lm::confidence_intervals(f, {.statistic = stat}); });
    CHECK(err.code() == code::not_applicable);
    CHECK(err.remedy() == "Give the data and the quantities");
  }

  // a coefficient under a lasso with a statistic other than Wald
  et::rng r(23);
  numbers y, x;
  for (int i = 0; i < 60; ++i) {
    for (int j = 0; j < 3; ++j) x.push_back(r.norm());
    y.push_back(1.0 + 1.5 * x[x.size() - 3] + 0.5 * r.norm());
  }
  lm::data_table tl;
  tl.add_column("y", std::move(y));
  tl.add_matrix("X", std::move(x), 60, 3, lm::matrix_order::row_major);
  lm::model_description ml;
  ml.response("y", lm::named_distrib("gaussian1"));
  ml.parameter("mu") = lm::intercept_term() + lm::penalized_term("X", lm::lasso_law({.lambda = lm::hold_value(40.0)}));
  const lm::fitted_model fl = lm::fit(ml, tl, {.method = lm::fit_method::penalized_likelihood, .inner_tolerance = 1e-12});
  const lm::fitted_quantity intercept{"mu", "intercept", "intercept"};
  for (const lm::interval_statistic& stat :
       {lm::interval_statistic{lm::lrt_statistic{}}, lm::interval_statistic{lm::score_statistic{}},
        lm::interval_statistic{lm::gradient_statistic{}}})
    CHECK(error_of([&] { (void)lm::confidence_intervals(fl, tl, {intercept}, {.statistic = stat}); }).code() ==
          code::not_applicable);
}

TEST_CASE("confidence_intervals: first overload") {
  const balanced_data dg(0.5);
  const lm::fitted_model fg = lm::fit(grouped(), dg.table, tight);
  const lm::result_table ci = lm::confidence_intervals(fg);
  const std::size_t expected_rows =
      fg.coefficient_table().row_count() + fg.hyper_table().row_count() + fg.constant_parameter_table().row_count();
  CHECK(ci.row_count() == expected_rows);
  const std::size_t row = row_of(ci, {{"equation", "mu"}, {"term", "intercept"}, {"name", "intercept"}});
  const double est = coefficient(fg, "mu", "intercept"), se = coefficient(fg, "mu", "intercept", "standard_error");
  check_close("first overload lower", ci.numbers("lower")[row], est - normal_975 * se, 1e-14);
  check_close("first overload upper", ci.numbers("upper")[row], est + normal_975 * se, 1e-14);
  CHECK(std::isnan(ci.numbers("lower_likelihood_ratio")[row]));
  CHECK(std::isnan(ci.numbers("upper_likelihood_ratio")[row]));

  // a coefficient at a kink has no_estimate
  et::rng r(23);
  numbers y, x;
  for (int i = 0; i < 60; ++i) {
    for (int j = 0; j < 3; ++j) x.push_back(r.norm());
    y.push_back(1.0 + 1.5 * x[x.size() - 3] + 0.5 * r.norm());
  }
  lm::data_table tl;
  tl.add_column("y", std::move(y));
  tl.add_matrix("X", std::move(x), 60, 3, lm::matrix_order::row_major);
  lm::model_description ml;
  ml.response("y", lm::named_distrib("gaussian1"));
  ml.parameter("mu") = lm::intercept_term() + lm::penalized_term("X", lm::lasso_law({.lambda = lm::hold_value(40.0)}));
  const lm::fitted_model fl = lm::fit(ml, tl, {.method = lm::fit_method::penalized_likelihood, .inner_tolerance = 1e-12});
  const lm::result_table cil = lm::confidence_intervals(fl);
  const auto& ct = fl.coefficient_table();
  bool saw_kink = false;
  for (std::size_t i = 0; i < ct.row_count(); ++i) {
    if (ct.text("state")[i] != "at_kink") continue;
    saw_kink = true;
    CHECK(cil.text("lower_state")[i] == "no_estimate");
    CHECK(cil.text("upper_state")[i] == "no_estimate");
    CHECK(std::isnan(cil.numbers("lower")[i]));
    CHECK(std::isnan(cil.numbers("upper")[i]));
  }
  REQUIRE(saw_kink);
}
