// confidence_intervals() on numbers of the marginal criterion: four statistics against closed forms, profile(), and a boundary.
#include "description_models.hpp"
#include "fit_common.hpp"

#include <laplace/model/confidence_intervals.hpp>
#include <laplace/model/profile.hpp>

#include <tuple>

using namespace fit_test;

namespace {

const lm::fit_options tight{.inner_tolerance = 1e-12, .outer_tolerance = 1e-12};
constexpr double normal_975 = 1.959963984540054;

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

const lm::fitted_quantity standard_deviation{"mu", "random(g)", "sd[1]"};

}  // namespace

TEST_CASE("confidence_intervals: sigma of a linear regression, four statistics") {
  const linear_data d(40);
  const lm::fitted_model f = lm::fit(model_description_test::linear_regression(), d.table, tight);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  const double sigma = constant(f, "sigma");
  const double e = std::log(sigma);

  const auto lrt_formula = [&](double s) {
    const double Q = std::exp(2.0 * (e - std::log(s)));
    return 37.0 * (Q - 1.0 - std::log(Q));
  };

  struct entry {
    const char* name;
    lm::interval_statistic stat;
    bool is_wald;
  };
  const entry cases[] = {
      {"wald", lm::wald_statistic{}, true},
      {"lrt", lm::lrt_statistic{}, false},
      {"score", lm::score_statistic{}, false},
      {"gradient", lm::gradient_statistic{}, false},
  };

  for (const entry& c : cases) {
    const lm::result_table ci = lm::confidence_intervals(f, d.table, {{"sigma"}}, {.statistic = c.stat});
    REQUIRE(ci.row_count() == 1);
    CHECK(ci.text("lower_state")[0] == "found");
    CHECK(ci.text("upper_state")[0] == "found");
    check_close(std::string(c.name) + " estimate", ci.numbers("estimate")[0], sigma, 1e-14);
    const double lo = ci.numbers("lower")[0], hi = ci.numbers("upper")[0];
    CHECK(lo < sigma);
    CHECK(hi > sigma);
    for (const auto& [label, s, lr_col] :
         std::vector<std::tuple<std::string, double, const char*>>{{"lower", lo, "lower_likelihood_ratio"},
                                                                   {"upper", hi, "upper_likelihood_ratio"}}) {
      const double t = std::log(s);
      const double Q = std::exp(2.0 * (e - t));
      const double own = std::holds_alternative<lm::wald_statistic>(c.stat)    ? 74.0 * (t - e) * (t - e)
                         : std::holds_alternative<lm::lrt_statistic>(c.stat)   ? 37.0 * (Q - 1.0 - std::log(Q))
                         : std::holds_alternative<lm::score_statistic>(c.stat) ? 37.0 * (1.0 - Q) * (1.0 - Q) / (2.0 * Q)
                                                                               : 37.0 * (1.0 - Q) * (t - e);
      check_close(std::string(c.name) + " root " + label, std::sqrt(own), normal_975, 1e-6);
      const double lr = ci.numbers(lr_col)[0];
      if (c.is_wald) CHECK(std::isnan(lr));
      else check_close(std::string(c.name) + " lr " + label, lr, lrt_formula(s), 1e-6);
    }
  }
}

TEST_CASE("confidence_intervals: likelihood ratio equals profile()") {
  const linear_data d(40);
  const lm::fitted_model f = lm::fit(model_description_test::linear_regression(), d.table, tight);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  const lm::fitted_profile p = lm::profile(f, d.table, {"sigma"}, {.points = 0});
  const lm::result_table ci = lm::confidence_intervals(f, d.table, {{"sigma"}}, {.statistic = lm::lrt_statistic{}});
  check_close("lower vs profile", ci.numbers("lower")[0], p.interval.numbers("lower")[0], 1e-7);
  check_close("upper vs profile", ci.numbers("upper")[0], p.interval.numbers("upper")[0], 1e-7);
}

TEST_CASE("confidence_intervals: boundary estimate of a grouping") {
  const balanced_data d(0.05);
  const lm::fitted_model f = lm::fit(grouped(), d.table);
  REQUIRE(f.certificate().state == lm::certificate_state::boundary);
  const lm::result_table lrt =
      lm::confidence_intervals(f, d.table, {standard_deviation}, {.statistic = lm::lrt_statistic{}});
  CHECK(lrt.text("lower_state")[0] == "domain_end");
  CHECK(lrt.numbers("lower")[0] == 0.0);
  CHECK(lrt.text("upper_state")[0] == "found");
  for (const lm::interval_statistic& s : {lm::interval_statistic{lm::wald_statistic{}}, lm::interval_statistic{lm::gradient_statistic{}}}) {
    const lm::result_table none = lm::confidence_intervals(f, d.table, {standard_deviation}, {.statistic = s});
    for (const char* side : {"lower", "upper"}) {
      CHECK(std::isnan(none.numbers(side)[0]));
      CHECK(none.text(std::string(side) + "_state")[0] == "no_estimate");
    }
  }
}
