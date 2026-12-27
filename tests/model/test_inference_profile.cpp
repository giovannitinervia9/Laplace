// profile(): against the closed forms of the restricted likelihood of a regression and of a balanced grouping.
#include "description_models.hpp"
#include "fit_common.hpp"

#include <laplace/model/confidence_intervals.hpp>
#include <laplace/model/profile.hpp>

using namespace fit_test;

namespace {

const lm::fit_options tight{.inner_tolerance = 1e-12, .outer_tolerance = 1e-12};
constexpr double normal_975 = 1.959963984540054;

const std::string& state(const lm::fitted_profile& p, const char* column) { return p.interval.text(column)[0]; }
double end(const lm::fitted_profile& p, const char* column) { return p.interval.numbers(column)[0]; }

// Six groups of five with residuals -1, -0.5, 0, 0.5, 1 and group means `spread` times -5, -3, -1, 1, 3, 5.
struct balanced_data {
  static constexpr int groups = 6, size = 5;
  double within = 0.0, between = 0.0;  // sums of squares
  lm::data_table table;
  explicit balanced_data(double spread) {
    numbers y;
    std::vector<int> group;
    for (int i = 0; i < groups * size; ++i) {
      const double effect = spread * (2 * (i / size) - 5), residual = 0.5 * (i % size - 2);
      group.push_back(i / size), y.push_back(2.0 + effect + residual);
      within += residual * residual, between += effect * effect;
    }
    table.add_column("y", std::move(y));
    table.add_factor("g", std::move(group), {"a", "b", "c", "d", "e", "f"});
  }
  // the restricted criterion without its constant
  double criterion(double sd, double log_sigma) const {
    const double s2 = std::exp(2.0 * log_sigma), total = s2 + size * sd * sd;
    return 0.5 * (groups * (size - 1) * std::log(s2) + (groups - 1) * std::log(total) + within / s2 + between / total);
  }
  // its minimum over sigma, by golden section
  double profile(double sd) const {
    double a = -4.0, b = 4.0;
    const double ratio = 0.5 * (std::sqrt(5.0) - 1.0);
    for (int k = 0; k < 90; ++k) {
      const double c = b - ratio * (b - a), d = a + ratio * (b - a);
      if (criterion(sd, c) < criterion(sd, d)) b = d;
      else a = c;
    }
    return criterion(sd, 0.5 * (a + b));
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

TEST_CASE("profile: sigma of a linear regression") {
  const linear_data d(40);
  const lm::fitted_model f = lm::fit(model_description_test::linear_regression(), d.table, tight);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  const double sigma = constant(f, "sigma");
  // V_p - V, with n - p = 37
  const auto difference = [&](double s) {
    const double q = sigma * sigma / (s * s);
    return 0.5 * 37.0 * (q - 1.0 - std::log(q));
  };
  const lm::fitted_profile p = lm::profile(f, d.table, {"sigma"});
  CHECK(state(p, "lower_state") == "found");
  CHECK(state(p, "upper_state") == "found");
  CHECK(end(p, "estimate") == sigma);
  CHECK(end(p, "lower") < sigma);
  CHECK(end(p, "upper") > sigma);
  for (const char* side : {"lower", "upper"})
    check_close(std::string("root at the end, ") + side, std::sqrt(2.0 * difference(end(p, side))), normal_975, 1e-6);
  const lm::result_table& t = p.points;
  REQUIRE(t.row_count() >= 23);
  for (std::size_t i = 0; i < t.row_count(); ++i) {
    CHECK(t.text("state")[i] == "estimated");
    if (i > 0) CHECK(t.numbers("free_value")[i] > t.numbers("free_value")[i - 1]);
    check_close("difference of the criterion", t.numbers("criterion_difference")[i], difference(t.numbers("value")[i]), 1e-9);
  }

  // the coefficient of the equation of sigma is its logarithm
  const lm::fitted_profile q = lm::profile(f, d.table, {"sigma", "intercept", "intercept"}, {.points = 0});
  check_close("lower end by the coefficient", std::exp(end(q, "lower")), end(p, "lower"), 1e-13);
  check_close("upper end by the coefficient", std::exp(end(q, "upper")), end(p, "upper"), 1e-13);
  const lm::fitted_profile narrow = lm::profile(f, d.table, {"sigma"}, {.level = 0.5, .points = 0});
  CHECK(end(narrow, "lower") > end(p, "lower"));
  CHECK(end(narrow, "upper") < end(p, "upper"));
}

TEST_CASE("profile: the standard deviation of a grouping, with both ends") {
  const balanced_data d(0.5);
  const lm::fitted_model f = lm::fit(grouped(), d.table, tight);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  const lm::fitted_profile p = lm::profile(f, d.table, standard_deviation);
  const double lowest = d.profile(end(p, "estimate"));
  CHECK(state(p, "lower_state") == "found");
  CHECK(state(p, "upper_state") == "found");
  for (const char* side : {"lower", "upper"})
    check_close(std::string("root at the end, ") + side, std::sqrt(2.0 * (d.profile(end(p, side)) - lowest)), normal_975, 1e-6);
  for (std::size_t i = 0; i < p.points.row_count(); ++i)
    check_close("difference of the criterion", p.points.numbers("criterion_difference")[i],
                d.profile(p.points.numbers("value")[i]) - lowest, 1e-8);
}

TEST_CASE("profile: an interval that begins at zero") {
  const balanced_data d(0.16);
  const lm::fitted_model f = lm::fit(grouped(), d.table, tight);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  const lm::fitted_profile p = lm::profile(f, d.table, standard_deviation);
  const double lowest = d.profile(end(p, "estimate"));
  REQUIRE(2.0 * (d.profile(0.0) - lowest) < normal_975 * normal_975);  // the data admit no variance
  CHECK(state(p, "lower_state") == "domain_end");
  CHECK(end(p, "lower") == 0.0);
  CHECK(state(p, "upper_state") == "found");
  check_close("root at the upper end", std::sqrt(2.0 * (d.profile(end(p, "upper")) - lowest)), normal_975, 1e-6);
}

TEST_CASE("profile: a correlation near one that the data do not determine") {
  constexpr int groups = 20, size = 10;
  numbers x, y;
  std::vector<int> group;
  labels names;
  for (int g = 0; g < groups; ++g) names.push_back("g" + std::to_string(g));
  for (int i = 0; i < groups * size; ++i) {
    const double g = i / size, v = 1.4 * std::cos(1.7 * i);
    group.push_back(i / size), x.push_back(v);
    y.push_back(1.0 + 0.5 * v + (0.9 + 0.15 * v) * std::sin(2.1 * g) + 1.4 * std::sin(2.3 * i + 0.4 * i * i));
  }
  lm::data_table table;
  table.add_column("x", std::move(x)), table.add_column("y", std::move(y));
  table.add_factor("g", std::move(group), names);
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term("x") +
                      lm::random_term("g", {"1", "x"}, {.structure = lm::scaled_structure(lm::unstructured_correlation())});
  const lm::fitted_model f = lm::fit(m, table);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  const lm::fitted_quantity correlation{"mu", f.hyper_table().text("term")[0], "correlation"};
  const lm::fitted_profile p = lm::profile(f, table, correlation, {.points = 0});
  CAPTURE(end(p, "estimate"));
  CHECK(state(p, "lower_state") == "domain_end");
  CHECK(state(p, "upper_state") == "domain_end");
  CHECK(end(p, "lower") == -1.0);
  CHECK(end(p, "upper") == 1.0);
  // followed close to both ends, by a few places
  const lm::result_table& t = p.points;
  CHECK(t.row_count() <= 9);
  CHECK(t.numbers("value").front() < -0.9999);
  CHECK(t.numbers("value").back() > 0.9999);
  for (const double r : t.numbers("signed_root")) CHECK(std::abs(r) < normal_975);

  // the search of confidence_intervals() has the same rule
  const lm::result_table c = lm::confidence_intervals(f, table, {correlation}, {.statistic = lm::lrt_statistic{}});
  CHECK(c.text("lower_state")[0] == "domain_end");
  CHECK(c.text("upper_state")[0] == "domain_end");
}

TEST_CASE("profile: an estimate at the end of its domain") {
  const balanced_data d(0.05);
  const lm::fitted_model f = lm::fit(grouped(), d.table);
  CAPTURE(f.certificate().reason);
  REQUIRE(f.certificate().state == lm::certificate_state::boundary);
  const lm::fitted_profile p = lm::profile(f, d.table, standard_deviation);
  CHECK(state(p, "lower_state") == "domain_end");
  CHECK(end(p, "lower") == 0.0);
  CHECK(state(p, "upper_state") == "found");
  check_close("root at the upper end", std::sqrt(2.0 * (d.profile(end(p, "upper")) - d.profile(0.0))), normal_975, 1e-5);
}

TEST_CASE("profile: beside a lasso the criterion has a value at the estimate") {
  balanced_data d(0.5);
  numbers x;
  for (int i = 0; i < 60; ++i) x.push_back(std::cos(1.7 * i));
  d.table.add_matrix("X", x, 30, 2, lm::matrix_order::row_major);
  lm::model_description m = grouped();
  m.parameter("mu") = lm::intercept_term() + lm::random_term("g") + lm::penalized_term("X", lm::lasso_law({.lambda = lm::hold_value(1.0)}));
  const lm::fitted_profile p = lm::profile(lm::fit(m, d.table, tight), d.table, standard_deviation);
  CHECK((state(p, "lower_state") == "found" && state(p, "upper_state") == "found"));
  for (const auto& s : p.points.text("state")) CHECK(s == "estimated");
}
