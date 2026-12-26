// covariance() and criterion_covariance(): against closed forms, against the matrix that they are the inverse of, and what
// has no covariance.
#include "after_fit_common.hpp"
#include "description_models.hpp"

using namespace after_fit_test;

namespace {

const lm::fit_options tight{.inner_tolerance = 1e-12, .outer_tolerance = 1e-12};

// the matrix of the columns 1, x1, x2 with itself
numbers products(const linear_data& d) {
  numbers a(9, 0.0);
  for (std::size_t i = 0; i < d.y.size(); ++i) {
    const double row[3] = {1.0, d.x1[i], d.x2[i]};
    for (std::size_t j = 0; j < 9; ++j) a[j] += row[j / 3] * row[j % 3];
  }
  return a;
}

struct grouped_data {
  numbers y;
  std::vector<int> g;
  labels names;
  lm::data_table table;
  explicit grouped_data(bool equal_means) {
    et::rng r(5);
    for (int k = 0; k < 10; ++k) {
      const double effect = equal_means ? 0.0 : 1.5 * r.norm();
      names.push_back("g" + std::to_string(k));
      for (const double e : {-1.0, -0.3, 0.4, 0.9}) y.push_back(1.0 + effect + e), g.push_back(k);
    }
    table.add_column("y", y);
    table.add_factor("g", g, names);
  }
};
lm::model_description grouped() {
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + lm::random_term("g");
  return m;
}

}  // namespace

TEST_CASE("covariance: of a linear regression, sigma^2 (X'X)^-1 and 1 / (2 (n - p))") {
  const linear_data d(40);
  const lm::fitted_model f = lm::fit(model_description_test::linear_regression(), d.table, tight);
  const lm::named_covariance c = f.covariance();
  REQUIRE(c.names.row_count() == 3);
  CHECK(c.names.text("label") == labels{"intercept", "x1", "x2"});
  CHECK(c.names.text("equation") == labels{"mu", "mu", "mu"});
  numbers scaled = products(d);
  for (double& v : scaled) v /= constant(f, "sigma") * constant(f, "sigma");
  check_close("X'X / sigma^2 times the covariance, less 1", distance_from_inverse(scaled, c.values, 3), 0.0, 1e-12);

  // one term: the same numbers
  const std::string term = f.coefficient_table().text("term")[row_of(f.coefficient_table(), {{"label", "x1"}})];
  const lm::named_covariance part = f.covariance(lm::covariance_kind::conditional, {term});
  CHECK(part.names.text("label") == labels{"x1", "x2"});
  CHECK(part.values == numbers{c.values[4], c.values[5], c.values[7], c.values[8]});

  const lm::named_covariance w = f.criterion_covariance();
  CHECK(w.names.text("equation") == labels{"sigma"});
  CHECK(w.names.text("name") == labels{"intercept"});
  REQUIRE(w.values.size() == 1);
  check_close("variance of log sigma", w.values[0], 1.0 / 74.0, 1e-7);
}

TEST_CASE("covariance: without a criterion it has every coefficient that is not held") {
  const linear_data d(40);
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term({"x1", "x2"}).hold("x2", -1.0);
  const lm::fitted_model f = lm::fit(m, d.table, {.method = lm::fit_method::penalized_likelihood, .inner_tolerance = 1e-12});
  const lm::named_covariance c = f.covariance();
  CHECK(c.names.text("label") == labels{"intercept", "x1", "intercept"});
  check_close("variance of log sigma", c.values.at(8), 1.0 / 80.0, 1e-9);
  check_close("covariance of log sigma and the slope", c.values[5], 0.0, 1e-9);
  CHECK(error_of([&] { (void)f.criterion_covariance(); }).code() == code::not_applicable);
}

TEST_CASE("covariance: of effects it is the inverse of the curvature, with the variances of the table") {
  const grouped_data d(false);
  const lm::fitted_model f = lm::fit(grouped(), d.table);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  const lm::named_covariance c = f.covariance();
  const std::size_t n = c.names.row_count();
  REQUIRE(n == 11);
  std::vector<int> j;
  for (int k = 0; k < static_cast<int>(f.data().x.size()); ++k)
    if (f.data().roles[static_cast<std::size_t>(k)] == lm::coordinate_role::integrated) j.push_back(k);
  check_close("curvature times the covariance, less 1", distance_from_inverse(curvature_of(f, j), c.values, n), 0.0, 1e-11);
  for (std::size_t a = 0; a < n; ++a) {
    const double e = coefficient(f, c.names.text("equation")[a], c.names.text("label")[a], "standard_error");
    check_close("a variance", c.values[a * n + a], e * e, 1e-12);
    for (std::size_t b = 0; b < n; ++b) CHECK(c.values[a * n + b] == c.values[b * n + a]);
  }
  const lm::named_covariance w = f.criterion_covariance();
  CHECK(w.names.text("name") == labels{"sd[1]", "intercept"});
  check_close("variance of the logarithm of the standard deviation", w.values.at(0),
              std::pow(f.hyper_table().numbers("free_standard_error")[0], 2), 1e-13);
}

TEST_CASE("covariance: a constant shown with its smooth has the covariance of what is shown") {
  et::rng r(16);
  numbers y, x;
  for (int i = 0; i < 120; ++i) x.push_back(10.0 * r.unif()), y.push_back(std::sin(x.back()) + 0.3 * r.norm());
  lm::data_table t;
  t.add_column("y", y);
  t.add_column("x", x);
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + lm::smooth_term("x", {.dimension = 10});
  const lm::fitted_model f = lm::fit(m, t);
  REQUIRE(f.data().centred.size() == 1);
  const lm::named_covariance c = f.covariance();
  const std::size_t n = c.names.row_count();
  REQUIRE(c.names.text("label")[0] == "intercept");
  const double e = coefficient(f, "mu", "intercept", "standard_error");
  check_close("variance of the constant", c.values[0], e * e, 1e-12);
  // the mean of the response is the constant: with a Gaussian law it does not covary with a curve of mean zero
  check_close("variance of the constant, sigma^2 / n", c.values[0], std::pow(constant(f, "sigma"), 2) / 120.0, 1e-9);
  for (std::size_t b = 1; b < n; ++b) check_close("covariance with the curve", c.values[b], 0.0, 1e-9);
}

TEST_CASE("covariance: a coefficient at its kink has none, and an estimate at the end of its domain neither") {
  et::rng r(23);
  numbers y, x;
  for (int i = 0; i < 60; ++i) {
    for (int j = 0; j < 3; ++j) x.push_back(r.norm());
    y.push_back(1.0 + 1.5 * x[x.size() - 3] + 0.5 * r.norm());
  }
  lm::data_table t;
  t.add_column("y", y);
  t.add_matrix("X", x, 60, 3, lm::matrix_order::row_major);
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + lm::penalized_term("X", lm::lasso_law({.lambda = lm::hold_value(40.0)}));
  const lm::fitted_model f = lm::fit(m, t, {.method = lm::fit_method::penalized_likelihood, .inner_tolerance = 1e-12});
  const lm::named_covariance c = f.covariance();
  const auto& table = f.coefficient_table();
  std::vector<int> off;
  numbers kept;
  const std::size_t n = c.names.row_count();
  for (std::size_t a = 0; a < n; ++a) {
    const bool kink = table.text("state")[a] == "at_kink";
    if (!kink) off.push_back(static_cast<int>(a));
    for (std::size_t b = 0; b < n; ++b) {
      const bool none = kink || table.text("state")[b] == "at_kink";
      CHECK(std::isnan(c.values[a * n + b]) == none);
      if (!none) kept.push_back(c.values[a * n + b]);
    }
  }
  REQUIRE(off.size() < n);
  check_close("curvature times the covariance off the kinks, less 1",
              distance_from_inverse(curvature_of(f, off), kept, off.size()), 0.0, 1e-11);

  const grouped_data d(true);
  const lm::fitted_model b = lm::fit(grouped(), d.table);
  REQUIRE(b.certificate().state == lm::certificate_state::boundary);
  const lm::named_covariance w = b.criterion_covariance();
  REQUIRE(w.values.size() == 4);
  for (std::size_t k = 0; k < 3; ++k) CHECK(std::isnan(w.values[k]));
  check_close("the other variance", w.values[3], std::pow(coefficient(b, "sigma", "intercept", "standard_error"), 2), 1e-13);
}

TEST_CASE("covariance: a coefficient that the data do not determine has none") {
  linear_data d(40);
  et::rng r(3);
  numbers x3;
  for (const double x : d.x1) x3.push_back(x + 1e-7 * r.norm());
  d.table.add_column("x3", x3);
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1").hold("sigma", 1.0));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term({"x1", "x2", "x3"});
  const lm::fitted_model f = lm::fit(m, d.table);
  REQUIRE(f.certificate().state == lm::certificate_state::unknown);
  const lm::named_covariance c = f.covariance();
  REQUIRE(c.names.text("label") == labels{"intercept", "x1", "x2", "x3"});
  for (std::size_t a = 0; a < 4; ++a)
    for (std::size_t b = 0; b < 4; ++b) CHECK(std::isnan(c.values[a * 4 + b]) == (a % 2 == 1 || b % 2 == 1));
}

TEST_CASE("covariance: what is refused") {
  const linear_data d(40);
  const lm::model_description m = model_description_test::linear_regression();
  const lm::fitted_model f = lm::fit(m, d.table);
  CHECK(error_of([&] { (void)f.covariance(lm::covariance_kind::with_criterion_uncertainty); }).code() == code::not_applicable);
  const auto unknown = error_of([&] { (void)f.covariance(lm::covariance_kind::conditional, {"x9"}); });
  CHECK(unknown.code() == code::unknown_name);
  CHECK(unknown.place().term == "x9");

  lm::model_description on;
  on.response("y", lm::named_distrib("gaussian1"));
  on.parameter("mu") = lm::intercept_term();
  on.parameter("sigma") = lm::intercept_term() + lm::linear_term("x1");
  const lm::fitted_model g = lm::fit(on, d.table);
  const std::string term = g.coefficient_table().text("term")[row_of(g.coefficient_table(), {{"label", "x1"}})];
  CHECK(error_of([&] { (void)g.covariance(lm::covariance_kind::conditional, {term}); }).code() == code::not_applicable);

  const lm::fitted_model stopped = lm::fit(m, d.table, {.outer_tolerance = 1e-14, .iteration_budget = 1});
  REQUIRE(stopped.certificate().state == lm::certificate_state::not_converged);
  CHECK(error_of([&] { (void)stopped.covariance(); }).code() == code::not_applicable);
  CHECK(error_of([&] { (void)stopped.criterion_covariance(); }).code() == code::not_applicable);
}
