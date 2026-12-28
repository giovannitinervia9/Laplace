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
  const lm::named_covariance c = f.covariance(lm::covariance_kind::conditional);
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
  const lm::named_covariance c = f.covariance(lm::covariance_kind::conditional);
  const lm::result_table table = f.coefficient_table(lm::covariance_kind::conditional);
  const std::size_t n = c.names.row_count();
  REQUIRE(n == 11);
  std::vector<int> j;
  for (int k = 0; k < static_cast<int>(f.data().x.size()); ++k)
    if (f.data().roles[static_cast<std::size_t>(k)] == lm::coordinate_role::integrated) j.push_back(k);
  check_close("curvature times the covariance, less 1", distance_from_inverse(curvature_of(f, j), c.values, n), 0.0, 1e-11);
  for (std::size_t a = 0; a < n; ++a) {
    const double e = table.numbers("standard_error")[row_of(
        table, {{"equation", c.names.text("equation")[a]}, {"label", c.names.text("label")[a]}})];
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
  const lm::named_covariance c = f.covariance(lm::covariance_kind::conditional);
  const std::size_t n = c.names.row_count();
  REQUIRE(c.names.text("label")[0] == "intercept");
  const double e = f.coefficient_table(lm::covariance_kind::conditional).numbers("standard_error")[0];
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

TEST_CASE("covariance: with criterion uncertainty on a balanced grouping") {
  constexpr int groups = 6, size = 5;
  numbers y;
  std::vector<int> group;
  for (int i = 0; i < groups * size; ++i) {
    const double effect = 0.5 * (2 * (i / size) - 5), residual = 0.5 * (i % size - 2);
    group.push_back(i / size), y.push_back(2.0 + effect + residual);
  }
  lm::data_table t;
  t.add_column("y", std::move(y));
  t.add_factor("g", std::move(group), {"a", "b", "c", "d", "e", "f"});
  const lm::fitted_model f = lm::fit(grouped(), t, tight);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  const lm::named_covariance cond = f.covariance(lm::covariance_kind::conditional);
  const lm::named_covariance uncert = f.covariance(lm::covariance_kind::with_criterion_uncertainty);
  const lm::named_covariance w = f.criterion_covariance();
  REQUIRE(cond.names.row_count() == 7);
  REQUIRE(w.values.size() == 4);
  const double sd = f.hyper_table().numbers("estimate")[0], sigma = constant(f, "sigma");
  const double k = 5.0 * sd * sd / (5.0 * sd * sd + sigma * sigma);
  const double factor = std::pow(2.0 * k * (1.0 - k), 2) * (w.values[0] - 2.0 * w.values[1] + w.values[3]);
  const std::size_t n = cond.names.row_count(), all = uncert.names.row_count();
  REQUIRE(all == n + 1);  // with that of sigma
  std::vector<std::size_t> at;  // the rows of the equation of the mean
  for (std::size_t a = 0; a < all; ++a)
    if (uncert.names.text("equation")[a] == "mu") at.push_back(a);
    else check_close("variance of log sigma", uncert.values[a * all + a], w.values[3], 1e-13);
  REQUIRE(at.size() == n);
  const auto joint = [&](std::size_t a, std::size_t b) { return uncert.values[at[a] * all + at[b]]; };
  check_close("constant variance", joint(0, 0), cond.values[0], 1e-9);
  double largest = 0.0;
  for (int a = 0; a < groups; ++a)
    for (int b = 0; b < groups; ++b) {
      const double da = 0.5 * (2 * a - 5), db = 0.5 * (2 * b - 5);
      largest = std::max(largest, std::abs(da * db * factor));
    }
  REQUIRE(largest > 0.0);
  for (int a = 0; a < groups; ++a)
    for (int b = 0; b < groups; ++b) {
      const double da = 0.5 * (2 * a - 5), db = 0.5 * (2 * b - 5);
      const auto r = static_cast<std::size_t>(a) + 1, c = static_cast<std::size_t>(b) + 1;
      const double got = joint(r, c) - cond.values[r * n + c];
      const double expected = da * db * factor;
      check_close("effect covariance difference", got / largest, expected / largest, 1e-6);
    }
}

TEST_CASE("covariance: with the coefficients on the criterion it is the inverse of the mixed model equations") {
  et::rng r(29);
  numbers y, x1, x2;
  std::vector<int> group;
  labels names;
  for (int k = 0; k < 6; ++k) {
    names.push_back("g" + std::to_string(k));
    for (int i = 0; i < k + 3; ++i) {
      const double a = r.norm();
      const double b = r.norm() + 0.5 * a;
      x1.push_back(a);
      x2.push_back(b);
      group.push_back(k);
      y.push_back(1.0 + 0.8 * a - 0.4 * b + (0.3 * k - 0.75) + 0.7 * r.norm());
    }
  }
  lm::data_table table;
  table.add_column("y", std::move(y));
  table.add_column("x1", numbers(x1));
  table.add_column("x2", numbers(x2));
  table.add_factor("g", std::vector<int>(group), names);

  const auto model = [](lm::coordinate_role first, lm::coordinate_role second) {
    lm::model_description m;
    m.response("y", lm::named_distrib("gaussian1").hold("sigma", 0.7));
    m.parameter("mu") = lm::intercept_term() + lm::linear_term({"x1", "x2"}).role("x1", first).role("x2", second) +
                        lm::random_term("g", {.hyper = {{"sd", lm::hold_value(0.9)}}});
    return m;
  };

  const lm::fitted_model fits[3] = {
      lm::fit(model(lm::integrated, lm::integrated), table, tight),
      lm::fit(model(lm::on_criterion, lm::on_criterion), table, tight),
      lm::fit(model(lm::on_criterion, lm::integrated), table, tight),
  };

  for (const lm::fitted_model& f : fits) {
    REQUIRE(f.certificate().state == lm::certificate_state::converged);
    const lm::named_covariance c = f.covariance(lm::covariance_kind::with_criterion_uncertainty);
    REQUIRE(c.names.row_count() == 9);
    const labels& cols = c.names.text("label");
    std::vector<numbers> design;
    std::vector<bool> effect;
    design.reserve(9);
    effect.reserve(9);
    for (const std::string& label : cols) {
      if (label == "intercept") {
        design.emplace_back(group.size(), 1.0);
        effect.push_back(false);
      } else if (label == "x1") {
        design.push_back(x1);
        effect.push_back(false);
      } else if (label == "x2") {
        design.push_back(x2);
        effect.push_back(false);
      } else {
        int found = -1;
        for (int k = 0; k < 6; ++k)
          if (label.starts_with("g[g" + std::to_string(k) + "]")) {
            found = k;
            break;
          }
        REQUIRE(found >= 0);
        numbers col(group.size(), 0.0);
        for (std::size_t i = 0; i < group.size(); ++i)
          if (group[i] == found) col[i] = 1.0;
        design.push_back(std::move(col));
        effect.push_back(true);
      }
    }
    numbers A(81, 0.0);
    for (std::size_t a = 0; a < 9; ++a)
      for (std::size_t b = 0; b < 9; ++b) {
        double sum = 0.0;
        for (std::size_t i = 0; i < group.size(); ++i) sum += design[a][i] * design[b][i];
        A[a * 9 + b] = sum / 0.49 + (a == b && effect[a] ? 1.0 / 0.81 : 0.0);
      }
    check_close("mixed model equations times the covariance, less 1",
                distance_from_inverse(A, c.values, 9), 0.0, 1e-12);
  }
  CHECK(fits[1].covariance().names.row_count() == 9);
  CHECK(fits[1].covariance(lm::covariance_kind::conditional).names.row_count() == 7);
}

TEST_CASE("criterion_covariance: a constant beside a smooth is the one that is shown") {
  et::rng r(31);
  numbers y, x;
  for (int i = 0; i < 120; ++i) x.push_back(10.0 * r.unif()), y.push_back(std::sin(x.back()) + 0.3 * r.norm());
  lm::data_table t;
  t.add_column("y", y);
  t.add_column("x", x);
  const auto mean = [] {
    return lm::intercept_term().role(lm::on_criterion) + lm::smooth_term("x", {.dimension = 10});
  };
  // sigma known: the constant is the mean of the response, whatever the smoothness
  lm::model_description known;
  known.response("y", lm::named_distrib("gaussian1").hold("sigma", 0.3));
  known.parameter("mu") = mean();
  // the constants of two equations, each beside a smooth
  lm::model_description both;
  both.response("y", lm::named_distrib("gaussian1"));
  both.parameter("mu") = mean();
  both.parameter("sigma") = lm::intercept_term() + lm::smooth_term("x", {.dimension = 6}).role(lm::integrated);

  int k = 0;
  for (const lm::model_description& m : {known, both}) {
    // the criterion of the second is flat in one lambda, and a search with a small tolerance stalls there
    const lm::fitted_model f = lm::fit(m, t, k == 0 ? tight : lm::fit_options{});
    REQUIRE(f.certificate().state != lm::certificate_state::not_converged);
    REQUIRE(f.data().on_criterion.size() == static_cast<std::size_t>(++k));
    REQUIRE(f.data().centred.size() == static_cast<std::size_t>(k));
    const lm::named_covariance w = f.criterion_covariance();
    const lm::named_covariance c = f.covariance(lm::covariance_kind::with_criterion_uncertainty);
    const std::size_t n = w.names.row_count(), all = c.names.row_count();
    std::vector<std::size_t> in_w, in_c;
    for (std::size_t a = 0; a < n; ++a)
      if (w.names.text("name")[a] == "intercept") in_w.push_back(a);
    for (std::size_t a = 0; a < all; ++a)
      if (c.names.text("label")[a] == "intercept") in_c.push_back(a);
    REQUIRE(in_w.size() == static_cast<std::size_t>(k));
    REQUIRE(in_c.size() == in_w.size());
    for (std::size_t a = 0; a < in_w.size(); ++a) {
      const std::string& equation = w.names.text("equation")[in_w[a]];
      REQUIRE(c.names.text("equation")[in_c[a]] == equation);
      const double e = coefficient(f, equation, "intercept", "standard_error");
      check_close("variance of the constant, against the table", w.values[in_w[a] * (n + 1)] / (e * e), 1.0, 1e-13);
      for (std::size_t b = 0; b < in_w.size(); ++b)
        check_close("the constants, against covariance()",
                    (w.values[in_w[a] * n + in_w[b]] - c.values[in_c[a] * all + in_c[b]]) / (e * e), 0.0, 1e-13);
    }
    if (k == 1) {
      check_close("variance of the mean of the response", w.values[in_w[0] * (n + 1)] / (0.09 / 120.0), 1.0, 1e-13);
      check_close("covariance with the smoothness", w.values[in_w[0] * n + (in_w[0] == 0 ? 1 : 0)] / std::sqrt(0.09 / 120.0), 0.0, 1e-13);
    }
  }
}

TEST_CASE("covariance: what is refused") {
  const linear_data d(40);
  const lm::model_description m = model_description_test::linear_regression();
  const lm::fitted_model f = lm::fit(m, d.table);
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
