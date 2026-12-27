// The candidates asked of the data, and several hyperparameters with candidates.
#include "selection_common.hpp"

using namespace selection_test;

namespace {

lm::fit_options in_two_parts() { return by_rule(lm::cross_validation({.folds = 2})); }

bool all_zero(const numbers& b) {
  return std::ranges::all_of(b, [](double v) { return v == 0.0; });
}

lm::distrib_description known_sigma() { return lm::named_distrib("gaussian1").hold("sigma", 1.0); }

lm::fitted_model at_value(const path_reference& r, const lm::distrib_description& law) {
  return lm::fit(penalized_model(known_sigma(), law), r.table, {.inner_tolerance = 1e-12});
}

}  // namespace

TEST_CASE("selection grid: the first candidate is the weakest penalty with every coefficient at zero") {
  const path_reference r("orthogonal_known", "lasso");
  // n times the largest least squares coefficient in absolute value: the columns are orthogonal and sigma is 1
  double strongest = 0.0;
  for (int j = 0; j < r.p; ++j) {
    double product = 0.0;
    for (int i = 0; i < r.n; ++i) product += r.x[static_cast<std::size_t>(i * r.p + j)] * r.y[static_cast<std::size_t>(i)];
    strongest = std::fmax(strongest, std::fabs(product));
  }
  const lm::hyper_setting grid = lm::candidate_values(lm::grid_from_data(4, 0.1));
  const auto check_grid = [&](const std::string& name, const lm::distrib_description& law, const std::string& column,
                              double first, double ratio, const auto& held) {
    CAPTURE(name);
    const lm::fitted_model f = lm::fit(penalized_model(known_sigma(), law), r.table, in_two_parts());
    const numbers& v = f.selection_table().numbers("mu, penalized(X), " + column);
    REQUIRE(v.size() == 4);
    check_close("strongest value", v[0], first, 1e-10);
    for (std::size_t i = 1; i < 4; ++i) check_close("spacing", v[i] / v[i - 1], ratio, 1e-13);
    CHECK(f.selection()->fits == 4 * 3 + 2);
    CHECK(f.plan().fit_count == 4 * 3 + 2);
    CHECK(!all_zero(path_coefficients(f, 1)));
    CHECK(all_zero(own_coefficients(at_value(r, held(first * (ratio < 1.0 ? 1.001 : 0.999))), r.p)));
    CHECK(!all_zero(own_coefficients(at_value(r, held(first * (ratio < 1.0 ? 0.999 : 1.001))), r.p)));
  };
  const double step = std::pow(0.1, 1.0 / 3.0);
  check_grid("lasso", lm::lasso_law({.lambda = grid}), "lambda", strongest, step,
             [](double v) { return lm::lasso_law({.lambda = lm::hold_value(v)}); });
  check_grid("elastic net", lm::elastic_net_law({.lambda = grid, .alpha = lm::hold_value(0.4)}), "lambda",
             strongest / 0.4, step,
             [](double v) { return lm::elastic_net_law({.lambda = lm::hold_value(v), .alpha = lm::hold_value(0.4)}); });
  check_grid("laplace1", lm::named_distrib("laplace1").hyper("sigma", grid).hold("mu", 0.0), "sigma", 1.0 / strongest,
             1.0 / step,
             [](double v) { return lm::named_distrib("laplace1").hold("sigma", v).hold("mu", 0.0); });
}

TEST_CASE("selection grid: the strongest value is read at the fit without the coefficients") {
  const path_reference r("poisson", "lasso");
  // beside a factor the fit without the coefficients has the mean of each level, which no start gives
  const auto rows = reference_rows("selection_path_data.csv", "poisson");
  std::map<std::string, std::pair<double, double>> level;  // sum and number of rows
  for (std::size_t i = 0; i < rows.size(); ++i) level[rows[i][2]].first += r.y[i], level[rows[i][2]].second += 1.0;
  REQUIRE(level.size() == 3);
  double strongest = 0.0;
  for (int j = 0; j < r.p; ++j) {
    double product = 0.0;
    for (std::size_t i = 0; i < rows.size(); ++i) {
      const auto& [sum, count] = level.at(rows[i][2]);
      product += r.x[i * static_cast<std::size_t>(r.p) + static_cast<std::size_t>(j)] * (r.y[i] - sum / count);
    }
    strongest = std::fmax(strongest, std::fabs(product));
  }
  lm::model_description m;
  m.response("y", lm::named_distrib("poisson"));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term("part") +
                      lm::penalized_term("X", lm::lasso_law({.lambda = lm::candidate_values(lm::grid_from_data(3, 0.1))}));
  const lm::fitted_model f = lm::fit(m, r.table, in_two_parts());
  check_close("strongest value, poisson", f.selection_table().numbers("mu, penalized(X), lambda")[0], strongest, 1e-9);
}

TEST_CASE("selection grid: values of a scale start from the smallest, the strongest penalty") {
  const path_reference r("orthogonal_known", "lasso");
  const lm::fitted_model f = lm::fit(
      penalized_model(known_sigma(),
                      lm::named_distrib("laplace1").hyper("sigma", lm::candidate_values({0.2, 0.05, 0.5})).hold("mu", 0.0)),
      r.table, in_two_parts());
  CHECK(f.selection_table().numbers("mu, penalized(X), sigma") == numbers{0.05, 0.2, 0.5});
}

TEST_CASE("selection grid: on the marginal criterion the first candidate has every coefficient at zero") {
  const path_reference r("orthogonal_10", "lasso");
  const lm::fitted_model f = lm::fit(
      penalized_model(lm::named_distrib("gaussian1"),
                      lm::lasso_law({.lambda = lm::candidate_values(lm::grid_from_data(5, 0.05))})),
      r.table, by_rule(lm::marginal_criterion_rule()));
  CHECK(f.selection_table().row_count() == 5);
  CHECK(all_zero(path_coefficients(f, 0)));
  CHECK(!all_zero(path_coefficients(f, 4)));
}

TEST_CASE("selection grid: two hyperparameters give every combination, the strength fastest") {
  const path_reference r("orthogonal_known", "lasso");
  const lm::fitted_model f = lm::fit(
      penalized_model(known_sigma(), lm::elastic_net_law({.lambda = lm::candidate_values({2.0, 20.0, 8.0}),
                                                          .alpha = lm::candidate_values({0.9, 0.3})})),
      r.table, in_two_parts());
  const lm::result_table& t = f.selection_table();
  CHECK(t.numbers("mu, penalized(X), alpha") == numbers{0.3, 0.3, 0.3, 0.9, 0.9, 0.9});
  CHECK(t.numbers("mu, penalized(X), lambda") == numbers{20.0, 8.0, 2.0, 20.0, 8.0, 2.0});
  CHECK(f.plan().candidate_count == 6);
  for (std::size_t i = 0; i < 6; ++i) {
    const numbers a = path_coefficients(f, i);
    const numbers b = own_coefficients(
        at_value(r, lm::elastic_net_law({.lambda = lm::hold_value(t.numbers("mu, penalized(X), lambda")[i]),
                                         .alpha = lm::hold_value(t.numbers("mu, penalized(X), alpha")[i])})), r.p);
    for (std::size_t j = 0; j < a.size(); ++j) check_close("coefficient", a[j], b[j], 1e-9);
  }

  // a grid from the data for each value of the other hyperparameter
  const lm::fitted_model g = lm::fit(
      penalized_model(known_sigma(), lm::elastic_net_law({.lambda = lm::candidate_values(lm::grid_from_data(2, 0.5)),
                                                          .alpha = lm::candidate_values({0.25, 0.5})})),
      r.table, in_two_parts());
  const numbers& lambda = g.selection_table().numbers("mu, penalized(X), lambda");
  REQUIRE(lambda.size() == 4);
  check_close("strength over the shape", lambda[0], 2.0 * lambda[2], 1e-13);
  CHECK(all_zero(path_coefficients(g, 0)));
  CHECK(all_zero(path_coefficients(g, 2)));
}

TEST_CASE("selection grid: a shared strength counts once") {
  const path_reference r("orthogonal_10", "lasso");
  const lm::hyper_setting one = lm::candidate_values({6.0, 24.0}).shared("rate");
  lm::model_description m = penalized_model(lm::named_distrib("gaussian1"), lm::lasso_law({.lambda = one}));
  m.parameter("sigma") = lm::intercept_term() + lm::penalized_term("X", lm::lasso_law({.lambda = one}));
  lm::fit_options o = in_two_parts();
  o.method = lm::fit_method::penalized_likelihood;
  o.outer_tolerance.reset();
  const lm::fitted_model f = lm::fit(m, r.table, o);
  CHECK(f.selection_table().numbers("rate") == numbers{24.0, 6.0});
  CHECK(path_coefficients(f, 0).size() == 20);
  CHECK(f.hyper_table().numbers("estimate")[0] == f.hyper_table().numbers("estimate")[1]);
}
