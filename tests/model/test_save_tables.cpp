// Round-trip saving of linear, additive, crossed and lasso fits.
#include "../../src/model/fitted_model_data.hpp"
#include "fit_common.hpp"
#include "save_common.hpp"

#include <cmath>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

using namespace save_test;

namespace {

lm::data_table linear_factor_data() {
  engine_test::rng r(101);
  constexpr int n = 45;
  std::vector<double> y, x1, x2;
  std::vector<int> f;
  y.reserve(n);
  x1.reserve(n);
  x2.reserve(n);
  f.reserve(n);
  const double shift[3] = {0.0, 0.7, -0.5};
  for (int i = 0; i < n; ++i) {
    const int level = i % 3;
    const double a = 2.0 * r.unif() - 1.0;
    const double b = r.unif();
    x1.push_back(a);
    x2.push_back(b);
    f.push_back(level);
    y.push_back(1.2 + 0.6 * a - 0.9 * b + shift[level] + 0.4 * r.norm());
  }
  lm::data_table t;
  t.add_column("y", std::move(y));
  t.add_column("x1", std::move(x1));
  t.add_column("x2", std::move(x2));
  t.add_factor("f", std::move(f), {"a", "b", "c"});
  return t;
}

lm::data_table linear_factor_new_rows() {
  lm::data_table t;
  t.add_column("x1", std::vector<double>{-0.5, 0.2, 0.8});
  t.add_column("x2", std::vector<double>{0.1, 0.5, 0.9});
  t.add_factor("f", std::vector<int>{0, 1, 2}, {"a", "b", "c"});
  return t;
}

lm::model_description linear_factor_model() {
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term({"x1", "x2", "f"});
  return m;
}

}  // namespace

TEST_CASE("save: linear regression with two covariates and a factor") {
  const lm::data_table data = linear_factor_data();
  const lm::data_table new_rows = linear_factor_new_rows();
  const lm::fitted_model fit = lm::fit(linear_factor_model(), data);
  CAPTURE(fit.certificate().reason);
  CHECK(fit.certificate().state == lm::certificate_state::converged);
  check_saved(fit, &new_rows);
}

TEST_CASE("save: coefficients that two terms share") {
  const lm::data_table data = linear_factor_data();
  const lm::data_table new_rows = linear_factor_new_rows();
  lm::model_description m = linear_factor_model();
  m.parameter("mu") = lm::intercept_term().share("intercept", "a") + lm::linear_term({"x1", "f"}).share("f[c]", "c");
  m.parameter("sigma") = lm::intercept_term().share("intercept", "a") + lm::linear_term({"x2", "f"}).share("f[c]", "c");
  const lm::fitted_model fit = lm::fit(m, data);
  CHECK(fit.certificate().state == lm::certificate_state::converged);
  check_saved(fit, &new_rows);
  const std::string term = fit.data().lowered.terms.back().term;
  REQUIRE(fit.data().lowered.terms.back().coordinates.size() == 3);
  check_same_answer("term_table", fit, lm::fitted_model_from_bytes(lm::fitted_model_to_bytes(fit)),
                    [&](const lm::fitted_model& f) { return f.term_table("sigma", term, new_rows); });
}

TEST_CASE("save: linear regression by penalized likelihood") {
  const lm::data_table data = linear_factor_data();
  const lm::data_table new_rows = linear_factor_new_rows();
  const lm::fitted_model fit =
      lm::fit(linear_factor_model(), data, {.method = lm::fit_method::penalized_likelihood});
  CAPTURE(fit.certificate().reason);
  CHECK(fit.certificate().state == lm::certificate_state::converged);
  check_saved(fit, &new_rows);
}

TEST_CASE("save: additive model with smooth, smooth by factor, random intercept and term_table") {
  engine_test::rng r(102);
  constexpr int n = 96;
  constexpr int groups = 6;
  std::vector<double> y, x, z;
  std::vector<int> g, grp;
  y.reserve(n);
  x.reserve(n);
  z.reserve(n);
  g.reserve(n);
  grp.reserve(n);
  std::vector<double> grp_eff;
  std::vector<std::string> grp_names;
  for (int k = 0; k < groups; ++k) {
    grp_eff.push_back(0.6 * r.norm());
    grp_names.push_back("g" + std::to_string(k));
  }
  for (int i = 0; i < n; ++i) {
    const double xi = r.unif();
    const double zi = r.unif();
    const int gi = i % 2;
    const int grpi = i % groups;
    x.push_back(xi);
    z.push_back(zi);
    g.push_back(gi);
    grp.push_back(grpi);
    const double by_curve = gi == 0 ? 0.5 * std::sin(4.0 * zi) : -0.4 * std::cos(4.0 * zi);
    y.push_back(1.0 + std::sin(5.0 * xi) + by_curve + grp_eff[static_cast<std::size_t>(grpi)] + 0.3 * r.norm());
  }
  lm::data_table data;
  data.add_column("y", std::move(y));
  data.add_column("x", std::move(x));
  data.add_column("z", std::move(z));
  data.add_factor("g", std::move(g), {"a", "b"});
  data.add_factor("grp", std::move(grp), grp_names);

  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term("g") + lm::smooth_term("x", {.dimension = 6}) +
                      lm::smooth_term("z", {.dimension = 6, .by = "g"}) + lm::random_term("grp");

  const lm::fitted_model fit = lm::fit(m, data);
  CAPTURE(fit.certificate().reason);
  CHECK(fit.certificate().state == lm::certificate_state::converged);

  lm::data_table new_rows;
  new_rows.add_column("x", std::vector<double>{0.2, 0.5, 0.8});
  new_rows.add_column("z", std::vector<double>{0.3, 0.6, 0.7});
  new_rows.add_factor("g", std::vector<int>{0, 1, 0}, {"a", "b"});
  new_rows.add_factor("grp", std::vector<int>{0, 2, 5}, grp_names);
  check_saved(fit, &new_rows);

  lm::data_table grid;
  grid.add_column("x", std::vector<double>{0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9});
  const lm::fitted_model back = lm::fitted_model_from_bytes(lm::fitted_model_to_bytes(fit));
  CHECK(fit.term_table("mu", "smooth(x)", grid).row_count() == 7);
  check_same_answer("term_table(smooth(x))", fit, back,
                    [&](const lm::fitted_model& model) { return model.term_table("mu", "smooth(x)", grid); });
}

TEST_CASE("save: two crossed groupings") {
  constexpr int plates = 8;
  constexpr int samples = 4;
  constexpr int n = plates * samples * 2;
  engine_test::rng r(103);
  std::vector<double> plate_eff, sample_eff, y;
  for (int k = 0; k < plates; ++k) plate_eff.push_back(0.7 * r.norm());
  for (int k = 0; k < samples; ++k) sample_eff.push_back(1.1 * r.norm());
  std::vector<int> plate, sample;
  for (int i = 0; i < n; ++i) {
    const int p = i % plates;
    const int s = (i / plates) % samples;
    plate.push_back(p);
    sample.push_back(s);
    y.push_back(2.5 + plate_eff[static_cast<std::size_t>(p)] + sample_eff[static_cast<std::size_t>(s)] +
                0.4 * r.norm());
  }
  std::vector<std::string> plate_names, sample_names;
  for (int k = 0; k < plates; ++k) plate_names.push_back("p" + std::to_string(k));
  for (int k = 0; k < samples; ++k) sample_names.push_back("s" + std::to_string(k));

  lm::data_table data;
  data.add_column("y", std::move(y));
  data.add_factor("plate", std::move(plate), plate_names);
  data.add_factor("sample", std::move(sample), sample_names);

  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + lm::random_term("plate") + lm::random_term("sample");

  const lm::fitted_model fit = lm::fit(m, data);
  CAPTURE(fit.certificate().reason);
  CHECK(fit.certificate().state == lm::certificate_state::converged);

  lm::data_table new_rows;
  new_rows.add_factor("plate", std::vector<int>{0, 3, 7}, plate_names);
  new_rows.add_factor("sample", std::vector<int>{1, 2, 0}, sample_names);
  check_saved(fit, &new_rows);
}

TEST_CASE("save: lasso with held rate and at least one coefficient at the kink") {
  constexpr int n = 60;
  constexpr int p = 6;
  engine_test::rng r(23);
  std::vector<double> y, x;
  y.reserve(n);
  x.reserve(static_cast<std::size_t>(n * p));
  for (int i = 0; i < n; ++i) {
    double mean = 1.0;
    for (int j = 0; j < p; ++j) {
      const double xij = r.norm();
      x.push_back(xij);
      mean += (j == 0 ? 1.5 : j == 1 ? -0.8 : 0.0) * xij;
    }
    y.push_back(mean + 0.5 * r.norm());
  }
  lm::data_table data;
  data.add_column("y", std::move(y));
  data.add_matrix("X", x, n, p, lm::matrix_order::row_major);

  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") =
      lm::intercept_term() + lm::penalized_term("X", lm::lasso_law({.lambda = lm::hold_value(20.0)}));

  const lm::fitted_model fit = lm::fit(m, data, {.method = lm::fit_method::penalized_likelihood});
  CAPTURE(fit.certificate().reason);
  CHECK(fit.certificate().state == lm::certificate_state::converged);
  REQUIRE(!fit.certificate().coefficients_at_kink.empty());

  std::vector<double> x_new(static_cast<std::size_t>(3 * p), 0.0);
  x_new[0] = 1.0;
  x_new[p + 1] = -1.0;
  x_new[2 * p + 2] = 0.5;
  lm::data_table new_rows;
  new_rows.add_matrix("X", x_new, 3, p, lm::matrix_order::row_major);
  check_saved(fit, &new_rows);
}

TEST_CASE("save: a standard deviation chosen among candidates, by each rule") {
  engine_test::rng r(31);
  std::vector<double> y;
  std::vector<int> g;
  for (int i = 0; i < 60; ++i) {
    g.push_back(i % 6);
    y.push_back(1.0 + 0.5 * (i % 6 - 2.5) + 0.4 * r.norm());
  }
  lm::data_table data;
  data.add_column("y", std::move(y));
  data.add_factor("g", std::move(g), {"a", "b", "c", "d", "e", "f"});
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() +
                      lm::random_term("g", {"1"}, {.hyper = {{"sd", lm::candidate_values({0.25, 0.5, 1.0})}}});
  for (const lm::selection_rule& rule : {lm::marginal_criterion_rule(), lm::cross_validation({.folds = 3}),
                                        lm::information_criterion("conditional_bic", 6.0)}) {
    const lm::fitted_model fit = lm::fit(m, data, {.selection = rule, .seed = 18446744073709551615u});
    REQUIRE(fit.selection().has_value());
    CHECK(fit.selection_table().row_count() == 3);
    check_saved(fit);
  }
}
