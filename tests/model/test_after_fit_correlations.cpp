// correlation_table() for blocks of effects: two and three columns, a held correlation, one column, and refusal of
// predicted_correlations() on a univariate response.
#include "after_fit_common.hpp"

using namespace after_fit_test;

namespace {

constexpr double hyper_bound = 1e-12;
constexpr double fd_step = 1e-5;
constexpr double fd_se_bound = 1e-7;
constexpr double held_bound = 1e-14;

struct two_col_data {
  numbers y, x;
  std::vector<int> g;
  labels names;
  lm::data_table table;

  two_col_data() {
    et::rng r(81);
    for (int k = 0; k < 30; ++k) {
      names.push_back("g" + std::to_string(k));
      const double z0 = r.norm(), z1 = r.norm();
      const double b0 = 0.9 * z0;
      const double b1 = 0.7 * (0.5 * z0 + std::sqrt(0.75) * z1);
      for (int m = 0; m < 8; ++m) {
        const double xi = r.norm();
        g.push_back(k);
        x.push_back(xi);
        y.push_back(1.0 + 0.4 * xi + b0 + b1 * xi + 0.4 * r.norm());
      }
    }
    table.add_column("y", y);
    table.add_column("x", x);
    table.add_factor("g", g, names);
  }
};

struct three_col_data {
  numbers y, x1, x2;
  std::vector<int> g;
  labels names;
  lm::data_table table;

  three_col_data() {
    et::rng r(82);
    for (int k = 0; k < 40; ++k) {
      names.push_back("g" + std::to_string(k));
      const double z0 = r.norm(), z1 = r.norm(), z2 = r.norm();
      const double b0 = 0.9 * z0;
      const double b1 = 0.7 * (0.4 * z0 + std::sqrt(0.84) * z1);
      const double b2 = 0.8 * (-0.3 * z0 + 0.4 * z1 + std::sqrt(0.75) * z2);
      for (int m = 0; m < 12; ++m) {
        const double a = r.norm(), b = r.norm();
        g.push_back(k);
        x1.push_back(a);
        x2.push_back(b);
        y.push_back(0.5 + 0.3 * a - 0.2 * b + b0 + b1 * a + b2 * b + 0.4 * r.norm());
      }
    }
    table.add_column("y", y);
    table.add_column("x1", x1);
    table.add_column("x2", x2);
    table.add_factor("g", g, names);
  }
};

}  // namespace

TEST_CASE("correlation_table: random intercept and slope match hyper_table") {
  const two_col_data d;
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term("x") + lm::random_term("g", {"1", "x"});
  const lm::fitted_model f = lm::fit(m, d.table);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  const lm::result_table c = f.correlation_table();
  REQUIRE(c.row_count() == 1);
  CHECK(c.text("first")[0] == "1");
  CHECK(c.text("second")[0] == "x");
  CHECK(c.text("state")[0] == "estimated");
  const lm::result_table& h = f.hyper_table();
  const std::size_t row = row_of(h, {{"name", "correlation"}});
  check_close("correlation estimate", c.numbers("estimate")[0], h.numbers("estimate")[row], hyper_bound);
  check_close("correlation standard error", c.numbers("standard_error")[0], h.numbers("standard_error")[row], hyper_bound);
}

TEST_CASE("correlation_table: three columns against covariance_of_block and central differences") {
  const three_col_data d;
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term({"x1", "x2"}) + lm::random_term("g", {"1", "x1", "x2"});
  const lm::fitted_model f = lm::fit(m, d.table);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  const lm::result_table c = f.correlation_table();
  REQUIRE(c.row_count() == 3);
  CHECK(c.text("first") == labels{"1", "1", "x1"});
  CHECK(c.text("second") == labels{"x1", "x2", "x2"});
  CHECK(c.text("state") == labels{"estimated", "estimated", "estimated"});

  const lm::penalized_block& b = f.data().penalties.blocks.at(0);
  const numbers& free = f.hyper_table().numbers("free_estimate");
  REQUIRE(free.size() == b.table.hyperparameters.size());
  const lm::block_covariance cov = lm::covariance_of_block(b.table, free);
  const std::size_t indices[3] = {1 * 3 + 0, 2 * 3 + 0, 2 * 3 + 1};
  for (std::size_t p = 0; p < 3; ++p)
    check_close("correlation estimate", c.numbers("estimate")[p], cov.correlation[indices[p]], hyper_bound);

  const lm::named_covariance w = f.criterion_covariance();
  const std::size_t n = w.names.row_count();
  std::vector<numbers> g(3, numbers(n, 0.0));
  for (std::size_t k = 0; k < free.size(); ++k) {
    const int a = b.sources[k].coordinate;
    if (a < 0) continue;
    numbers plus = free, minus = free;
    plus[k] += fd_step;
    minus[k] -= fd_step;
    const numbers cp = lm::covariance_of_block(b.table, plus).correlation;
    const numbers cm = lm::covariance_of_block(b.table, minus).correlation;
    for (std::size_t p = 0; p < 3; ++p)
      g[p][static_cast<std::size_t>(a)] += (cp[indices[p]] - cm[indices[p]]) / (2.0 * fd_step);
  }
  for (std::size_t p = 0; p < 3; ++p) {
    double var = 0.0;
    for (std::size_t a = 0; a < n; ++a)
      for (std::size_t q = 0; q < n; ++q) var += g[p][a] * g[p][q] * w.values[a * n + q];
    check_close("correlation standard error", c.numbers("standard_error")[p], std::sqrt(var), fd_se_bound);
  }
}

TEST_CASE("correlation_table: held correlation, one column, and predicted_correlations refused") {
  const two_col_data d;
  lm::model_description held;
  held.response("y", lm::named_distrib("gaussian1"));
  held.parameter("mu") = lm::intercept_term() + lm::linear_term("x") +
                         lm::random_term("g", {"1", "x"}, {.hyper = {{"correlation", lm::hold_value(0.5)}}});
  const lm::fitted_model fh = lm::fit(held, d.table);
  REQUIRE(fh.certificate().state == lm::certificate_state::converged);
  const lm::result_table ch = fh.correlation_table();
  REQUIRE(ch.row_count() == 1);
  check_close("held correlation", ch.numbers("estimate")[0], 0.5, held_bound);
  CHECK(std::isnan(ch.numbers("standard_error")[0]));
  CHECK(ch.text("state")[0] == "held");

  lm::model_description one;
  one.response("y", lm::named_distrib("gaussian1"));
  one.parameter("mu") = lm::intercept_term() + lm::random_term("g");
  const lm::fitted_model fo = lm::fit(one, d.table);
  CHECK(fo.correlation_table().row_count() == 0);
  CHECK(error_of([&] { (void)fo.fitted_value_table({lm::predicted_correlations()}); }).code() == code::not_applicable);
  CHECK(error_of([&] { (void)fo.predict(d.table, {.quantities = {lm::predicted_correlations()}}); }).code() ==
        code::not_applicable);
}
