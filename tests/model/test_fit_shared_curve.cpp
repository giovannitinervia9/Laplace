// fit() with a smooth in a value that two equations read, one of them without a constant, against the same model written
// with the basis as columns, and with the column mirrored; and the constants and the curve that the tables of proportional
// odds show.
#include "shared_constant_common.hpp"

using namespace shared_constant_test;

namespace {

constexpr double bound_value = 1e-11;
constexpr double bound_estimate = 1e-6;
constexpr double bound_exact = 1e-14;

const lm::fit_options tight{.inner_tolerance = 1e-12, .outer_tolerance = 1e-9};

double mean_of(const numbers& v) {
  double s = 0.0;
  for (const double one : v) s += one / static_cast<double>(v.size());
  return s;
}

// mu = v, log sigma = 1 + v
lm::model_description of_scale(const lm::term_sum& smooth) {
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  const auto v = m.value("v", smooth);
  m.parameter("mu") = v;
  m.parameter("sigma") = lm::intercept_term() + v;
  return m;
}

}  // namespace

TEST_CASE("fit: mu is a smooth, and log sigma a constant plus the same smooth") {
  curve_data d(200);
  d.table.add_matrix("B", basis_at(d.x), 200, functions, lm::matrix_order::row_major);
  d.table.add_auxiliary_matrix("S", lm::dense_matrix(penalty_matrix(), functions, functions, lm::matrix_order::row_major));
  const lm::fitted_model f = lm::fit(of_scale(curve("x")), d.table, tight);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  const lm::fitted_model hand = lm::fit(of_scale(lm::penalized_term("B", lm::quadratic_law("S"))), d.table, tight);
  check_close("scale, by hand: criterion", f.criterion().value, hand.criterion().value, bound_value);
  check_close("scale, by hand: log lambda", std::log(lambda_of(f)), std::log(lambda_of(hand)), bound_estimate);
  check_close("scale, by hand: constant", coefficient(f, "sigma", "intercept"), coefficient(hand, "sigma", "intercept"), bound_estimate);
  for (int j = 1; j <= functions; ++j) {
    const std::string k = "[" + std::to_string(j) + "]";
    check_close("scale, by hand: coefficient " + k, coefficient(f, "v", "basis" + k), coefficient(hand, "v", "B" + k), bound_estimate);
  }

  const lm::fitted_model turned = lm::fit(of_scale(curve("m")), d.table, tight);
  check_close("scale, mirrored: criterion", f.criterion().value, turned.criterion().value, bound_value);
  for (const char* column : {"mu", "sigma"})
    for (std::size_t i = 0; i < d.x.size(); i += 20)
      check_close(std::string("scale, mirrored: ") + column, f.row_table().numbers(column)[i], turned.row_table().numbers(column)[i], bound_estimate);
}

TEST_CASE("fit tables: the thresholds of proportional odds beside a smooth") {
  et::rng r(17);
  numbers x;
  std::vector<int> category;
  for (int i = 0; i < 300; ++i) {
    x.push_back(r.unif());
    const double u = r.unif(), eta = 1.2 * std::sin(5.0 * x.back()) + std::log(u / (1.0 - u));
    category.push_back((eta > -1.0) + (eta > 0.3) + (eta > 1.4));
  }
  lm::data_table t;
  t.add_column("x", x);
  t.add_factor("pain", category, {"none", "mild", "moderate", "severe"});
  lm::model_description m;
  m.response("pain", lm::ordinal_distrib({.type = lm::ordinal_comparison::cumulative, .link = lm::logit_map()}));
  const auto common = m.value("common", curve("x"));
  m.parameter("mu") = lm::intercept_term() + common;
  const lm::fitted_model f = lm::fit(m, t, tight);
  const numbers estimate = f.term_table("common", "smooth(x)", t).numbers("estimate");
  check_close("proportional odds: mean of the curve", mean_of(estimate), 0.0, bound_exact);
  for (int k = 1; k <= 3; ++k) {
    const std::string name = "mu[" + std::to_string(k) + "]";
    const double a = coefficient(f, name, "intercept");
    for (std::size_t i = 0; i < x.size(); i += 30)
      check_close("proportional odds: " + name, a + estimate[i], f.row_table().numbers(name)[i], bound_exact);
  }
}
