// Two Gaussian equations with one curve in a value, against the two responses in one column with one equation: the
// estimates when only the second has a constant, and the tables when each has its own, where the curve has mean zero.
#include "shared_constant_common.hpp"

#include <laplace/model/profile.hpp>

using namespace shared_constant_test;

namespace {

constexpr double bound_value = 1e-11;
constexpr double bound_estimate = 1e-6;
constexpr double bound_exact = 1e-14;
constexpr double bound_shown = 1e-8;

const lm::fit_options tight{.inner_tolerance = 1e-12, .outer_tolerance = 1e-9};

lm::model_description of_two() {
  lm::model_description m;
  m.response({"a", "b"}, lm::mvgaussian_distrib(lm::scaled_identity_structure()));
  return m;
}

double mean_of(const numbers& v) {
  double s = 0.0;
  for (const double one : v) s += one / static_cast<double>(v.size());
  return s;
}

}  // namespace

TEST_CASE("fit: two Gaussian equations with one curve, a constant only in the second") {
  const curve_data d(150);
  for (const auto role : {lm::integrated, lm::on_criterion}) {
    const auto two = [&](const char* column) {
      lm::model_description m;
      m.response({"a", "b"}, lm::mvgaussian_distrib(lm::scaled_identity_structure()));
      const auto v = m.value("v", curve(column));
      m.parameter("a.mu") = v;
      m.parameter("b.mu") = lm::intercept_term().role(role) + v;
      return lm::fit(m, d.table, tight);
    };
    lm::model_description one;
    one.response("y", lm::named_distrib("gaussian1"));
    one.parameter("mu") = lm::linear_term("second").role(role) + curve("x");
    const lm::fitted_model f = two("x"), stacked = lm::fit(one, d.stacked, tight), turned = two("m");
    REQUIRE(f.certificate().state == lm::certificate_state::converged);
    check_close("two equations, stacked: criterion", f.criterion().value, stacked.criterion().value, bound_value);
    check_close("two equations, mirrored: criterion", f.criterion().value, turned.criterion().value, bound_value);
    check_close("two equations, stacked: log lambda", std::log(lambda_of(f)), std::log(lambda_of(stacked)), bound_estimate);
    check_close("two equations, stacked: constant", coefficient(f, "b.mu", "intercept"), coefficient(stacked, "mu", "second"), bound_estimate);
    for (int j = 1; j <= functions; ++j) {
      const std::string k = "basis[" + std::to_string(j) + "]";
      check_close("two equations, stacked: " + k, coefficient(f, "v", k), coefficient(stacked, "mu", k), bound_estimate);
    }
  }
}

TEST_CASE("fit tables: two constants beside one curve, against one equation") {
  const curve_data d(150);
  lm::model_description m = of_two();
  const auto v = m.value("v", curve("x"));
  m.parameter("a.mu") = lm::intercept_term() + v;
  m.parameter("b.mu") = lm::intercept_term() + v;
  const lm::fitted_model f = lm::fit(m, d.table, tight);
  lm::model_description one;
  one.response("y", lm::named_distrib("gaussian1"));
  one.parameter("mu") = lm::intercept_term() + lm::linear_term("second") + curve("x");
  const lm::fitted_model stacked = lm::fit(one, d.stacked, tight);

  for (const char* column : {"estimate", "standard_error"})
    check_close(std::string("one equation: constant, ") + column, coefficient(f, "a.mu", "intercept", column),
                coefficient(stacked, "mu", "intercept", column), bound_shown);
  check_close("one equation: the other constant", coefficient(f, "b.mu", "intercept") - coefficient(f, "a.mu", "intercept"),
              coefficient(stacked, "mu", "second"), bound_shown);
  // the rows of both tables have the same mean of the basis
  const lm::result_table shown = f.term_table("v", "smooth(x)", d.table), same = stacked.term_table("mu", "smooth(x)", d.table);
  check_close("mean of the curve", mean_of(shown.numbers("estimate")), 0.0, bound_exact);
  for (const char* column : {"estimate", "standard_error"})
    for (std::size_t i = 0; i < d.x.size(); i += 15)
      check_close(std::string("one equation: curve, ") + column, shown.numbers(column)[i], same.numbers(column)[i], bound_shown);

  const auto refused = error_of([&] { lm::profile(f, d.table, {.equation = "a.mu", .term = "intercept", .name = "intercept"}); });
  CHECK(refused.code() == code::not_applicable);
}

TEST_CASE("fit tables: a curve stays as it is where its mean has no single place") {
  const curve_data d(150);
  const auto sum_of_terms = [&](const lm::fitted_model& f, const std::string& constant_of, const char* parameter) {
    const numbers estimate = f.term_table("v", "smooth(x)", d.table).numbers("estimate");
    const double a = coefficient(f, constant_of, "intercept");
    for (std::size_t i = 0; i < d.x.size(); i += 15)
      check_close(std::string("sum of the terms of ") + parameter, a + estimate[i], f.row_table().numbers(parameter)[i], bound_exact);
    CHECK(std::fabs(mean_of(estimate)) > 1e-3);
  };
  {
    // b reads the constant without the curve
    lm::model_description m = of_two();
    const auto c = m.value("c", lm::intercept_term());
    const auto v = m.value("v", curve("x"));
    m.parameter("a.mu") = c + v;
    m.parameter("b.mu") = c + lm::linear_term("x");
    const lm::fitted_model f = lm::fit(m, d.table, tight);
    sum_of_terms(f, "c", "a.mu");
  }
  {
    // the second equation has two constants
    lm::model_description m = of_two();
    const auto c = m.value("c", lm::intercept_term());
    const auto v = m.value("v", curve("x"));
    m.parameter("a.mu") = c + v;
    m.parameter("b.mu") = lm::intercept_term() + c + v;
    const lm::fitted_model f = lm::fit(m, d.table, tight);
    sum_of_terms(f, "c", "a.mu");
  }
}
