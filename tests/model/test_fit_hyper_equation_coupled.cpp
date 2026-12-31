// Fits with equations on the hyperparameters of random effects joined by a Gaussian coupling.
#include "coupled_effects_common.hpp"

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

using namespace coupled_effects_test;

namespace {

constexpr double bound = 5e-5;
constexpr double bound_criterion = 1e-9;

lm::data_table split_table(const student_data& d) {
  const std::size_t n = d.y.size();
  numbers in_A(n), in_B(n), x_A(n), x_B(n);
  for (std::size_t i = 0; i < n; ++i) {
    const double a = d.g[i] < 20 ? 1.0 : 0.0;
    const double b = 1.0 - a;
    in_A[i] = a;
    in_B[i] = b;
    x_A[i] = d.x[i] * a;
    x_B[i] = d.x[i] * b;
  }
  lm::data_table t;
  t.add_column("y", numbers(d.y));
  t.add_column("x", numbers(d.x));
  t.add_factor("g", std::vector<int>(d.g), d.groups);
  t.add_column("in_A", std::move(in_A));
  t.add_column("in_B", std::move(in_B));
  t.add_column("x_A", std::move(x_A));
  t.add_column("x_B", std::move(x_B));
  return t;
}

lm::term_sum by_group() { return lm::linear_term("in_A") + lm::linear_term("in_B"); }

const char* state_name(lm::certificate_state state) {
  switch (state) {
    case lm::certificate_state::converged: return "converged";
    case lm::certificate_state::boundary: return "boundary";
    case lm::certificate_state::not_converged: return "not_converged";
    case lm::certificate_state::unknown: return "unknown";
  }
  return "unknown";
}

void print_fit(const std::string& name, const lm::fitted_model& f) {
  if (std::getenv("LAPLACE_PRINT_ERRORS") == nullptr) return;
  std::printf("%s: state=%s criterion=%.12g\n", name.c_str(), state_name(f.certificate().state), f.criterion().value);
}

std::vector<std::size_t> rows_named(const lm::result_table& t, const std::string& name) {
  std::vector<std::size_t> rows;
  const labels& names = t.text("name");
  for (std::size_t i = 0; i < t.row_count(); ++i)
    if (names[i] == name) rows.push_back(i);
  return rows;
}

}  // namespace

TEST_CASE("equation of a hyperparameter: joined Gaussian effects against the bivariate Gaussian law") {
  const student_data d;
  const lm::data_table t = split_table(d);

  lm::model_description m1;
  auto u1 = m1.effects("u", {.by = "g"});
  u1.coordinate("a", lm::named_distrib("gaussian1"));
  u1.coordinate("b", lm::named_distrib("gaussian1"));
  u1.joined_by(lm::gaussian_coupling(lm::unstructured_correlation()));
  u1.hyper("correlation") = lm::intercept_term() + lm::linear_term("in_B");
  u1.hyper("b.sigma") = lm::intercept_term() + lm::linear_term("in_B");
  m1.response("y", lm::named_distrib("gaussian1"));
  m1.parameter("mu") = lm::intercept_term() + lm::linear_term("x") + u1["a"] + u1["b"] * lm::column("x");

  lm::model_description m2;
  auto u2 = m2.effects("u", {.by = "g", .size = 2});
  u2.hyper("correlation") = lm::intercept_term() + lm::linear_term("in_B");
  u2.hyper("sd[2]") = lm::intercept_term() + lm::linear_term("in_B");
  m2.response("y", lm::named_distrib("gaussian1"));
  m2.parameter("mu") = lm::intercept_term() + lm::linear_term("x") + u2[1] + u2[2] * lm::column("x");

  const lm::fitted_model f1 = lm::fit(m1, t, tight);
  const lm::fitted_model f2 = lm::fit(m2, t, tight);
  print_fit("joined Gaussian", f1);
  print_fit("bivariate Gaussian", f2);

  REQUIRE(f1.certificate().state == lm::certificate_state::converged);
  REQUIRE(f2.certificate().state == lm::certificate_state::converged);
  check_close("criterion", f1.criterion().value, f2.criterion().value, bound_criterion);

  const lm::result_table hv1 = f1.hyper_value_table();
  const lm::result_table hv2 = f2.hyper_value_table();
  const std::vector<std::pair<std::string, std::string>> pairs = {{"correlation", "correlation"}, {"b.sigma", "sd[2]"}};
  const labels columns = {"estimate", "standard_error", "lower", "upper"};

  for (const auto& [name1, name2] : pairs) {
    const std::vector<std::size_t> r1 = rows_named(hv1, name1);
    const std::vector<std::size_t> r2 = rows_named(hv2, name2);
    REQUIRE(r1.size() == 40);
    REQUIRE(r2.size() == 40);
    for (std::size_t i = 0; i < 40; ++i) {
      const std::string& level = hv1.text("level")[r1[i]];
      REQUIRE(level == hv2.text("level")[r2[i]]);
      for (const std::string& col : columns)
        check_close(name1 + " " + level + " " + col, hv1.numbers(col)[r1[i]], hv2.numbers(col)[r2[i]], bound);
    }
  }

  CHECK(f1.correlation_table().row_count() == 0);
}

TEST_CASE("equation of a hyperparameter: joined effects with every parameter by group against two blocks") {
  const student_data d;
  const lm::data_table t = split_table(d);

  lm::model_description m1;
  auto u = m1.effects("u", {.by = "g"});
  u.coordinate("a", lm::named_distrib("student_t1").hold("nu", 4.0));
  u.coordinate("b", lm::named_distrib("gaussian1"));
  u.joined_by(lm::gaussian_coupling(lm::unstructured_correlation()));
  u.hyper("a.sigma") = by_group();
  u.hyper("b.sigma") = by_group();
  u.hyper("correlation") = by_group();
  m1.response("y", lm::named_distrib("gaussian1"));
  m1.parameter("mu") = lm::intercept_term() + lm::linear_term("x") + u["a"] + u["b"] * lm::column("x");

  lm::model_description m2;
  auto p = m2.effects("p", {.by = "g"});
  p.coordinate("a", lm::named_distrib("student_t1").hold("nu", 4.0));
  p.coordinate("b", lm::named_distrib("gaussian1"));
  p.joined_by(lm::gaussian_coupling(lm::unstructured_correlation()));
  auto q = m2.effects("q", {.by = "g"});
  q.coordinate("a", lm::named_distrib("student_t1").hold("nu", 4.0));
  q.coordinate("b", lm::named_distrib("gaussian1"));
  q.joined_by(lm::gaussian_coupling(lm::unstructured_correlation()));
  m2.response("y", lm::named_distrib("gaussian1"));
  m2.parameter("mu") = lm::intercept_term() + lm::linear_term("x") + p["a"] * lm::column("in_A") +
                       p["b"] * lm::column("x_A") + q["a"] * lm::column("in_B") + q["b"] * lm::column("x_B");

  const lm::fitted_model f1 = lm::fit(m1, t, tight);
  const lm::fitted_model f2 = lm::fit(m2, t, tight);
  print_fit("joined by group", f1);
  print_fit("two blocks", f2);

  REQUIRE(f1.certificate().state == lm::certificate_state::converged);
  REQUIRE(f2.certificate().state == lm::certificate_state::converged);
  // Each block of the second fit has 20 levels whose columns are zero. Their integral is 1, and its Laplace approximation, at the
  // mode 0 of a Student t with 4 degrees of freedom of density 0.375 and curvature 1.25 there, is 0.375 sqrt(2 pi / 1.25).
  const double without_rows = -std::log(0.375 * std::sqrt(2.0 * std::acos(-1.0) / 1.25));
  check_close("criterion", f1.criterion().value + 40.0 * without_rows, f2.criterion().value, bound_criterion);

  const lm::result_table hv = f1.hyper_value_table();
  const lm::result_table& ht = f2.hyper_table();
  const std::vector<std::pair<std::string, std::string>> groups = {{"g0", "p"}, {"g39", "q"}};
  const labels names = {"a.sigma", "b.sigma", "correlation"};
  const labels columns = {"estimate", "standard_error"};

  for (const auto& [level, term] : groups) {
    for (const std::string& name : names) {
      const std::size_t r1 = row_of(hv, {{"level", level}, {"name", name}});
      const std::size_t r2 = row_of(ht, {{"term", term}, {"name", name}});
      for (const std::string& col : columns)
        check_close(level + " " + name + " " + col, hv.numbers(col)[r1], ht.numbers(col)[r2], bound);
    }
  }
}

TEST_CASE("equation of a hyperparameter: joined effects, equation on one law only") {
  const student_data d;
  const lm::data_table t = split_table(d);

  lm::model_description m;
  auto u = m.effects("u", {.by = "g"});
  u.coordinate("a", lm::named_distrib("student_t1").hold("nu", 4.0));
  u.coordinate("b", lm::named_distrib("gaussian1"));
  u.joined_by(lm::gaussian_coupling(lm::unstructured_correlation()));
  u.hyper("b.sigma") = by_group();
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term("x") + u["a"] + u["b"] * lm::column("x");

  const lm::fitted_model f = lm::fit(m, t, tight);
  print_fit("one law only", f);

  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const lm::result_table corr = f.correlation_table();
  REQUIRE(corr.row_count() == 1);
  CHECK(corr.text("first")[0] == "a");
  CHECK(corr.text("second")[0] == "b");
  check_close("correlation estimate", corr.numbers("estimate")[0], hyper(f, "correlation"), 1e-12);

  const lm::result_table hv = f.hyper_value_table();
  REQUIRE(hv.row_count() == 40);
  for (std::size_t i = 0; i < hv.row_count(); ++i) CHECK(hv.text("name")[i] == "b.sigma");
}
