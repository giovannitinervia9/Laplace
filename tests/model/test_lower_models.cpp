// lower_plain_model() on whole models: the specifications that the engine's tests write by hand (engine_models.hpp), rebuilt
// from a description and a table of their data, and the first three models of description_models.hpp.
#include <doctest/doctest.h>

#include "../engine/engine_models.hpp"
#include "description_models.hpp"
#include "lower_common.hpp"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

using namespace lower_test;
namespace et = engine_test;

namespace {

labels numbered(const std::string& name, int n) {
  labels l;
  for (int k = 1; k <= n; ++k) l.push_back(name + std::to_string(k));
  return l;
}

lm::model_description location_scale(lm::term_sum mu, lm::term_sum sigma) {
  lm::model_description m = gaussian(std::move(mu));
  m.parameter("sigma") = std::move(sigma);
  return m;
}

}  // namespace

TEST_CASE("lowering: the engine's Gaussian model with a group effect") {
  const le::row_model_spec s = et::gauss_spec(200, 9, 11);
  lm::data_table t;
  t.add_column("y", s.y);
  t.add_column("x", s.design[1].value);
  t.add_column("w", s.design[3].value);
  t.add_factor("g", s.group, numbered("g", s.n_groups));
  const auto m = lowered(location_scale(lm::intercept_term() + lm::linear_term("x") + lm::random_term("g"),
                                        lm::intercept_term() + lm::linear_term("w")), t);
  check_same_spec(m.spec, s);
  CHECK_NOTHROW(le::build_row_model(m.spec, 2));
}

TEST_CASE("lowering: the engine's block of two effects in two equations") {
  const le::row_model_spec s = et::gauss2_spec(200, 9, 12);
  lm::data_table t;
  t.add_column("y", s.y);
  t.add_column("x", s.design[1].value);
  t.add_column("w", s.design[3].value);
  t.add_factor("g", s.group, numbered("g", s.n_groups));
  lm::model_description d;
  auto u = d.effects("u", {.by = "g", .size = 2});
  d.response("y", lm::named_distrib("gaussian1"));
  d.parameter("mu") = lm::intercept_term() + lm::linear_term("x") + u[1];
  d.parameter("sigma") = lm::intercept_term() + lm::linear_term("w") + u[2];
  check_same_spec(lowered(d, t).spec, s);
}

TEST_CASE("lowering: the engine's crossed groupings") {
  const le::row_model_spec s = et::crossed_spec(300, 9, 5, 13);
  lm::data_table t;
  t.add_column("y", s.y);
  t.add_column("x", s.design[1].value);
  t.add_column("w", s.design[3].value);
  t.add_factor("a", s.group, numbered("a", s.n_groups));
  t.add_factor("b", s.crossed[0].group, numbered("b", s.crossed[0].n_groups));
  lm::model_description d;
  auto u = d.effects("u", {.by = "a", .size = 2});
  d.response("y", lm::named_distrib("gaussian1"));
  // the grouping with fewer levels is written first
  d.parameter("mu") = lm::intercept_term() + lm::linear_term("x") + lm::random_term("b") + u[1];
  d.parameter("sigma") = lm::intercept_term() + lm::linear_term("w") + u[2];
  const auto m = lowered(d, t);
  check_same_spec(m.spec, s);
  CHECK_NOTHROW(le::build_row_model(m.spec, 2));
}

TEST_CASE("lowering: the engine's sparse location and its Student t") {
  const le::row_model_spec s = et::lasso_spec(100, 14);
  lm::data_table t;
  t.add_column("y", s.y);
  for (int k = 1; k <= 6; ++k) t.add_column("x" + std::to_string(k), s.design[k].value);
  t.add_column("w", s.design[8].value);
  check_same_spec(lowered(location_scale(lm::intercept_term() + lm::penalized_term(numbered("x", 6),
                                             lm::lasso_law({.lambda = lm::hold_value(1.0)})),
                                         lm::intercept_term() + lm::linear_term("w")), t).spec, s);

  const le::row_model_spec v = et::student_spec(100, 15);
  lm::data_table tv;
  tv.add_column("y", v.y);
  tv.add_column("x", v.design[1].value);
  tv.add_column("w", v.design[3].value);
  lm::model_description d;
  d.response("y", lm::named_distrib("student_t1"));
  d.parameter("mu") = lm::intercept_term() + lm::linear_term("x");
  d.parameter("sigma") = lm::intercept_term() + lm::linear_term("w");
  const auto m = lowered(d, tv);  // nu has no equation: a constant
  check_same_spec(m.spec, v);
  check_coordinates(m, {"mu | intercept | intercept", "mu | linear(x) | x", "sigma | intercept | intercept",
                        "sigma | linear(w) | w", "nu | intercept | intercept"});
}

TEST_CASE("lowering: a linear regression") {
  lm::data_table t;
  const numbers y{1, 2, 4, 3}, x1{0.5, 1, 1.5, 3}, x2{1, 0, 2, 5}, one(4, 1.0);
  t.add_column("y", y);
  t.add_column("x1", x1);
  t.add_column("x2", x2);
  const auto m = lowered(model_description_test::linear_regression(), t);
  le::row_model_spec s;
  s.n_predictors = 2;
  s.y = y;
  s.n_global = 4;
  s.design = {le::design_column(0, one, 0), le::design_column(0, x1, 1), le::design_column(0, x2, 2),
              le::design_column(1, one, 3)};
  s.nodes = {et::link_node(1)};
  s.param_value = {0, 2};
  check_same_spec(m.spec, s);
  check_coordinates(m, {"mu | intercept | intercept", "mu | linear(x1, x2) | x1", "mu | linear(x1, x2) | x2",
                        "sigma | intercept | intercept"});
  CHECK(m.decisions.empty());
  REQUIRE(m.terms.size() == 3);
  CHECK(m.terms[1] == lm::lowered_term{"mu", "linear(x1, x2)", 1, 2, -1, lm::linear_term({"x1", "x2"})});
}

// The basis is that of the engine's tests (a cubic B-spline with the last function left out), on the range of the data; the
// penalty is integrated by the rule of three points of kokkos_fit_model(), exact for the square of a line.
TEST_CASE("lowering: an additive model for the mean and the dispersion") {
  et::rng r(16);
  const int n = 60;
  numbers y(n), x(n), one(n, 1.0);
  for (int i = 0; i < n; ++i) x[i] = 2.0 + 50.0 * r.unif(), y[i] = 0.1 + r.unif();
  lm::data_table t;
  t.add_column("accel", y);
  t.add_column("times", x);
  const auto m = lowered(model_description_test::additive(), t);

  const double lo = *std::min_element(x.begin(), x.end()), hi = *std::max_element(x.begin(), x.end());
  const auto b20 = laplace::basis::bspline_basis_owner::uniform_clamped(lo, hi, 20, 3);
  const auto b10 = laplace::basis::bspline_basis_owner::uniform_clamped(lo, hi, 10, 3);
  le::row_model_spec s;
  s.n_predictors = 2;
  s.y = y;
  s.n_global = 30;
  s.design = {le::design_column(0, one, 0), le::design_basis(0, b20.host(), x, 1, {19}), le::design_column(1, one, 20),
              le::design_basis(1, b10.host(), x, 21, {9})};
  s.nodes = {et::link_node(0), et::link_node(1)};
  s.param_value = {2, 3};
  check_same_spec(m.spec, s);
  CHECK_NOTHROW(le::build_row_model(m.spec, 2));

  REQUIRE(m.smooths.size() == 2);
  const lm::lowered_smooth& f = m.smooths[1];
  CHECK(f.equation == "phi");
  CHECK(f.first == 21);
  CHECK(f.columns == 9);
  CHECK(f.dropped_column == 9);
  CHECK(f.margins[0] == lm::lowered_margin{"times", lm::smooth_basis::bspline, 10, 3, lo, hi, lm::derivative_penalty(2)});
  const auto basis = b10.host();
  numbers S(81, 0.0);
  const double gx[3] = {-std::sqrt(0.6), 0.0, std::sqrt(0.6)}, gw[3] = {5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0};
  for (int k = 0; k < 7; ++k) {
    const double a = lo + (hi - lo) * k / 7.0, b = lo + (hi - lo) * (k + 1) / 7.0;
    for (int q = 0; q < 3; ++q) {
      double d2[4];
      const int first = basis.row_d2(0.5 * (a + b) + 0.5 * (b - a) * gx[q], d2);
      for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
          if (first + i < 9 && first + j < 9) S[first + i + 9 * (first + j)] += 0.5 * (b - a) * gw[q] * d2[i] * d2[j];
    }
  }
  REQUIRE(f.penalty.size() == 1);
  REQUIRE(f.penalty[0].size() == 81);
  double largest = 0.0, error = 0.0;
  for (int e = 0; e < 81; ++e)
    largest = std::max(largest, std::fabs(S[e])), error = std::max(error, std::fabs(S[e] - f.penalty[0][e]));
  CAPTURE(error / largest);
  CHECK(error <= 1e-13 * largest);
}

TEST_CASE("lowering: two crossed groupings, the larger one first") {
  lm::data_table t;
  const numbers y{1, 2, 3, 4, 5, 6}, one(6, 1.0);
  const codes plate{0, 0, 1, 1, 0, 1}, sample{0, 1, 2, 0, 1, 2};
  t.add_column("diameter", y);
  t.add_factor("plate", plate, labels{"a", "b"});
  t.add_factor("sample", sample, labels{"A", "B", "C"});
  const auto m = lowered(model_description_test::crossed_effects(), t);
  le::row_model_spec s;
  s.n_predictors = 2;
  s.y = y;
  s.n_global = 2;
  s.group = sample, s.n_groups = 3, s.group_width = 1;
  s.crossed = {{plate, 2, 1, -1}};
  s.design = {le::design_column(0, one, 0), le::design_column(1, one, 1), le::design_group_effect(s, 0, one, 0),
              le::design_crossed_effect(s, 1, 0, one, 0)};
  s.nodes = {et::link_node(1)};
  s.param_value = {0, 2};
  check_same_spec(m.spec, s);
  check_coordinates(m, {"mu | intercept | intercept", "sigma | intercept | intercept",
                        "mu | random(sample) | sample[A]", "mu | random(sample) | sample[B]",
                        "mu | random(sample) | sample[C]", "mu | random(plate) | plate[a]",
                        "mu | random(plate) | plate[b]"});
  CHECK(decided(m, "", "", "The grouping `sample` is the first of the model, because it has the most levels."));
}

TEST_CASE("lowering: the same arguments give the same model") {
  const auto d = location_scale(lm::intercept_term() + lm::tensor_smooth_term({"x", "z"}) + lm::random_term("g") +
                                    lm::random_term("h"),
                                lm::intercept_term() + lm::smooth_term("x", {.basis = lm::smooth_basis::legendre, .dimension = 4}));
  const auto a = lowered(d), b = lowered(d);
  check_same_spec(a.spec, b.spec);
  CHECK(a.parameters == b.parameters);
  CHECK(a.coordinates == b.coordinates);
  CHECK(a.terms == b.terms);
  CHECK(a.groupings == b.groupings);
  CHECK(a.smooths == b.smooths);
  CHECK(a.decisions == b.decisions);
}
