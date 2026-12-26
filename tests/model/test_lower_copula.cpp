// lower_plain_model() on responses joined by a copula: the specifications that the engine's tests of the copulas write by
// hand (test_copula_fit.cpp, make_spec() of test_copula_criterion.cpp and simulate() of test_student_copula_fit.cpp, local to
// those files and copied here), the design's example with two explanatory variables, and what a correlation or the degrees of
// freedom become when they are held or modelled alone.
#include <doctest/doctest.h>

#include "description_models.hpp"
#include "lower_common.hpp"

#include <laplace/bijector/scalar.hpp>

#include <cmath>
#include <string>
#include <utility>
#include <vector>

using namespace lower_test;

namespace {

constexpr int n = 60, n_groups = 10;

le::pointwise_node log_link(int input) {
  le::pointwise_node node;
  node.kind = le::pointwise_node_kind::link;
  node.input[0] = input;
  node.link = laplace::bijector::scalar_bijector{laplace::bijector::scalar_bijector_map::log};
  return node;
}

// positive numbers without a pattern, different for every k
numbers some_values(int k) {
  numbers v(n);
  for (int i = 0; i < n; ++i) v[static_cast<std::size_t>(i)] = 1.5 + std::sin(1.7 * i + 0.9 * k * k + k);
  return v;
}

numbers side_by_side(const std::vector<numbers>& columns) {
  numbers y;
  for (std::size_t i = 0; i < columns[0].size(); ++i)
    for (const numbers& c : columns) y.push_back(c[i]);
  return y;
}

lm::data_table hospital_data() {
  lm::data_table t;
  t.add_column("cost", some_values(1));
  t.add_column("stay", some_values(2));
  t.add_column("time", some_values(3));
  t.add_column("age", some_values(4));
  t.add_column("severity", some_values(5));
  return t;
}

// test_copula_fit.cpp: Gaussian, gamma and Weibull margins; the locations and the correlations have a slope
le::row_model_spec three_margins(const numbers& of_margins, const numbers& of_correlations) {
  const numbers one(n, 1.0);
  le::row_model_spec s;
  s.n_predictors = 9;
  s.response_dimension = 3;
  s.y = side_by_side({some_values(1), some_values(2), some_values(3)});
  s.n_global = 15;
  s.design = {le::design_column(0, one, 0),  le::design_column(0, of_margins, 1), le::design_column(1, one, 2),
              le::design_column(2, one, 3),  le::design_column(2, of_margins, 4), le::design_column(3, one, 5),
              le::design_column(4, one, 6),  le::design_column(4, of_margins, 7), le::design_column(5, one, 8),
              le::design_column(6, one, 9),  le::design_column(6, of_correlations, 10),
              le::design_column(7, one, 11), le::design_column(7, of_correlations, 12),
              le::design_column(8, one, 13), le::design_column(8, of_correlations, 14)};
  s.nodes = {log_link(1), log_link(2), log_link(3), log_link(4), log_link(5)};
  s.param_value = {0, 9, 10, 11, 12, 13, 6, 7, 8};
  return s;
}

// make_spec() of test_copula_criterion.cpp: gamma and Weibull margins, an effect by group in each location or one in both
le::row_model_spec two_margins(const std::vector<int>& group, bool shared_effect) {
  const numbers one(n, 1.0), age = some_values(4);
  le::row_model_spec s;
  s.n_predictors = 5;
  s.response_dimension = 2;
  s.y = side_by_side({some_values(2), some_values(3)});
  s.n_global = 8;
  s.n_groups = n_groups;
  s.group_width = shared_effect ? 1 : 2;
  s.group = group;
  s.design = {le::design_column(0, one, 0), le::design_column(0, age, 1), le::design_column(1, one, 2),
              le::design_column(2, one, 3), le::design_column(2, age, 4), le::design_column(3, one, 5),
              le::design_column(4, one, 6), le::design_column(4, age, 7)};
  s.design.push_back(le::design_group_effect(s, 0, one, 0));
  s.design.push_back(le::design_group_effect(s, 2, one, shared_effect ? 0 : 1));
  s.nodes = {log_link(0), log_link(1), log_link(2), log_link(3)};
  s.param_value = {5, 6, 7, 8, 4};
  return s;
}

// simulate() of test_student_copula_fit.cpp: Gaussian and gamma margins, one effect by group in both locations
le::row_model_spec student_margins(const std::vector<int>& group) {
  const numbers one(n, 1.0), age = some_values(4);
  le::row_model_spec s;
  s.n_predictors = 6;
  s.response_dimension = 2;
  s.y = side_by_side({some_values(1), some_values(2)});
  s.n_global = 8;
  s.design = {le::design_column(0, one, 0), le::design_column(0, age, 1), le::design_column(1, one, 2),
              le::design_column(2, one, 3), le::design_column(2, age, 4), le::design_column(3, one, 5),
              le::design_column(4, one, 6), le::design_column(5, one, 7)};
  if (!group.empty()) {
    s.n_groups = n_groups;
    s.group_width = 1;
    s.group = group;
    s.design.push_back(le::design_group_effect(s, 0, one, 0));
    s.design.push_back(le::design_group_effect(s, 2, one, 0));
  }
  s.nodes = {log_link(1), log_link(2), log_link(3), log_link(5)};
  s.param_value = {0, 6, 7, 8, 4, 9};
  return s;
}

lm::distrib_description student_law() {
  return lm::copula_distrib({lm::named_distrib("gaussian1"), lm::named_distrib("gamma1")},
                            lm::student_coupling(lm::unstructured_correlation()));
}

lm::distrib_description gamma_and_weibull() {
  return lm::copula_distrib({lm::named_distrib("gamma1"), lm::named_distrib("weibull")}, lm::unstructured_correlation());
}

}  // namespace

TEST_CASE("lowering: the engine's copula of three margins") {
  lm::model_description d = model_description_test::copula();
  d.parameter("correlation") = lm::intercept_term() + lm::linear_term("age");
  const auto same_variable = lowered(d, hospital_data());
  check_same_spec(same_variable.spec, three_margins(some_values(4), some_values(4)));
  CHECK_NOTHROW(le::build_row_model(same_variable.spec, 9, 16));

  // the design's example: the correlations have a variable of their own
  const auto m = lowered(model_description_test::copula(), hospital_data());
  check_same_spec(m.spec, three_margins(some_values(4), some_values(5)));
  CHECK(m.law == *model_description_test::copula().content().distrib);
  CHECK_FALSE(m.windowed);
  check_coordinates(m, {"cost.mu | intercept | intercept", "cost.mu | linear(age) | age", "cost.sigma | intercept | intercept",
                        "stay.mu | intercept | intercept", "stay.mu | linear(age) | age", "stay.phi | intercept | intercept",
                        "time.m | intercept | intercept", "time.m | linear(age) | age", "time.sigma | intercept | intercept",
                        "correlation[1] | intercept | intercept", "correlation[1] | linear(severity) | severity",
                        "correlation[2] | intercept | intercept", "correlation[2] | linear(severity) | severity",
                        "correlation[3] | intercept | intercept", "correlation[3] | linear(severity) | severity"});
}

TEST_CASE("lowering: the engine's copula with effects by group") {
  codes group;
  labels names;
  for (int i = 0; i < n; ++i) group.push_back(i % n_groups);
  for (int g = 0; g < n_groups; ++g) names.push_back("g" + std::to_string(g));
  lm::data_table t = hospital_data();
  t.add_factor("hospital", group, names);
  for (const bool shared : {false, true}) {
    CAPTURE(shared);
    lm::model_description d;
    auto u = d.effects("u", {.by = "hospital", .size = shared ? 1 : 2});
    d.response({"stay", "time"}, gamma_and_weibull());
    d.parameter("stay.mu") = lm::intercept_term() + lm::linear_term("age") + u[1];
    d.parameter("time.m") = lm::intercept_term() + lm::linear_term("age") + u[shared ? 1 : 2];
    d.parameter("correlation") = lm::intercept_term() + lm::linear_term("age");
    const auto m = lowered(d, t);
    check_same_spec(m.spec, two_margins(group, shared));
    CHECK_NOTHROW(le::build_row_model(m.spec, 5, 8));
  }
}

TEST_CASE("lowering: a correlation of a copula held or modelled alone") {
  lm::model_description d;
  d.response({"stay", "time"}, gamma_and_weibull().hold("correlation", 0.5));
  const auto held = lowered(d, hospital_data());
  // the law reads the hyperbolic arc tangent of the correlation, here half the logarithm of 3; within four rounding units
  REQUIRE(held.spec.offset.at(4).size() == n);
  for (const double v : held.spec.offset.at(4)) CHECK(std::fabs(v - 0.5 * std::log(3.0)) <= 5e-16);
  CHECK(held.spec.n_global == 4);
  CHECK(held.parameters.back().held == 0.5);

  lm::model_description e = model_description_test::copula();
  e.parameter("correlation") = lm::intercept_term();
  e.parameter("correlation[2]") = lm::intercept_term() + lm::linear_term("severity");
  const labels lines = coordinate_lines(lowered(e, hospital_data()));
  REQUIRE(lines.size() == 13);
  CHECK(labels(lines.begin() + 9, lines.end()) ==
        labels{"correlation[1] | intercept | intercept", "correlation[2] | intercept | intercept",
               "correlation[2] | linear(severity) | severity", "correlation[3] | intercept | intercept"});
}

TEST_CASE("lowering: the engine's Student t copula") {
  codes group;
  labels names;
  for (int i = 0; i < n; ++i) group.push_back(i % n_groups);
  for (int g = 0; g < n_groups; ++g) names.push_back("g" + std::to_string(g));
  lm::data_table t = hospital_data();
  t.add_factor("hospital", group, names);
  for (const bool effects : {false, true}) {
    CAPTURE(effects);
    lm::model_description d;
    d.response({"cost", "stay"}, student_law());
    lm::term_sum cost = lm::intercept_term() + lm::linear_term("age"), stay = cost;
    if (effects) {
      auto u = d.effects("u", {.by = "hospital", .size = 1});
      cost = cost + u[1];
      stay = stay + u[1];
    }
    d.parameter("cost.mu") = cost;
    d.parameter("stay.mu") = stay;
    const auto m = lowered(d, t);
    check_same_spec(m.spec, student_margins(effects ? group : codes{}));
    CHECK(m.parameters.back().name == "nu");
    CHECK_NOTHROW(le::build_row_model(m.spec, 6, 10));
  }
}

TEST_CASE("lowering: the degrees of freedom of a Student t copula modelled or held") {
  lm::model_description d;
  d.response({"cost", "stay"}, student_law());
  d.parameter("nu") = lm::intercept_term() + lm::linear_term("severity");
  const auto m = lowered(d, hospital_data());
  const labels lines = coordinate_lines(m);
  REQUIRE(lines.size() == 7);
  CHECK(labels(lines.end() - 2, lines.end()) ==
        labels{"nu | intercept | intercept", "nu | linear(severity) | severity"});
  CHECK(m.parameters.back().link == lm::log_map());

  // held: the law reads the number itself, without a link
  lm::model_description e;
  e.response({"cost", "stay"}, student_law().hold("nu", 5.0));
  const auto held = lowered(e, hospital_data());
  CHECK(held.spec.n_global == 5);
  CHECK(held.spec.param_value.back() == 5);
  CHECK(held.spec.offset.at(5) == numbers(n, 5.0));
  CHECK(held.spec.nodes.size() == 3);
  CHECK(held.parameters.back().held == 5.0);

  // the degrees of freedom of a margin are another parameter
  lm::model_description both;
  both.response({"cost", "stay"},
                lm::copula_distrib({lm::named_distrib("student_t1").hold("nu", 4.0), lm::named_distrib("gamma1")},
                                   lm::student_coupling(lm::unstructured_correlation())));
  both.parameter("nu") = lm::intercept_term() + lm::linear_term("severity");
  const auto two = lowered(both, hospital_data());
  REQUIRE(two.parameters.size() == 7);
  CHECK(two.parameters[2].name == "cost.nu");
  CHECK(two.parameters[2].held == 4.0);
  CHECK_FALSE(two.parameters[6].held);
  CHECK(coordinate_lines(two).back() == "nu | linear(severity) | severity");
}

TEST_CASE("lowering: a copula needs every component of a row") {
  lm::data_table t;
  numbers stay = some_values(2);
  stay[3] = std::nan("");
  t.add_column("stay", stay);
  t.add_column("time", some_values(3));
  lm::model_description d;
  d.response({"stay", "time"}, gamma_and_weibull());
  std::string text;
  try {
    lm::validate(d, t);
  } catch (const lm::model_error& error) {
    text = error.what();
  }
  CAPTURE(text);
  CHECK(text.find("`stay`") != std::string::npos);
  CHECK(text.find("row 4") != std::string::npos);
  CHECK(lowered(d, t, lm::missing_rule::drop_rows).spec.y.size() == 2 * (n - 1));
  const auto kept = lowered(d, t, lm::missing_rule::keep_observed);
  REQUIRE(kept.spec.y.size() == 2 * n);
  CHECK(std::isnan(kept.spec.y[6]));
  CHECK(kept.spec.y[7] == some_values(3)[3]);
}

TEST_CASE("lowering: a law of a vector beyond the parameters and the nodes of one response") {
  lm::data_table t;
  t.add_column("age", some_values(9));
  labels columns;
  std::vector<lm::distrib_description> margins;
  for (int k = 1; k <= 8; ++k) {
    columns.push_back("r" + std::to_string(k));
    margins.push_back(lm::named_distrib("gamma1"));
    t.add_column(columns.back(), some_values(k));
  }
  lm::model_description d;
  d.response(columns, lm::copula_distrib(margins, lm::unstructured_correlation()));
  d.parameter("correlation[28]") = lm::intercept_term() + lm::linear_term("age");
  const auto m = lowered(d, t);
  CHECK(m.spec.param_value.size() == 44);
  CHECK(m.spec.n_predictors == 44);
  CHECK(m.spec.nodes.size() == 16);
  // each coordinate has its own parameter, the last two the last one
  REQUIRE(m.coordinates.size() == 45);
  for (int c = 0; c < 45; ++c) CHECK(m.coordinates[c].parameters == std::vector<int>{std::min(c, 43)});
  const le::row_model built = le::build_row_model(m.spec, 44, 16);
  CHECK(built.view.has_wide_layer);
  for (int j = 0; j < 44; ++j) CHECK(built.view.parameter_value(j) == m.spec.param_value[j]);
}
