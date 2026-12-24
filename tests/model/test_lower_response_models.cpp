// lower_plain_model() on whole models with a censored or a transformed response: the specifications that the engine's tests
// write by hand, and three models of description_models.hpp.
#include <doctest/doctest.h>

#include "../engine/censored_fit.hpp"
#include "../engine/engine_models.hpp"
#include "description_models.hpp"
#include "lower_common.hpp"

#include <cmath>
#include <limits>
#include <string>

using namespace lower_test;
namespace et = engine_test;

namespace {

constexpr double inf = std::numeric_limits<double>::infinity();

labels numbered(const std::string& name, int n) {
  labels l;
  for (int k = 1; k <= n; ++k) l.push_back(name + std::to_string(k));
  return l;
}

le::pointwise_node transform_node(le::pointwise_node_kind kind, int exponent) {
  le::pointwise_node node;
  node.kind = kind;
  node.input[0] = exponent;
  node.data_column = 0;
  return node;
}

// bc_spec() and, with groups, bcg_spec() of tests/engine/test_box_cox_response.cpp
le::row_model_spec box_cox_spec(int n, int groups) {
  numbers x(n), y(n), one(n, 1.0);
  for (int i = 0; i < n; ++i) {
    x[i] = -1.0 + 2.0 * static_cast<double>(i) / static_cast<double>(n - 1);
    y[i] = std::exp(0.4 + 0.3 * x[i] + 0.25 * std::sin(3.0 * static_cast<double>(i) + 1.0));
  }
  le::row_model_spec s;
  s.n_predictors = 3;
  s.n_global = 4;
  s.y = y;
  s.data_column = {y};
  s.design = {le::design_column(0, one, 0), le::design_column(0, x, 1), le::design_column(1, one, 2),
              le::design_column(2, one, 3)};
  s.nodes = {et::link_node(1), transform_node(le::pointwise_node_kind::box_cox_of_data, 2),
             transform_node(le::pointwise_node_kind::box_cox_log_jacobian, 2)};
  s.param_value = {0, 3};
  s.response_value = 4;
  s.contribution_value = 5;
  if (groups > 0) {
    s.n_groups = groups, s.group_width = 1;
    for (int i = 0; i < n; ++i) s.group.push_back(i % groups);
    s.design.push_back(le::design_group_effect(s, 0, one, 0));
  }
  return s;
}

}  // namespace

TEST_CASE("lowering: the engine's censored Gaussian with a window per row") {
  for (const int groups : {0, 6}) {
    CAPTURE(groups);
    le::row_model_spec s = censored_fit_test::censored_spec(censored_fit_test::GAUSS, 120, groups, 21);
    lm::data_table t;
    t.add_column("lower", s.y);
    t.add_column("entry", s.data_column[0]);
    t.add_column("exit", s.data_column[1]);
    t.add_column("upper", s.data_column[2]);
    t.add_column("x", s.design[1].value);
    if (groups > 0) t.add_factor("g", s.group, numbered("g", groups));
    lm::model_description d;
    d.response(lm::interval_response("lower", "upper").entry("entry").exit("exit"), lm::named_distrib("gaussian1"));
    d.parameter("mu") = lm::intercept_term() + lm::linear_term("x");
    if (groups > 0) d.parameter("mu") = lm::intercept_term() + lm::linear_term("x") + lm::random_term("g");
    d.parameter("sigma") = lm::intercept_term() + lm::linear_term("x");
    const auto m = lowered(d, t);
    s.distrib_instance = {};  // the instance of the law is not the lowering's
    check_same_spec(m.spec, s);
    CHECK_NOTHROW(le::build_row_model(m.spec, 2));
  }
}

TEST_CASE("lowering: the engine's Box-Cox response") {
  for (const int groups : {0, 12}) {
    CAPTURE(groups);
    const le::row_model_spec s = box_cox_spec(120, groups);
    lm::data_table t;
    t.add_column("y", s.y);
    t.add_column("x", s.design[1].value);
    if (groups > 0) t.add_factor("g", s.group, numbered("g", groups));
    lm::model_description d;
    d.response(lm::box_cox_response("y"), lm::named_distrib("gaussian1"));
    d.parameter("mu") = lm::intercept_term() + lm::linear_term("x");
    if (groups > 0) d.parameter("mu") = lm::intercept_term() + lm::linear_term("x") + lm::random_term("g");
    const auto m = lowered(d, t);
    check_same_spec(m.spec, s);
    CHECK_NOTHROW(le::build_row_model(m.spec, 2));
  }
}

TEST_CASE("lowering: intervals of time with a delayed entry") {
  const numbers time{1.0, 2.0, 0.5, 3.0}, time_upper{1.0, 2.5, 0.5, inf}, entry{0.0, 1.0, 0.25, 0.0}, age{30, 40, 50, 60},
      one(4, 1.0), b{0, 1, 0, 1};
  lm::data_table t;
  t.add_column("time", time);
  t.add_column("time_upper", time_upper);
  t.add_column("entry", entry);
  t.add_column("age", age);
  t.add_factor("treatment", codes{0, 1, 0, 1}, labels{"a", "b"});
  const auto m = lowered(model_description_test::interval_censored(), t);
  const auto treated = [](int predictor, int coefficient) {
    le::design_entries d;
    d.predictor = predictor, d.width = 1, d.value = {0, 1, 0, 1}, d.coefficient = {-1, coefficient, -1, coefficient};
    return d;
  };
  le::row_model_spec s;
  s.n_predictors = 2;
  s.y = time;
  s.n_global = 5;
  s.design = {le::design_column(0, one, 0), le::design_column(0, age, 1), treated(0, 2), le::design_column(1, one, 3),
              treated(1, 4)};
  s.nodes = {et::link_node(0), et::link_node(1)};
  s.param_value = {2, 3};
  s.data_column = {entry, numbers(4, inf), time_upper};
  s.distrib_data = {0, 1, 2};
  check_same_spec(m.spec, s);
  CHECK(m.windowed);
  CHECK(m.law == lm::named_distrib("weibull"));
}

TEST_CASE("lowering: inflated zeros with an explanatory variable") {
  const numbers visits{0, 3, 0, 1}, age{30, 40, 50, 60}, exposure{0.1, 0.2, 0.3, 0.4}, insured{0, 1, 1, 0}, one(4, 1.0);
  lm::data_table t;
  t.add_column("visits", visits);
  t.add_column("age", age);
  t.add_column("log_exposure", exposure);
  t.add_column("insured", insured);
  const auto m = lowered(model_description_test::zero_inflated(), t);
  le::row_model_spec s;
  s.n_predictors = 3;
  s.y = visits;
  s.n_global = 5;
  s.offset = {exposure, {}, {}};
  s.design = {le::design_column(0, one, 0), le::design_column(0, age, 1), le::design_column(1, one, 2),
              le::design_column(2, one, 3), le::design_column(2, insured, 4)};
  s.nodes = {et::link_node(0), et::link_node(1)};
  s.param_value = {3, 4, 2};
  check_same_spec(m.spec, s);
  CHECK(m.law == lm::named_distrib("negbin2").inflated_at(0));
  CHECK(!m.windowed);
}

TEST_CASE("lowering: a transformed response with effects in two equations") {
  const numbers distance{20, 21, 24, 26, 22, 25}, age{8, 10, 12, 8, 10, 12}, one(6, 1.0);
  const codes subject{0, 0, 0, 1, 1, 1};
  lm::data_table t;
  t.add_column("distance", distance);
  t.add_column("age", age);
  t.add_factor("Subject", subject, labels{"M1", "M2"});
  const auto m = lowered(model_description_test::box_cox_shared_effects(), t);
  le::row_model_spec s;
  s.n_predictors = 3;
  s.y = distance;
  s.data_column = {distance};
  s.n_global = 4;
  s.group = subject, s.n_groups = 2, s.group_width = 2;
  s.design = {le::design_column(0, one, 0), le::design_column(0, age, 1), le::design_column(1, one, 2),
              le::design_column(2, one, 3), le::design_group_effect(s, 0, one, 0), le::design_group_effect(s, 1, one, 1)};
  s.nodes = {et::link_node(1), transform_node(le::pointwise_node_kind::box_cox_of_data, 2),
             transform_node(le::pointwise_node_kind::box_cox_log_jacobian, 2)};
  s.param_value = {0, 3};
  s.response_value = 4;
  s.contribution_value = 5;
  check_same_spec(m.spec, s);
  CHECK_NOTHROW(le::build_row_model(m.spec, 2));
  CHECK(m.coordinates[3] == lm::lowered_coordinate{"exponent", "intercept", "intercept", {2}});
}
