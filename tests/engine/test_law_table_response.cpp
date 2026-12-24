// The table of operations against its list on a model whose response comes through a Box-Cox node, and its refusals: the
// expected information, the starts, a table built on a plain list.
#include "law_table_common.hpp"

namespace {
using namespace law_table_test;
using response_list = le::response_distrib_list<ld::gaussian1_distrib>;
using plain_list = le::distrib_list<ld::gaussian1_distrib>;

// the model BCG of test_box_cox_response.cpp
le::row_model_spec box_cox_spec() {
  constexpr int n = 120, G = 12;
  std::vector<double> x(n), y(n), one(n, 1.0);
  le::row_model_spec s;
  s.group.resize(n);
  for (int i = 0; i < n; ++i) {
    x[i] = -1.0 + 2.0 * i / (n - 1.0);
    y[i] = std::exp(0.4 + 0.3 * x[i] + 0.25 * std::sin(3.0 * i + 1.0));
    s.group[i] = i % G;
  }
  s.n_predictors = 3;
  s.n_global = 4;
  s.n_groups = G, s.group_width = 1;
  s.y = y;
  s.data_column = {y};
  s.design = {le::design_column(0, one, 0), le::design_column(0, x, 1), le::design_column(1, one, 2),
              le::design_column(2, one, 3)};
  s.design.push_back(le::design_group_effect(s, 0, one, 0));
  s.nodes = {engine_test::link_node(1), {}, {}};
  s.nodes[1].kind = le::pointwise_node_kind::box_cox_of_data;
  s.nodes[2].kind = le::pointwise_node_kind::box_cox_log_jacobian;
  for (int k = 1; k < 3; ++k) s.nodes[k].input[0] = 2, s.nodes[k].data_column = 0;
  s.param_value = {0, 3};
  s.response_value = 4;
  s.contribution_value = 5;
  return s;
}

law_case response_case() {
  const auto s = box_cox_spec();
  law_case c;
  c.name = "box_cox";
  c.model = le::build_row_model(s, 2);
  le::attach_law(c.model, le::law_operations_on<response_list>());
  c.penalties = {engine_test::group_gaussian_prior(s, 0, 0, 0.2)};
  c.hyperparameters = {{engine_test::log_link()}};
  c.outer = {3};
  c.x0 = padded({0.6, 0.35, -0.9, 0.3}, c.model);
  c.u0 = {std::log(0.2), 0.3};
  return c;
}
}  // namespace

TEST_CASE("engine law table: a response through a node, the table equals the list") {
  const law_case c = response_case();
  compare_rows<response_list>(c, 3);
  compare_criterion<response_list>(c);
}

TEST_CASE("engine law table: a response through a node, the refusals of the list") {
  law_case c = response_case();
  check_same_refusal("expected information", rows<response_list>(c, le::row_quantity::expected_information),
                     rows<le::law_table>(c, le::row_quantity::expected_information), "transformed response");
  check_same_refusal("start", start<response_list>(c), start<le::law_table>(c), "has no start from the data");
  const auto s = box_cox_spec();
  const auto nonlinear = [&]<class L>() {
    return outcome_of([&] {
      (void)le::nonlinear_start_values<L>(c.model, s, 0);
      return std::vector<entry>{};
    });
  };
  check_same_refusal("nonlinear start", nonlinear.operator()<response_list>(), nonlinear.operator()<le::law_table>(),
                     "response comes through a node");
  le::attach_law(c.model, le::law_operations_on<plain_list>());
  const std::string text =
      ": the model needs a response through a node, which is not compiled for its law (law 0 of the table, compiled for: plain rows, a third cumulant); attach "
      "law_operations_on() with a response_distrib_list of a continuous law without data fields on the response's "
      "scale, alone or joined with other lists";
  check_uncompiled("plain list", rows<le::law_table>(c, le::row_quantity::value), "assemble_row_model" + text);
  check_uncompiled("criterion on a plain list", criterion<le::law_table>(c, {}), "row model" + text);
  le::law_capabilities needed{.rows = true, .response_through_node = true};
  CHECK(le::required_capabilities(c.model) == needed);
}
