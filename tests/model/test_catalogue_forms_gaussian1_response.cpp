// gaussian1 in the form of the catalogue for a response through a node against its list.
#include "catalogue_form_common.hpp"

#include <laplace/distrib/gaussian1.hpp>

namespace {
using namespace catalogue_form_test;
using D = ld::gaussian1_distrib;

// a Box-Cox transformed response with a group intercept
small_model response_model() {
  constexpr int n = 120, G = 12;
  le::row_model_spec s;
  std::vector<double> x(n), one(n, 1.0);
  s.y.resize(n), s.group.resize(n);
  for (int i = 0; i < n; ++i) {
    x[i] = -1.0 + 2.0 * i / (n - 1.0), s.group[i] = i % G;
    s.y[i] = std::exp(0.4 + 0.3 * x[i] + 0.25 * std::sin(3.0 * i + 1.0));
  }
  s.n_predictors = 3, s.n_global = 4, s.n_groups = G, s.group_width = 1;
  s.data_column = {s.y};
  s.design = {le::design_column(0, one, 0), le::design_column(0, x, 1), le::design_column(1, one, 2),
              le::design_column(2, one, 3)};
  s.design.push_back(le::design_group_effect(s, 0, one, 0));
  le::pointwise_node bc, jac;
  bc.kind = le::pointwise_node_kind::box_cox_of_data, bc.input[0] = 2, bc.data_column = 0;
  jac.kind = le::pointwise_node_kind::box_cox_log_jacobian, jac.input[0] = 2, jac.data_column = 0;
  s.nodes = {engine_test::link_node(1), bc, jac};  // values 3, 4, 5
  s.param_value = {0, 3}, s.response_value = 4, s.contribution_value = 5;
  small_model a = with_group_prior(std::move(s), {0.6, 0.35, -0.9, 0.3});
  a.u0 = std::log(0.2);
  return a;
}
}  // namespace

TEST_CASE("compiled forms: gaussian1 for a response through a node") {
  const small_model a = response_model();
  compare_form<le::response_distrib_list<D>>(
      list_case(D{}, a),
      catalogue_case(lm::named_distrib("gaussian1"), {.capabilities = {.rows = true, .response_through_node = true}}, a));
}
