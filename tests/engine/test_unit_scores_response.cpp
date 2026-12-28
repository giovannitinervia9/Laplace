// The scores of the units with a response through a Box-Cox node and its log Jacobian, and the refusal on a plain
// distrib_list.
#include "engine_instances.hpp"
#include "unit_scores_common.hpp"

namespace {
using namespace unit_values_test;
using namespace unit_scores_test;

constexpr double difference_bound = 1e-10;
constexpr double sum_bound = 2e-15;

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
}  // namespace

TEST_CASE("engine unit scores: response through a Box-Cox node") {
  const auto s = box_cox_spec();
  const le::row_model m = le::build_row_model(s, 2);
  const std::vector<double> x = padded({0.6, 0.35, -0.9, 0.3}, m);
  (void)check_scores<le::response_distrib_list<ld::gaussian1_distrib>>("box-cox", m, x, difference_bound, sum_bound);
  CHECK(refusal([&] { (void)le::row_model_unit_scores<le::distrib_list<ld::gaussian1_distrib>>(m, x); })
            .find("response_distrib_list") != std::string::npos);
}
