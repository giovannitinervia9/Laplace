// The numbers and the curves that validate() knows, against the headers of the engine and of the laws.
#include <doctest/doctest.h>

#include <laplace/distrib/elliptical_copula.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/mvgaussian1.hpp>
#include <laplace/engine/nonlinear_models.hpp>
#include <laplace/engine/recursion_step.hpp>
#include <laplace/engine/row_model.hpp>
#include <laplace/pdmat/ar1.hpp>
#include <laplace/pdmat/graph.hpp>

#include "../../src/model/curve_names.hpp"
#include "../../src/model/validate_checks.hpp"

namespace lv = laplace::model::detail_validate;

TEST_CASE("validate limits: the capacities are those of the engine") {
  CHECK(lv::law_parameter_limit == laplace::engine::row_param_capacity);
  CHECK(lv::predictor_limit == laplace::engine::row_predictor_capacity);
  CHECK(lv::node_limit == laplace::engine::row_node_capacity);
  CHECK(lv::vector_predictor_limit == laplace::engine::row_vector_predictor_capacity);
  CHECK(lv::grouping_limit == laplace::engine::row_grouping_capacity);
  CHECK(lv::formula_input_limit == laplace::engine::formula_node_input_capacity);
  CHECK(lv::vector_response_limit == laplace::distrib::detail_mv_unit::structured_unit_max_dim);
  CHECK(lv::graph_limit == laplace::pdmat::graph_dim_capacity);
  using copula = laplace::distrib::elliptical_copula_distrib<
      laplace::distrib::mvgaussian1_distrib<laplace::pdmat::ar1_pdmat>, laplace::distrib::gaussian1_distrib>;
  CHECK(lv::copula_limit == copula::max_dim);
  CHECK(lv::interval_response_limit == laplace::distrib::detail_mv_unit::max_censored);
  CHECK(lv::term_lag_limit == laplace::engine::gas_pq_step_type::max_lags);
  CHECK(lv::recursion_lag_limit == laplace::engine::gas_joint_step_type::max_states);
  CHECK(lv::recursion_level_limit == laplace::engine::gas_joint_step_type::max_levels);
  CHECK(lv::spline_degree_limit == laplace::basis::bspline_max_degree);
  CHECK(lv::active_function_limit == laplace::engine::smooth_row_capacity);
  CHECK(lv::hidden_state_limit == laplace::engine::regime_step_type::max_states_K);
}

TEST_CASE("validate limits: the curves are those of the engine") {
  const auto& table = laplace::model::detail_curves::curve_table();
  CHECK(table.size() == laplace::engine::nonlinear_model_table().size());
  for (const laplace::engine::nonlinear_model_entry& e : laplace::engine::nonlinear_model_table()) {
    CAPTURE(e.name);
    const auto at = table.find(e.name);
    REQUIRE(at != table.end());
    CHECK(at->second.from_zero == e.reads_log_time);
    CHECK(at->second.data == e.data);
    REQUIRE(at->second.parameters.size() == e.parameters.size());
    for (std::size_t k = 0; k < e.parameters.size(); ++k) CHECK(at->second.parameters[k] == e.parameters[k].name);
  }
}
