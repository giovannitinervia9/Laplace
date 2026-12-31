// Formula node for a linear predictor plus a sum of positive effects (laplace::model).
//
// Evaluates rest + sum_k T_k, where each effect T_k is either plain, x_k exp(b_k), or centred,
// x_k exp(m_k) expm1(b_k), with x_k a data column or 1. Builds the straight-line formula_program
// and its derivatives up to order 5 directly, so it works in a library built without SymEngine.
#pragma once

#include <laplace/engine/detail/runtime_chain_rule.hpp>
#include <laplace/engine/formula_node.hpp>
#include <laplace/engine/pointwise_node.hpp>
#include <laplace/engine/row_model.hpp>
#include <laplace/formula/program.hpp>

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace laplace::model {

struct positive_effect_values {  ///< where the node reads one effect
  int effect = -1;               ///< the value b
  int log_mean = -1;             ///< the value m of the centred form, -1 for the plain one
  int column = -1;               ///< the data column x, -1 for 1
};

inline formula::formula_program positive_effects_program(const std::vector<positive_effect_values>& effects,
                                                         int order) {
  if (order < 0 || order > 5) {
    throw std::invalid_argument("positive effects: order " + std::to_string(order) + " outside 0..5");
  }
  if (effects.empty()) {
    throw std::invalid_argument("positive effects: at least one effect is required");
  }

  int n_params = 1;  // rest
  int n_data = 0;
  for (const auto& e : effects) {
    n_params += e.log_mean >= 0 ? 2 : 1;
    if (e.column >= 0) ++n_data;
  }
  if (n_params > engine::formula_node_input_capacity) {
    throw std::invalid_argument("positive effects: the node reads " + std::to_string(n_params) +
                                " values, at most " + std::to_string(engine::formula_node_input_capacity));
  }

  formula::formula_program prog;
  prog.n_params = n_params;
  prog.n_data = n_data;
  prog.max_order = order;
  prog.constants = {1.0};  // slot 0 holds 1.0 for d/d(rest)

  const int nc = 1;
  auto data_slot = [nc](int q) { return nc + q; };
  auto param_slot = [nc, n_data](int j) { return nc + n_data + j; };

  int next_slot = nc + n_data + n_params;
  int acc_slot = param_slot(0);

  if (order >= 1) {
    prog.outputs.push_back(formula::formula_output{1, 0, 0});
  }

  int p = 1;
  int q = 0;
  for (const auto& e : effects) {
    const bool has_col = e.column >= 0;
    const bool centred = e.log_mean >= 0;
    const int x_slot = has_col ? data_slot(q++) : -1;

    int T_slot = -1;
    int D_slot = -1;
    int m_param = -1;
    int b_param = -1;

    if (!centred) {
      b_param = p++;
      const int e_slot = next_slot++;
      prog.instructions.push_back(
          formula::formula_instruction{formula::formula_op::exp, e_slot, param_slot(b_param), 0, 0});
      if (has_col) {
        T_slot = next_slot++;
        prog.instructions.push_back(
            formula::formula_instruction{formula::formula_op::mul, T_slot, x_slot, e_slot, 0});
      } else {
        T_slot = e_slot;
      }
    } else {
      m_param = p++;
      b_param = p++;
      const int a_slot = next_slot++;
      prog.instructions.push_back(
          formula::formula_instruction{formula::formula_op::exp, a_slot, param_slot(m_param), 0, 0});
      const int c_slot = next_slot++;
      prog.instructions.push_back(
          formula::formula_instruction{formula::formula_op::expm1, c_slot, param_slot(b_param), 0, 0});
      int a2_slot = a_slot;
      if (has_col) {
        a2_slot = next_slot++;
        prog.instructions.push_back(
            formula::formula_instruction{formula::formula_op::mul, a2_slot, x_slot, a_slot, 0});
      }
      T_slot = next_slot++;
      prog.instructions.push_back(
          formula::formula_instruction{formula::formula_op::mul, T_slot, a2_slot, c_slot, 0});
      if (order >= 1) {
        const int d_slot = next_slot++;
        prog.instructions.push_back(
            formula::formula_instruction{formula::formula_op::exp, d_slot, param_slot(b_param), 0, 0});
        D_slot = next_slot++;
        prog.instructions.push_back(
            formula::formula_instruction{formula::formula_op::mul, D_slot, a2_slot, d_slot, 0});
      }
    }

    const int sum_slot = next_slot++;
    prog.instructions.push_back(
        formula::formula_instruction{formula::formula_op::add, sum_slot, acc_slot, T_slot, 0});
    acc_slot = sum_slot;

    for (int k = 1; k <= order; ++k) {
      int tuple[5] = {};
      if (!centred) {
        for (int j = 0; j < k; ++j) tuple[j] = b_param;
        const int pos = engine::detail_runtime::rt_packed_position(tuple, k, n_params);
        prog.outputs.push_back(formula::formula_output{k, pos, T_slot});
      } else {
        for (int i = 0; i <= k; ++i) {
          for (int j = 0; j < i; ++j) tuple[j] = m_param;
          for (int j = i; j < k; ++j) tuple[j] = b_param;
          const int pos = engine::detail_runtime::rt_packed_position(tuple, k, n_params);
          prog.outputs.push_back(formula::formula_output{k, pos, i == k ? T_slot : D_slot});
        }
      }
    }
  }

  prog.outputs.push_back(formula::formula_output{0, 0, acc_slot});
  std::sort(prog.outputs.begin(), prog.outputs.end(),
            [](const formula::formula_output& a, const formula::formula_output& b) {
              return a.order != b.order ? a.order < b.order : a.position < b.position;
            });
  prog.n_slots = next_slot;
  return prog;
}

inline int add_positive_effects_node(engine::row_model_spec& s, int rest,
                                     const std::vector<positive_effect_values>& effects) {
  engine::formula_node_spec spec;
  for (int K = 0; K <= 4; ++K) {
    spec.program[static_cast<std::size_t>(K)] = positive_effects_program(effects, K);
  }
  spec.compile = [effects](int K) { return positive_effects_program(effects, K); };

  spec.param_names.push_back("rest");
  spec.input.push_back(rest);
  spec.text = "rest";

  for (std::size_t idx = 0; idx < effects.size(); ++idx) {
    const auto& e = effects[idx];
    const std::string ks = std::to_string(idx + 1);
    const bool has_col = e.column >= 0;
    const bool centred = e.log_mean >= 0;

    if (has_col) {
      spec.data_names.push_back("x" + ks);
      spec.data_column.push_back(e.column);
    }
    if (centred) {
      spec.param_names.push_back("m" + ks);
      spec.input.push_back(e.log_mean);
      spec.param_names.push_back("b" + ks);
      spec.input.push_back(e.effect);
    } else {
      spec.param_names.push_back("b" + ks);
      spec.input.push_back(e.effect);
    }

    spec.text += " + ";
    if (has_col) spec.text += "x" + ks + " * ";
    if (centred) {
      spec.text += "exp(m" + ks + ") * expm1(b" + ks + ")";
    } else {
      spec.text += "exp(b" + ks + ")";
    }
  }

  const int idx = static_cast<int>(s.formulas.size());
  s.formulas.push_back(std::move(spec));
  engine::pointwise_node nd;
  nd.kind = engine::pointwise_node_kind::formula;
  nd.formula = idx;
  s.nodes.push_back(nd);
  return s.n_predictors + static_cast<int>(s.nodes.size()) - 1;
}

}  // namespace laplace::model
