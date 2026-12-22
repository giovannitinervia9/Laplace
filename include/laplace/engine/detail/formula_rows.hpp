#pragma once

// Kernel-callable evaluation of compiled formula nodes for both the compile-time and run-time node layers.
// Included by row_kernels.hpp right after detail_rows::value_order.

#include <cstddef>

namespace laplace::engine {

namespace detail_rows {

struct formula_deriv_block {
  const int* slot_of;
  detail_formula_node::formula_slots slots;
  LAPLACE_HD double operator[](int p) const {
    const int sl = slot_of[p];
    return sl >= 0 ? slots[sl] : 0.0;
  }
};

struct formula_deriv_accessor {
  const int* slot_of;
  detail_formula_node::formula_slots slots;
  int n;
  LAPLACE_HD formula_deriv_block operator[](int m_minus_1) const {
    return {slot_of + detail_runtime::rt_block_offset(n, m_minus_1 + 1), slots};
  }
};

// The formula of node nd at unit i: returns its value and, for K >= 1, writes its derivatives of orders
// 1 to K over E directions at od[q], q >= 1 the flat offset.
// x: the n input values. in[j][q], q >= 1: the derivatives of input j over the E directions, same offsets
// (read only when the formula is not direct). For a direct formula od is zeroed by the caller.
inline LAPLACE_HD_NOINLINE double formula_unit(const row_model_view& M, int i,
                                               const detail_formula_node::formula_data& fd, const double* x,
                                               const double* const* in, int E, int K, double* od) {
  const auto& set = *M.formulas;
  const auto& pg = fd.program[K];
  if (pg.slot_of == nullptr) return Kokkos::Experimental::quiet_NaN_v<double>;  // a program that was not compiled
  const int t = detail_formula_node::acquire_slots(set, i);
  const auto slots = detail_formula_node::slots_for(set, t);
  for (int q = 0; q < pg.n_constants; ++q) slots[q] = pg.constants[q];
  for (int q = 0; q < fd.n_columns; ++q) slots[pg.n_constants + q] = M.data(i, fd.columns[q]);
  for (int j = 0; j < fd.n_inputs; ++j) slots[pg.n_constants + fd.n_columns + j] = x[j];
  formula::evaluate_formula_instructions(pg.instructions, pg.n_instructions, slots);
  const int vslot = pg.slot_of[0];
  const double val = vslot >= 0 ? slots[vslot] : 0.0;
  if (K >= 1) {
    if (fd.direct && E == fd.directions) {
      for (int q = 0; q < pg.n_outputs; ++q) {
        const auto& out = pg.outputs[q];
        if (out.order >= 1) od[out.position] = slots[out.slot];
      }
    } else if (fd.n_inputs == 0) {
      const int stride = detail_runtime::rt_value_stride(E, K);
      for (int q = 1; q < stride; ++q) od[q] = 0.0;
    } else {
      double work[detail_runtime::rt_chain_work_doubles(formula_node_input_capacity)];
      const formula_deriv_accessor f{pg.slot_of, slots, fd.n_inputs};
      for (int k = 1; k <= K; ++k) {
        detail_runtime::rt_chain_rule_order_from(k, E, fd.n_inputs, in, f,
                                                 od + detail_runtime::rt_block_offset(E, k), work);
      }
    }
  }
  detail_formula_node::release_slots(set, t);
  return val;
}

template <int R, int K>
LAPLACE_HD void walk_formula_node(const row_model_view& M, int i, const pointwise_node& nd,
                                  const predictor_value<R, value_order<K>>* val,
                                  predictor_value<R, value_order<K>>& o) {
  using V = predictor_value<R, value_order<K>>;
  static_assert(offsetof(V, d1) == 2 * sizeof(double), "predictor_value::d1 must follow v and support");
  static_assert(offsetof(V, d2) == offsetof(V, d1) + R * sizeof(double),
                "predictor_value::d2 must follow d1 directly");
  const auto& fd = M.formulas->formula[nd.formula];
  double x[formula_node_input_capacity];
  const double* in[formula_node_input_capacity];
  unsigned sup = 0u;
  for (int j = 0; j < fd.n_inputs; ++j) {
    const V& vj = val[fd.input[j]];
    x[j] = vj.v;
    in[j] = reinterpret_cast<const double*>(&vj) + 1;
    sup |= vj.support;
  }
  o.support = sup;
  double* const od = reinterpret_cast<double*>(&o) + 1;
  constexpr int n_doubles = static_cast<int>((sizeof(V) - offsetof(V, d1)) / sizeof(double));
  for (int q = 1; q <= n_doubles; ++q) od[q] = 0.0;
  o.v = formula_unit(M, i, fd, x, in, R, K, od);
}

LAPLACE_HD double formula_node_value(const row_model_view& M, int i, const pointwise_node& nd, const double* v) {
  const auto& fd = M.formulas->formula[nd.formula];
  double x[formula_node_input_capacity];
  for (int j = 0; j < fd.n_inputs; ++j) x[j] = v[fd.input[j]];
  return formula_unit(M, i, fd, x, nullptr, 0, 0, nullptr);
}

}  // namespace detail_rows

namespace detail_runtime {

// Not inlined: rt_forward serves every model of the run-time form, and most have no formula.
inline LAPLACE_HD_NOINLINE void rt_walk_formula_node(const row_model_view& M, int i, int E, int K, int S, const pointwise_node& nd,
                                     const double* ws, double* o) {
  const auto& fd = M.formulas->formula[nd.formula];
  double x[formula_node_input_capacity];
  const double* in[formula_node_input_capacity];
  for (int j = 0; j < fd.n_inputs; ++j) {
    in[j] = ws + fd.input[j] * S;
    x[j] = in[j][0];
  }
  for (int q = 1; q < S; ++q) o[q] = 0.0;
  o[0] = detail_rows::formula_unit(M, i, fd, x, in, E, K, o);
}

}  // namespace detail_runtime

}  // namespace laplace::engine
