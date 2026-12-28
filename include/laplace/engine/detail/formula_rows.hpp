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

// Derivative block of order m (0 = value) of a library node at its input values x; formula and smooth
// nodes are skipped. Output f must hold up to detail_node::packed_size(3, 5) = 21 doubles.
template <class T>
LAPLACE_HD void library_node_derivatives_of_type(const row_model_view& M, int i, const pointwise_node& nd,
                                                 const double* x, int m, double* f) {
  if constexpr (T::kind != pointwise_node_kind::formula && T::kind != pointwise_node_kind::smooth_of_value) {
    double t = 0.0;
    if constexpr (T::reads_data_column) {
      t = M.data(i, nd.data_column);
    }
    switch (m) {
      case 0: f[0] = T::value(nd, x, t); break;
      case 1: T::d1(nd, x, t, f); break;
      case 2: T::d2(nd, x, t, f); break;
      case 3: T::d3(nd, x, t, f); break;
      case 4: T::d4(nd, x, t, f); break;
      default: T::d5(nd, x, t, f); break;
    }
  } else {
    (void)M, (void)i, (void)nd, (void)x, (void)m, (void)f;
  }
}

template <class... Ts>
LAPLACE_HD void library_node_derivatives_in(node_type_list<Ts...>, const row_model_view& M, int i,
                                            const pointwise_node& nd, const double* x, int m, double* f) {
  (void)((nd.kind == Ts::kind ? (library_node_derivatives_of_type<Ts>(M, i, nd, x, m, f), true) : false) || ...);
}

LAPLACE_HD void library_node_derivatives(const row_model_view& M, int i, const pointwise_node& nd, const double* x,
                                         int m, double* f) {
  library_node_derivatives_in(library_node_types{}, M, i, nd, x, m, f);
}

// Evaluates the library leaves of pg into the leaf data slots, once per run of equal (value, order).
inline LAPLACE_HD_NOINLINE void fill_formula_leaves(const row_model_view& M, int i,
                                                    const detail_formula_node::program_data& pg, const double* values,
                                                    std::size_t stride, detail_formula_node::formula_slots slots) {
  const int base = pg.n_constants + pg.n_columns;
  double blk[detail_node::packed_size(pointwise_node_input_capacity, 5)];
  for (int q = 0; q < pg.n_leaves;) {
    const int val = pg.leaves[q].value;
    const int ord = pg.leaves[q].order;
    const pointwise_node& nd = M.node(val - M.R);
    double lx[pointwise_node_input_capacity];
    const int ni = nd.n_inputs();
    for (int j = 0; j < ni; ++j) lx[j] = values[static_cast<std::size_t>(nd.input[j]) * stride];
    library_node_derivatives(M, i, nd, lx, ord, blk);
    while (q < pg.n_leaves && pg.leaves[q].value == val && pg.leaves[q].order == ord) {
      slots[base + q] = blk[pg.leaves[q].position];
      ++q;
    }
  }
}

// The formula of node nd at unit i: returns its value and, for K >= 1, writes its derivatives of orders
// 1 to K over E directions at od[q], q >= 1 the flat offset.
// values[j * stride]: value j of the model. in[j][q], q >= 1: the derivatives of input j over the E
// directions, same offsets (read only when the formula is not direct). For a direct formula od is zeroed
// by the caller.
inline LAPLACE_HD_NOINLINE double formula_unit(const row_model_view& M, int i,
                                               const detail_formula_node::formula_data& fd, const double* values,
                                               std::size_t stride, const double* const* in, int E, int K, double* od) {
  const auto& set = *M.formulas;
  const auto& pg = fd.program[K];
  if (pg.slot_of == nullptr) return Kokkos::Experimental::quiet_NaN_v<double>;  // a program that was not compiled
  const int t = detail_formula_node::acquire_slots(set, i);
  const auto slots = detail_formula_node::slots_for(set, t);
  for (int q = 0; q < pg.n_constants; ++q) slots[q] = pg.constants[q];
  for (int q = 0; q < pg.n_columns; ++q) slots[pg.n_constants + q] = M.data(i, pg.columns[q]);
  if (pg.n_leaves > 0) fill_formula_leaves(M, i, pg, values, stride, slots);
  const int pbase = pg.n_constants + pg.n_columns + pg.n_leaves;
  for (int j = 0; j < fd.n_inputs; ++j) slots[pbase + j] = values[static_cast<std::size_t>(fd.input[j]) * stride];
  formula::evaluate_formula_instructions(pg.instructions, pg.n_instructions, slots);
  const int vslot = pg.slot_of[0];
  const double val = vslot >= 0 ? slots[vslot] : 0.0;
  if (K >= 1) {
    if (fd.direct && E == pg.directions) {
      for (int q = 0; q < pg.n_outputs; ++q) {
        const auto& out = pg.outputs[q];
        if (out.order >= 1) od[out.position] = slots[out.slot];
      }
    } else if (fd.n_inputs == 0) {
      const int stride_e = detail_runtime::rt_value_stride(E, K);
      for (int q = 1; q < stride_e; ++q) od[q] = 0.0;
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

// The value (f[0]) and the packed derivatives of orders 1 to K of formula fd at unit i over its own inputs
// (block m at rt_block_offset(fd.n_inputs, m)); values[v] is value v of the model.
inline LAPLACE_HD_NOINLINE void formula_input_derivatives(const row_model_view& M, int i,
                                                          const detail_formula_node::formula_data& fd,
                                                          const double* values, int K, double* f) {
  const auto& set = *M.formulas;
  const auto& pg = fd.program[K];
  const int n_out = detail_runtime::rt_value_stride(fd.n_inputs, K);
  if (pg.slot_of == nullptr) {
    const double nan = Kokkos::Experimental::quiet_NaN_v<double>;
    for (int q = 0; q < n_out; ++q) f[q] = nan;
    return;
  }
  const int t = detail_formula_node::acquire_slots(set, i);
  const auto slots = detail_formula_node::slots_for(set, t);
  for (int q = 0; q < pg.n_constants; ++q) slots[q] = pg.constants[q];
  for (int q = 0; q < pg.n_columns; ++q) slots[pg.n_constants + q] = M.data(i, pg.columns[q]);
  if (pg.n_leaves > 0) fill_formula_leaves(M, i, pg, values, 1, slots);
  const int pbase = pg.n_constants + pg.n_columns + pg.n_leaves;
  for (int j = 0; j < fd.n_inputs; ++j) slots[pbase + j] = values[fd.input[j]];
  formula::evaluate_formula_instructions(pg.instructions, pg.n_instructions, slots);
  for (int q = 0; q < n_out; ++q) {
    const int sl = pg.slot_of[q];
    f[q] = sl >= 0 ? slots[sl] : 0.0;
  }
  detail_formula_node::release_slots(set, t);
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
  // a direct program is laid out over the directions it was compiled for; a latent class walks over its own
  const bool direct = fd.direct && R == fd.program[K].directions;
  const double* in[formula_node_input_capacity];
  unsigned sup = 0u;
  for (int j = 0; j < fd.n_inputs; ++j) {
    const V& vj = val[fd.input[j]];
    if (!direct) in[j] = reinterpret_cast<const double*>(&vj) + 1;
    sup |= vj.support;
  }
  o.support = sup;
  double* const od = reinterpret_cast<double*>(&o) + 1;
  constexpr int n_doubles = static_cast<int>((sizeof(V) - offsetof(V, d1)) / sizeof(double));
  for (int q = 1; q <= n_doubles; ++q) od[q] = 0.0;
  o.v = formula_unit(M, i, fd, reinterpret_cast<const double*>(val), sizeof(V) / sizeof(double),
                     direct ? nullptr : in, R, K, od);
}

LAPLACE_HD double formula_node_value(const row_model_view& M, int i, const pointwise_node& nd, const double* v) {
  const auto& fd = M.formulas->formula[nd.formula];
  return formula_unit(M, i, fd, v, 1, nullptr, 0, 0, nullptr);
}

}  // namespace detail_rows

namespace detail_runtime {

// Not inlined: rt_forward serves every model of the run-time form, and most have no formula.
inline LAPLACE_HD_NOINLINE void rt_walk_formula_node(const row_model_view& M, int i, int E, int K, int S,
                                                     const pointwise_node& nd, const double* ws, double* o) {
  const auto& fd = M.formulas->formula[nd.formula];
  const double* in[formula_node_input_capacity];
  if (!fd.direct) {
    for (int j = 0; j < fd.n_inputs; ++j) in[j] = ws + fd.input[j] * S;
  }
  for (int q = 1; q < S; ++q) o[q] = 0.0;
  o[0] = detail_rows::formula_unit(M, i, fd, ws, static_cast<std::size_t>(S), fd.direct ? nullptr : in, E, K, o);
}

}  // namespace detail_runtime

}  // namespace laplace::engine
