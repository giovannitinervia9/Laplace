#pragma once

// Kernel-callable evaluation of a model's compiled unit log-density program for the observed outer
// passes, for both the compile-time and run-time node layers.
// Included by outer_rows.hpp after detail_layer::outer_backward and detail_runtime::rt_outer_backward.

namespace laplace::engine {

namespace detail_layer {

// Evaluates the unit log-density program of order K at unit i into the flat value od over NB bases
// (orders 3 to K). d[m - 1] holds the packed order-m derivatives of the log-density over its P
// parameters; rho[m] holds the m-th derivative of the smooth at its input (null without a smooth).
inline LAPLACE_HD_NOINLINE void unit_program_tensors(const row_model_view& M, int i, int K, const double* v,
                                                     const double* const* d, const double* rho, double* od) {
  const auto& set = *M.formulas;
  const auto& fd = set.formula[M.unit_formula];
  const auto& pg = fd.program[K];
  const int NB = pg.directions;
  const int off3 = detail_runtime::rt_block_offset(NB, 3);
  const int endk = detail_runtime::rt_value_stride(NB, K);
  for (int q = off3; q < endk; ++q) od[q] = 0.0;

  const int t = detail_formula_node::acquire_slots(set, i);
  const auto slots = detail_formula_node::slots_for(set, t);
  for (int q = 0; q < pg.n_constants; ++q) slots[q] = pg.constants[q];
  for (int q = 0; q < pg.n_columns; ++q) slots[pg.n_constants + q] = M.data(i, pg.columns[q]);

  const int lbase = pg.n_constants + pg.n_columns;
  const int last_val = M.R + M.n_nodes;
  const int smooth_val = M.smooth_node >= 0 ? M.R + M.smooth_node : -1;
  double blk[detail_node::packed_size(pointwise_node_input_capacity, 5)];
  for (int q = 0; q < pg.n_leaves;) {
    const int val = pg.leaves[q].value;
    const int ord = pg.leaves[q].order;
    if (val == last_val) {
      const double* const dm = ord >= 1 ? d[ord - 1] : nullptr;
      while (q < pg.n_leaves && pg.leaves[q].value == val && pg.leaves[q].order == ord) {
        slots[lbase + q] = dm ? dm[pg.leaves[q].position] : 0.0;
        ++q;
      }
    } else if (val == smooth_val) {
      const double rv = rho[ord];
      while (q < pg.n_leaves && pg.leaves[q].value == val && pg.leaves[q].order == ord) {
        slots[lbase + q] = rv;
        ++q;
      }
    } else {
      const pointwise_node& nd = M.nodes[val - M.R];
      double lx[pointwise_node_input_capacity];
      const int ni = nd.n_inputs();
      for (int j = 0; j < ni; ++j) lx[j] = v[nd.input[j]];
      detail_rows::library_node_derivatives(M, i, nd, lx, ord, blk);
      while (q < pg.n_leaves && pg.leaves[q].value == val && pg.leaves[q].order == ord) {
        slots[lbase + q] = blk[pg.leaves[q].position];
        ++q;
      }
    }
  }

  const int pbase = lbase + pg.n_leaves;
  for (int j = 0; j < pg.n_params; ++j) {
    const int dir = pg.param_directions[j];
    slots[pbase + j] = dir < M.R ? v[dir] : 0.0;
  }

  formula::evaluate_formula_instructions(pg.instructions, pg.n_instructions, slots);
  for (int q = 0; q < pg.n_outputs; ++q) {
    const auto& out = pg.outputs[q];
    if (out.order >= 3) od[out.position] = slots[out.slot];
  }
  detail_formula_node::release_slots(set, t);
}

template <int E, int Order, bool Smooth, class HD, class RH, class VL>
LAPLACE_HD void unit_program_outer_at(
    const row_model_view& M, int i, int b, const double* xl, const double* v, double wi, const double* const* d,
    const outer_information_view& Hi, const outer_matrix_view& V,
    const Kokkos::View<const double*, row_model_view::mem>& third_cumulant, int nA, int nJ, const int* gi,
    double* tau, HD& hd, RH& rh, double* qq, VL& vl, double* ph, double* h5, double* k5, double* xi_buf, double* bw,
    double* sw, double* tw) {
  constexpr int NB = Smooth ? E - 1 + Order : E;
  double* const od = Smooth ? sw : bw;
  detail_outer::outer_unit_tensors<NB, true> T;
  const double w4 = -wi;
  if constexpr (Smooth) {
    (void)bw;
    detail_rows::smooth_unit_rows<Order> SU;
    const double u0 = v[M.nodes[M.smooth_node].input[0]];
    detail_rows::smooth_unit_rows_at<Order>(M, i, E - 1, u0, xl, SU);
    unit_program_tensors(M, i, Order, v, d, SU.rho, od);
    T.d3 = od + detail_runtime::rt_block_offset(NB, 3);
    T.s3 = -wi;
    if constexpr (Order >= 4) {
      T.d4 = od + detail_runtime::rt_block_offset(NB, 4);
    }
    if constexpr (Order == 5) {
      T.d5 = od + detail_runtime::rt_block_offset(NB, 5);
      T.s5 = -wi;
    }
    detail_outer::smooth_outer_contract<E, Order, marginal_determinant_information::observed>(
        M, i, b, SU, T, w4, Hi, V, third_cumulant, nA, nJ, gi, tau, hd, rh, qq, vl, ph, h5, k5, xi_buf, tw);
  } else {
    (void)xl, (void)sw;
    unit_program_tensors(M, i, Order, v, d, nullptr, od);
    T.d3 = od + detail_runtime::rt_block_offset(NB, 3);
    T.s3 = -wi;
    if constexpr (Order >= 4) {
      T.d4 = od + detail_runtime::rt_block_offset(NB, 4);
    }
    if constexpr (Order == 5) {
      T.d5 = od + detail_runtime::rt_block_offset(NB, 5);
      T.s5 = -wi;
    }
    outer_contract<E, Order, marginal_determinant_information::observed>(
        M, i, b, T, w4, Hi, V, third_cumulant, nA, nJ, gi, tau, hd, rh, qq, vl, ph, h5, k5, xi_buf, tw);
  }
}

// Observed outer pass step of unit i using the compiled unit log-density program on the compile-time
// node layer: evaluates the tensors of orders 3 to Order directly over the NB bases, then contracts.
template <int P, int Order, bool Smooth, class HD, class RH, class VL>
LAPLACE_HD_NOINLINE void unit_program_outer(
    const row_model_view& M, int i, int b, const double* xl, const double* v, double wi, const double* const* d,
    const outer_information_view& Hi, const outer_matrix_view& V,
    const Kokkos::View<const double*, row_model_view::mem>& third_cumulant, int nA, int nJ, const int* gi,
    double* tau, HD& hd, RH& rh, double* qq, VL& vl, double* ph, double* h5, double* k5, double* xi_buf, double* bw,
    double* sw, double* tw) {
  switch (layer_directions(M)) {
    case 1:
      if constexpr (!Smooth) {
        unit_program_outer_at<1, Order, Smooth>(M, i, b, xl, v, wi, d, Hi, V, third_cumulant, nA, nJ, gi, tau, hd, rh,
                                                qq, vl, ph, h5, k5, xi_buf, bw, sw, tw);
      }
      break;
    case 2:
      unit_program_outer_at<2, Order, Smooth>(M, i, b, xl, v, wi, d, Hi, V, third_cumulant, nA, nJ, gi, tau, hd, rh, qq,
                                              vl, ph, h5, k5, xi_buf, bw, sw, tw);
      break;
    case 3:
      unit_program_outer_at<3, Order, Smooth>(M, i, b, xl, v, wi, d, Hi, V, third_cumulant, nA, nJ, gi, tau, hd, rh, qq,
                                              vl, ph, h5, k5, xi_buf, bw, sw, tw);
      break;
    default:
      unit_program_outer_at<4, Order, Smooth>(M, i, b, xl, v, wi, d, Hi, V, third_cumulant, nA, nJ, gi, tau, hd, rh, qq,
                                              vl, ph, h5, k5, xi_buf, bw, sw, tw);
      break;
  }
}

}  // namespace detail_layer

namespace detail_runtime {

// Observed outer pass step of unit i using the compiled unit log-density program on the run-time node
// layer: carves od and the contraction workspace from ws, evaluates the tensors over NB, then contracts.
template <int Order>
LAPLACE_HD_NOINLINE void rt_unit_program_outer(
    const row_model_view& M, int i, int b, const double* xl, const double* v, double* ws, double wi,
    const double* const* d, const outer_information_view& Hi, const outer_matrix_view& V,
    const Kokkos::View<const double*, row_model_view::mem>& third_cumulant, int nA, int nJ, const int* gi,
    double* tau, const detail_rows::scratch_rows& hd, const detail_rows::scratch_rows& rh, double* qq,
    const detail_rows::scratch_rows& vl, double* ph, double* h5, double* k5, double* xi_buf) {
  const bool smooth = M.smooth_node >= 0;
  const int NB = smooth ? M.R + Order : M.R;
  double* const od = ws;
  double* const cw = od + rt_value_stride(NB, Order);
  rt_unit_tensors T;
  T.R = NB;
  T.observed = true;
  T.d3 = od + rt_block_offset(NB, 3);
  T.s3 = -wi;
  if constexpr (Order >= 4) {
    T.d4 = od + rt_block_offset(NB, 4);
  }
  if constexpr (Order == 5) {
    T.d5 = od + rt_block_offset(NB, 5);
    T.s5 = -wi;
  }
  const double w4 = -wi;
  if (smooth) {
    detail_rows::smooth_unit_rows<Order> SU;
    const double u0 = v[M.nodes[M.smooth_node].input[0]];
    detail_rows::smooth_unit_rows_at<Order>(M, i, M.R, u0, xl, SU);
    detail_layer::unit_program_tensors(M, i, Order, v, d, SU.rho, od);
    rt_outer_contract<Order, marginal_determinant_information::observed>(
        M, i, b, rt_smooth_leaves(SU), T, w4, Hi, V, third_cumulant, nA, nJ, gi, tau, hd, rh, qq, vl, ph, h5, k5,
        xi_buf, cw);
  } else {
    detail_layer::unit_program_tensors(M, i, Order, v, d, nullptr, od);
    rt_outer_contract<Order, marginal_determinant_information::observed>(
        M, i, b, rt_design_leaves(M, i), T, w4, Hi, V, third_cumulant, nA, nJ, gi, tau, hd, rh, qq, vl, ph, h5, k5,
        xi_buf, cw);
  }
}

}  // namespace detail_runtime

}  // namespace laplace::engine
