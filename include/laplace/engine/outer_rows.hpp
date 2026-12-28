#pragma once

// The row kernels of the outer criterion (laplace::engine; plan, sections 7.9
// and 7.10): the passes over the units that the derivatives of the Laplace
// marginal criterion (marginal_criterion.hpp) read, one kernel for each
// derivative order, which computes that order and nothing above it.
//
// For the objective F(x) = -sum_i w_i l_i(x) + penalties, write T for the
// third derivatives of its first term in x and Q for the fourth (the
// penalties are quadratic, so they have none), Hi for a symmetric N x N
// matrix (the inverse of the Hessian, with the rows and columns of held
// coordinates zero) and v_1, ..., v_A for directions in x. A unit reads Hi
// only between coordinates of its own block, which are positions of the
// information layout, so Hi is given on that layout (one number per
// position): a dense inverse or a selected one gives it alike. The passes are
//
//   order 3   tau_c = sum_rs Hi_rs T_rsc                  (N numbers)
//   order 4   tau, and for each direction a and pair a <= b
//             T[v_a]_rs = sum_c T_rsc v_a,c               (on the information layout)
//             T[v_a, v_b]_c = sum_rs T_crs v_a,r v_b,s    (N numbers)
//             q_ab = sum_rstu Hi_rs Q_rstu v_a,t v_b,u    (one number)
//
// For one unit, with X the design row (X_sp the value of the entry of local
// slot s that feeds predictor p) and L3, L4 the third and fourth derivatives
// of -w_i l_i in the linear predictors, the contractions are taken once for
// the unit (plan, 7.9 point 4):
//
//   M_pq = sum_rs X_rp Hi_rs X_sq,   xi_a,p = sum_s X_sp v_a,s,
//   tau_c       += sum_t (sum_pq L3_pqt M_pq) X_ct
//   T[v_a]_rs   += sum_pq (sum_t L3_pqt xi_a,t) X_rp X_sq
//   T[v_a,v_b]_c += sum_t (sum_pq L3_pqt xi_a,p xi_b,q) X_ct
//   q_ab        += sum_tu (sum_pq L4_pqtu M_pq) xi_a,t xi_b,u
//
// Output, in one device vector: tau (N); then for order 4 the A matrices T[v_a]
// in the information layout of row_model.hpp, the A (A + 1) / 2 vectors
// T[v_a, v_b] (pairs a <= b in lexicographic order) and the A (A + 1) / 2
// numbers q_ab.
//
// Order 5 computes everything order 4 does and, with Q5 the fifth derivatives
// of the first term of F, a vector m and a symmetric tensor of third cumulants
// kappa_jkl over J vectors w_1, ..., w_J (the columns of V after the A
// directions: m, then the w_j), the A (A + 1) / 2 numbers of each of
//
//   h_ab = sum_rstuv Q5_rstuv Hi_rs m_t v_a,u v_b,v
//   k_ab = sum_rstuv Q5_rstuv K_rst v_a,u v_b,v,  K_rst = sum_jkl kappa_jkl w_j,r w_k,s w_l,t
//
// For one unit, with m_p = sum_s X_sp m_s, W_pj = sum_s X_sp w_j,s,
// K_pqt = sum_jkl kappa_jkl W_pj W_qk W_tl and L5 the fifth derivatives of
// -w_i l_i in the linear predictors,
//
//   h_ab += sum_uv (sum_pqt L5_pqtuv M_pq m_t) xi_a,u xi_b,v
//   k_ab += sum_uv (sum_pqt L5_pqtuv K_pqt) xi_a,u xi_b,v
//
// so that the expectation of Q5[v_a, v_b, d, d, d] under a law of d with mean
// m, second moment S2 = C + m m' (C the covariance) and third cumulant K3 is
// 3 h_ab + k_ab with Hi = S2 and w = [m, ...]: by the identity
//   E[d (x) d (x) d] = 3 sym(m (x) S2) - 2 m (x) m (x) m + K3,
// kappa carries -2 on the entry of m (the mean's cube) beside the law's own
// third cumulant, and one Hi (S2) serves the order-4 and order-5 blocks.
// The order-5 pass reads the observed derivatives only.
//
// Given m and the w_j (J > 0), the observed passes of order 4 and 5 also return the N numbers
//
//   phi_c = sum_rst Q_crst E3_rst,  E3_rst = 3 m_r Hi_st + K_rst   (symmetrized by Q),
//
// the fourth derivatives against the third moment E[d (x) d (x) d] of the same law (Hi = S2), one free
// index; for one unit phi_c += sum_u (sum_pqt L4_pqtu (3 m_p M_qt + K_pqt)) X_cu.
//
// With marginal_determinant_information::expected the passes read, in place of
// L3 and L4, the first and second derivatives in the linear predictors of the
// unit's expected information K = J' I(theta) J (J = d theta / d eta through the
// nodes, I the distrib's expected information): d_t K_pq takes the place of
// L3_pqt and d2_tu K_pq that of L4_pqtu, with
//
//   d_t K_pq   = I'_jk,t th_j,p th_k,q + I_jk (th_j,pt th_k,q + th_j,p th_k,qt)
//   d2_tu K_pq = I''_jk,tu th_j,p th_k,q + I'_jk,t (th_j,pu th_k,q + th_j,p th_k,qu)
//              + I'_jk,u (th_j,pt th_k,q + th_j,p th_k,qt)
//              + I_jk (th_j,ptu th_k,q + th_j,pt th_k,qu + th_j,pu th_k,qt + th_j,p th_k,qtu)
//
// (sums over the parameters j, k; I'_jk,t = sum_c dI_jk/dtheta_c th_c,t and
// I''_jk,tu = sum_cd d2I_jk/dtheta_c dtheta_d th_c,t th_d,u + sum_c dI_jk/dtheta_c th_c,tu).
// They need the distrib's expected information to order 2 in theta and the nodes
// to order 3. K is symmetric in (p, q) only, so the index of the derivative is
// kept apart. The vectors T[v_a, v_b] belong to the observed pass alone: the
// expected pass leaves them zero.
//
// Hi is read from device memory for each pair of design entries of a unit, at
// row_model_view::information_position() of the pair of local slots. The
// local sums of a block live on the thread's stack when the block has at most
// row_outer_stack_local_capacity local slots and there are at most
// row_outer_stack_direction_capacity directions, and otherwise in a buffer of
// their own size per thread in the model's scratch buffer (row_model_view::scratch_buffer, row_accumulator_route).
// On a device the stack route is not compiled: every outer pass takes the
// scratch route, and the unit's working arrays (the walk's values, the unit
// tensors, the chain rule's unpacked derivatives, the contractions' arrays)
// live in the thread's slot of the model's buffer, sized at run time from the
// model (outer_unit_ws_doubles), so that a thread's stack holds no array whose
// size grows with the model. On a host they stay on the thread's stack.

#include <laplace/core/config.hpp>
#include <laplace/core/device_stack.hpp>
#include <laplace/engine/detail/expected_info_core.hpp>
#include <laplace/engine/row_kernels.hpp>

#include <Kokkos_Core.hpp>
#include <Kokkos_ScatterView.hpp>

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>

namespace laplace::engine {

/**
 * \ingroup engine_outer_passes
 * \brief Largest number of local slots of a block whose sums the outer passes keep on the thread's stack; a block
 *        with more takes the scratch route.
 * \see row_accumulator_route, assemble_outer_rows(), \ref engine
 */
inline constexpr int row_outer_stack_local_capacity = 16;
/**
 * \ingroup engine_outer_passes
 * \brief Largest number of outer directions for which the order-4 pass keeps its sums on the thread's stack; more
 *        take the scratch route.
 * \see row_accumulator_route, assemble_outer_rows(), \ref engine
 */
inline constexpr int row_outer_stack_direction_capacity = 4;
/**
 * \ingroup engine_outer_passes
 * \brief Largest number \f$J\f$ of vectors of the third-cumulant tensor that the order-5 pass reads; more are refused.
 * \see assemble_outer_rows(), assemble_outer_row_model(), \ref engine
 */
inline constexpr int outer_cumulant_vector_capacity = 9;

/**
 * \ingroup engine_outer_passes
 * \brief Which information enters \f$\log|\cdot|\f$ of laplace_marginal_criterion, and which tensors the outer passes read.
 * \see laplace_marginal_criterion::set_determinant_information(), assemble_outer_rows(), \ref engine
 */
enum class marginal_determinant_information : int {
  observed,  ///< The default: the observed Hessian \f$H\f$ of the inner objective at \f$\hat x\f$; the passes read the log-density's third and fourth derivatives.
  expected,  ///< The expected information \f$I_E\f$ at \f$\hat x\f$ (plus the penalties' Hessian); the passes read its first and second derivatives.
};

/**
 * \ingroup engine_outer_passes
 * \brief Device matrix read by the outer passes: the directions (\f$N \times A\f$), column-major.
 * \see assemble_outer_rows(), \ref engine
 */
using outer_matrix_view = Kokkos::View<const double**, Kokkos::LayoutLeft, row_model_view::mem>;

/**
 * \ingroup engine_outer_passes
 * \brief Device vector read by the outer passes as \f$H^{-1}\f$ on the information layout: the entry at position \f$q\f$ is \f$H^{-1}_{rc}\f$ with \f$r\f$ = `row_model::information_row[q]` and \f$c\f$ = `information_column[q]`.
 * \see assemble_outer_rows(), \ref engine
 */
using outer_information_view = Kokkos::View<const double*, row_model_view::mem>;

/**
 * \ingroup engine_outer_passes
 * \brief Sizes of the output of an outer pass: \f$N\f$ coordinates, \f$A\f$ directions, the information layout.
 * \see assemble_outer_rows(), \ref engine
 */
struct outer_pass_layout {
  int n = 0, n_directions = 0, information = 0;
  /**
   * \ingroup engine_outer_passes
   * \brief Number of sorted pairs \f$0 \le a \le b < A\f$ of outer directions.
   * \return \f$A(A + 1)/2\f$, where \f$A = \f$ `n_directions`.
   */
  LAPLACE_HD int n_pairs() const { return n_directions * (n_directions + 1) / 2; }
  /**
   * \ingroup engine_outer_passes
   * \brief Offset of the vector \f$\tau\f$ of length \f$N\f$ in the pass output.
   * \return Zero.
   */
  LAPLACE_HD int tau() const { return 0; }
  /**
   * \ingroup engine_outer_passes
   * \brief Offset of the matrix \f$T[v_a]\f$, in the information layout, for direction `a` in an order-4 pass output.
   * \param a Direction index \f$0 \le a < \f$ `n_directions`.
   * \return Zero-based offset \f$N + a \cdot \f$ `information`.
   */
  LAPLACE_HD int third_direction(int a) const { return n + a * information; }
  /**
   * \ingroup engine_outer_passes
   * \brief Offset of the vector \f$T[v_a, v_b]\f$ of length \f$N\f$ for pair index `ab` in an order-4 pass output.
   * \param ab Lexicographic pair index \f$0 \le \mathrm{ab} < \f$ `n_pairs()`.
   * \return Zero-based offset \f$N + A \cdot \f$ `information` \f$+ \mathrm{ab} \cdot N\f$.
   */
  LAPLACE_HD int third_pair(int ab) const { return n + n_directions * information + ab * n; }
  /**
   * \ingroup engine_outer_passes
   * \brief Offset of the scalar \f$q_{ab}\f$ for pair index `ab` in an order-4 pass output.
   * \param ab Lexicographic pair index \f$0 \le \mathrm{ab} < \f$ `n_pairs()`.
   * \return Zero-based offset \f$N + A \cdot \f$ `information` \f$+ \f$ `n_pairs()` \f$\cdot N + \mathrm{ab}\f$.
   */
  LAPLACE_HD int fourth_pair(int ab) const { return n + n_directions * information + n_pairs() * n + ab; }
  /**
   * \ingroup engine_outer_passes
   * \brief Offset of the scalar \f$h_{ab}\f$ (the fifth derivatives against \f$H^{-1}\f$ and the vector \f$m\f$) for
   *        pair index `ab` in an order-5 pass output.
   * \param ab Lexicographic pair index \f$0 \le \mathrm{ab} < \f$ `n_pairs()`.
   * \return Zero-based offset `fourth_pair(n_pairs()) + ab`.
   */
  LAPLACE_HD int fifth_mean_pair(int ab) const { return fourth_pair(n_pairs()) + ab; }
  /**
   * \ingroup engine_outer_passes
   * \brief Offset of the scalar \f$k_{ab}\f$ (the fifth derivatives against the third-cumulant tensor) for pair
   *        index `ab` in an order-5 pass output.
   * \param ab Lexicographic pair index \f$0 \le \mathrm{ab} < \f$ `n_pairs()`.
   * \return Zero-based offset `fifth_mean_pair(n_pairs()) + ab`.
   */
  LAPLACE_HD int fifth_cumulant_pair(int ab) const { return fifth_mean_pair(n_pairs()) + ab; }
  /**
   * \ingroup engine_outer_passes
   * \brief Total number of scalars in the output of the outer pass of the given order.
   * \param order Pass order (`3`, `4` or `5`).
   * \return `n` when `order == 3`, `fourth_pair(n_pairs())` when `order == 4`, `fifth_cumulant_pair(n_pairs())` when
   *         `order == 5`.
   */
  LAPLACE_HD int size(int order) const {
    return order == 3 ? n : order == 4 ? fourth_pair(n_pairs()) : fifth_cumulant_pair(n_pairs());
  }
  /**
   * \ingroup engine_outer_passes
   * \brief Offset of the vector \f$\varphi = Q[\cdot, E_3]\f$ of length \f$N\f$ (the fourth derivatives against the
   *        third moment \f$E_3 = \mathrm{E}[\delta\otimes\delta\otimes\delta]\f$) in the output of an observed outer
   *        pass of order 4 or 5 given a third cumulant over its directions.
   *
   * Populated when `n_cumulant_vectors` \f$J > 0\f$ and `marginal_determinant_information::observed` is used; with
   * `marginal_determinant_information::expected`, an order-4 pass given a third cumulant throws
   * `std::invalid_argument`. The \f$N\f$ numbers are appended after every other output of the order.
   * \param order Pass order (`4` or `5`).
   * \return `size(order)`: the vector follows all other outputs of the order.
   * \see size(), assemble_outer_rows(), \ref engine
   */
  LAPLACE_HD int fourth_third_moment(int order) const { return size(order); }
};

namespace detail_outer {

template <class D, int Order, bool Resp = false>
struct outer_sizes {
  static constexpr int P = D::n_params + (Resp ? 1 : 0);  // the distrib's inputs in the node layer: theta, then y
  static constexpr int LC = row_outer_stack_local_capacity;
  static constexpr int AC = row_outer_stack_direction_capacity;
  static constexpr int NH = Order >= 4 ? LC * (LC + 1) / 2 : 1;
  static constexpr int NA = Order >= 4 ? AC : 1;
  static constexpr int NAA = Order >= 4 ? AC * (AC + 1) / 2 : 1;
  static constexpr int NAA5 = Order == 5 ? NAA : 1;
  static constexpr int NPH = Order >= 4 ? LC : 1;
};

// Bytes of team scratch one thread needs for one block of an outer pass on the scratch route: xl and tau (L each);
// at order 4 the matrices T[v_a] of the block (A L(L+1)/2), the vectors T[v_a, v_b] (A(A+1)/2 L) and the numbers
// q_ab (A(A+1)/2), the directions (A L) and the unit's xi (A R); at order 5 the numbers h_ab and k_ab (A(A+1)/2
// each); with the third moment (J > 0) the block's phi (L); then the global indices gi as ints.
inline std::size_t outer_block_scratch_bytes(int L, int A, int R, int order, bool third_moment = false) {
  const std::size_t l = static_cast<std::size_t>(L), a = static_cast<std::size_t>(order >= 4 ? A : 0);
  const std::size_t aa = a * (a + 1) / 2, aa5 = order == 5 ? 2 * aa : 0, ph = order >= 4 && third_moment ? l : 0;
  return sizeof(double) *
         (2 * l + a * l * (l + 1) / 2 + aa * l + aa + a * l + a * static_cast<std::size_t>(R) + aa5 + ph + (l + 1) / 2);
}

// Whether the engine's kernels run on a host execution space: there a unit's arrays stay on the thread's stack
inline constexpr bool outer_host_exec =
    Kokkos::SpaceAccessibility<Kokkos::HostSpace, typename row_model_view::exec::memory_space>::accessible;

// Doubles of one predictor_value<R, K> (K >= 2): v and support (2 doubles with the padding), d1, d2, then d3, d4,
// d5 of their packed sizes when K reaches them, else 1 each (predictor_tensor.hpp)
LAPLACE_HD constexpr int predictor_value_doubles(int R, int K) {
  const int t3 = R * (R + 1) * (R + 2) / 6, t4 = t3 * (R + 3) / 4, t5 = t4 * (R + 4) / 5;
  return 2 + R + R * (R + 1) / 2 + (K >= 3 ? t3 : 1) + (K >= 4 ? t4 : 1) + (K >= 5 ? t5 : 1);
}

// Doubles of the contraction area of one unit (outer_unit_contract.inc) over R bases
LAPLACE_HD constexpr int outer_contract_ws_doubles(int R) {
  const int NP2 = R * (R + 1) / 2, NT3 = (R + 2) * (R + 1) * R / 6;
  return NP2 * R + R * R + R + NP2 * NP2 + R * R + R + R * R + R + R * outer_cumulant_vector_capacity + NT3 +
         NP2 * R + NP2 * R + R + R * R + R * R + row_outer_stack_direction_capacity * R;
}

// Doubles of the backward step's area bw of the unit workspace (outer_unit_ws_doubles)
LAPLACE_HD constexpr int outer_backward_ws_doubles(int E, int P, int order, bool observed) {
  const int NP2 = E * (E + 1) / 2;
  return predictor_value_doubles(E, order) +
         (observed ? detail_tensor::chain_rule_work_doubles(P, order)
                   : NP2 * E + NP2 * NP2 + NP2 + expected_core_ws_doubles(E, P));
}

// the smooth path's area (0 without a smooth node); Rp = E
LAPLACE_HD constexpr int outer_smooth_ws_doubles(int E, int order, bool observed, bool smooth) {
  if (!smooth) return 0;
  const int R = E - 1 + order, NP2 = R * (R + 1) / 2;
  if (observed) return predictor_value_doubles(R, order);  // the tensors of the unit's compiled program
  return ((E - 1 > 1 ? E - 1 : 1) + 1) * predictor_value_doubles(R, order) +
         NP2 * R + NP2 * NP2 + expected_core_ws_doubles(R, E);
}

// Doubles of the unit workspace uw = [vb | bw | sw | tw] of one thread of an outer pass of the given order on the
// compile-time node layer: the walk's values vb ((E + n_nodes) predictor_value<E, order> with E = layer_directions(M)),
// the backward step's area bw (outer_backward_ws_doubles), the smooth path's area sw (outer_smooth_ws_doubles, 0
// without a smooth node) and the contraction area tw (outer_contract_ws_doubles over R = E - 1 + order in a smooth
// model, else E). 0 on the run-time form (its workspace is counted by outer_runtime_ws_bytes) and on a host space
// (where uw stays on the thread's stack).
LAPLACE_HD constexpr int outer_unit_ws_doubles(int E, int P, int n_nodes, int order, bool observed, bool smooth) {
  return (E + n_nodes) * predictor_value_doubles(E, order) + outer_backward_ws_doubles(E, P, order, observed) +
         outer_smooth_ws_doubles(E, order, observed, smooth) + outer_contract_ws_doubles(smooth ? E - 1 + order : E);
}

// The same for model M; 0 on a host execution space and on the run-time form
inline std::size_t outer_unit_ws_bytes(const row_model_view& M, int order, bool observed) {
  if constexpr (detail_outer::outer_host_exec) return 0;
  if (row_runtime_layer(M)) return 0;
  return sizeof(double) *
         static_cast<std::size_t>(outer_unit_ws_doubles(detail_layer::layer_directions(M), M.n_inputs(), M.n_nodes,
                                                        order, observed, M.smooth_node >= 0));
}

// Bytes of the arrays one thread of an outer pass holds on its stack on the stack route, over P inputs: the unit
// workspace at the compile-time capacities and the block's sums (outer_sizes). An estimate of the kernel's frame,
// which also holds the kernel's other locals.
inline std::size_t outer_stack_frame_bytes(int P, int order, bool observed, bool smooth) {
  constexpr int LC = row_outer_stack_local_capacity, AC = row_outer_stack_direction_capacity;
  const int NH = order >= 4 ? LC * (LC + 1) / 2 : 1, NA = order >= 4 ? AC : 1, NAA = order >= 4 ? AC * (AC + 1) / 2 : 1;
  const int NAA5 = order == 5 ? NAA : 1, NPH = order >= 4 ? LC : 1;
  return sizeof(double) *
         static_cast<std::size_t>(outer_unit_ws_doubles(detail_layer::layer_compile_time_capacity, P, row_node_capacity,
                                                        order, observed, smooth) +
                                  3 * LC + NA * NH + NAA * LC + NAA + NA * LC + 2 * NAA5 + NPH);
}

// The view an outer pass of model m reads. A pass of a model with one smooth_of_value node runs over the list of its
// entries (detail/smooth_set.hpp), on the run-time form, with two exceptions that read the model's view and run over all
// the bases: the observed information when the unit's compiled program gives the tensors, and the expected information
// on the compile-time form, which is the faster one there (benchmarks/engine_node_layer.cpp). Builds the list of the
// order when it is missing.
inline row_model_view outer_pass_view(const row_model& m, int order, bool observed) {
  row_model_view v = m.view;
  const bool program = v.unit_formula >= 0 && detail_formula_node::wants_unit_program(true, false, order, v.n, v.R);
  if (m.smooth_storage && !v.smooths && (observed ? !program : row_runtime_layer(v)))
    v.smooths = m.smooth_storage->device.data(), v.host_smooths = &m.smooth_storage->host;
  if (v.smooths) detail_smooths::prepare_smooth_list(m.smooth_storage.get(), order);
  return v;
}

// Whether an outer pass of model M of the given order with A directions takes the stack route: within the stack
// capacities on the compile-time node layer, and on a device only when its frame fits
// row_model_spec::device_stack_memory_share of the device's memory.
inline bool outer_stack_route(const row_model_view& M, int A, int order, bool observed) {
  if (M.n_local() > row_outer_stack_local_capacity || A > row_outer_stack_direction_capacity ||
      detail_scratch::force_scratch_route || row_runtime_layer(M))
    return false;
  if constexpr (outer_host_exec) return true;
  return detail_scratch::device_stack_fits(outer_stack_frame_bytes(M.n_inputs(), order, observed, M.smooth_node >= 0),
                                         M.device_stack_memory_share);
}

// The route the outer passes of model m take with A directions (order 4 and the observed information by default).
inline row_accumulator_route outer_route(const row_model& m, int A, int order = 4, bool observed = true) {
  return outer_stack_route(outer_pass_view(m, order, observed), A, order, observed) ? row_accumulator_route::stack : row_accumulator_route::scratch;
}

// Bytes of the run-time node layer's workspace of one unit in an outer pass of the given order (0 when the
// model runs the compile-time forms): the larger of the observed and the expected information's
inline std::size_t outer_runtime_ws_bytes(const row_model_view& M, int order, bool observed) {
  if (!row_runtime_layer(M)) return 0;
  if (M.smooths) {
    const int E = M.R + M.n_smooths;
    return sizeof(double) *
           static_cast<std::size_t>(detail_runtime::rt_outer_ws_doubles(E, M.n_nodes, order, M.n_inputs(), observed) +
                                    E * (E + 1) / 2 +
                                    detail_smooths::list_outer_ws_doubles(*M.host_smooths, M.R, M.width, order, observed));
  }
  if (M.smooth_node >= 0) {  // one smooth without the list: the unit's compiled program (rt_unit_program_outer)
    const int NB = M.R + order;
    return sizeof(double) * static_cast<std::size_t>(detail_runtime::rt_value_stride(NB, order) +
                                                     detail_runtime::rt_outer_contract_ws_doubles(NB, order, observed));
  }
  return sizeof(double) *
         static_cast<std::size_t>(detail_runtime::rt_outer_ws_doubles(M.R, M.n_nodes, order, M.n_inputs(), observed));
}

// The bases of the unit tensors of an outer pass: the predictors, plus `order` channels for each smooth
inline int outer_bases(const row_model_view& M, int order) { return M.R + M.n_smooths * order; }

// Refuses an outer pass of order 4 or 5 with A directions on the scratch route whose buffers do not fit (row_model.hpp).
inline void check_outer_scratch(const std::string& who, const row_model& m, int A, int order = 4,
                                bool third_moment = false) {
  const int ord = order >= 4 ? order : 4;
  const row_model_view vo = outer_pass_view(m, ord, true), ve = outer_pass_view(m, ord, false);
  const std::size_t uw = std::max(outer_unit_ws_bytes(vo, ord, true), outer_unit_ws_bytes(ve, ord, false));
  const bool scratch = outer_route(m, A, ord) == row_accumulator_route::scratch;
  if (!scratch) return;
  const std::size_t bytes =
      uw + (scratch ? outer_block_scratch_bytes(m.view.n_local(), A, outer_bases(m.view, order),
                                                ord, third_moment) +
                          std::max(outer_runtime_ws_bytes(vo, ord, true), outer_runtime_ws_bytes(ve, ord, false))
                    : 0);
  detail_scratch::check_scratch(who, std::string(order == 5 ? "order-five" : "order-four") + " pass of this model (" +
                                         std::to_string(m.view.n_local()) + " local slots, " + std::to_string(A) +
                                         " outer directions, R = " + std::to_string(m.view.R) + ")",
                                bytes, m.view.n_blocks, m.n_coordinates(), m.scratch_memory_limit);
}

// The unit's derivative tensors in the predictors, as the outer body reads them; every read has p <= q.
// Observed: the derivatives of the log-density read in place from the unit's packed tensors (fully symmetric),
// L3 = s3 d3, L4 = d4, L5 = s5 d5. Expected: K3 on (p <= q, t) at packed_pair(p, q) R + t and K4 on
// (p <= q, t <= u) at packed_pair(p, q) NP + packed_pair(t, u), NP = R (R + 1) / 2 (expected_info_core),
// symmetric in (p, q) and in (t, u) only.
template <int R, bool Observed>
struct outer_unit_tensors {
  const double* d3 = nullptr;
  const double* d4 = nullptr;
  const double* d5 = nullptr;
  double s3 = 1.0, s5 = 1.0;
  LAPLACE_HD double l3(int p, int q, int t) const {
    if constexpr (Observed) {
      return s3 * d3[sorted_triple<R>(p, q, t)];
    } else {
      return d3[packed_pair(p, q, R) * R + t];
    }
  }
  LAPLACE_HD double l4(int p, int q, int t, int u) const {
    if constexpr (Observed) {
      int x[4] = {p, q, t, u};
      return d4[packed_position<R>(x)];
    } else {
      return d4[packed_pair(p, q, R) * (R * (R + 1) / 2) + (t <= u ? packed_pair(t, u, R) : packed_pair(u, t, R))];
    }
  }
  LAPLACE_HD double l5(int p, int q, int t, int u, int v) const {
    int x[5] = {p, q, t, u, v};
    return s5 * d5[packed_position<R>(x)];
  }
};

// Contractions of one unit of an outer pass of a smooth model over the NB = Rp - 1 + Order bases and
// the unit's smooth leaf list SU, given its derivative tensors T in the bases.
template <int Rp, int Order, marginal_determinant_information Info, class HD, class RH, class VL>
LAPLACE_HD_NOINLINE void smooth_outer_contract(
    const row_model_view& M, int i, int b, const detail_rows::smooth_unit_rows<Order>& SU,
    const outer_unit_tensors<Rp - 1 + Order, Info == marginal_determinant_information::observed>& T, double w4,
    const outer_information_view& Hi, const outer_matrix_view& V,
    const Kokkos::View<const double*, row_model_view::mem>& third_cumulant, int nA, int nJ, const int* gi,
    double* tau, HD& hd, RH& rh, double* qq, VL& vl, double* ph, double* h5, double* k5, double* xi_buf, double* tw) {
  constexpr int R = Rp - 1 + Order;
  constexpr int NP2 = R * (R + 1) / 2;
  constexpr bool observed = Info == marginal_determinant_information::observed;
  (void)NP2, (void)observed;
#define LAPLACE_ENGINE_OUTER_XI const detail_rows::scratch_rows xi{xi_buf ? xi_buf : tw + detail_outer::outer_contract_ws_doubles(R) - row_outer_stack_direction_capacity * R, R};
#define LAPLACE_OUTER_N SU.n()
#define LAPLACE_OUTER_SLOT(e) SU.slot(e)
#define LAPLACE_OUTER_VALUE(e) SU.value(e)
#define LAPLACE_OUTER_BASE(e) SU.base(e)
#ifndef LAPLACE_DOXYGEN  // the body is not documented
#include <laplace/engine/detail/outer_unit_contract.inc>
#endif
#undef LAPLACE_ENGINE_OUTER_XI
#undef LAPLACE_OUTER_N
#undef LAPLACE_OUTER_SLOT
#undef LAPLACE_OUTER_VALUE
#undef LAPLACE_OUTER_BASE
}

// One unit of an outer pass with the expected information of a model with one smooth, on the compile-time form (the
// observed passes run over the list of entries or read the unit's compiled program). It does not depend on the distrib,
// so it is compiled once per (Rp, Order) and called from every distrib's body. Rp = R + 1: p = (eta, zeta). The unit's
// tensors in p (K2p = w K, K3p, K4p, the weighted expected information in p and its derivatives) are carried to the
// NB = R + Order bases (the linear predictors and the channels t_0..t_{Order-1}) through the congruence K_b = J' K_p J
// and its derivatives (expected_info_core() with I = K_p), with J from p as functions of the bases
// (detail_rows::smooth_p_inputs()). Then smooth_outer_contract runs the contractions over
// the NB bases and the unit's leaf list (detail_rows::smooth_unit_rows). xi_buf is the scratch route's xi
// (A NB doubles), or null on the stack route.
template <int Rp, int Order, class UV, class HD, class RH, class VL>
LAPLACE_HD_NOINLINE void smooth_outer_unit(const row_model_view& M, int i, int b, const double* xl, const UV& u,
                                           const double* K2p, const double* K3p,
                                           const double* K4p, const outer_information_view& Hi,
                                           const outer_matrix_view& V,
                                           const Kokkos::View<const double*, row_model_view::mem>& third_cumulant,
                                           int nA, int nJ, const int* gi, double* tau, HD& hd, RH& rh, double* qq,
                                           VL& vl, double* ph, double* h5, double* k5, double* xi_buf, double* sw,
                                           double* tw) {
  constexpr int RL = Rp - 1, R = RL + Order;  // R: the bases, as the contractions read it
  constexpr int NP2 = R * (R + 1) / 2;
  using VB = predictor_value<R, Order>;
  detail_rows::smooth_unit_rows<Order> SU;
  detail_rows::smooth_unit_rows_at<Order>(M, i, RL, u.v, xl, SU);
  constexpr int NV = (RL > 1 ? RL : 1) + 1;  // E, z
  static_assert(sizeof(VB) == sizeof(double) * predictor_value_doubles(R, Order),
                "outer_unit_ws_doubles counts predictor_value<R, Order> as predictor_value_doubles(R, Order) doubles");
  VB* const E = reinterpret_cast<VB*>(sw);
  VB& z = E[NV - 1];
  double* const K3b = sw + NV * predictor_value_doubles(R, Order);  // K3b, K4b, expected_info_core work
  double* const K4b = K3b + NP2 * R;
  double* const ews = K4b + NP2 * NP2;
  const VB* pin[Rp];
  detail_rows::smooth_p_inputs<Rp, Order>(u, SU, E, z, pin);
  outer_unit_tensors<R, false> T;
  constexpr int NPp = Rp * (Rp + 1) / 2;
  auto i0 = [&](int x) { return K2p[x]; };
  auto i1 = [&](int x, int c) { return K3p[x * Rp + c]; };
  auto i2 = [&](int x, int ce) { return K4p[x * NPp + ce]; };
  expected_info_core<R, Rp, Order>(i0, i1, i2, pin, 1.0, K3b, K4b, ews);
  T.d3 = K3b, T.d4 = K4b;
  smooth_outer_contract<Rp, Order, marginal_determinant_information::expected>(M, i, b, SU, T, 1.0, Hi, V, third_cumulant, nA, nJ, gi, tau, hd, rh, qq, vl,
                                         ph, h5, k5, xi_buf, tw);
}

}  // namespace detail_outer

}  // namespace laplace::engine

// the node layer's run-time form of the outer passes (E, P at run time, arrays in a workspace)
#include <laplace/engine/detail/runtime_outer.hpp>
#include <laplace/engine/detail/recursion_outer.hpp>
#include <laplace/engine/detail/latent_class_outer.hpp>

namespace laplace::engine {

namespace detail_layer {

// The contractions of one unit of an outer pass over its design entries (outer_unit_contract.inc), from the unit's
// tensors T in the E linear predictors: compiled once per (E, Order, Info) and route, shared by every distrib.
// xi_buf is the scratch route's xi (A E doubles), or null on the stack route.
template <int E, int Order, marginal_determinant_information Info, class HD, class RH, class VL>
LAPLACE_HD_NOINLINE void outer_contract(const row_model_view& M, int i, int b,
                                        const detail_outer::outer_unit_tensors<E, Info == marginal_determinant_information::observed>& T,
                                        double w4, const outer_information_view& Hi, const outer_matrix_view& V,
                                        const Kokkos::View<const double*, row_model_view::mem>& third_cumulant,
                                        int nA, int nJ, const int* gi, double* tau, HD& hd, RH& rh, double* qq,
                                        VL& vl, double* ph, double* h5, double* k5, double* xi_buf, double* tw) {
  constexpr int R = E;
  constexpr int NP2 = R * (R + 1) / 2;
  constexpr bool observed = Info == marginal_determinant_information::observed;
  (void)NP2, (void)observed;
#define LAPLACE_ENGINE_OUTER_XI const detail_rows::scratch_rows xi{xi_buf ? xi_buf : tw + detail_outer::outer_contract_ws_doubles(R) - row_outer_stack_direction_capacity * R, R};
#define LAPLACE_OUTER_N M.width
#define LAPLACE_OUTER_SLOT(e) M.design_slot(i, e)
#define LAPLACE_OUTER_VALUE(e) M.design_value(i, e)
#define LAPLACE_OUTER_BASE(e) M.entry_predictor(e)
#ifndef LAPLACE_DOXYGEN  // the body is not documented
#include <laplace/engine/detail/outer_unit_contract.inc>
#endif
#undef LAPLACE_ENGINE_OUTER_XI
#undef LAPLACE_OUTER_N
#undef LAPLACE_OUTER_SLOT
#undef LAPLACE_OUTER_VALUE
#undef LAPLACE_OUTER_BASE
}

// The distrib's tensors of one unit, as the outer pass's backward step reads them. Observed: the log-density's
// derivatives in theta, d[k - 1] of order k (null above the pass's order). Expected: the information I (i0), its
// first (i1) and, at order 4, second (i2) derivatives in theta.
template <int P>
struct outer_distrib_tensors {
  const double* d[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
  const distrib::sym_tensor<P, 2>* i0 = nullptr;
  const distrib::expected_info_tensor<P, 1>* i1 = nullptr;
  const distrib::expected_info_tensor<P, 2>* i2 = nullptr;
};

// The outer pass's backward step of unit i at E directions: the distrib's tensors carried to eta, then the
// contractions (outer_contract), or in a smooth model the smooth path (detail_outer::smooth_outer_unit)
template <int E, int P, int Order, marginal_determinant_information Info, bool Smooth, class HD, class RH, class VL>
LAPLACE_HD void outer_backward_at(const row_model_view& M, int i, int b, const double* xl, const unsigned char* buf,
                                  double wi, const outer_distrib_tensors<P>& F, const outer_information_view& Hi,
                                  const outer_matrix_view& V,
                                  const Kokkos::View<const double*, row_model_view::mem>& third_cumulant, int nA,
                                  int nJ, const int* gi, double* tau, HD& hd, RH& rh, double* qq, VL& vl, double* ph,
                                  double* h5, double* k5, double* xi_buf, double* bw, double* sw, double* tw) {
  constexpr int R = E;
  using Val = predictor_value<R, Order>;
  const Val* const val = reinterpret_cast<const Val*>(buf);
  const Val* pin[P];
  for (int j = 0; j < P; ++j) pin[j] = &val[M.param_value[j]];
  // The unit's derivative tensors (detail_outer::outer_unit_tensors): L3_pqt, the derivative along eta_t of the
  // unit's information in (eta_p, eta_q), at order 4 L4_pqtu the second along (eta_t, eta_u), times w4, and at
  // order 5 L5. Observed: the derivatives of -w l, read in place from o (L3 and L5 scaled by -w, w4 = -w).
  // Expected: w d_t K_pq and w d2_tu K_pq on p <= q (outer_rows.hpp), w4 = 1.
  constexpr bool observed = Info == marginal_determinant_information::observed;
  constexpr int NP2 = R * (R + 1) / 2;
  static_assert(sizeof(Val) == sizeof(double) * detail_outer::predictor_value_doubles(R, Order),
                "the unit workspace counts predictor_value<E, Order> as predictor_value_doubles(E, Order) doubles");
  Val& o = *reinterpret_cast<Val*>(bw);
  double* const cw = bw + detail_outer::predictor_value_doubles(R, Order);  // the chain rule's work (observed)
  double* const K3p = cw;                                                   // expected: K3p, K4p, K2p, expected_info_core work
  double* const K4p = K3p + NP2 * R;
  double* const K2p = K4p + NP2 * NP2;
  double* const ew = K2p + NP2;
  detail_outer::outer_unit_tensors<R, observed> T;
  double w4 = 1.0;
  if constexpr (!observed) {
    (void)o;
    auto i0 = [&](int x) { return (*F.i0)[x]; };
    auto i1 = [&](int x, int c) { return F.i1->pair[x][c]; };
    if constexpr (Order == 4) {
      auto i2 = [&](int x, int ce) { return F.i2->pair[x][ce]; };
      detail_outer::expected_info_core<R, P, Order>(i0, i1, i2, pin, wi, K3p, K4p, ew);
    } else {
      auto i2 = [](int, int) { return 0.0; };
      detail_outer::expected_info_core<R, P, Order>(i0, i1, i2, pin, wi, K3p, K4p, ew);
    }
    T.d3 = K3p, T.d4 = K4p;
  } else {
    (void)K3p, (void)K4p, (void)K2p, (void)ew;
    chain_rule_d1<R, P>(pin, F.d[0], o);
    chain_rule_d3<R, P>(pin, F.d[0], F.d[1], F.d[2], o, cw);
    // a response model's contribution value (never in a smooth model): its derivatives added order by order
    const Val* const cv = M.has_contribution ? &val[M.param_value[P]] : nullptr;
    if (cv) add_contribution(o.d3, cv->d3, Val::n_triples);
    T.d3 = o.d3, T.s3 = -wi;
    if constexpr (Order >= 4) {
      chain_rule_d4<R, P>(pin, F.d[0], F.d[1], F.d[2], F.d[3], o, cw);
      if (cv) add_contribution(o.d4, cv->d4, Val::n_quads);
      T.d4 = o.d4;
      if constexpr (Order == 5) {
        chain_rule_d5<R, P>(pin, F.d[0], F.d[1], F.d[2], F.d[3], F.d[4], o, cw);
        if (cv) add_contribution(o.d5, cv->d5, Val::n_quints);
        T.d5 = o.d5, T.s5 = -wi;
      }
    }
    w4 = -wi;
  }
  if constexpr (Smooth) {
    // a model with one smooth, expected information (outer_backward): the tensors are in p = (eta, zeta); the step to
    // the bases and the contractions over the leaf list do not depend on the distrib (detail_outer::smooth_outer_unit)
    static_assert(!observed, "an observed pass of a model with a smooth has no compile-time backward step");
    (void)w4, (void)T;
    for (int p = 0; p < R; ++p)
      for (int q = p; q < R; ++q) {
        double t = 0.0;
        for (int j = 0; j < P; ++j)
          for (int k = 0; k < P; ++k)
            t += (*F.i0)[j <= k ? packed_pair(j, k, P) : packed_pair(k, j, P)] * pin[j]->d1[p] * pin[k]->d1[q];
        K2p[packed_pair(p, q, R)] = wi * t;
      }
    detail_outer::smooth_outer_unit<R, Order>(M, i, b, xl, val[M.nodes[M.smooth_node].input[0]], K2p,
                                                    K3p, K4p, Hi, V, third_cumulant, nA, nJ, gi, tau, hd, rh, qq, vl,
                                                    ph, h5, k5, xi_buf, sw, tw);
  } else {
    (void)sw, (void)K2p;
    outer_contract<R, Order, Info>(M, i, b, T, w4, Hi, V, third_cumulant, nA, nJ, gi, tau, hd, rh, qq, vl, ph, h5,
                                   k5, xi_buf, tw);
  }
}

template <int P, int Order, marginal_determinant_information Info, bool Smooth, class HD, class RH, class VL>
LAPLACE_HD_NOINLINE void outer_backward(const row_model_view& M, int i, int b, const double* xl,
                                        const unsigned char* buf, double wi, const outer_distrib_tensors<P>& F,
                                        const outer_information_view& Hi, const outer_matrix_view& V,
                                        const Kokkos::View<const double*, row_model_view::mem>& third_cumulant,
                                        int nA, int nJ, const int* gi, double* tau, HD& hd, RH& rh, double* qq,
                                        VL& vl, double* ph, double* h5, double* k5, double* xi_buf, double* bw,
                                        double* sw, double* tw) {
  if constexpr (Smooth && Info == marginal_determinant_information::observed) {
    Kokkos::abort("assemble_outer_rows: an observed pass of a model with a smooth has neither its list nor its program");
  } else {
    switch (layer_directions(M)) {
      case 1:
        if constexpr (!Smooth)
          outer_backward_at<1, P, Order, Info, Smooth>(M, i, b, xl, buf, wi, F, Hi, V, third_cumulant, nA, nJ, gi, tau,
                                                       hd, rh, qq, vl, ph, h5, k5, xi_buf, bw, sw, tw);
        break;
      case 2:
        outer_backward_at<2, P, Order, Info, Smooth>(M, i, b, xl, buf, wi, F, Hi, V, third_cumulant, nA, nJ, gi, tau, hd,
                                                     rh, qq, vl, ph, h5, k5, xi_buf, bw, sw, tw);
        break;
      case 3:
        outer_backward_at<3, P, Order, Info, Smooth>(M, i, b, xl, buf, wi, F, Hi, V, third_cumulant, nA, nJ, gi, tau, hd,
                                                     rh, qq, vl, ph, h5, k5, xi_buf, bw, sw, tw);
        break;
      default:
        outer_backward_at<4, P, Order, Info, Smooth>(M, i, b, xl, buf, wi, F, Hi, V, third_cumulant, nA, nJ, gi, tau, hd,
                                                     rh, qq, vl, ph, h5, k5, xi_buf, bw, sw, tw);
        break;
    }
  }
}

}  // namespace detail_layer

}  // namespace laplace::engine

// compiled unit log-density programs for the observed outer passes
#include <laplace/engine/detail/unit_program.hpp>

namespace laplace::engine {

/**
 * \ingroup engine_outer_passes
 * \brief Executes the outer pass of order 3, 4 or 5 for distribution `D` and \f$R\f$ predictors, adding into `acc`.
 *
 * Throws `std::invalid_argument` for `Info = marginal_determinant_information::expected` on a distrib without an
 * expected information (censored, or a multivariate one that declares none).
 *
 * \tparam D Distribution type satisfying \ref distrib_core, with log-density derivatives to the pass's order.
 * \tparam Order 3 (the vector \f$\tau\f$), 4 (also the direction terms of the header) or 5 (also \f$h_{ab}\f$ and
 *         \f$k_{ab}\f$; observed information only).
 * \tparam Info marginal_determinant_information::observed (the default: the log-density's third and fourth
 *         derivatives) or marginal_determinant_information::expected (the first and second derivatives of the
 *         expected information, which needs the distrib's expected information to order 2; the vectors
 *         \f$T[v_a, v_b]\f$ stay zero).
 * \tparam Smooth Whether the model has a smooth_of_value node (`M.smooth_node >= 0`); a smooth model's kernel is
 *         a separate instantiation, so that the kernels of the other models carry none of its code or stack.
 * \param M Built device model view. A pass of a model with one smooth_of_value node that runs over the list of its
 *        entries needs a view that holds the list, which assemble_outer_row_model() prepares; without it, throws
 *        `std::invalid_argument`.
 * \param instance The distrib the model holds (distrib::distrib_at_unit()).
 * \param x Device coordinates, length \f$N\f$.
 * \param Hi Device \f$H^{-1}\f$ on the information layout (outer_information_view).
 * \param V Device directions, \f$N \times A\f$ at order 4; at order 5 \f$N \times (A + 1 + J)\f$, the directions,
 *          then \f$m\f$, then \f$w_1, \dots, w_J\f$.
 * \param n_directions \f$A\f$ (0 when `Order == 3`).
 * \param acc Device accumulator of length outer_pass_layout::size().
 * \param n_cumulant_vectors \f$J\f$, \f$0 \le J \le\f$ outer_cumulant_vector_capacity (order 5).
 * \param third_cumulant Device \f$J^3\f$ numbers, \f$\kappa_{jkl}\f$ at \f$(j J + k) J + l\f$, symmetric (order 5).
 *
 * \see outer_pass_layout, assemble_outer_row_model(), \ref engine
 */
template <class D, int Order, marginal_determinant_information Info = marginal_determinant_information::observed,
          bool Smooth = false, bool Resp = false>
void assemble_outer_rows(const row_model_view& M, const D& instance,
                         const Kokkos::View<const double*, row_model_view::mem>& x,
                         const outer_information_view& Hi,
                         const outer_matrix_view& V,
                         int n_directions, const row_model_view::dview& acc, int n_cumulant_vectors = 0,
                         const Kokkos::View<const double*, row_model_view::mem>& third_cumulant = {}) {
  static_assert(Order >= 3 && Order <= 5, "an outer pass has order 3, 4 or 5");
  if ((M.smooth_node >= 0) != Smooth)
    throw std::invalid_argument("assemble_outer_rows: Smooth must say whether the model has a smooth_of_value node");
  if (M.has_response != Resp)
    throw std::invalid_argument("assemble_outer_rows: Resp must say whether the model has a response through a node");
  static_assert(!(Smooth && Resp), "a response through a node with a smooth_of_value node is not in this version");
  static_assert(!Resp || Info == marginal_determinant_information::observed,
                "the expected information with a transformed response is not in this version");
  static_assert(Order < 5 || Info == marginal_determinant_information::observed,
                "the order-5 pass reads the observed derivatives only");
  if constexpr (Info == marginal_determinant_information::expected)
    detail_rows::check_kernel_expected_information<D>("assemble_outer_rows");
  using exec = row_model_view::exec;
  using SV = Kokkos::Experimental::ScatterView<double*, typename row_model_view::dview::array_layout, exec>;
  using S = detail_outer::outer_sizes<D, Order, Resp>;
  static_assert(S::P <= row_param_capacity, "the distrib has more parameters than row_param_capacity");
  const outer_pass_layout out{M.n_coordinates(), n_directions, M.information_size};
  const int nA = n_directions, nJ = n_cumulant_vectors;
  SV sv(acc);
  const int Lh = M.n_local();
  // the node layer's run-time form (detail_runtime) runs on the scratch route only, its workspace before gi
  const bool rt = row_runtime_layer(M);
  const bool up = Info == marginal_determinant_information::observed && !Resp && M.unit_formula >= 0 &&
                  detail_formula_node::wants_unit_program(Smooth, rt, Order, M.n, M.R) && !M.smooths;
  if (Smooth && !M.smooths && !up && (rt || Info == marginal_determinant_information::observed))
    throw std::invalid_argument("assemble_outer_rows: this pass of a model with a smooth_of_value node reads the list of "
                                "its entries: call assemble_outer_row_model()");
  const std::size_t nuw = detail_outer::outer_unit_ws_bytes(M, Order, Info == marginal_determinant_information::observed) / sizeof(double);
  bool stack = detail_outer::outer_stack_route(M, nA, Order, Info == marginal_determinant_information::observed);
  if (stack) {
    {
      // the stack route: the block's sums and the unit's working arrays on the thread's stack (on a device only when
      // the frame fits row_model_spec::device_stack_memory_share of its memory)
#define LAPLACE_ENGINE_OUTER_XI_BUF nullptr
#define LAPLACE_ENGINE_OUTER_RT 0
      const auto body = LAPLACE_KERNEL_LAMBDA(const int b) {
            auto a = sv.access();
            (void)out, (void)nA, (void)V, (void)Hi, (void)instance, (void)nJ, (void)third_cumulant, (void)up;  // captured here: nvcc refuses a first capture inside if constexpr
            // the unit's working arrays on the thread's stack
            double uwl[detail_outer::outer_unit_ws_doubles(detail_layer::layer_compile_time_capacity, S::P, row_node_capacity,
                                                           Order, Info == marginal_determinant_information::observed, Smooth)];
            double* const uw = uwl;
            const int L = M.n_local();
            int gi[S::LC];
            double xl[S::LC], tau[S::LC];
            for (int s = 0; s < L; ++s) {
              gi[s] = M.global_index(s, b);
              xl[s] = x(gi[s]);
              tau[s] = 0.0;
            }
            double hd[S::NA][S::NH], rh[S::NAA][S::LC], qq[S::NAA], vl[S::NA][S::LC], h5[S::NAA5], k5[S::NAA5], ph[S::NPH];
#ifndef LAPLACE_DOXYGEN  // the body is not documented
#include <laplace/engine/detail/outer_block_body.inc>
#endif
          };
#if defined(KOKKOS_ENABLE_CUDA)
      if constexpr (std::is_same_v<exec, Kokkos::Cuda>) {
        // the stack limit is raised once, before the launch, to the next power of two above the larger of the kernel's
        // own frame and the estimate of its arrays: below the frame with its callees the driver resizes the reservation
        // at every launch. A frame that cannot be read, or a limit that no longer fits the share, takes the scratch route.
        const std::size_t own = detail_scratch::cuda_range_kernel_local_bytes<std::decay_t<decltype(body)>>();
        const std::size_t need = detail_scratch::power_of_two_above(std::max(
            own, detail_outer::outer_stack_frame_bytes(S::P, Order, Info == marginal_determinant_information::observed, Smooth)));
        stack = own > 0 && detail_scratch::device_stack_fits(need, M.device_stack_memory_share);
        if (stack) detail_device_stack::raise_device_stack(need);
      }
#endif
      if (stack) {
        detail_device_stack::clear_device_launch_error();
        Kokkos::parallel_for("laplace::engine::assemble_outer_rows", Kokkos::RangePolicy<exec>(0, M.n_blocks), body);
        detail_device_stack::check_device_launch("laplace::engine::assemble_outer_rows");
      }
#undef LAPLACE_ENGINE_OUTER_XI_BUF
#undef LAPLACE_ENGINE_OUTER_RT
    }
  }
  M.outer_route_taken = stack ? row_accumulator_route::stack : row_accumulator_route::scratch;
  if (!stack) {
    // the scratch route: one block per thread, its sums in a slot of the model's scratch buffer (row_model_view::scratch_buffer)
    using team_policy = Kokkos::TeamPolicy<exec>;
    using member = typename team_policy::member_type;
    // a smooth model's xi has the bases of its smooth path (route b2)
    const int RX = detail_outer::outer_bases(M, Order);
    const std::size_t nws = detail_outer::outer_runtime_ws_bytes(
                              M, Order, Info == marginal_determinant_information::observed) / sizeof(double);
    // with coordinates left out: after gi, the number of the unit's design entries that stay and their positions
    const std::size_t left_bytes =
        M.outer_left_out.extent(0) > 0 ? sizeof(double) * static_cast<std::size_t>((M.width + 2) / 2) : 0;
    const std::size_t bytes = detail_outer::outer_block_scratch_bytes(Lh, nA, RX, Order, nJ > 0) + nws * sizeof(double) + nuw * sizeof(double) + left_bytes;
    // the team size from the block's sums alone: the unit workspace lives in the global buffer, not in level-1 scratch
    const int ts = row_scratch_team_size(bytes - nuw * sizeof(double));
    if (ts == 0) throw std::invalid_argument("assemble_outer_rows: a thread's scratch buffer exceeds a team's level-1 scratch");
    team_policy pol((M.n_blocks + ts - 1) / ts, ts);
    const detail_scratch::scratch_token token;
    const int slots = detail_scratch::scratch_slots(M.n_blocks, token);
    // checked here, where the route is final (a device pass whose stack frame does not fit lands here too)
    detail_scratch::check_scratch("assemble_outer_rows", "outer pass of order " + std::to_string(Order) + " of this model",
                                  bytes, M.n_blocks, M.n_coordinates(), M.scratch_memory_limit);
    detail_scratch::reserve_scratch(M, bytes, slots);
    const row_model_view::dview buf = M.scratch_buffer;
    const std::size_t stride = detail_scratch::slot_doubles(bytes);
    const bool by_token = slots < M.n_blocks;
#define LAPLACE_ENGINE_OUTER_XI_BUF xi_buf
#define LAPLACE_ENGINE_OUTER_RT 1
    detail_device_stack::clear_device_launch_error();
    Kokkos::parallel_for(
        "laplace::engine::assemble_outer_rows_scratch", pol, LAPLACE_KERNEL_LAMBDA(const member& t) {
          const int b = t.league_rank() * t.team_size() + t.team_rank();
          if (b >= M.n_blocks) return;
          auto a = sv.access();
          (void)out, (void)nA, (void)V, (void)Hi, (void)instance, (void)bytes, (void)nJ, (void)third_cumulant, (void)RX, (void)rt, (void)nws, (void)nuw, (void)stride, (void)by_token, (void)up;
          const int L = M.n_local();
          const int LL = L * (L + 1) / 2, nAA = nA * (nA + 1) / 2;
          // the buffer: xl, tau, hd, rh, qq, vl, xi, h5, k5, ph as doubles, the run-time layer's workspace ws (nws
          // doubles, none for the compile-time forms), the compile-time layer's unit workspace uw (nuw doubles, none on
          // the run-time form), then gi as ints (outer_block_scratch_bytes); with coordinates left out, the unit's list of entries after gi
          const int slot = by_token ? token.acquire() : b;
          double* const xl = buf.data() + static_cast<std::size_t>(slot) * stride;
          double* const tau = xl + L;
          const detail_rows::scratch_rows hd{tau + L, LL};
          const detail_rows::scratch_rows rh{hd.p + (Order >= 4 ? nA * LL : 0), L};
          double* const qq = rh.p + (Order >= 4 ? nAA * L : 0);
          const detail_rows::scratch_rows vl{qq + (Order >= 4 ? nAA : 0), L};
          double* const xi_buf = vl.p + (Order >= 4 ? nA * L : 0);
          double* const h5 = xi_buf + (Order >= 4 ? nA * RX : 0);
          double* const k5 = h5 + (Order == 5 ? nAA : 0);
          double* const ph = k5 + (Order == 5 ? nAA : 0);
          double* const ws = ph + (Order >= 4 && nJ > 0 ? L : 0);
          // the unit's working arrays: on the thread's stack on a host, in the model's buffer on a device
          double uwl[detail_outer::outer_host_exec ? detail_outer::outer_unit_ws_doubles(
                                                         detail_layer::layer_compile_time_capacity, S::P, row_node_capacity,
                                                         Order, Info == marginal_determinant_information::observed, Smooth)
                                                   : 1];
          double* const uw = detail_outer::outer_host_exec ? uwl : ws + nws;
          int* const gi = reinterpret_cast<int*>(ws + nws + nuw);
          for (int s = 0; s < L; ++s) {
            gi[s] = M.global_index(s, b);
            xl[s] = x(gi[s]);
            tau[s] = 0.0;
          }
#ifndef LAPLACE_DOXYGEN  // the body is not documented
#include <laplace/engine/detail/outer_block_body.inc>
#endif
          if (by_token) token.release(slot);
        });
    detail_device_stack::check_device_launch("laplace::engine::assemble_outer_rows_scratch");
#undef LAPLACE_ENGINE_OUTER_XI_BUF
#undef LAPLACE_ENGINE_OUTER_RT
  }
  Kokkos::Experimental::contribute(acc, sv);
}

namespace detail_outer {

template <class D, marginal_determinant_information Info, int MaxOrder, bool CompileSmooth, bool CompileResp = false>
void run_order(const row_model& m, const D& instance, int order,
               const Kokkos::View<const double*, row_model_view::mem>& x,
               const outer_information_view& Hi,
               const outer_matrix_view& V, int nA,
               const row_model_view::dview& acc, int nJ,
               const Kokkos::View<const double*, row_model_view::mem>& kappa) {
  if constexpr (CompileResp && D::kind == distrib::distrib_kind::continuous) {
    if (m.view.has_response) {  // a response through a node: the kernels at P + 1 inputs, observed information only
      if constexpr (Info == marginal_determinant_information::observed) {
        if (order == 3) assemble_outer_rows<D, 3, Info, false, true>(m.view, instance, x, Hi, V, nA, acc);
        else if (order == 4) assemble_outer_rows<D, 4, Info, false, true>(m.view, instance, x, Hi, V, nA, acc, nJ, kappa);
        else if constexpr (MaxOrder >= 5) {
          assemble_outer_rows<D, 5, Info, false, true>(m.view, instance, x, Hi, V, nA, acc, nJ, kappa);
        }
      } else {
        throw std::invalid_argument("assemble_outer_row_model: the expected information with a transformed response is "
                                    "not in this version");
      }
      return;
    }
  }
  if constexpr (CompileSmooth) {
    if (m.view.smooth_node >= 0) {  // a smooth model's kernels are instantiated with Smooth
      const row_model_view v = outer_pass_view(m, order, Info == marginal_determinant_information::observed);
      if (order == 3) assemble_outer_rows<D, 3, Info, true>(v, instance, x, Hi, V, nA, acc);
      else if (order == 4) assemble_outer_rows<D, 4, Info, true>(v, instance, x, Hi, V, nA, acc, nJ, kappa);
      else if constexpr (MaxOrder >= 5 && Info == marginal_determinant_information::observed) {
        assemble_outer_rows<D, 5, Info, true>(v, instance, x, Hi, V, nA, acc, nJ, kappa);
      }
      m.view.scratch_buffer = v.scratch_buffer, m.view.outer_route_taken = v.outer_route_taken;  // the model keeps them
      return;
    }
  }
  if (order == 3) assemble_outer_rows<D, 3, Info>(m.view, instance, x, Hi, V, nA, acc);
  else if (order == 4) assemble_outer_rows<D, 4, Info>(m.view, instance, x, Hi, V, nA, acc, nJ, kappa);
  else if constexpr (MaxOrder >= 5 && Info == marginal_determinant_information::observed) {
    assemble_outer_rows<D, 5, Info>(m.view, instance, x, Hi, V, nA, acc, nJ, kappa);
  }
}

template <class D, marginal_determinant_information Info, int MaxOrder, bool CompileSmooth, bool CompileResp = false>
void run_distrib(const row_model& m, int order, const Kokkos::View<const double*, row_model_view::mem>& x,
                 const outer_information_view& Hi,
                 const outer_matrix_view& V, int nA,
                 const row_model_view::dview& acc, int nJ,
                 const Kokkos::View<const double*, row_model_view::mem>& kappa) {
  detail_rows::check_distrib<D>(m);
  detail_rows::check_smooth_compiled(m, CompileSmooth, "assemble_outer_row_model");
  detail_rows::check_response_compiled<D>(m, CompileResp, "assemble_outer_row_model");
  const D instance = detail_rows::model_instance<D>(m);
  run_order<D, Info, MaxOrder, CompileSmooth, CompileResp>(m, instance, order, x, Hi, V, nA, acc, nJ, kappa);
}

// Overload for multivariate distributions (defined in detail/vector_unit_outer.hpp).
template <distrib::multivariate_distrib D, marginal_determinant_information Info, int MaxOrder, bool CompileSmooth,
          bool CompileResp = false>
void run_distrib(const row_model& m, int order, const Kokkos::View<const double*, row_model_view::mem>& x,
                 const outer_information_view& Hi, const outer_matrix_view& V, int nA,
                 const row_model_view::dview& acc, int nJ,
                 const Kokkos::View<const double*, row_model_view::mem>& kappa);

// T[v_a, v_b] = T[v_a] v_b for every pair a <= b (lexicographic), from the T[v_a] in out (information layout of m),
// written into out at lo.third_pair(ab); V read on the host
inline void third_pairs_from_directions(const row_model& m, const outer_matrix_view& V, int nA,
                                        std::vector<double>& out) {
  const int N = m.n_coordinates();
  const outer_pass_layout lo{N, nA, m.view.information_size};
  auto hV = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), V);
  const int n_pos = static_cast<int>(m.information_row.size());
  for (int a = 0; a < nA; ++a) {
    const int ta = lo.third_direction(a);
    for (int b = a; b < nA; ++b) {
      const int ab = packed_pair(a, b, nA);
      const int tp = lo.third_pair(ab);
      for (int c = 0; c < N; ++c) out[static_cast<std::size_t>(tp + c)] = 0.0;
      for (int q = 0; q < n_pos; ++q) {
        const int r = m.information_row[static_cast<std::size_t>(q)];
        const int c = m.information_column[static_cast<std::size_t>(q)];
        const double tq = out[static_cast<std::size_t>(ta + q)];
        out[static_cast<std::size_t>(tp + r)] += tq * hV(c, b);
        if (r != c) out[static_cast<std::size_t>(tp + c)] += tq * hV(r, b);
      }
    }
  }
}

// Gives the running pass the coordinates it may leave out (row_model_view::outer_left_out), and takes them back at the end
struct outer_left_out_scope {
  const row_model_view& view;
  outer_left_out_scope(const row_model_view& v, const Kokkos::View<const int*, row_model_view::mem>& left_out) : view(v) {
    view.outer_left_out = left_out;
  }
  ~outer_left_out_scope() { view.outer_left_out = {}; }
  outer_left_out_scope(const outer_left_out_scope&) = delete;
  outer_left_out_scope& operator=(const outer_left_out_scope&) = delete;
};

template <class List, int MaxOrder = 4>
void assemble_outer_row_model_x(const row_model& m, int order, const Kokkos::View<const double*, row_model_view::mem>& x,
                                const outer_information_view& Hi,
                                const outer_matrix_view& V,
                                int n_directions, std::vector<double>& out,
                                marginal_determinant_information info = marginal_determinant_information::observed,
                                int n_cumulant_vectors = 0,
                                const Kokkos::View<const double*, row_model_view::mem>& third_cumulant = {},
                                const Kokkos::View<const int*, row_model_view::mem>& left_out = {}) {
  static_assert(MaxOrder == 4 || MaxOrder == 5, "MaxOrder is 4 or 5");
  if (order == 5 && MaxOrder < 5)
    throw std::invalid_argument("assemble_outer_row_model: order 5 is compiled only with MaxOrder = 5");
  if (order < 3 || order > 5) throw std::invalid_argument("assemble_outer_row_model: the order must be 3, 4 or 5");
  if (m.latent.n_classes > 0) {  // a latent class per group: detail/latent_class_outer.hpp
    if (order == 5 || n_cumulant_vectors != 0 || info == marginal_determinant_information::expected)
      throw std::invalid_argument("assemble_outer_row_model: on a model with a latent class per group order 5, a third "
                                  "cumulant and the expected information are not in this version");
    const int nA = order >= 4 ? n_directions : 0;
    if (nA < 0) throw std::invalid_argument("assemble_outer_row_model: a negative number of directions");
    if (nA > 0 && static_cast<long>(V.extent(1)) < nA)
      throw std::invalid_argument("assemble_outer_row_model: V must hold at least n_directions columns");
    if constexpr (!distrib_list_compiles_latent_v<List>) {
      throw std::invalid_argument("assemble_outer_row_model: the model has a latent class per group, whose kernels are "
                                  "compiled only for a latent_class_distrib_list: name the distribs in a "
                                  "latent_class_distrib_list");
    } else {
      const outer_pass_layout lo{m.n_coordinates(), nA, m.view.information_size};
      const int total = lo.size(order);
      row_model_view::dview acc("laplace::engine::outer_pass", total);
      bool found = false;
      [&]<class... Ds>(distrib_list<Ds...>) {
        int k = 0;
        ((k++ == m.distrib
              ? (detail_rows::check_distrib<Ds>(m),
                 detail_latent::outer_latent<Ds>(m, detail_rows::model_instance<Ds>(m), x, Hi, V, nA, acc),
                 found = true)
              : false),
         ...);
      }(List{});
      if (!found) throw std::invalid_argument("assemble_outer_row_model: the distrib index is outside the list");
      auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), acc);
      out.assign(h.data(), h.data() + total);
      if (order == 4) detail_outer::third_pairs_from_directions(m, V, nA, out);
      return;
    }
  }
  if (m.rec.n_series > 0) {
    if (order == 5)
      throw std::invalid_argument("assemble_outer_row_model: on a model with a recursion order 5 is not in this "
                                  "version");
    if (n_cumulant_vectors != 0)
      throw std::invalid_argument("assemble_outer_row_model: on a model with a recursion a third cumulant is not in "
                                  "this version");
    if (info == marginal_determinant_information::expected)
      throw std::invalid_argument("assemble_outer_row_model: the expected information of a model with a recursion is "
                                  "not in this version");
    const int nA = order >= 4 ? n_directions : 0;
    if (nA < 0) throw std::invalid_argument("assemble_outer_row_model: a negative number of directions");
    if (nA > 0 && static_cast<long>(V.extent(1)) < nA)
      throw std::invalid_argument("assemble_outer_row_model: V must hold at least n_directions columns");
    if constexpr (!distrib_list_compiles_recursion_v<List>) {
      throw std::invalid_argument("assemble_outer_row_model: the model has a recursion, whose kernels are compiled "
                                  "only for a recursive_distrib_list: name the distribs in a recursive_distrib_list, or the "
                                  "mixtures of a hidden Markov chain in a hidden_chain_distrib_list");
    } else {
      // the recursion walks the nodes one order above the pass
      detail_formula_node::prepare_formula_programs(
          m, order, info == marginal_determinant_information::observed, detail_scratch::device_free_bytes());
      const outer_pass_layout lo{m.n_coordinates(), nA, m.view.information_size};
      const int total = lo.size(order);
      row_model_view::dview acc("laplace::engine::outer_pass", total);
      bool found = false;
      [&]<class... Ds>(distrib_list<Ds...>) {
        int k = 0;
        ((k++ == m.distrib
              ? (detail_rows::check_distrib<Ds>(m),
                 detail_recursion::outer_recursive<detail_recursion::law_in_passes<List, Ds>>(
                     m, {detail_rows::model_instance<Ds>(m)}, x, Hi, V, nA, acc),
                 found = true)
              : false),
         ...);
      }(List{});
      if (!found) throw std::invalid_argument("assemble_outer_row_model: the distrib index is outside the list");
      auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), acc);
      out.assign(h.data(), h.data() + total);
      if (order == 4) detail_outer::third_pairs_from_directions(m, V, nA, out);
      return;
    }
  }
  const int nA = order >= 4 ? n_directions : 0, nJ = order >= 4 ? n_cumulant_vectors : 0;
  if (nA < 0) throw std::invalid_argument("assemble_outer_row_model: a negative number of directions");
  if (order == 5 || nJ != 0) {
    if (info == marginal_determinant_information::expected)
      throw std::invalid_argument(order == 5 ? "assemble_outer_row_model: the order-5 pass reads the observed derivatives only"
                                             : "assemble_outer_row_model: the order-4 pass with a third cumulant reads the "
                                               "observed derivatives only");
    if (nJ < 0 || nJ > outer_cumulant_vector_capacity)
      throw std::invalid_argument("assemble_outer_row_model: " + std::to_string(nJ) +
                                  " vectors of the third cumulant, outside 0 to outer_cumulant_vector_capacity = " +
                                  std::to_string(outer_cumulant_vector_capacity));
    if (static_cast<long>(third_cumulant.extent(0)) != static_cast<long>(nJ) * nJ * nJ)
      throw std::invalid_argument("assemble_outer_row_model: third_cumulant must hold J^3 numbers");
    if (static_cast<long>(V.extent(1)) < nA + 1 + nJ)
      throw std::invalid_argument("assemble_outer_row_model: V must hold the directions, m and the J vectors");
#ifndef NDEBUG
    // the pass reads kappa on sorted triples only (Kt packed on p <= q <= t): a debug build checks its symmetry
    if (nJ > 0) {
      auto hk = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, third_cumulant);
      for (int j = 0; j < nJ; ++j)
        for (int k = 0; k < nJ; ++k)
          for (int l = 0; l < nJ; ++l) {
            const double v = hk((j * nJ + k) * nJ + l);
            if (v != hk((k * nJ + j) * nJ + l) || v != hk((j * nJ + l) * nJ + k))
              throw std::invalid_argument("assemble_outer_row_model: third_cumulant is not symmetric");
          }
    }
#endif
  }
  if (info == marginal_determinant_information::expected)
    detail_rows::check_expected_information<List>(m, "assemble_outer_row_model");
  detail_formula_node::prepare_formula_programs(
      m, order, info == marginal_determinant_information::observed && !detail_rows::model_distrib_is_vector<List>(m),
      detail_scratch::device_free_bytes());
  // the vector pass checks its own buffer
  if (!detail_rows::model_distrib_is_vector<List>(m))
    detail_outer::check_outer_scratch("assemble_outer_row_model", m, nA, order, nJ > 0);
  const outer_pass_layout lo{m.n_coordinates(), nA, m.view.information_size};
  const int total = lo.size(order) + (nJ > 0 ? lo.n : 0);
  row_model_view::dview acc("laplace::engine::outer_pass", total);
  if (left_out.extent(0) > 0 && static_cast<int>(left_out.extent(0)) != m.n_coordinates())
    throw std::invalid_argument("assemble_outer_row_model: the coordinates to leave out must be given as N numbers");
  const outer_left_out_scope scope(m.view, m.view.smooth_node < 0 ? left_out : Kokkos::View<const int*, row_model_view::mem>{});
  bool found = false;
  [&]<class... Ds>(distrib_list<Ds...>) {
    int k = 0;
    auto run = [&]<class D>() {
      if (info == marginal_determinant_information::expected)
        detail_outer::run_distrib<D, marginal_determinant_information::expected, MaxOrder, distrib_list_compiles_smooth_v<List>,
                                  distrib_list_compiles_response_v<List>>(m, order, x, Hi, V, nA, acc,
                                                                                           nJ, third_cumulant);
      else
        detail_outer::run_distrib<D, marginal_determinant_information::observed, MaxOrder, distrib_list_compiles_smooth_v<List>,
                                  distrib_list_compiles_response_v<List>>(m, order, x, Hi, V, nA, acc,
                                                                                           nJ, third_cumulant);
    };
    ((k++ == m.distrib ? (run.template operator()<Ds>(), found = true) : false), ...);
  }(List{});
  if (!found) throw std::invalid_argument("assemble_outer_row_model: the distrib index is outside the list");
  auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), acc);
  out.assign(h.data(), h.data() + total);
}

}  // namespace detail_outer

/**
 * \ingroup engine_outer_passes
 * \brief Runs the outer pass of order 3, 4 or 5 and copies its output (outer_pass_layout) to the host.
 *
 * Switches on `m.distrib` within `List` and on \f$R\f$. Throws `std::invalid_argument` when the order is
 * not 3 or 4 (or 5 with `MaxOrder` 5), when the number of directions is negative, when the model has a
 * recursion (row_reduction_kind::recursion) and the order is 5, a third cumulant is given
 * (`n_cumulant_vectors != 0`), the information is the expected one, `List` is not a
 * recursive_distrib_list or a hidden_chain_distrib_list, `V` has fewer than \f$A\f$ columns (at order 4 with \f$A > 0\f$), a thread's
 * scratch buffer on a recursion outer pass exceeds a team's level-1 scratch, or the recursion outer
 * store does not fit row_model_spec::scratch_memory_limit (with the bytes in the message); when order 5 is asked
 * with the expected information, with \f$J\f$ outside \f$[0,\f$ outer_cumulant_vector_capacity\f$]\f$, with
 * `third_cumulant` not of \f$J^3\f$ numbers or `V` with fewer than \f$A + 1 + J\f$ columns; when the
 * pass takes the scratch route and its buffers do not fit the device
 * (row_model_spec::scratch_memory_limit), with the bytes in the message; when `info ==
 * marginal_determinant_information::expected` on a distrib without an expected information (censored, or a
 * multivariate one that declares none); or if the model has a
 * smooth_of_value node and `List` is not a smooth_distrib_list.
 * On a model with coordinate charts, `x` holds y, `Hi` is the inverse in y and `V` the directions in y; the
 * pass runs in x and its outputs are carried to y (coordinate_chart.hpp); order 5, a third cumulant and the
 * expected information are refused there.
 *
 * \tparam List distrib_list of the distribs the model may name (smooth_distrib_list for a model with a
 *         smooth_of_value node).
 * \tparam MaxOrder 4 (the default) or 5: the highest order compiled, so that the order-5 pass is
 *         instantiated only where a caller asks for it.
 * \param m Built model.
 * \param order 3, 4 or 5 (5 only with `MaxOrder` 5).
 * \param x Device coordinates.
 * \param Hi Device \f$H^{-1}\f$ on the information layout (outer_information_view).
 * \param V Device \f$N \times A\f$ directions (order 4).
 * \param n_directions \f$A\f$ (order 4; ignored at order 3).
 * \param out Host vector receiving outer_pass_layout::size() numbers.
 * \param info Which tensors the pass reads (assemble_outer_rows(), template parameter `Info`); default
 *        marginal_determinant_information::observed.
 * \param n_cumulant_vectors \f$J\f$ (order 5; assemble_outer_rows()).
 * \param third_cumulant Device \f$J^3\f$ numbers (order 5; assemble_outer_rows()).
 * \param left_out Device vector of \f$N\f$ numbers, not 0 for a coordinate whose entries of \f$T[v_a]\f$ and
 *        \f$T[v_a, v_b]\f$ the caller does not read; empty: every entry is read. The pass may leave those entries at
 *        zero, which saves most of its time when many coordinates are left out, or compute them; \f$\tau\f$ and
 *        \f$q_{ab}\f$ are always complete.
 *
 * \see assemble_outer_rows(), outer_pass_layout, \ref engine
 */
template <class List, int MaxOrder = 4>
void assemble_outer_row_model(const row_model& m, int order, const Kokkos::View<const double*, row_model_view::mem>& x,
                              const outer_information_view& Hi,
                              const outer_matrix_view& V,
                              int n_directions, std::vector<double>& out,
                              marginal_determinant_information info = marginal_determinant_information::observed,
                              int n_cumulant_vectors = 0,
                              const Kokkos::View<const double*, row_model_view::mem>& third_cumulant = {},
                              const Kokkos::View<const int*, row_model_view::mem>& left_out = {}) {
  if (m.chart_instances.empty()) {
    detail_outer::assemble_outer_row_model_x<List, MaxOrder>(m, order, x, Hi, V, n_directions, out, info,
                                                             n_cumulant_vectors, third_cumulant, left_out);
    return;
  }
  static_assert(MaxOrder == 4 || MaxOrder == 5, "MaxOrder is 4 or 5");
  if (order == 5)
    throw std::invalid_argument("assemble_outer_row_model: under a coordinate chart order 5 is not in this version");
  if (order < 3 || order > 4) throw std::invalid_argument("assemble_outer_row_model: the order must be 3, 4 or 5");
  if (n_cumulant_vectors != 0)
    throw std::invalid_argument(
        "assemble_outer_row_model: under a coordinate chart a third cumulant is not in this version");
  if (info == marginal_determinant_information::expected)
    throw std::invalid_argument(
        "assemble_outer_row_model: under a coordinate chart the expected information is not in this version");
  const int nA = order == 4 ? n_directions : 0;
  if (nA < 0) throw std::invalid_argument("assemble_outer_row_model: a negative number of directions");
  if (nA > 0 && static_cast<long>(V.extent(1)) < nA)
    throw std::invalid_argument("assemble_outer_row_model: V must hold at least n_directions columns");

  const int N = m.n_coordinates();
  const int I = m.view.information_size;
  auto hy = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), x);
  std::vector<double> y(hy.data(), hy.data() + N), xx(static_cast<std::size_t>(N));
  auto hHi = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), Hi);
  std::vector<double> W(hHi.data(), hHi.data() + I);
  std::vector<std::vector<double>> v(static_cast<std::size_t>(nA), std::vector<double>(static_cast<std::size_t>(N)));
  if (nA > 0) {
    auto hV = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), V);
    for (int al = 0; al < nA; ++al)
      for (int j = 0; j < N; ++j) v[static_cast<std::size_t>(al)][static_cast<std::size_t>(j)] = hV(j, al);
  }
  row_chart_values(m, y.data(), xx.data());
  Kokkos::View<double*, row_model_view::mem> xd("laplace::engine::chart_outer_x", N);
  auto hx = Kokkos::create_mirror_view(xd);
  for (int j = 0; j < N; ++j) hx(j) = xx[static_cast<std::size_t>(j)];
  Kokkos::deep_copy(xd, hx);

  const auto d = row_chart_tensors(m, y.data(), order);
  row_assembly ax;
  detail_rows::assemble_row_model_x<List>(m, xd, row_quantity::observed_information, ax);

  const auto L = detail_chart::make_chart_layout(m);
  const std::vector<double> Hx = detail_chart::sandwich_JMJt(m, L, d, W.data());
  Kokkos::View<double*, row_model_view::mem> Hxd("laplace::engine::chart_outer_Hx", I);
  auto hHx = Kokkos::create_mirror_view(Hxd);
  for (int p = 0; p < I; ++p) hHx(p) = Hx[static_cast<std::size_t>(p)];
  Kokkos::deep_copy(Hxd, hHx);

  Kokkos::View<double**, Kokkos::LayoutLeft, row_model_view::mem> Ud("laplace::engine::chart_outer_U", N, nA);
  if (nA > 0) {
    auto hU = Kokkos::create_mirror_view(Ud);
    std::vector<double> u;
    for (int al = 0; al < nA; ++al) {
      detail_chart::apply_J(m, d, v[static_cast<std::size_t>(al)], u);
      for (int j = 0; j < N; ++j) hU(j, al) = u[static_cast<std::size_t>(j)];
    }
    Kokkos::deep_copy(Ud, hU);
  }

  std::vector<double> px;
  detail_outer::assemble_outer_row_model_x<List, MaxOrder>(m, order, xd, Hxd, Ud, nA, px, info, 0, {});
  row_chart_outer(m, d, ax.gradient, ax.information, W, v, px, order, out);
}

}  // namespace laplace::engine

#include <laplace/engine/detail/vector_unit_outer.hpp>
