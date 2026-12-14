#pragma once

// Workspace sizes and packed tensor layout offsets for the run-time node layer of the engine.
// Every function uses plain integer arithmetic and is usable on both host and device.

#include <laplace/core/config.hpp>

namespace laplace::engine {
namespace detail_runtime {

// Binomial coefficient C(n, k), returning 0 when k < 0 or k > n.
LAPLACE_HD constexpr int rt_binomial(int n, int k) {
  if (k < 0 || k > n) return 0;
  if (k > n - k) k = n - k;
  long long r = 1;
  for (int j = 1; j <= k; ++j) r = r * (n - k + j) / j;
  return static_cast<int>(r);
}

// Number of entries in the packed order-k symmetric derivative block over E directions: C(E + k - 1, k).
LAPLACE_HD constexpr int rt_tensor_size(int E, int k) { return rt_binomial(E + k - 1, k); }

// Start offset of derivative block dk inside a flat value [v | d1 | d2 | ... | dK].
LAPLACE_HD constexpr int rt_block_offset(int E, int k) {
  int off = 1;
  for (int j = 1; j < k; ++j) off += rt_tensor_size(E, j);
  return off;
}

// Total number of doubles in one value stored to order K over E directions.
LAPLACE_HD constexpr int rt_value_stride(int E, int K) { return rt_block_offset(E, K + 1); }

// Doubles reserved for the chain rule scratch area: 5 * Mx doubles for nonzero derivative values,
// followed by 5 * Mx ints stored in the trailing (5 * Mx + 1) / 2 doubles.
LAPLACE_HD constexpr int rt_chain_work_doubles(int Mx) { return 5 * Mx + (5 * Mx + 1) / 2; }

// Doubles needed by rt_forward: all (E + n_nodes) unit values followed by the chain rule work area.
LAPLACE_HD constexpr int rt_forward_ws_doubles(int E, int n_nodes, int K, int P) {
  const int Mx = P > 3 ? P : 3;
  return (E + n_nodes) * rt_value_stride(E, K) + rt_chain_work_doubles(Mx);
}

// Doubles of the smooth unit's zeta step over Rp = E directions to order KC (rt_smooth_zeta): the RL = Rp - 1
// linear values and z over NB = Rp - 1 + KC bases, g and h_1..h_{KC-1} over Rp, and a chain-rule work area for
// Rp inputs.
LAPLACE_HD constexpr int rt_smooth_zeta_ws_doubles(int Rp, int KC) {
  const int NB = Rp - 1 + KC;
  return Rp * rt_value_stride(NB, KC) + KC * rt_value_stride(Rp, KC) + rt_chain_work_doubles(Rp > 3 ? Rp : 3);
}

// Doubles for the smooth row spread: the zeta step, ob over NB at order KC, and packed info over NB.
LAPLACE_HD constexpr int rt_smooth_rows_ws_doubles(int Rp, int KC) {
  const int NB = Rp - 1 + KC;
  return rt_smooth_zeta_ws_doubles(Rp, KC) + rt_value_stride(NB, KC) + NB * (NB + 1) / 2;
}

// Doubles needed by a row kernel unit pass: the forward area, the output value o, packed info, and (when smooth)
// the smooth row spread area.
LAPLACE_HD constexpr int rt_row_ws_doubles(int E, int n_nodes, int K, int P, bool smooth = false) {
  return rt_forward_ws_doubles(E, n_nodes, K, P) + rt_value_stride(E, K) + E * (E + 1) / 2 +
         (smooth ? rt_smooth_rows_ws_doubles(E, K) : 0);
}

// Doubles needed by rt_expected_info_core in declaration order:
//   G  : P * E
//   B  : P * E * E
//   A1 : P * P * E
//   U  : P * E
//   U1 : P * E * E
//   A2 : P * P       (Order == 4 only)
LAPLACE_HD constexpr int rt_expected_core_ws_doubles(int E, int P, int Order) {
  return P * E + P * E * E + P * P * E + P * E + P * E * E + (Order == 4 ? P * P : 0);
}

// Doubles needed by rt_outer_contract for every local array whose size depends on R = E,
// with NP2 = E * (E + 1) / 2, JC = 9 (outer_cumulant_vector_capacity), and
// NT3 = E * (E + 1) * (E + 2) / 6, in declaration order (xis is supplied by the caller):
//   Always (Order >= 3):
//     L3c : NP2 * E
//     Mq  : E * E
//     c3  : E
//   Order >= 4:
//     L4c : NP2 * NP2
//     N4  : E * E
//     z   : E
//     C   : E * E
//     mp  : E
//     Wp  : E * JC
//     Kt  : NT3
//     Ktc : NP2 * E
//     E3s : NP2 * E
//     F4  : E
//   Order == 5:
//     G5  : E * E
//     K5  : E * E
LAPLACE_HD constexpr int rt_outer_contract_ws_doubles(int E, int Order, bool observed) {
  (void)observed;
  const int NP2 = E * (E + 1) / 2;
  const int JC = 9;
  const int NT3 = E * (E + 1) * (E + 2) / 6;
  int n = NP2 * E + E * E + E;
  if (Order >= 4) {
    n += NP2 * NP2 + E * E + E + E * E + E + E * JC + NT3 + NP2 * E + NP2 * E + E;
  }
  if (Order == 5) {
    n += E * E + E * E;
  }
  return n;
}

// Doubles for the smooth outer unit: K2p packed over Rp, the zeta step at KC = Order, ob over NB at Order,
// K3b (NP2b * NB), K4b (NP2b^2, Order >= 4), the expected core over (NB, Rp) (expected only), and the contraction
// area over NB.
LAPLACE_HD constexpr int rt_smooth_outer_ws_doubles(int Rp, int Order, bool observed) {
  const int NB = Rp - 1 + Order, NP2b = NB * (NB + 1) / 2;
  return Rp * (Rp + 1) / 2 + rt_smooth_zeta_ws_doubles(Rp, Order) + rt_value_stride(NB, Order) + NP2b * NB +
         (Order >= 4 ? NP2b * NP2b : 0) + (observed ? 0 : rt_expected_core_ws_doubles(NB, Rp, Order)) +
         rt_outer_contract_ws_doubles(NB, Order, observed);
}

// Doubles needed by an outer pass unit workspace: the forward area, the output value o, K3p, K4p
// (Order >= 4), the expected-information core area (expected only), and either the smooth outer area
// (when smooth) or the contraction area at E.
LAPLACE_HD constexpr int rt_outer_ws_doubles(int E, int n_nodes, int Order, int P, bool observed, bool smooth = false) {
  const int NP2 = E * (E + 1) / 2;
  return rt_forward_ws_doubles(E, n_nodes, Order, P) + rt_value_stride(E, Order) + NP2 * E +
         (Order >= 4 ? NP2 * NP2 : 0) + (observed ? 0 : rt_expected_core_ws_doubles(E, P, Order)) +
         (smooth ? rt_smooth_outer_ws_doubles(E, Order, observed) : rt_outer_contract_ws_doubles(E, Order, observed));
}

}  // namespace detail_runtime
}  // namespace laplace::engine
