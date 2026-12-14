#pragma once

// Packed symmetric tensor adaptor for a continuous distribution whose response y enters the node layer as an
// extra input after the P parameters: g(theta, y) = log f(y; theta) over N = P + 1 inputs (0..P-1 parameters,
// P response). The contribution value of a transformed response (its log Jacobian) is not an input here: the
// node layer adds its derivatives to the unit's tensors after the chain rule (row_kernels.hpp, outer_rows.hpp).

#include <laplace/core/config.hpp>
#include <laplace/distrib/core.hpp>
#include <laplace/engine/detail/runtime_rows.hpp>

namespace laplace::engine {
namespace detail_rows {

LAPLACE_HD constexpr int response_input_buf_size(int P, int K) {
  int s = 0;
  for (int j = 0; j <= K; ++j) s += distrib::sym_tensor_size(P, K - j);
  return s;
}

template <int K, class D>
LAPLACE_HD distrib::sym_tensor<D::n_params + 1, K> response_input_dk(const D& d, double y) {
  static_assert(D::kind == distrib::distrib_kind::continuous, "a response through a node needs a continuous distrib");
  static_assert(K >= 1 && K <= 5);
  constexpr int P = D::n_params;
  constexpr int N = P + 1;
  constexpr int buf_size = response_input_buf_size(P, K);
  // buf holds the K + 1 tensors of logpdf_dy_dk<j, K - j>, j the order in y

  double buf[buf_size];
  int off[K + 2];
  off[0] = 0;
  for (int j = 0; j <= K; ++j) off[j + 1] = off[j] + distrib::sym_tensor_size(P, K - j);

  {
    const auto t0 = d.template logpdf_dy_dk<0, K>(y);
    for (int i = 0; i < distrib::sym_tensor<P, K>::size; ++i) buf[off[0] + i] = t0.v[i];
  }
  if constexpr (K >= 1) {
    const auto t1 = d.template logpdf_dy_dk<1, K - 1>(y);
    for (int i = 0; i < distrib::sym_tensor<P, K - 1>::size; ++i) buf[off[1] + i] = t1.v[i];
  }
  if constexpr (K >= 2) {
    const auto t2 = d.template logpdf_dy_dk<2, K - 2>(y);
    for (int i = 0; i < distrib::sym_tensor<P, K - 2>::size; ++i) buf[off[2] + i] = t2.v[i];
  }
  if constexpr (K >= 3) {
    const auto t3 = d.template logpdf_dy_dk<3, K - 3>(y);
    for (int i = 0; i < distrib::sym_tensor<P, K - 3>::size; ++i) buf[off[3] + i] = t3.v[i];
  }
  if constexpr (K >= 4) {
    const auto t4 = d.template logpdf_dy_dk<4, K - 4>(y);
    for (int i = 0; i < distrib::sym_tensor<P, K - 4>::size; ++i) buf[off[4] + i] = t4.v[i];
  }
  if constexpr (K >= 5) {
    const auto t5 = d.template logpdf_dy_dk<5, K - 5>(y);
    for (int i = 0; i < distrib::sym_tensor<P, K - 5>::size; ++i) buf[off[5] + i] = t5.v[i];
  }

  // walk the sorted K-tuples t over N inputs in packed order; the j entries equal to P are orders in y, the rest a
  // sorted tuple over the P parameters (they come first, since P is the last input)
  distrib::sym_tensor<N, K> out;
  int t[5] = {0, 0, 0, 0, 0};
  int pos = 0;
  for (;;) {
    int j = 0, np = 0;
    int s[5] = {0, 0, 0, 0, 0};
    for (int a = 0; a < K; ++a) {
      if (t[a] == P) ++j;
      else s[np++] = t[a];
    }
    const int q = np == 0 ? 0 : detail_runtime::rt_packed_position(s, np, P);
    out[pos] = buf[off[j] + q];
    ++pos;
    int u = K - 1;
    while (u >= 0 && t[u] == N - 1) --u;
    if (u < 0) break;
    ++t[u];
    for (int l = u + 1; l < K; ++l) t[l] = t[u];
  }
  (void)pos;  // pos ends at sym_tensor<N, K>::size (tests/engine/test_box_cox_node.cpp)
  return out;
}

}  // namespace detail_rows
}  // namespace laplace::engine
