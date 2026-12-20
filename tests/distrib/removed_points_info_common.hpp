#pragma once
// Shared by test_removed_points_info.cpp and the six law units test_removed_points_info_<law>.cpp,
// one law type per unit so that each device entry stays small.

#include <laplace/distrib/atom_mixture.hpp>
#include <laplace/distrib/betabinom.hpp>
#include <laplace/distrib/generic_info.hpp>
#include <laplace/distrib/negbin2.hpp>
#include <laplace/distrib/poisson.hpp>
#include <laplace/distrib/truncated.hpp>
#include <Kokkos_Core.hpp>

namespace ld = laplace::distrib;

using rp_tpo = ld::truncated_distrib<ld::poisson_distrib>;
using rp_tnb = ld::truncated_distrib<ld::negbin2_distrib>;
using rp_apo1 = ld::atom_mixture_distrib<ld::poisson_distrib, ld::atom_mode::adjusted>;
using rp_apo2 = ld::atom_mixture_distrib<ld::poisson_distrib, ld::atom_mode::adjusted, ld::atom_mode::adjusted>;
using rp_anb1 = ld::atom_mixture_distrib<ld::negbin2_distrib, ld::atom_mode::adjusted>;
using rp_anb2 = ld::atom_mixture_distrib<ld::negbin2_distrib, ld::atom_mode::adjusted, ld::atom_mode::adjusted>;

// orders 0 .. 4 of one law by the member and by the generic sum, flat in the order of the reference file.
// Named functions with external linkage, called from the kernel below (not a lambda in a TEST_CASE: see
// the comment on gaussian3_kernel_case in test_gaussian3.cpp).
// WM, WG: whether the member's values (m) and the generic sum's (g) are computed; the pointers move past the
// order either way
template <int K, bool WM = true, bool WG = true, class W>
LAPLACE_HD void rp_order(const W& w, double*& m, double*& g) {
  constexpr int P = W::n_params, NP = ld::sym_tensor<P, 2>::size;
  constexpr int n = K == 0 ? NP : NP * ld::sym_tensor<P, K>::size;
  if constexpr (WM) {
    const auto a = ld::distrib_expected_info<K>(w);
    if constexpr (K == 0) {
      for (int pr = 0; pr < NP; ++pr) m[pr] = a[pr];
    } else {
      for (int pr = 0; pr < NP; ++pr)
        for (int c = 0; c < ld::sym_tensor<P, K>::size; ++c) m[pr * ld::sym_tensor<P, K>::size + c] = a.pair[pr][c];
    }
  }
  if constexpr (WG) {
    const auto b = ld::expected_info_by_integral<K, ld::generic_info_form<W>()>(w);
    if constexpr (K == 0) {
      for (int pr = 0; pr < NP; ++pr) g[pr] = b[pr];
    } else {
      for (int pr = 0; pr < NP; ++pr)
        for (int c = 0; c < ld::sym_tensor<P, K>::size; ++c) g[pr * ld::sym_tensor<P, K>::size + c] = b.pair[pr][c];
    }
  }
  m += n;
  g += n;
}

template <class W>
LAPLACE_HD void rp_law(const W& w, double* m, double* g) {
  rp_order<0>(w, m, g);
  rp_order<1>(w, m, g);
  rp_order<2>(w, m, g);
  rp_order<3>(w, m, g);
  rp_order<4>(w, m, g);
}

// orders K0 .. K1 of the law alone, written where rp_law writes them: a kernel per range of orders keeps
// each device entry small (the laws whose kernels were the heaviest run orders 0..2, 3 and 4 in three units)
template <class W, int K>
constexpr int rp_offset() {
  constexpr int P = W::n_params, NP = ld::sym_tensor<P, 2>::size;
  if constexpr (K == 0) return 0;
  else if constexpr (K == 1) return NP;
  else return rp_offset<W, K - 1>() + NP * ld::sym_tensor<P, K - 1>::size;
}

template <int K0, int K1, bool WM = true, bool WG = true, class W>
LAPLACE_HD void rp_law_orders(const W& w, double* m, double* g) {
  m += rp_offset<W, K0>();
  g += rp_offset<W, K0>();
  if constexpr (K0 <= 0 && 0 <= K1) rp_order<0, WM, WG>(w, m, g);
  if constexpr (K0 <= 1 && 1 <= K1) rp_order<1, WM, WG>(w, m, g);
  if constexpr (K0 <= 2 && 2 <= K1) rp_order<2, WM, WG>(w, m, g);
  if constexpr (K0 <= 3 && 3 <= K1) rp_order<3, WM, WG>(w, m, g);
  if constexpr (K0 <= 4 && 4 <= K1) rp_order<4, WM, WG>(w, m, g);
}

using rp_view = Kokkos::View<double**, Kokkos::LayoutRight>;

// par: one row per cell (wrapper, parent, na, p1, p2, L, c0, c1, u0, u1); each launch writes rows
// m(i, .) and g(i, .) of the cells of its own law only
void rp_launch_tpo(const rp_view& par, const rp_view& m, const rp_view& g);
void rp_launch_tnb(const rp_view& par, const rp_view& m, const rp_view& g);
void rp_launch_apo1(const rp_view& par, const rp_view& m, const rp_view& g);
void rp_launch_apo2(const rp_view& par, const rp_view& m, const rp_view& g);
void rp_launch_anb1(const rp_view& par, const rp_view& m, const rp_view& g);
void rp_launch_anb2(const rp_view& par, const rp_view& m, const rp_view& g);
// orders 3 and 4 of the laws split by order, in test_removed_points_info_<law>_k<3|4>.cpp
void rp_launch_anb2_k3(const rp_view& par, const rp_view& m, const rp_view& g);
void rp_launch_anb2_k4(const rp_view& par, const rp_view& m, const rp_view& g);
void rp_launch_anb1_k3(const rp_view& par, const rp_view& m, const rp_view& g);
void rp_launch_anb1_k4(const rp_view& par, const rp_view& m, const rp_view& g);
void rp_launch_tnb_k3(const rp_view& par, const rp_view& m, const rp_view& g);
void rp_launch_tnb_k4(const rp_view& par, const rp_view& m, const rp_view& g);
// order 4 by the generic sum alone (the member's order 4 in _k4), in test_removed_points_info_<law>_k4g.cpp
void rp_launch_anb2_k4g(const rp_view& par, const rp_view& m, const rp_view& g);
void rp_launch_anb1_k4g(const rp_view& par, const rp_view& m, const rp_view& g);
void rp_launch_tnb_k4g(const rp_view& par, const rp_view& m, const rp_view& g);
