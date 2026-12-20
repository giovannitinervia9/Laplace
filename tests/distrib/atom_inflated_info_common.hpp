#pragma once
// Shared by test_atom_inflated_info.cpp and the six law units test_atom_inflated_info_<law>.cpp,
// one law type per unit so that each device entry stays small.

#include <laplace/distrib/atom_mixture.hpp>
#include <laplace/distrib/betabinom.hpp>
#include <laplace/distrib/generic_info.hpp>
#include <laplace/distrib/negbin2.hpp>
#include <laplace/distrib/poisson.hpp>
#include <Kokkos_Core.hpp>

namespace ld = laplace::distrib;

using infl_po1 = ld::atom_mixture_distrib<ld::poisson_distrib, ld::atom_mode::inflated>;
using infl_po2 = ld::atom_mixture_distrib<ld::poisson_distrib, ld::atom_mode::inflated, ld::atom_mode::inflated>;
using infl_nb1 = ld::atom_mixture_distrib<ld::negbin2_distrib, ld::atom_mode::inflated>;
using infl_nb2 = ld::atom_mixture_distrib<ld::negbin2_distrib, ld::atom_mode::inflated, ld::atom_mode::inflated>;
using infl_bb1 = ld::atom_mixture_distrib<ld::betabinom_distrib, ld::atom_mode::inflated>;
using infl_bb2 = ld::atom_mixture_distrib<ld::betabinom_distrib, ld::atom_mode::inflated, ld::atom_mode::inflated>;

// orders 0 .. 4 of one law by the member (through distrib_expected_info) and by the generic sum, flat
// in the order of the reference file. Named functions with external linkage, called from the kernel
// below (not a lambda in a TEST_CASE: see the comment on gaussian3_kernel_case in test_gaussian3.cpp).
template <int K, class W>
LAPLACE_HD void infl_order(const W& w, double*& m, double*& g) {
  constexpr int P = W::n_params, NP = ld::sym_tensor<P, 2>::size;
  const auto a = ld::distrib_expected_info<K>(w);
  const auto b = ld::expected_info_by_integral<K, ld::generic_info_form<W>()>(w);
  if constexpr (K == 0) {
    for (int pr = 0; pr < NP; ++pr) *m++ = a[pr], *g++ = b[pr];
  } else {
    for (int pr = 0; pr < NP; ++pr)
      for (int c = 0; c < ld::sym_tensor<P, K>::size; ++c) *m++ = a.pair[pr][c], *g++ = b.pair[pr][c];
  }
}

template <class W>
LAPLACE_HD void infl_law(const W& w, double* m, double* g) {
  infl_order<0>(w, m, g);
  infl_order<1>(w, m, g);
  infl_order<2>(w, m, g);
  infl_order<3>(w, m, g);
  infl_order<4>(w, m, g);
}

// orders K0 .. K1 of the law alone, written where infl_law writes them: a kernel per range of orders keeps
// each device entry small (the laws whose kernels were the heaviest run orders 0..2, 3 and 4 in three units)
template <class W, int K>
constexpr int infl_offset() {
  constexpr int P = W::n_params, NP = ld::sym_tensor<P, 2>::size;
  if constexpr (K == 0) return 0;
  else if constexpr (K == 1) return NP;
  else return infl_offset<W, K - 1>() + NP * ld::sym_tensor<P, K - 1>::size;
}

template <int K0, int K1, class W>
LAPLACE_HD void infl_law_orders(const W& w, double* m, double* g) {
  m += infl_offset<W, K0>();
  g += infl_offset<W, K0>();
  if constexpr (K0 <= 0 && 0 <= K1) infl_order<0>(w, m, g);
  if constexpr (K0 <= 1 && 1 <= K1) infl_order<1>(w, m, g);
  if constexpr (K0 <= 2 && 2 <= K1) infl_order<2>(w, m, g);
  if constexpr (K0 <= 3 && 3 <= K1) infl_order<3>(w, m, g);
  if constexpr (K0 <= 4 && 4 <= K1) infl_order<4>(w, m, g);
}

using infl_view = Kokkos::View<double**, Kokkos::LayoutRight>;

// par: one row per cell (parent, na, p1, p2, n, c0, c1, u0, u1); each launch writes rows m(i, .) and
// g(i, .) of the cells of its own law only
void infl_launch_po1(const infl_view& par, const infl_view& m, const infl_view& g);
void infl_launch_po2(const infl_view& par, const infl_view& m, const infl_view& g);
void infl_launch_nb1(const infl_view& par, const infl_view& m, const infl_view& g);
void infl_launch_nb2(const infl_view& par, const infl_view& m, const infl_view& g);
void infl_launch_bb1(const infl_view& par, const infl_view& m, const infl_view& g);
void infl_launch_bb2(const infl_view& par, const infl_view& m, const infl_view& g);
// orders 3 and 4 of the laws split by order, in test_atom_inflated_info_<law>_k<3|4>.cpp
void infl_launch_nb2_k3(const infl_view& par, const infl_view& m, const infl_view& g);
void infl_launch_nb2_k4(const infl_view& par, const infl_view& m, const infl_view& g);
void infl_launch_bb2_k3(const infl_view& par, const infl_view& m, const infl_view& g);
void infl_launch_bb2_k4(const infl_view& par, const infl_view& m, const infl_view& g);
void infl_launch_nb1_k3(const infl_view& par, const infl_view& m, const infl_view& g);
void infl_launch_nb1_k4(const infl_view& par, const infl_view& m, const infl_view& g);
void infl_launch_bb1_k3(const infl_view& par, const infl_view& m, const infl_view& g);
void infl_launch_bb1_k4(const infl_view& par, const infl_view& m, const infl_view& g);
