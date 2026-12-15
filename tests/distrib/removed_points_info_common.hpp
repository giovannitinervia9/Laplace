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
template <int K, class W>
LAPLACE_HD void rp_order(const W& w, double*& m, double*& g) {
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
LAPLACE_HD void rp_law(const W& w, double* m, double* g) {
  rp_order<0>(w, m, g);
  rp_order<1>(w, m, g);
  rp_order<2>(w, m, g);
  rp_order<3>(w, m, g);
  rp_order<4>(w, m, g);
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
