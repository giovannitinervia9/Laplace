#pragma once
// Shared by test_generic_cdf_atoms.cpp and the seven law units test_generic_cdf_atoms_<law>.cpp,
// one law type per unit so that each device entry stays small.

#include <laplace/distrib/atom_mixture.hpp>
#include <laplace/distrib/betabinom.hpp>
#include <laplace/distrib/generic_cdf.hpp>
#include <laplace/distrib/generic_quantile.hpp>
#include <laplace/distrib/negbin2.hpp>
#include <laplace/distrib/poisson.hpp>
#include <Kokkos_Core.hpp>

#include <vector>

namespace ld = laplace::distrib;

constexpr int cdf_atoms_order = 6;
constexpr int cdf_atoms_width = 28;  // the largest tensor, order 6 over 3 parameters

// the size of a tensor of order k over the parameters of the wrapper: 2 over poisson with one atom
// (parents 2 and 3), 3 otherwise
LAPLACE_HD int tensor_size(int k, int parent) { return parent == 2 || parent == 3 ? k + 1 : (k + 1) * (k + 2) / 2; }

// One order of one side of one point by the generic routes: order 0 writes log F or log(1 - F), order k
// its tensor. Named functions with external linkage, called from the kernels below
// (not a lambda in a TEST_CASE: see the comment on gaussian3_kernel_case in test_gaussian3.cpp).
template <int K, class W>
LAPLACE_HD void cdf_atom_order(const W& w, double y, int side, double* out) {
  const auto a = side ? ld::distrib_log_ccdf_dk<K>(w, y) : ld::distrib_log_cdf_dk<K>(w, y);
  for (int i = 0; i < ld::sym_tensor<W::n_params, K>::size; ++i) out[i] = a[i];
}

template <class W>
LAPLACE_HD void cdf_atom_law(const W& w, double y, int order, int side, double* out) {
  switch (order) {
    case 0: out[0] = side ? ld::distrib_log_ccdf(w, y) : ld::distrib_log_cdf(w, y); break;
    case 1: cdf_atom_order<1>(w, y, side, out); break;
    case 2: cdf_atom_order<2>(w, y, side, out); break;
    case 3: cdf_atom_order<3>(w, y, side, out); break;
    case 4: cdf_atom_order<4>(w, y, side, out); break;
    case 5: cdf_atom_order<5>(w, y, side, out); break;
    default: cdf_atom_order<6>(w, y, side, out); break;
  }
}

// the same for the orders K0 .. K1 only: a kernel per range of orders keeps each device entry small
template <int K0, int K1, class W>
LAPLACE_HD void cdf_atom_law_range(const W& w, double y, int order, int side, double* out) {
  switch (order) {
    case 0: if constexpr (K0 <= 0) out[0] = side ? ld::distrib_log_ccdf(w, y) : ld::distrib_log_cdf(w, y); break;
    case 1: if constexpr (K0 <= 1 && 1 <= K1) cdf_atom_order<1>(w, y, side, out); break;
    case 2: if constexpr (K0 <= 2 && 2 <= K1) cdf_atom_order<2>(w, y, side, out); break;
    case 3: if constexpr (K0 <= 3 && 3 <= K1) cdf_atom_order<3>(w, y, side, out); break;
    case 4: if constexpr (K0 <= 4 && 4 <= K1) cdf_atom_order<4>(w, y, side, out); break;
    case 5: if constexpr (K0 <= 5 && 5 <= K1) cdf_atom_order<5>(w, y, side, out); break;
    default: if constexpr (K1 >= 6) cdf_atom_order<6>(w, y, side, out); break;
  }
}

// par: n rows of 9 (parent, mode, c, u, c2, u2, y, order, side); out: n rows of cdf_atoms_width.
// One launch on the execution space Space; only the rows whose law is Law (Law::matches) and whose order is in
// K0 .. K1 are computed and copied into out, the others are left as they are.
template <class Space, class Law, int K0 = 0, int K1 = cdf_atoms_order>
void cdf_atoms_launch_in_space(const std::vector<double>& par, std::vector<double>& out) {
  const int n = int(par.size()) / 9;
  using view = Kokkos::View<double**, Kokkos::LayoutRight, typename Space::memory_space>;
  view p("par", n, 9), o("out", n, cdf_atoms_width);
  auto hp = Kokkos::create_mirror_view(p);
  for (int j = 0; j < n; ++j)
    for (int m = 0; m < 9; ++m) hp(j, m) = par[std::size_t(j) * 9 + m];
  Kokkos::deep_copy(p, hp);
  Kokkos::parallel_for(
      "cdf_atoms", Kokkos::RangePolicy<Space>(0, n), KOKKOS_LAMBDA(const int j) {
        const int parent = int(p(j, 0)), mode = int(p(j, 1));
        const int k = int(p(j, 7));
        if (!Law::matches(parent, mode) || k < K0 || (k > K1 && K1 < cdf_atoms_order)) return;
        double v[cdf_atoms_width];
        cdf_atom_law_range<K0, K1>(Law::law(parent, p(j, 2), p(j, 3), p(j, 4), p(j, 5)), p(j, 6), k, int(p(j, 8)), v);
        const int w = k == 0 ? 1 : tensor_size(k, parent);
        for (int m = 0; m < w; ++m) o(j, m) = v[m];
      });
  auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), o);
  for (int j = 0; j < n; ++j)
    if (Law::matches(int(par[std::size_t(j) * 9]), int(par[std::size_t(j) * 9 + 1])) &&
        int(par[std::size_t(j) * 9 + 7]) >= K0 && (int(par[std::size_t(j) * 9 + 7]) <= K1 || K1 == cdf_atoms_order))
      for (int m = 0; m < cdf_atoms_width; ++m) out[std::size_t(j) * cdf_atoms_width + m] = h(j, m);
}

// par: n rows of 7 (parent, mode, c, u, c2, u2, p); out: n quantiles; only the rows of Law are written
template <class Law>
void quantile_atoms_launch(const std::vector<double>& par, std::vector<double>& out) {
  const int n = int(par.size()) / 7;
  Kokkos::View<double**, Kokkos::LayoutRight> p("par", n, 7);
  Kokkos::View<double*> o("out", n);
  auto hp = Kokkos::create_mirror_view(p);
  for (int i = 0; i < n; ++i)
    for (int m = 0; m < 7; ++m) hp(i, m) = par[std::size_t(i) * 7 + m];
  Kokkos::deep_copy(p, hp);
  Kokkos::parallel_for(
      "quantile_atoms", n, KOKKOS_LAMBDA(const int i) {
        const int parent = int(p(i, 0)), mode = int(p(i, 1));
        if (!Law::matches(parent, mode)) return;
        o(i) = Law::quantile(parent, p(i, 2), p(i, 3), p(i, 4), p(i, 5), p(i, 6));
      });
  auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), o);
  for (int i = 0; i < n; ++i)
    if (Law::matches(int(par[std::size_t(i) * 7]), int(par[std::size_t(i) * 7 + 1]))) out[i] = h(i);
}

// defined in test_generic_cdf_atoms_<law>.cpp, one law type per unit; on_host: the host execution space,
// otherwise the default one
void cdf_atoms_launch_bb_adj(const std::vector<double>& par, std::vector<double>& out, bool on_host);
void quantile_atoms_launch_bb_adj(const std::vector<double>& par, std::vector<double>& out);
void cdf_atoms_launch_bb_infl(const std::vector<double>& par, std::vector<double>& out, bool on_host);
void quantile_atoms_launch_bb_infl(const std::vector<double>& par, std::vector<double>& out);
void cdf_atoms_launch_nb_adj(const std::vector<double>& par, std::vector<double>& out, bool on_host);
void quantile_atoms_launch_nb_adj(const std::vector<double>& par, std::vector<double>& out);
void cdf_atoms_launch_nb_infl(const std::vector<double>& par, std::vector<double>& out, bool on_host);
void quantile_atoms_launch_nb_infl(const std::vector<double>& par, std::vector<double>& out);
void cdf_atoms_launch_po_adj(const std::vector<double>& par, std::vector<double>& out, bool on_host);
void quantile_atoms_launch_po_adj(const std::vector<double>& par, std::vector<double>& out);
void cdf_atoms_launch_po_infl(const std::vector<double>& par, std::vector<double>& out, bool on_host);
void quantile_atoms_launch_po_infl(const std::vector<double>& par, std::vector<double>& out);
void cdf_atoms_launch_po_two(const std::vector<double>& par, std::vector<double>& out, bool on_host);
void quantile_atoms_launch_po_two(const std::vector<double>& par, std::vector<double>& out);
// orders 5 and 6 on the default space, and every order on the host space, of the laws split by order, in
// test_generic_cdf_atoms_<law>_<k5|k6|host|host56>.cpp
void cdf_atoms_launch_bb_adj_k5(const std::vector<double>& par, std::vector<double>& out);
void cdf_atoms_launch_bb_adj_k6(const std::vector<double>& par, std::vector<double>& out);
void cdf_atoms_launch_bb_infl_k5(const std::vector<double>& par, std::vector<double>& out);
void cdf_atoms_launch_bb_infl_k6(const std::vector<double>& par, std::vector<double>& out);
void cdf_atoms_launch_nb_adj_k5(const std::vector<double>& par, std::vector<double>& out);
void cdf_atoms_launch_nb_adj_k6(const std::vector<double>& par, std::vector<double>& out);
void cdf_atoms_launch_nb_infl_k5(const std::vector<double>& par, std::vector<double>& out);
void cdf_atoms_launch_nb_infl_k6(const std::vector<double>& par, std::vector<double>& out);
void cdf_atoms_launch_bb_adj_host(const std::vector<double>& par, std::vector<double>& out);
void cdf_atoms_launch_bb_infl_host(const std::vector<double>& par, std::vector<double>& out);
void cdf_atoms_launch_nb_adj_host(const std::vector<double>& par, std::vector<double>& out);
void cdf_atoms_launch_nb_infl_host(const std::vector<double>& par, std::vector<double>& out);
void cdf_atoms_launch_bb_adj_host56(const std::vector<double>& par, std::vector<double>& out);
void cdf_atoms_launch_bb_infl_host56(const std::vector<double>& par, std::vector<double>& out);
void cdf_atoms_launch_nb_adj_host56(const std::vector<double>& par, std::vector<double>& out);
void cdf_atoms_launch_nb_infl_host56(const std::vector<double>& par, std::vector<double>& out);
