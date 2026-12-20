// Device kernel of order 4 for betabinom with two inflated atoms in test_atom_inflated_info.cpp.
#include "atom_inflated_info_common.hpp"

void infl_launch_bb2_k4(const infl_view& par, const infl_view& m, const infl_view& g) {
  Kokkos::parallel_for(
      "atom_inflated_info_bb2_k4", int(par.extent(0)), KOKKOS_LAMBDA(const int i) {
        const int parent = int(par(i, 0)), na = int(par(i, 1));
        if (!(parent != 0 && parent != 1 && na != 1)) return;
        const double p1 = par(i, 2), p2 = par(i, 3), n = par(i, 4);
        const double c[2] = {par(i, 5), par(i, 6)}, u[2] = {par(i, 7), par(i, 8)};
        infl_law_orders<4, 4>(infl_bb2{.parent = {p1, p2, n}, .atom_alr = {u[0], u[1]}, .point = {c[0], c[1]}}, &m(i, 0), &g(i, 0));
      });
}
