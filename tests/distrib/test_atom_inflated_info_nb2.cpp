// Device kernel of orders 0 to 2 for negbin2 with two inflated atoms in test_atom_inflated_info.cpp (orders 3 and 4 in _k3, _k4).
#include "atom_inflated_info_common.hpp"

void infl_launch_nb2(const infl_view& par, const infl_view& m, const infl_view& g) {
  Kokkos::parallel_for(
      "atom_inflated_info_nb2", int(par.extent(0)), KOKKOS_LAMBDA(const int i) {
        const int parent = int(par(i, 0)), na = int(par(i, 1));
        if (!(parent == 1 && na != 1)) return;
        const double p1 = par(i, 2), p2 = par(i, 3);
        const double c[2] = {par(i, 5), par(i, 6)}, u[2] = {par(i, 7), par(i, 8)};
        infl_law_orders<0, 2>(infl_nb2{.parent = {p1, p2}, .atom_alr = {u[0], u[1]}, .point = {c[0], c[1]}}, &m(i, 0), &g(i, 0));
      });
  infl_launch_nb2_k3(par, m, g);
  infl_launch_nb2_k4(par, m, g);
}
