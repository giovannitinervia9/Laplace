// Device kernel of orders 0 to 2 for negbin2 with two adjusted atoms in test_removed_points_info.cpp (orders 3 and 4 in _k3, _k4).
#include "removed_points_info_common.hpp"

void rp_launch_anb2(const rp_view& par, const rp_view& m, const rp_view& g) {
  Kokkos::parallel_for(
      "removed_points_info_anb2", int(par.extent(0)), KOKKOS_LAMBDA(const int i) {
        const double* q = &par(i, 0);
        const int wrapper = int(q[0]), parent = int(q[1]), na = int(q[2]);
        if (!(wrapper != 0 && parent != 0 && na != 1)) return;
        const double p1 = q[3], p2 = q[4];
        rp_law_orders<0, 2>(rp_anb2{.parent = {p1, p2}, .atom_alr = {q[8], q[9]}, .point = {q[6], q[7]}}, &m(i, 0), &g(i, 0));
      });
  rp_launch_anb2_k3(par, m, g);
  rp_launch_anb2_k4(par, m, g);
  rp_launch_anb2_k4g(par, m, g);
}
