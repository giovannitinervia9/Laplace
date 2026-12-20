// Device kernel of order 4, the law's own member (the generic sum in _k4g), for negbin2 with one adjusted atom in test_removed_points_info.cpp.
#include "removed_points_info_common.hpp"

void rp_launch_anb1_k4(const rp_view& par, const rp_view& m, const rp_view& g) {
  Kokkos::parallel_for(
      "removed_points_info_anb1_k4", int(par.extent(0)), KOKKOS_LAMBDA(const int i) {
        const double* q = &par(i, 0);
        const int wrapper = int(q[0]), parent = int(q[1]), na = int(q[2]);
        if (!(wrapper != 0 && parent != 0 && na == 1)) return;
        const double p1 = q[3], p2 = q[4];
        rp_law_orders<4, 4, true, false>(rp_anb1{.parent = {p1, p2}, .atom_alr = {q[8]}, .point = {q[6]}}, &m(i, 0), &g(i, 0));
      });
}
