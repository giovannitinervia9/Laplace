// Device kernel for poisson with two adjusted atoms in test_removed_points_info.cpp.
#include "removed_points_info_common.hpp"

void rp_launch_apo2(const rp_view& par, const rp_view& m, const rp_view& g) {
  Kokkos::parallel_for(
      "removed_points_info_apo2", int(par.extent(0)), KOKKOS_LAMBDA(const int i) {
        const double* q = &par(i, 0);
        const int wrapper = int(q[0]), parent = int(q[1]), na = int(q[2]);
        if (!(wrapper != 0 && parent == 0 && na != 1)) return;
        const double p1 = q[3];
        rp_law(rp_apo2{.parent = {p1}, .atom_alr = {q[8], q[9]}, .point = {q[6], q[7]}}, &m(i, 0), &g(i, 0));
      });
}
