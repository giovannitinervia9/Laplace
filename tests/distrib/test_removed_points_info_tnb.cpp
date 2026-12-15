// Device kernel for truncated negbin2 in test_removed_points_info.cpp.
#include "removed_points_info_common.hpp"

void rp_launch_tnb(const rp_view& par, const rp_view& m, const rp_view& g) {
  Kokkos::parallel_for(
      "removed_points_info_tnb", int(par.extent(0)), KOKKOS_LAMBDA(const int i) {
        const double* q = &par(i, 0);
        const int wrapper = int(q[0]), parent = int(q[1]);
        if (!(wrapper == 0 && parent != 0)) return;
        const double p1 = q[3], p2 = q[4], L = q[5];
        rp_law(rp_tnb{.parent = {p1, p2}, .lower = L, .upper = ld::distrib_infinity}, &m(i, 0), &g(i, 0));
      });
}
