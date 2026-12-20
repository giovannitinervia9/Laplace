// Device kernel of order 4, the law's own member (the generic sum in _k4g), for truncated negbin2 in test_removed_points_info.cpp.
#include "removed_points_info_common.hpp"

void rp_launch_tnb_k4(const rp_view& par, const rp_view& m, const rp_view& g) {
  Kokkos::parallel_for(
      "removed_points_info_tnb_k4", int(par.extent(0)), KOKKOS_LAMBDA(const int i) {
        const double* q = &par(i, 0);
        const int wrapper = int(q[0]), parent = int(q[1]);
        if (!(wrapper == 0 && parent != 0)) return;
        const double p1 = q[3], p2 = q[4], L = q[5];
        rp_law_orders<4, 4, true, false>(rp_tnb{.parent = {p1, p2}, .lower = L, .upper = ld::distrib_infinity}, &m(i, 0), &g(i, 0));
      });
}
