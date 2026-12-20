// Device kernel of orders 0 to 2 for truncated negbin2 in test_removed_points_info.cpp (orders 3 and 4 in _k3, _k4).
#include "removed_points_info_common.hpp"

void rp_launch_tnb(const rp_view& par, const rp_view& m, const rp_view& g) {
  Kokkos::parallel_for(
      "removed_points_info_tnb", int(par.extent(0)), KOKKOS_LAMBDA(const int i) {
        const double* q = &par(i, 0);
        const int wrapper = int(q[0]), parent = int(q[1]);
        if (!(wrapper == 0 && parent != 0)) return;
        const double p1 = q[3], p2 = q[4], L = q[5];
        rp_law_orders<0, 2>(rp_tnb{.parent = {p1, p2}, .lower = L, .upper = ld::distrib_infinity}, &m(i, 0), &g(i, 0));
      });
  rp_launch_tnb_k3(par, m, g);
  rp_launch_tnb_k4(par, m, g);
  rp_launch_tnb_k4g(par, m, g);
}
