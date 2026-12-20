// Host-space kernel, orders 5 and 6, for the law of test_generic_cdf_atoms_bb_infl.cpp (the same law struct).
#include "generic_cdf_atoms_common.hpp"

struct cdf_atoms_law_bb_infl {
  using W = ld::atom_mixture_distrib<ld::betabinom_distrib, ld::atom_mode::inflated>;
  LAPLACE_HD static W law(int, double c, double u, double, double) {
    return W{.parent = ld::betabinom_distrib{0.3, 0.01, 1000.0}, .atom_alr = {u}, .point = {c}};
  }
  LAPLACE_HD static bool matches(int parent, int mode) { return parent == 0 && mode != 0; }
  LAPLACE_HD static void cdf(int parent, double c, double u, double c2, double u2, double y, int order, int side,
                             double* out) {
    cdf_atom_law(law(parent, c, u, c2, u2), y, order, side, out);
  }
  LAPLACE_HD static double quantile(int parent, double c, double u, double c2, double u2, double p) {
    return ld::distrib_quantile(law(parent, c, u, c2, u2), p);
  }
};

void cdf_atoms_launch_bb_infl_host56(const std::vector<double>& par, std::vector<double>& out) {
  cdf_atoms_launch_in_space<Kokkos::DefaultHostExecutionSpace, cdf_atoms_law_bb_infl, 5, cdf_atoms_order>(par, out);
}
