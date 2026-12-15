// Device kernels for poisson with one inflated atom in test_generic_cdf_atoms.cpp.
#include "generic_cdf_atoms_common.hpp"

struct cdf_atoms_law_po_infl {
  using W = ld::atom_mixture_distrib<ld::poisson_distrib, ld::atom_mode::inflated>;
  LAPLACE_HD static W law(int parent, double c, double u, double, double) {
    return W{.parent = ld::poisson_distrib{parent == 2 ? 30.0 : 1000.0}, .atom_alr = {u}, .point = {c}};
  }
  LAPLACE_HD static bool matches(int parent, int mode) { return (parent == 2 || parent == 3) && mode != 0; }
  LAPLACE_HD static void cdf(int parent, double c, double u, double c2, double u2, double y, int order, int side,
                             double* out) {
    cdf_atom_law(law(parent, c, u, c2, u2), y, order, side, out);
  }
  LAPLACE_HD static double quantile(int parent, double c, double u, double c2, double u2, double p) {
    return ld::distrib_quantile(law(parent, c, u, c2, u2), p);
  }
};

void cdf_atoms_launch_po_infl(const std::vector<double>& par, std::vector<double>& out, bool on_host) {
  if (on_host) cdf_atoms_launch_in_space<Kokkos::DefaultHostExecutionSpace, cdf_atoms_law_po_infl>(par, out);
  else cdf_atoms_launch_in_space<Kokkos::DefaultExecutionSpace, cdf_atoms_law_po_infl>(par, out);
}

void quantile_atoms_launch_po_infl(const std::vector<double>& par, std::vector<double>& out) {
  quantile_atoms_launch<cdf_atoms_law_po_infl>(par, out);
}
