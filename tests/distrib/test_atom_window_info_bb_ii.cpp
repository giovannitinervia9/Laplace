// The expected information of atom_mixture over betabinom with two inflated atoms, which the member
// computes in closed form from the parent's own information (inflated_info_closed), against mpmath from
// the definition (atom_window_info_common.hpp). Set LAPLACE_PRINT_ERRORS=1 to print the worst errors.
#include "atom_window_info_common.hpp"

#include <laplace/distrib/atom_mixture.hpp>
#include <laplace/distrib/betabinom.hpp>

using awi_bb_ii_law = laplace::distrib::atom_mixture_distrib<laplace::distrib::betabinom_distrib,
                                                             laplace::distrib::atom_mode::inflated,
                                                             laplace::distrib::atom_mode::inflated>;
static_assert(awi_bb_ii_law::inflated_info_closed);

struct awi_bb_ii {
  static LAPLACE_HD awi_bb_ii_law make(const double* q) {
    return {.parent = {q[0], q[1], q[2]}, .atom_alr = {q[6], q[7]}, .point = {q[4], q[5]}};
  }
};

TEST_CASE("distrib atom_mixture over betabinom, two inflated atoms: expected information against mpmath") {
  // Bounds: E, orders 0-2, about 1.5 times the worse of gcc and CUDA
  // (gcc 1.61, 1.05, 2.13, 2.69; CUDA 1.61, 1.05, 1.93, 1.79).
  // Orders 3 and 4 are in the benchmark distrib_atom_window_grid: at order 4, two of the three units took
  // more than 5 minutes of CUDA compilation each.
  const double bound[4] = {2.5, 1.6, 3.2, 4.1};
  awi::check_law<awi_bb_ii, 2>("bb_ii", 5, bound);
}
