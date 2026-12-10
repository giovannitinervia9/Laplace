// The expected information of negbin2 truncated to [L, inf) with L > 64: the member's closed route removes at
// most 64 points, so it falls back at run time to the generic sum over the support; against mpmath from the
// definition (atom_window_info_common.hpp). Set LAPLACE_PRINT_ERRORS=1 to print the worst errors.
#include "atom_window_info_common.hpp"

#include <laplace/distrib/negbin2.hpp>
#include <laplace/distrib/truncated.hpp>

using awi_nb2_trunc_law = laplace::distrib::truncated_distrib<laplace::distrib::negbin2_distrib>;

struct awi_nb2_trunc {
  static LAPLACE_HD awi_nb2_trunc_law make(const double* q) {
    return {.parent = {q[0], q[1]}, .lower = q[3], .upper = laplace::distrib::distrib_infinity};
  }
};

TEST_CASE("distrib negbin2 truncated beyond 64 points: expected information against mpmath") {
  // Bounds: E, orders 0-2, about 1.5 times the worse of gcc and CUDA
  // (gcc 22, 5.62, 11.9, 13.5; CUDA 22, 6.42, 12.5, 13.5).
  // Orders 3 and 4 are in the benchmark distrib_atom_window_grid: at order 4, two of the three units took
  // more than 5 minutes of CUDA compilation each.
  const double bound[4] = {33, 9.7, 19, 21};
  awi::check_law<awi_nb2_trunc, 2>("nb2_trunc", 4, bound);
}
