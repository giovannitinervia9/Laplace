// The expected information of atom_mixture over negbin2 with an adjusted atom then an inflated one, which
// declares no member, so the library takes the generic sum over the support, against mpmath from the
// definition (atom_window_info_common.hpp). Set LAPLACE_PRINT_ERRORS=1 to print the worst errors.
#include "atom_window_info_common.hpp"

#include <laplace/distrib/atom_mixture.hpp>
#include <laplace/distrib/negbin2.hpp>

using awi_nb2_ai_law = laplace::distrib::atom_mixture_distrib<laplace::distrib::negbin2_distrib,
                                                              laplace::distrib::atom_mode::adjusted,
                                                              laplace::distrib::atom_mode::inflated>;
template <class W>
concept awi_has_info_member = requires(const W w) { w.expected_info(); };
static_assert(!awi_has_info_member<awi_nb2_ai_law>);

struct awi_nb2_ai {
  static LAPLACE_HD awi_nb2_ai_law make(const double* q) {
    return {.parent = {q[0], q[1]}, .atom_alr = {q[6], q[7]}, .point = {q[4], q[5]}};
  }
};

TEST_CASE("distrib atom_mixture over negbin2, adjusted and inflated atoms: expected information against mpmath") {
  // Bounds: E, orders 0-2, about 1.5 times the worse of gcc and CUDA
  // (gcc 2.5, 2.81, 3.4, 9.18; CUDA 3, 2.81, 2.98, 9.18).
  // Orders 3 and 4 are in the benchmark distrib_atom_window_grid: at order 4, two of the three units took
  // more than 5 minutes of CUDA compilation each.
  const double bound[4] = {4.5, 4.3, 5.1, 14};
  awi::check_law<awi_nb2_ai, 2>("nb2_ai", 4, bound);
}
