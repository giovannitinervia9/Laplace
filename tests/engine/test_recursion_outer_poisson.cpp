// Bodies of the order-3 outer pass tests (test_recursion_outer.cpp) for the poisson score model: this unit compiles
// the outer passes of one distrib only.

#include "recursion_outer_common.hpp"

namespace outer_test {

void mpmath_poisson(const outer_tau_references& ref_tau, const outer_tau_references& ref_w) {
  mpmath_model<only_distrib<ld::poisson_distrib>>(ref_tau, ref_w, "poisson");
}

void differences_poisson() { differences_model<only_distrib<ld::poisson_distrib>>("poisson"); }

}  // namespace outer_test
