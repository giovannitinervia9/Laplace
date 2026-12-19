// Bodies of the order-3 outer pass tests (test_recursion_outer.cpp) for the gamma score model: this unit compiles
// the outer passes of one distrib only.

#include "recursion_outer_common.hpp"

namespace outer_test {

void mpmath_gamma(const outer_tau_references& ref_tau, const outer_tau_references& ref_w) {
  mpmath_model<only_distrib<ld::gamma1_distrib>>(ref_tau, ref_w, "gamma");
}

void differences_gamma() { differences_model<only_distrib<ld::gamma1_distrib>>("gamma"); }

}  // namespace outer_test
