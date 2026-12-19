// Bodies of the order-4 outer pass tests (test_recursion_outer4.cpp) for the gamma score model: this unit
// compiles the outer passes of one distrib only.

#include "recursion_outer4_common.hpp"

namespace outer4_test {

void mpmath_gamma(const outer4_references& refs) { mpmath_model<only_distrib<ld::gamma1_distrib>>(refs, "gamma"); }

void differences_gamma() { differences_model<only_distrib<ld::gamma1_distrib>>("gamma"); }

}  // namespace outer4_test
