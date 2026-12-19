// Bodies of the order-4 outer pass tests (test_recursion_outer4.cpp) for the poisson score model: this unit
// compiles the outer passes of one distrib only.

#include "recursion_outer4_common.hpp"

namespace outer4_test {

void mpmath_poisson(const outer4_references& refs) { mpmath_model<only_distrib<ld::poisson_distrib>>(refs, "poisson"); }

void differences_poisson() { differences_model<only_distrib<ld::poisson_distrib>>("poisson"); }

}  // namespace outer4_test
