// Bodies of the order-3 outer pass tests (test_recursion_outer.cpp) for the t score model: this unit compiles
// the outer passes of one distrib only.

#include "recursion_outer_common.hpp"

namespace outer_test {

void mpmath_t(const outer_tau_references& ref_tau, const outer_tau_references& ref_w) {
  mpmath_model<only_distrib<held_student>>(ref_tau, ref_w, "t");
}

void differences_t() { differences_model<only_distrib<held_student>>("t"); }

}  // namespace outer_test
