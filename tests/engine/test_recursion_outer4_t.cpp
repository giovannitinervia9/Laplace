// Bodies of the order-4 outer pass tests (test_recursion_outer4.cpp) for the t score model: this unit
// compiles the outer passes of one distrib only.

#include "recursion_outer4_common.hpp"

namespace outer4_test {

void mpmath_t(const outer4_references& refs) { mpmath_model<only_distrib<held_student>>(refs, "t"); }

void differences_t() { differences_model<only_distrib<held_student>>("t"); }

void differences_t_group() {
  std::vector<double> truth;
  const le::row_model_spec s = gas_simulated_spec(6, 40, true, 24, &truth);
  const le::row_model m = le::build_row_model(s, 2, 16);
  const std::vector<double> x = perturbed_point(truth);
  check_order4_differences<recursive_distribs>(std::string("t_group"), std::string("0"), m, x);
}

}  // namespace outer4_test
