// The outer route tests of test_recursion_outer_route.cpp for the poisson score models.

#include "recursion_outer_route_common.hpp"

namespace outer_route_test {

void scratch_equals_stack_poisson(const std::string& label, const le::row_model& m, const std::vector<double>& truth) {
  check_scratch_equals_stack<only_distrib<ld::poisson_distrib>>(label, m, truth);
}

void route_differences_poisson(const std::string& label, const le::row_model& m, const std::vector<double>& x, int A,
                               bool check_tau_fd) {
  check_order4_route_differences<only_distrib<ld::poisson_distrib>>(label, m, x, A, check_tau_fd);
}

}  // namespace outer_route_test
