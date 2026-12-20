// The case kernel of test_mvstudent_t.cpp for structure 0 (mvstudent_t_common.hpp).
#include "mvstudent_t_common.hpp"

template void mvstudent_t_test::evaluate_structure<0>(const mvstudent_t_test::DeviceCases& dc, Kokkos::View<double* [mvstudent_t_test::max_out]> val, double theta_sign, bool swap, bool table);
