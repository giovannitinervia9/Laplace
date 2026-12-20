// The case kernel of test_mvpowerexp.cpp for structure 3 (mvpowerexp_common.hpp).
#include "mvpowerexp_common.hpp"

template void mvpowerexp_test::evaluate_structure<3>(const mvpowerexp_test::DeviceCases& dc, Kokkos::View<double* [mvpowerexp_test::max_out]> val, double theta_sign, bool swap, bool table);
