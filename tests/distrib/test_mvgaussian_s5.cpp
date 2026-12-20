// The case kernel of test_mvgaussian.cpp for structure 5 (mvgaussian_common.hpp).
#include "mvgaussian_common.hpp"

template void mvgaussian_test::evaluate_structure<5>(const mvgaussian_test::DeviceCases& dc, Kokkos::View<double* [mvgaussian_test::max_out]> val, Kokkos::View<double* [mvgaussian_test::max_out]> fd, double sign, bool swap, bool table);
