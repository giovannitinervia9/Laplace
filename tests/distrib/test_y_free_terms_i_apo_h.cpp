// The expected-information kernel of test_y_free_terms.cpp for apo, hessian form (y_free_terms_common.hpp).
#include "y_free_terms_common.hpp"

template void y_free_terms_test::info_launch<y_free_terms_test::apo, 1>(const y_free_terms_test::apo&,
                                                                          const Kokkos::View<double[6]>&);
