// The expected-information kernel of test_y_free_terms.cpp for mpo, hessian form (y_free_terms_common.hpp).
#include "y_free_terms_common.hpp"

template void y_free_terms_test::info_launch<y_free_terms_test::mpo, 1>(const y_free_terms_test::mpo&,
                                                                          const Kokkos::View<double[6]>&);
