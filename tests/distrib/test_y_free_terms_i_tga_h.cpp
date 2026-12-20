// The expected-information kernel of test_y_free_terms.cpp for tga, hessian form (y_free_terms_common.hpp).
#include "y_free_terms_common.hpp"

template void y_free_terms_test::info_launch<y_free_terms_test::tga, 1>(const y_free_terms_test::tga&,
                                                                          const Kokkos::View<double[6]>&);
