// The overload kernel of test_y_free_terms.cpp for mpo (y_free_terms_common.hpp).
#include "y_free_terms_common.hpp"

template void y_free_terms_test::check_overloads<y_free_terms_test::mpo>(const y_free_terms_test::mpo&,
    const double (&)[y_free_terms_test::n_y], const double (&)[5], const char*);
