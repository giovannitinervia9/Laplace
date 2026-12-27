// The kernel of log P(W) of negbin2, for the test cases of
// test_censored_negbin2.cpp and test_censored_truncated_negbin2.cpp (censored_reference.hpp).
#include <laplace/distrib/censored.hpp>
#include <laplace/distrib/negbin2.hpp>
#include <laplace/distrib/unit_truncated.hpp>

#include "censored_reference.hpp"

namespace ld = laplace::distrib;

LAPLACE_TEST_CENSORED_WINDOW(, ld::negbin2_distrib)
