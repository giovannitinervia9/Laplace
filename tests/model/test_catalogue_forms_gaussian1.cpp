// gaussian1 in the plain form of the catalogue against its list.
#include "catalogue_form_common.hpp"

#include <laplace/distrib/gaussian1.hpp>

namespace {
using namespace catalogue_form_test;
using D = ld::gaussian1_distrib;
}  // namespace

TEST_CASE("compiled forms: gaussian1, plain") {
  check_plain<D>("gaussian1", gaussian_model());
}
