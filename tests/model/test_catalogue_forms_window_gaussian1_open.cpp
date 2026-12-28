// The windowed form of gaussian1 without a window against the law itself.
#include "catalogue_form_window.hpp"

#include <laplace/distrib/gaussian1.hpp>

namespace {
using namespace catalogue_form_test;
using D = ld::gaussian1_distrib;
}  // namespace

TEST_CASE("compiled forms: gaussian1 without a window equals the law itself") {
  const small_model a = bounded_response(gaussian_model(), 0.25, 4.0);
  compare_laws<le::distrib_list<D>>(
      list_case(D{}, a), catalogue_case(lm::named_distrib("gaussian1"), {.windowed = true}, in_window(a, {})));
}
