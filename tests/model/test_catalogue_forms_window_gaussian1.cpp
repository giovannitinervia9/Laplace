// The windowed form of gaussian1 against its list.
#include "catalogue_form_window.hpp"

#include <laplace/distrib/censored.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/unit_truncated.hpp>

namespace {
using namespace catalogue_form_test;
using D = ld::gaussian1_distrib;
using windowed = ld::censored_distrib<ld::unit_truncated_distrib<D>>;
}  // namespace

TEST_CASE("compiled forms: gaussian1 in a window per row, some rows censored") {
  small_model a = in_window(bounded_response(gaussian_model(), 0.25, 4.0), lm::truncation_window({.above = 0.2, .to = 4.0}));
  for (std::size_t i = 0; i < a.spec.y.size(); i += 5) a.spec.data_column[2][i] = a.spec.data_column[1][i];  // above y
  compare_form<le::distrib_list<windowed>>(list_case(ld::censored(ld::unit_truncated(D{})), a),
                                           catalogue_case(lm::named_distrib("gaussian1"), {.windowed = true}, a));
}
