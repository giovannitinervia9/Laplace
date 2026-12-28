// The windowed form of poisson against its list.
#include "catalogue_form_window.hpp"

#include <laplace/distrib/censored.hpp>
#include <laplace/distrib/poisson.hpp>
#include <laplace/distrib/unit_truncated.hpp>

namespace {
using namespace catalogue_form_test;
using D = ld::poisson_distrib;
using windowed = ld::censored_distrib<ld::unit_truncated_distrib<D>>;
}  // namespace

TEST_CASE("compiled forms: poisson in a window per row, some rows censored") {
  small_model a = in_window(bounded_response(log_mean_model(200, 10, 43, poisson_draw), 1.0, 6.0), lm::truncation_window({.from = 1.0, .below = 7.0}));
  for (std::size_t i = 0; i < a.spec.y.size(); i += 5) a.spec.data_column[2][i] = a.spec.data_column[1][i];  // above y
  compare_form<le::distrib_list<windowed>>(list_case(ld::censored(ld::unit_truncated(D{})), a),
                                           catalogue_case(lm::named_distrib("poisson"), {.windowed = true}, a));
}
