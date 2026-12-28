// The windowed form of poisson in the place of its truncation, against the truncation.
#include "catalogue_form_window.hpp"

#include <laplace/distrib/poisson.hpp>
#include <laplace/distrib/truncated.hpp>

namespace {
using namespace catalogue_form_test;
using D = ld::poisson_distrib;
}  // namespace

TEST_CASE("compiled forms: poisson with constant bounds is served by its windowed form") {
  const lm::distrib_description law = lm::named_distrib("poisson").truncated({.from = 1.0, .below = 7.0});
  const lm::compiled_form_choice choice = lm::find_compiled_form(law);
  REQUIRE(choice.window);
  CHECK(lm::form_text(choice.form.form) == "windowed");
  CHECK(choice.cost == "the form `windowed` in place of `truncated` has no expected information and is slower");
  const small_model a = bounded_response(log_mean_model(200, 10, 43, poisson_draw), 1.0, 6.0);
  compare_laws<le::distrib_list<ld::truncated_distrib<D>>>(list_case(ld::truncated(D{1.0}, 1.0, 6.0), a),
                                                           catalogue_case(law, {}, in_window(a, *choice.window)));
}
