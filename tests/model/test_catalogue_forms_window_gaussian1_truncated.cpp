// The windowed form of gaussian1 in the place of its truncation, against the truncation.
#include "catalogue_form_window.hpp"

#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/truncated.hpp>

namespace {
using namespace catalogue_form_test;
using D = ld::gaussian1_distrib;
}  // namespace

TEST_CASE("compiled forms: gaussian1 with constant bounds is served by its windowed form") {
  const lm::distrib_description law = lm::named_distrib("gaussian1").truncated({.above = 0.2, .to = 4.0});
  const lm::compiled_form_choice choice = lm::find_compiled_form(law);
  REQUIRE(choice.window);
  CHECK(lm::form_text(choice.form.form) == "windowed");
  CHECK(choice.cost == "the form `windowed` in place of `truncated` has no expected information and is slower");
  const small_model a = bounded_response(gaussian_model(), 0.25, 4.0);
  compare_laws<le::distrib_list<ld::truncated_distrib<D>>>(list_case(ld::truncated(D{0.0, 1.0}, 0.2, 4.0, true), a),
                                                           catalogue_case(law, {}, in_window(a, *choice.window)));
}
