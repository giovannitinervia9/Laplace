// The windowed form of gaussian1 against its list, and in the place of two other forms: the law itself and its truncation.
#include "catalogue_form_common.hpp"

#include <laplace/distrib/censored.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/truncated.hpp>
#include <laplace/distrib/unit_truncated.hpp>

namespace {
using namespace catalogue_form_test;
using D = ld::gaussian1_distrib;
using windowed = ld::censored_distrib<ld::unit_truncated_distrib<D>>;


// values within the bounds of the truncation, above 0.2 and up to 4
small_model bounded_model() {
  small_model a = gaussian_model();
  for (double& y : a.spec.y) y = std::min(std::max(y, 0.25), 4.0);
  return a;
}

// the model with the columns of an exact response under the window w
small_model in_window(small_model a, const lm::constant_window& w) {
  write_window(a.spec, w);
  return a;
}
}  // namespace

TEST_CASE("compiled forms: gaussian1 in a window per row, some rows censored") {
  small_model a = in_window(bounded_model(), lm::truncation_window({.above = 0.2, .to = 4.0}));
  for (std::size_t i = 0; i < a.spec.y.size(); i += 5) a.spec.data_column[2][i] = a.spec.data_column[1][i];  // above y
  compare_form<le::distrib_list<windowed>>(list_case(ld::censored(ld::unit_truncated(D{})), a),
                                           catalogue_case(lm::named_distrib("gaussian1"), {.windowed = true}, a));
}

TEST_CASE("compiled forms: gaussian1 without a window equals the law itself") {
  const small_model a = bounded_model();
  compare_laws<le::distrib_list<D>>(
      list_case(D{}, a), catalogue_case(lm::named_distrib("gaussian1"), {.windowed = true}, in_window(a, {})));
}

TEST_CASE("compiled forms: gaussian1 with constant bounds is served by its windowed form") {
  const lm::distrib_description law = lm::named_distrib("gaussian1").truncated({.above = 0.2, .to = 4.0});
  const lm::compiled_form_choice choice = lm::find_compiled_form(law);
  REQUIRE(choice.window);
  CHECK(lm::form_text(choice.form.form) == "windowed");
  CHECK(choice.cost == "the form `windowed` in place of `truncated` has no expected information and is slower");
  const small_model a = bounded_model();
  compare_laws<le::distrib_list<ld::truncated_distrib<D>>>(list_case(ld::truncated(D{0.0, 1.0}, 0.2, 4.0, true), a),
                                                           catalogue_case(law, {}, in_window(a, *choice.window)));
}
