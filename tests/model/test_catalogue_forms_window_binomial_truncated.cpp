// The windowed form of binomial, whose number of trials is a data field before the window, in the place of its truncation.
#include "catalogue_form_window.hpp"

#include <laplace/distrib/binomial.hpp>
#include <laplace/distrib/truncated.hpp>

namespace {
using namespace catalogue_form_test;
using D = ld::binomial_distrib;

// a logit of the mean; 6 trials per row, read by the law from the first data column
small_model share_model() {
  small_model a = log_mean_model(200, 10, 41, [&](auto& r, double mu) {
    double y = 0.0;
    for (int t = 0; t < 6; ++t) y += r.unif() < mu / (1.0 + mu);
    return y;
  });
  a.spec.nodes[0].link = laplace::bijector::scalar_bijector{laplace::bijector::scalar_bijector_map::logit};
  a.spec.data_column = {std::vector<double>(200, 6.0)}, a.spec.distrib_data = {0};
  return a;
}
}  // namespace

TEST_CASE("compiled forms: binomial with constant bounds is served by its windowed form") {
  const lm::distrib_description law = lm::named_distrib("binomial").truncated({.from = 1.0, .below = 6.0});
  const lm::compiled_form_choice choice = lm::find_compiled_form(law);
  REQUIRE(choice.window);
  CHECK(lm::form_text(choice.form.form) == "windowed");
  CHECK(choice.cost == "the form `windowed` in place of `truncated` has no expected information and is slower");
  const small_model a = bounded_response(share_model(), 1.0, 5.0);
  compare_laws<le::distrib_list<ld::truncated_distrib<D>>>(list_case(ld::truncated(D{0.5, 6.0}, 1.0, 5.0), a),
                                                           catalogue_case(law, {}, in_window(a, *choice.window)));
}
