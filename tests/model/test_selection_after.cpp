// What follows a fit with a value chosen among candidates: the model computed again has that value.
#include "selection_common.hpp"

#include <laplace/model/profile.hpp>

using namespace selection_test;

TEST_CASE("selection: a profile holds the value chosen") {
  const path_reference r("orthogonal_10", "lasso");
  const auto fit_with = [&](lm::hyper_setting lambda, lm::fit_options o) {
    return lm::fit(penalized_model(lm::named_distrib("gaussian1"), lm::lasso_law({.lambda = std::move(lambda)})), r.table, o);
  };
  const lm::fitted_model f = fit_with(lm::candidate_values(r.shuffled()), by_rule(lm::marginal_criterion_rule()));
  REQUIRE(chosen_row(f) != 0);  // the strongest candidate is where the model is first prepared
  lm::fit_options held;
  held.inner_tolerance = held.outer_tolerance = 1e-12;
  const lm::fitted_model alone = fit_with(lm::hold_value(r.strengths[chosen_row(f)]), held);

  const lm::fitted_profile p = lm::profile(f, r.table, {"sigma"}, {.points = 0});
  const lm::fitted_profile q = lm::profile(alone, r.table, {"sigma"}, {.points = 0});
  for (const char* state : {"lower_state", "upper_state"}) {
    CHECK(p.interval.text(state)[0] == "found");
    CHECK(q.interval.text(state)[0] == "found");
  }
  for (const char* column : {"estimate", "lower", "upper"})
    check_close(std::string("interval, ") + column, p.interval.numbers(column)[0], q.interval.numbers(column)[0], 1e-6);

  const lm::result_table a = f.degrees_of_freedom_table(), b = alone.degrees_of_freedom_table();
  REQUIRE(a.row_count() == b.row_count());
  for (std::size_t i = 0; i < a.row_count(); ++i)
    check_close("degrees of freedom", a.numbers("degrees_of_freedom")[i], b.numbers("degrees_of_freedom")[i], 1e-6);
}
