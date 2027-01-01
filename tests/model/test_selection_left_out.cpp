// Certificate events for candidates left out of the choice: none when every candidate is kept, and one event with their
// count when some cannot be compared.
#include <laplace/model/save_fit.hpp>

#include <chrono>
#include <filesystem>
#include <string>

#include "selection_common.hpp"

using namespace selection_test;

namespace {

const lm::certificate_event* left_out_event(const lm::fitted_model& f) {
  const lm::certificate_event* found = nullptr;
  int count = 0;
  for (const lm::certificate_event& e : f.certificate().events)
    if (e.kind == lm::certificate_event_kind::points_left_out) {
      found = &e;
      ++count;
    }
  CHECK(count <= 1);
  return found;
}

}  // namespace

TEST_CASE("selection left out: no event when every candidate is kept") {
  const path_reference r("orthogonal_10", "lasso");
  const lm::model_description m =
      penalized_model(lm::named_distrib("gaussian1"), lm::lasso_law({.lambda = lm::candidate_values(r.strengths)}));
  for (const lm::selection_rule& rule :
       {lm::marginal_criterion_rule(), lm::information_criterion("conditional_bic"), lm::cross_validation({.folds = 2})}) {
    const lm::fitted_model f = lm::fit(m, r.table, by_rule(rule));
    CHECK(left_out_event(f) == nullptr);
  }
}

TEST_CASE("selection left out: candidates left out add one event and the certificate is that of the chosen row") {
  const path_reference counts("poisson", "lasso");
  const lm::model_description m = penalized_model(
      lm::named_distrib("poisson"), lm::lasso_law({.lambda = lm::candidate_values({1e6, 0.6, 0.5})}));
  bool left_out_all_but_one = false;
  for (const int budget : {1, 2, 3, 4}) {
    CAPTURE(budget);
    lm::fit_options o = by_rule(lm::information_criterion("conditional_bic"));
    o.iteration_budget = budget;
    std::optional<lm::fitted_model> fit_result;
    try {
      fit_result.emplace(lm::fit(m, counts.table, o));
    } catch (const lm::model_error&) {
      MESSAGE("budget " << budget << ": model_error");
      continue;
    }
    const lm::fitted_model& f = *fit_result;
    const lm::result_table& t = f.selection_table();
    REQUIRE(t.row_count() == 3);
    long expected = 0;
    for (const double s : t.numbers("rule_value"))
      if (!std::isfinite(s)) ++expected;
    MESSAGE("budget " << budget << ": left out = " << expected);
    const lm::certificate_event* e = left_out_event(f);
    if (expected == 0) {
      CHECK(e == nullptr);
    } else {
      REQUIRE(e != nullptr);
      CHECK(e->name == "points_left_out");
      CHECK(e->count == expected);
      const std::string prefix = std::to_string(expected) + " of the 3 candidates ";
      CHECK(e->text.starts_with(prefix));
      const auto ticks = std::chrono::steady_clock::now().time_since_epoch().count();
      const auto file = std::filesystem::temp_directory_path() / ("laplace_selection_left_out_" + std::to_string(ticks));
      lm::save_fitted_model(f, file);
      const lm::fitted_model again = lm::load_fitted_model(file);
      std::filesystem::remove(file);
      const lm::certificate_event* read = left_out_event(again);
      REQUIRE(read != nullptr);
      CHECK(read->text == e->text);
    }
    if (expected == 2) left_out_all_but_one = true;
    const std::size_t row = chosen_row(f);
    if (t.text("state")[row] == "converged") CHECK(f.certificate().state == lm::certificate_state::converged);
  }
  REQUIRE(left_out_all_but_one);
}
