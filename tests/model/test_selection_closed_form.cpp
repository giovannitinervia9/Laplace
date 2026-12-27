// The path of a penalized likelihood where every fit is known: orthogonal columns with a known standard deviation, for the
// lasso, SCAD and MCP; and a Poisson response with the scores of a cross-validation.
#include "selection_common.hpp"

using namespace selection_test;

namespace {

const std::string strength = "mu, penalized(X), lambda";

lm::fit_options by_parts(lm::cross_validation_options o) {
  lm::fit_options f = by_rule(lm::cross_validation(std::move(o)));
  f.outer_tolerance.reset();
  return f;
}

void check_known(const std::string& name, const lm::distrib_description& law, double bound) {
  const path_reference r("orthogonal_known", name);
  const lm::fitted_model f = lm::fit(penalized_model(lm::named_distrib("gaussian1").hold("sigma", 1.0), law), r.table,
                                     by_parts({.folds = 2}));
  CAPTURE(name);
  check_path(f, r, strength, bound);
  CHECK(std::ranges::all_of(f.selection_table().numbers("marginal_criterion"), [](double v) { return std::isnan(v); }));
}

}  // namespace

TEST_CASE("selection path: orthogonal columns, lasso, scad and mcp") {
  const auto rates = [](const char* law) { return lm::candidate_values(path_reference("orthogonal_known", law).shuffled()); };
  check_known("lasso", lm::lasso_law({.lambda = rates("lasso")}), 1e-9);
  check_known("scad", lm::scad_law({.lambda = rates("scad"), .a = lm::hold_value(3.7)}), 1e-9);
  check_known("mcp", lm::mcp_law({.lambda = rates("mcp"), .gamma = lm::hold_value(3.0)}), 1e-9);
}

TEST_CASE("selection path: a poisson response, and the score of every part left out") {
  const path_reference r("poisson", "lasso");
  const lm::model_description m =
      penalized_model(lm::named_distrib("poisson"), lm::lasso_law({.lambda = lm::candidate_values(r.shuffled())}));
  const lm::fitted_model f = lm::fit(m, r.table, by_parts({.folds = 3, .by = "part"}));
  check_path(f, r, strength, 5e-7);
  const lm::result_table& t = f.selection_table();
  std::size_t best = 0;
  numbers sums, errors;
  for (std::size_t i = 0; i < 8; ++i) {
    double sum = 0.0, squares = 0.0;
    for (int k = 0; k < 3; ++k) sum += r.at(i, "score", k);
    for (int k = 0; k < 3; ++k) squares += std::pow(r.at(i, "score", k) - sum / 3.0, 2);
    sums.push_back(sum), errors.push_back(std::sqrt(3.0 * squares / 2.0));
    check_close("score", t.numbers("rule_value")[i], sum, 5e-7);
    check_close("standard error of the score", t.numbers("rule_standard_error")[i], errors.back(), 2e-6);
    if (sum < sums[best]) best = i;
  }
  CHECK(chosen_row(f) == best);
  CHECK(t.numbers("chosen")[best] == 1.0);
  // the fit chosen is that of all the rows, and not of those that the last part left
  const numbers chosen = own_coefficients(f, r.p);
  for (int j = 0; j < r.p; ++j)
    check_close("coefficient of the fit chosen", chosen[static_cast<std::size_t>(j)], r.at(best, "coefficient", j), 5e-7);
  CHECK(f.selection()->fits == 8 * 4 + 1);
  CHECK(f.plan().fit_count == 8 * 4 + 1);
  CHECK(f.selection()->at_end_of_grid == (best == 0 || best == 7));

  // the strongest value whose score is within one standard error of the smallest
  std::size_t strongest = 0;
  while (sums[strongest] > sums[best] + errors[best]) ++strongest;
  const lm::fitted_model g = lm::fit(m, r.table, by_parts({.folds = 3, .by = "part", .one_standard_error = true}));
  CHECK(chosen_row(g) == strongest);
}
