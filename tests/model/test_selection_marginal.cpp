// The marginal criterion as a rule: orthogonal columns, where it has a closed form, by the sum over orthants and by
// Expectation Propagation. The result is the fit at the value chosen.
#include "selection_common.hpp"

using namespace selection_test;

namespace {

lm::fitted_model check_orthogonal(const std::string& problem, const std::string& integral, const std::string& correction,
                                  double bound) {
  CAPTURE(problem);
  const path_reference r(problem, "lasso");
  const lm::fitted_model f =
      lm::fit(penalized_model(lm::named_distrib("gaussian1"), lm::lasso_law({.lambda = lm::candidate_values(r.shuffled())})),
              r.table, by_rule(lm::marginal_criterion_rule()));
  check_path(f, r, "mu, penalized(X), lambda", bound);
  const lm::result_table& t = f.selection_table();
  std::size_t best = 0;
  for (std::size_t i = 0; i < t.row_count(); ++i) {
    CAPTURE(i);
    check_close("criterion", t.numbers("marginal_criterion")[i], r.at(i, "criterion"), bound);
    CHECK(t.numbers("rule_value")[i] == t.numbers("marginal_criterion")[i]);
    CHECK(std::isnan(t.numbers("rule_standard_error")[i]));
    CHECK(t.text("kink_integral")[i] == integral);
    CHECK(t.text("kink_correction")[i] == correction);
    if (r.at(i, "criterion") < r.at(best, "criterion")) best = i;
  }
  CHECK(chosen_row(f) == best);
  CHECK(f.selection()->fits == 9);
  check_close("log sigma", std::log(constant(f, "sigma")), r.at(best, "log_sigma"), bound);
  return f;
}

}  // namespace

TEST_CASE("selection: the marginal criterion of a lasso on three columns, by the sum over orthants" *
          doctest::test_suite("slow")) {
  check_orthogonal("orthogonal_3", "orthant_sum", "cubic", 5e-7);
}

TEST_CASE("selection: the marginal criterion of a lasso on ten columns, by expectation propagation") {
  const lm::fitted_model f = check_orthogonal("orthogonal_10", "expectation_propagation", "none", 5e-7);

  // the result is what fit() gives with that value held, from its own start
  const path_reference r("orthogonal_10", "lasso");
  const double lambda = r.strengths[chosen_row(f)];
  lm::fit_options o;
  o.inner_tolerance = o.outer_tolerance = 1e-12;
  const lm::fitted_model alone =
      lm::fit(penalized_model(lm::named_distrib("gaussian1"), lm::lasso_law({.lambda = lm::hold_value(lambda)})), r.table, o);
  CHECK(!alone.selection());
  CHECK(alone.selection_table().row_count() == 0);
  const numbers a = own_coefficients(f, r.p), b = own_coefficients(alone, r.p), path = path_coefficients(f, chosen_row(f));
  for (std::size_t j = 0; j < a.size(); ++j) {
    check_close("coefficient of the fit chosen", a[j], b[j], 1e-7);
    check_close("coefficient of its candidate", a[j], path[j], 1e-9);
  }
  check_close("criterion of the fit chosen", f.criterion().value, alone.criterion().value, 1e-10);
  check_close("standard error", constant(f, "sigma", "standard_error"), constant(alone, "sigma", "standard_error"), 1e-6);
  const lm::result_table& h = f.hyper_table();
  REQUIRE(h.row_count() == 1);
  CHECK(h.text("state")[0] == "chosen");
  CHECK(h.numbers("estimate")[0] == lambda);
  CHECK(std::isnan(h.numbers("standard_error")[0]));
  // a chosen value is no start: a fit that estimates or holds it would refuse the row
  CHECK(std::ranges::none_of(lm::start_from(f), [](const lm::start_value& v) { return v.label == "lambda"; }));
}

TEST_CASE("selection: the marginal criterion with nothing else to estimate") {
  const path_reference r("orthogonal_known", "lasso");
  const lm::fitted_model f = lm::fit(penalized_model(lm::named_distrib("gaussian1").hold("sigma", 1.0),
                                                     lm::lasso_law({.lambda = lm::candidate_values(r.shuffled())})),
                                     r.table, by_rule(lm::marginal_criterion_rule()));
  check_path(f, r, "mu, penalized(X), lambda", 5e-7);
  const numbers& criterion = f.selection_table().numbers("marginal_criterion");
  std::size_t best = 0;
  for (std::size_t i = 0; i < criterion.size(); ++i) {
    CAPTURE(i);
    check_close("criterion", criterion[i], r.at(i, "criterion"), 5e-7);
    if (r.at(i, "criterion") < r.at(best, "criterion")) best = i;
  }
  CHECK(chosen_row(f) == best);
  CHECK(f.selection()->fits == 9);
  CHECK(f.criterion().kind == lm::criterion_kind::laplace_marginal);
  check_close("criterion of the fit chosen", f.criterion().value, r.at(best, "criterion"), 5e-7);
  CHECK(f.certificate().state == lm::certificate_state::converged);
  CHECK(f.certificate().reason == "The search over the coefficients converged, and the criterion has nothing else to search.");
  check_close("standard error", coefficient(f, "mu", "intercept", "standard_error"), 1.0 / std::sqrt(r.n), 1e-9);
  CHECK(error_of([&] { (void)f.criterion_covariance(); }).code() == code::not_applicable);
}
