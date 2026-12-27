// What a choice refuses at run time, the end of the candidates, and the progress over the fits.
#include "selection_common.hpp"

#include "../../src/model/selection.hpp"

using namespace selection_test;
namespace ld = laplace::model::detail_fit;

namespace {
bool says(const lm::model_error& e, const std::string& text) {
  CAPTURE(std::string(e.what()));
  const bool found = std::string(e.what()).find(text) != std::string::npos;
  CHECK(found);
  return found;
}
}  // namespace

TEST_CASE("selection refusals: criteria with different integrals or corrections are not compared") {
  lm::planned_options orthants, propagation, uncorrected;
  orthants.kink_integral = uncorrected.kink_integral = lm::kink_integral_kind::orthant_sum;
  orthants.kink_correction = lm::kink_correction_kind::cubic;
  propagation.kink_integral = lm::kink_integral_kind::expectation_propagation;
  propagation.kink_correction = uncorrected.kink_correction = lm::kink_correction_kind::none;
  CHECK_NOTHROW(ld::check_same_integral({{"lambda = 2", orthants}, {"lambda = 1", orthants}}));
  CHECK_NOTHROW(ld::check_same_integral({{"sd = 2", {}}, {"sd = 1", {}}}));
  CHECK_NOTHROW(ld::check_same_integral({}));
  for (const auto& [other, text] : {std::pair(propagation, "the integral `expectation_propagation` with the correction `none`"),
                                    std::pair(uncorrected, "the integral `orthant_sum` with the correction `none`")}) {
    const lm::model_error e =
        error_of([&] { ld::check_same_integral({{"lambda = 3", orthants}, {"lambda = 2", orthants}, {"lambda = 1", other}}); });
    CHECK(e.code() == code::unsupported_combination);
    says(e, "the candidate lambda = 3 used the integral `orthant_sum` with the correction `cubic` and the "
            "candidate lambda = 1 used " +
                std::string(text));
  }
}

TEST_CASE("selection refusals: a shape is no strength, and a fit that does not converge is not chosen") {
  const path_reference r("orthogonal_known", "lasso");
  const lm::distrib_description response = lm::named_distrib("gaussian1").hold("sigma", 1.0);
  const lm::model_error shape = error_of([&] {
    (void)lm::fit(
        penalized_model(response,
                        lm::elastic_net_law({.lambda = lm::hold_value(5.0), .alpha = lm::candidate_values({0.2, 0.8})})),
                  r.table, by_rule(lm::cross_validation({.folds = 2, .one_standard_error = true})));
  });
  CHECK(shape.code() == code::not_applicable);
  says(shape, "`mu, penalized(X), alpha` is not the strength of a penalty");

  const path_reference counts("poisson", "lasso");
  lm::fit_options o = by_rule(lm::cross_validation({.folds = 2}));
  o.iteration_budget = 1;
  const lm::model_error none = error_of([&] {
    (void)lm::fit(penalized_model(lm::named_distrib("poisson"), lm::lasso_law({.lambda = lm::candidate_values({0.5, 0.6})})),
                  counts.table, o);
  });
  CHECK(none.code() == code::not_applicable);
  says(none, "no candidate has a fit that can be compared; the first one, mu, penalized(X), lambda = 0.6: ");
}

TEST_CASE("selection refusals: candidate values beside a break-point term") {
  lm::data_table t;
  t.add_column("y", numbers{1.0, 1.4, 2.9, 0.7, 1.6, 3.5, 1.2, 1.1, 2.4});
  t.add_column("x", numbers{0.0, 1.0, 2.0, 0.0, 1.0, 2.0, 0.0, 1.0, 2.0});
  t.add_factor("id", std::vector<int>{0, 0, 0, 1, 1, 1, 2, 2, 2}, labels{"a", "b", "c"});
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + lm::random_term("id", {"1"}, {.hyper = {{"sd", lm::candidate_values({0.5, 1.0})}}}) +
                      lm::break_point_term("x").position(lm::intercept_term() + lm::random_term("id"));
  const lm::model_error e = error_of([&] { (void)lm::fit(m, t); });
  CHECK(e.code() == code::unsupported_combination);
  says(e, "a hyperparameter has candidate values, and with a break-point term no choice among them is made in this version");
}

TEST_CASE("selection: the end of the candidates is an event, and the progress counts the fits") {
  const path_reference r("orthogonal_10", "lasso");
  const lm::model_description m =
      penalized_model(lm::named_distrib("gaussian1"), lm::lasso_law({.lambda = lm::candidate_values({900.0, 800.0})}));
  std::int64_t last = 0, total = 0;
  bool in_order = true;
  const lm::fitted_model f =
      lm::fit(m, r.table, by_rule(lm::marginal_criterion_rule()), [&](const lm::fit_progress& p) {
        in_order = in_order && p.selection_fit >= last && p.selection_fit <= p.selection_fits;
        last = p.selection_fit, total = p.selection_fits;
        return lm::fit_request::proceed;
      });
  CHECK(in_order);
  CHECK(total == 3);
  CHECK(f.selection()->fits == 3);
  // so strong a penalty is worse the stronger it is: the prior puts the coefficients much closer to zero than they are
  CHECK(chosen_row(f) == 1);
  CHECK(f.selection()->at_end_of_grid);
  CHECK(std::ranges::count_if(f.certificate().events, [](const lm::certificate_event& e) {
          return e.kind == lm::certificate_event_kind::end_of_candidates && e.name == "weakest_candidate";
        }) == 1);
}

TEST_CASE("selection: a stop before the choice is refused, and the last fit ends by itself when it takes no step") {
  const path_reference r("orthogonal_10", "lasso");
  const lm::model_description m =
      penalized_model(lm::named_distrib("gaussian1"), lm::lasso_law({.lambda = lm::candidate_values({900.0, 800.0})}));
  std::int64_t last = 0;  // the last fit that took a step
  const auto stopped_in = [&](std::int64_t fit) {
    return lm::fit(m, r.table, by_rule(lm::marginal_criterion_rule()), [&, fit](const lm::fit_progress& p) {
      last = p.selection_fit;
      return p.selection_fit == fit ? lm::fit_request::stop : lm::fit_request::proceed;
    });
  };
  const lm::model_error e = error_of([&] { (void)stopped_in(2); });
  CHECK(e.code() == code::not_applicable);
  says(e, "the fit was stopped after 1 fit and before the choice among the candidate values");
  const lm::fitted_model f = stopped_in(3);
  // it starts from the estimates of the candidate chosen, so in general there is no step at which it could stop
  const bool stepped = last == 3;
  CHECK(f.certificate().stopped_by_request == stepped);
  CHECK(f.certificate().state == (stepped ? lm::certificate_state::not_converged : lm::certificate_state::converged));
  CHECK(f.selection_table().row_count() == 2);
}
