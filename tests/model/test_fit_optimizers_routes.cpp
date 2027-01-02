// The optimizers of the options on the other routes of fit(): the penalized likelihood, penalties with kinks, points in place of
// the Laplace approximation, a score-driven recursion, hidden states, and break-points common to all the rows.
#include "common_break_point_data.hpp"
#include "optimizer_fit_common.hpp"

using namespace optimizer_fit_test;

namespace {

const std::vector<lo::smooth_optimizer_choice>& quasi_newton() {
  static const std::vector<lo::smooth_optimizer_choice> both{lo::bfgs_settings{}, lo::lbfgs_settings{}};
  return both;
}

// both searches, each with BFGS and L-BFGS; `outer` false: there is no criterion
void compare(const std::string& what, const lm::model_description& m, const lm::data_table& t, const lm::fit_options& base = {},
             bool outer = true) {
  const lm::fitted_model newton = lm::fit(m, t, base);
  CAPTURE(newton.certificate().reason);
  REQUIRE(newton.certificate().state == lm::certificate_state::converged);
  for (const lo::smooth_optimizer_choice& choice : quasi_newton()) {
    const std::string name(lo::optimizer_name(choice));
    lm::fit_options o = base;
    o.inner_optimizer = as_inner(choice);
    check_same_end(what + ", inner " + name, lm::fit(m, t, o), newton);
    if (!outer) continue;
    o = base;
    o.outer_optimizer = choice;
    check_same_end(what + ", outer " + name, lm::fit(m, t, o), newton);
  }
}

}  // namespace

TEST_CASE("fit, optimizers: penalized likelihood") {
  const linear_data d(120);
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term("x1") + lm::linear_term("x2");
  m.parameter("sigma") = lm::intercept_term() + lm::linear_term("x1");
  const lm::fitted_model newton = lm::fit(m, d.table, {.method = lm::fit_method::penalized_likelihood});
  for (const lo::smooth_optimizer_choice& choice : other_optimizers()) {
    const std::string name(lo::optimizer_name(choice));
    const lm::fitted_model f =
        lm::fit(m, d.table, {.method = lm::fit_method::penalized_likelihood, .inner_optimizer = as_inner(choice)});
    check_same_end("likelihood, inner " + name, f, newton);
    REQUIRE(f.certificate().first_coefficient_search);
  }
}

TEST_CASE("fit, optimizers: penalties with kinks") {
  et::rng r(23);
  const int n = 60, p = 6;
  numbers y, x;
  for (int i = 0; i < n; ++i) {
    double mean = 1.0;
    for (int j = 0; j < p; ++j) x.push_back(r.norm()), mean += (j == 0 ? 1.5 : j == 1 ? -0.8 : 0.0) * x.back();
    y.push_back(mean + 0.5 * r.norm());
  }
  lm::data_table t;
  t.add_column("y", std::move(y));
  t.add_matrix("X", x, n, p, lm::matrix_order::row_major);
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + lm::penalized_term("X", lm::lasso_law({.lambda = lm::hold_value(20.0)}));
  for (const auto method : {lm::fit_method::penalized_likelihood, lm::fit_method::marginal_laplace}) {
    CAPTURE(static_cast<int>(method));
    const lm::fitted_model newton = lm::fit(m, t, {.method = method});
    REQUIRE(newton.certificate().state == lm::certificate_state::converged);
    for (const lo::any_optimizer_choice& choice :
         {lo::any_optimizer_choice(lo::proximal_gradient_settings{}), lo::any_optimizer_choice(lo::proximal_newton_settings{})}) {
      const lm::fitted_model f = lm::fit(m, t, {.method = method, .inner_optimizer = choice});
      check_same_end("kinks, inner " + std::string(lo::optimizer_name(choice)), f, newton);
      CHECK(f.certificate().coefficients_at_kink == newton.certificate().coefficients_at_kink);
    }
    if (method == lm::fit_method::marginal_laplace)
      for (const lo::smooth_optimizer_choice& choice : quasi_newton())
        check_same_end("kinks, outer " + std::string(lo::optimizer_name(choice)),
                       lm::fit(m, t, {.method = method, .outer_optimizer = choice}), newton);
  }
}

TEST_CASE("fit, optimizers: points in place of the Laplace approximation") {
  const grouped_counts d;
  lm::model_description m;  // the points take maximum likelihood only
  m.response("y", lm::named_distrib("poisson"));
  m.parameter("mu") = lm::intercept_term().role(lm::on_criterion) + lm::linear_term("x").role(lm::on_criterion) + lm::random_term("id", {"1"});
  compare("points", m, d.table, {.method = lm::fit_method::marginal_laplace, .integral = lm::adaptive_quadrature{.points = 9}});
}

TEST_CASE("fit, optimizers: places of break-points common to all the rows") {
  const common_break_point_test::slope_data d;
  const auto m = common_break_point_test::model_of(lm::intercept_term() + lm::linear_term("z") + common_break_point_test::breaks());
  compare("common places, likelihood", m, d.table, {.method = lm::fit_method::penalized_likelihood}, false);
  compare("common places, criterion", m, d.table, {.method = lm::fit_method::marginal_laplace});
}
