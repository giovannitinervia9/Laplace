// A censored Gaussian with one truncation window per unit through the inner fit.
// The models, the references and the bounds are in censored_fit.hpp.
#include "censored_fit.hpp"

using namespace censored_fit_test;

namespace {
using censored_distribs = le::distrib_list<cens_gauss>;
}

TEST_CASE("engine censored fit: gaussian1 with windows, value against minus_loglik, gradient and curvature against differences") { objective_case<censored_distribs>(GAUSS); }

TEST_CASE("engine censored fit: gaussian1 with windows, glms fitted by the engine, at a stationary point of minus_loglik") { glm_case<censored_distribs>(GAUSS); }

TEST_CASE("engine censored fit: gaussian1 with windows, glms started without x0") { start_case<censored_distribs>(GAUSS); }

TEST_CASE("engine censored fit: gaussian1 with windows, check_observation_rows accepts the simulated sample") { rows_case(GAUSS); }

// Where the observed information has no factor, observed_else_expected asks for the expected one, which a
// censored distrib does not have: the matrix stays the observed one, the event is counted, and the fit from
// that point still reaches the point of the fit from near the truth.
TEST_CASE("engine censored fit: the observed information is kept where it has no factor") {
  const int k = GAUSS;
  const auto s = censored_spec(k, 2000, 0, 1201 + k);
  const auto m = le::build_row_model(s, case_params[k], 16);
  const int N = m.n_coordinates();
  const std::vector<double> far = {6.0, 0.0, 0.0, 0.0};
  le::row_model_objective<censored_distribs, lo::sparse_curvature_matrix> o(m, {}, {}, le::row_curvature::observed_else_expected);
  const auto r = le::fit_inner(o, vec(far), tight()).optimizer;
  const auto counts = o.counts();  // each fit starts its counts again
  const auto rt = le::fit_inner(o, vec(near_truth(k)), tight()).optimizer;
  MESSAGE("expected information asked for ", counts.expected_fallbacks, " times, not finite ", counts.expected_not_finite,
          " times; iterations ", r.iterations);
  CHECK(counts.expected_not_finite > 0);
  CHECK(counts.expected_not_finite == counts.expected_fallbacks);
  REQUIRE(lo::optimizer_succeeded(r.status));
  REQUIRE(lo::optimizer_succeeded(rt.status));
  for (int j = 0; j < N; ++j) CHECK(std::abs(r.point(j) - rt.point(j)) <= 1e-9 * (1.0 + std::abs(rt.point(j))));
}
