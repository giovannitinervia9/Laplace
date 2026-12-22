// A censored Poisson through the inner fit.
// The models, the references and the bounds are in censored_fit.hpp.
#include "censored_fit.hpp"
#include "recursion_models.hpp"

using namespace censored_fit_test;

namespace {
using censored_distribs = le::distrib_list<cens_poisson>;
}

TEST_CASE("engine censored fit: poisson, value against minus_loglik, gradient and curvature against differences") { objective_case<censored_distribs>(POISSON); }

TEST_CASE("engine censored fit: poisson, glms fitted by the engine, at a stationary point of minus_loglik") { glm_case<censored_distribs>(POISSON); }

TEST_CASE("engine censored fit: poisson, glms started without x0") { start_case<censored_distribs>(POISSON); }

TEST_CASE("engine censored fit: poisson, check_observation_rows accepts the simulated sample") { rows_case(POISSON); }

TEST_CASE("engine censored fit: poisson, a scaled recursion score refused") {
  // A recursion whose score is scaled by the expected information is refused for a censored distrib.
  {
    const auto m = le::build_row_model(engine_test::score_reference_spec("poisson", 0.5), 1, 7);
    CHECK_THROWS_AS(le::detail_recursion::check_score_scaling<ld::censored_distrib<ld::poisson_distrib>>(m), std::invalid_argument);
    CHECK_NOTHROW(le::detail_recursion::check_score_scaling<ld::poisson_distrib>(m));
  }
}
