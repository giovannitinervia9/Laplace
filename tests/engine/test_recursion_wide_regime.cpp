// Two-state Poisson hidden Markov chain with 5 linear predictors: inner and outer passes against mpmath, nested and
// crossed.
#include "recursion_wide_models.hpp"

using namespace recursion_wide_test;

constexpr double inner_bound = 2e-14;
constexpr double outer_bound = 5e-14;

TEST_CASE("engine: wide two-state regime with 5 linear predictors, against mpmath") {
  using List = regime_test::regime_distribs;
  const model_reference ref = read_model(reference_file, "regime");
  for (const bool crossed : {false, true}) {
    const le::row_model m = le::build_row_model(regime_wide_spec(crossed), regime_test::poisson_mixture::n_params, 16);
    REQUIRE(m.rec.crossed == crossed);
    const std::string label = crossed ? "regime crossed" : "regime nested";
    check_inner<List>(label, m, ref, inner_bound);
    check_outer<List>(label, m, ref, outer_bound);
  }
}
