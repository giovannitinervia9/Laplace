// gas_joint with explanatory variables and random effects on its coefficients: value, gradient and information against
// mpmath (nested, crossed), a lagged cross term included, and a zero covariate against the model without terms.
#include "recursion_coef_models.hpp"

using namespace recursion_coef_test;

constexpr double coef_reference_bound = 2e-14;  // measured on gcc: 5.0e-15

TEST_CASE("engine: gas_joint with coefficient terms against mpmath") {
  for (const bool crossed : {false, true}) {
    const le::row_model m = le::build_row_model(joint_coef_spec(crossed), 2, 16);
    REQUIRE(m.rec.crossed == crossed);
    check_inner<recursive_distribs>(crossed ? "joint crossed" : "joint nested", m, read_model(reference_file, "joint"),
                                    coef_reference_bound);
  }
}

TEST_CASE("engine: gas_joint with a zero coefficient covariate equals the model without terms") {
  for (const bool crossed : {false, true}) {
    std::vector<double> truth;
    le::row_model_spec s = joint_simulated_spec(5, 30, 1, 31u, &truth);
    s.reduction.recursion.force_union = crossed;
    check_zero_covariate<recursive_distribs>(crossed ? "gas_joint crossed" : "gas_joint nested", s, 2, truth);
  }
}
