// The outer passes of orders 3 and 4 of gas_joint with coefficient terms: against mpmath (nested, crossed) and, with a
// zero covariate, against the model without terms bit for bit.
#include "recursion_coef_models.hpp"

using namespace recursion_coef_test;

constexpr double coef_outer_bound = 1e-13;  // measured on gcc: 2.0e-14

TEST_CASE("engine: gas_joint with coefficient terms, outer passes against mpmath") {
  for (const bool crossed : {false, true}) {
    const le::row_model m = le::build_row_model(joint_coef_spec(crossed), 2, 16);
    check_outer<recursive_distribs>(crossed ? "joint crossed" : "joint nested", m,
                                    read_model("engine_recursive_coef_outer.csv", "joint"), coef_outer_bound);
  }
}

TEST_CASE("engine: gas_joint with a zero coefficient covariate, outer passes of the model without terms") {
  for (const bool crossed : {false, true}) {
    std::vector<double> x;
    le::row_model_spec s = joint_simulated_spec(5, 30, 1, 31u, &x);
    s.reduction.recursion.force_union = crossed;
    check_zero_covariate_outer<recursive_distribs>(crossed ? "gas_joint crossed" : "gas_joint nested", s, 2, x);
  }
}
