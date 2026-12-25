// A filtered level read by a formula of several inputs: the outer passes of orders 3 and 4 against mpmath, nested and
// crossed.
#include "recursion_state_formula_models.hpp"

using namespace state_formula_test;

constexpr double outer_bound = 2e-13;  // measured on gcc: 6.0e-14

TEST_CASE("engine: a gas level in a formula of several inputs, outer passes against mpmath") {
  for (const bool crossed : {false, true})
    for (const int d : {0, 1}) {
      const std::string name = "gas_formula_d" + std::to_string(d);
      const le::row_model m = le::build_row_model(gas_formula_spec(d, crossed), 2, 16);
      check_outer<recursive_distribs>(name + (crossed ? " crossed" : " nested"), m, read_model(reference_file, name),
                                      outer_bound);
    }
}

TEST_CASE("engine: two gas_joint levels in one formula, outer passes against mpmath") {
  for (const bool crossed : {false, true}) {
    const le::row_model m = le::build_row_model(joint_formula_spec(crossed), 2, 16);
    check_outer<recursive_distribs>(crossed ? "joint_formula crossed" : "joint_formula nested", m,
                                    read_model(reference_file, "joint_formula"), outer_bound);
  }
}
