// A filtered level read by a formula of several inputs: value, gradient and information of gas (d = 0 and 1, with a
// second formula feeding the persistence) and gas_joint (two levels in one formula) against mpmath, nested and crossed.
#include "recursion_state_formula_models.hpp"

using namespace state_formula_test;

constexpr double inner_bound = 2e-14;  // measured on gcc: 4.3e-15

TEST_CASE("engine: a gas level in a formula of several inputs, against mpmath") {
  for (const bool crossed : {false, true})
    for (const int d : {0, 1}) {
      const std::string name = "gas_formula_d" + std::to_string(d);
      const le::row_model m = le::build_row_model(gas_formula_spec(d, crossed), 2, 16);
      REQUIRE(m.rec.crossed == crossed);
      check_inner<recursive_distribs>(name + (crossed ? " crossed" : " nested"), m, read_model(reference_file, name),
                                      inner_bound);
    }
}

TEST_CASE("engine: two gas_joint levels in one formula, against mpmath") {
  for (const bool crossed : {false, true}) {
    const le::row_model m = le::build_row_model(joint_formula_spec(crossed), 2, 16);
    REQUIRE(m.rec.crossed == crossed);
    check_inner<recursive_distribs>(crossed ? "joint_formula crossed" : "joint_formula nested", m,
                                    read_model(reference_file, "joint_formula"), inner_bound);
  }
}
