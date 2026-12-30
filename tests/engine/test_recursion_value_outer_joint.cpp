// The outer passes of orders 3 and 4 of gas_joint with step coefficients read from values of the model: against mpmath
// (nested, crossed, scratch route).
#include "recursion_value_models.hpp"

using namespace recursion_value_test;

constexpr double joint_value_outer_bound = 1e-13;

TEST_CASE("engine: gas_joint with coefficients read from values, outer passes against mpmath") {
  const model_reference ref = read_model("engine_recursive_value_outer.csv", "joint");
  for (const bool crossed : {false, true}) {
    const le::row_model m = le::build_row_model(joint_value_spec(crossed), 2, 16);
    REQUIRE(m.rec.crossed == crossed);
    check_outer<recursive_distribs>(crossed ? "joint crossed" : "joint nested", m, ref, joint_value_outer_bound);
    le::detail_scratch::force_scratch_route = true;
    check_outer<recursive_distribs>(crossed ? "joint crossed scratch" : "joint nested scratch", m, ref,
                                    joint_value_outer_bound);
    le::detail_scratch::force_scratch_route = false;
  }
}
