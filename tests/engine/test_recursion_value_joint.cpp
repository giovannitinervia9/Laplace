// gas_joint with step coefficients read from values of the model, one of them reading the predictor of its own level:
// value, gradient and information against mpmath (nested, crossed, scratch route); the units add up to the value.
#include "recursion_value_models.hpp"

#include <laplace/engine/unit_values.hpp>

using namespace recursion_value_test;

constexpr double joint_value_bound = 5e-14;

TEST_CASE("engine: gas_joint with coefficients read from values against mpmath") {
  const model_reference ref = read_model(value_reference_file, "joint");
  for (const bool crossed : {false, true}) {
    const le::row_model m = le::build_row_model(joint_value_spec(crossed), 2, 16);
    REQUIRE(m.rec.crossed == crossed);
    check_inner<recursive_distribs>(crossed ? "joint crossed" : "joint nested", m, ref, joint_value_bound);
    le::detail_scratch::force_scratch_route = true;
    check_inner<recursive_distribs>("joint scratch", m, ref, joint_value_bound);
    le::detail_scratch::force_scratch_route = false;
  }
}

TEST_CASE("engine unit values: gas_joint with coefficients read from values, the units add up to the value") {
  const le::row_model m = le::build_row_model(joint_value_spec(false), 2, 16);
  std::vector<double> x(static_cast<std::size_t>(m.n_coordinates()), 0.1);
  const auto v = le::row_model_unit_law_values<recursive_distribs>(m, x);
  double f = 0.0;
  for (int i = 0; i < v.n_units; ++i) f -= v.weight[static_cast<std::size_t>(i)] * v.log_density[static_cast<std::size_t>(i)];
  const double value = outer4_test::run_list<recursive_distribs>(m, x, le::row_quantity::value).value;
  MESSAGE("sum of the units against the value: ", relative_to_one(f, value));
  CHECK(relative_to_one(f, value) <= joint_value_bound);
}
