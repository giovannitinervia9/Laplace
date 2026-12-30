// The outer passes of orders 3 and 4 of gas_pq with step coefficients read from values of the model: against mpmath
// (nested, crossed, scratch route) and, for gas_pq(1, 1), against gas.
#include "recursion_value_models.hpp"

#include <limits>

using namespace recursion_value_test;

constexpr double value_outer_bound = 1e-13;

namespace {

std::vector<double> outer4(const le::row_model& m, const std::vector<double>& x) {
  std::vector<double> w1, w2, v1, v2;
  outer4_test::make_w_vectors(m.n_coordinates(), w1, w2);
  outer4_test::make_v_vectors(m.n_coordinates(), v1, v2);
  return outer4_test::run_outer_order4<recursive_distribs>(m, x, outer4_test::dense_outer_w(w1, w2), {v1, v2});
}

void check_gas_twin(const std::string& name, const le::row_model_spec& s, const std::vector<double>& x) {
  const le::row_model a = le::build_row_model(s, 2, 16), b = le::build_row_model(gas_as_gas_pq(s), 2, 16);
  REQUIRE(b.rec.has_term_values);
  const double outer = worst_relative(outer4(b, x), outer4(a, x));
  MESSAGE("gas_pq(1, 1) with values against gas, outer, ", name, ": ", outer);
  CHECK(outer <= value_outer_bound);
}

}  // namespace

TEST_CASE("engine: gas_pq with coefficients read from values, outer passes against mpmath") {
  for (const bool crossed : {false, true})
    for (const int d : {0, 1}) {
      const std::string name = "pq_d" + std::to_string(d);
      const le::row_model m = le::build_row_model(pq_value_spec(d, crossed), 2, 16);
      REQUIRE(m.rec.crossed == crossed);
      const model_reference ref = read_model("engine_recursive_value_outer.csv", name);
      check_outer<recursive_distribs>(name + (crossed ? " crossed" : " nested"), m, ref, value_outer_bound);
      le::detail_scratch::force_scratch_route = true;
      check_outer<recursive_distribs>(name + (crossed ? " crossed scratch" : " nested scratch"), m, ref,
                                      value_outer_bound);
      le::detail_scratch::force_scratch_route = false;
    }
}

TEST_CASE("engine: gas_pq(1, 1) with coefficients read from values equals gas, outer passes") {
  std::vector<double> x;
  const le::row_model_spec s = gas_simulated_spec(6, 40, true, 11u, &x, true);
  for (const bool crossed : {false, true})
    for (const double d : {0.0, 0.5, 1.0}) {
      le::row_model_spec a = s;
      a.reduction.recursion.force_union = crossed;
      a.reduction.recursion.score_power = d;
      check_gas_twin((crossed ? "crossed, d = " : "nested, d = ") + std::to_string(d), a, x);
    }
  le::row_model_spec silent = s;  // units without a response: the state moves on by its coefficients
  silent.reduction.recursion.no_response.assign(s.y.size(), 0);
  for (const std::size_t i : {std::size_t{3}, std::size_t{4}, std::size_t{50}}) {
    silent.reduction.recursion.no_response[i] = 1;
    silent.y[i] = std::numeric_limits<double>::quiet_NaN();
  }
  check_gas_twin("units without a response", silent, x);
  le::row_model_spec reads_state = s;  // kappa = tanh of the predictor that holds the state
  reads_state.nodes[1].input[0] = 0;
  reads_state.reduction.recursion.step_value = {5, 3};
  std::vector<double> at = x;
  at[5] = 0.5;
  check_gas_twin("kappa reads the state's predictor", reads_state, at);
  std::vector<double> xc;
  const le::row_model_spec c = gas_crossed_spec(8, 12, 5, 12, true, 5u, &xc, true);
  check_gas_twin("series that cross the groups", c, xc);
}
