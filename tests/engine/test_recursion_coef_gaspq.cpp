// gas_pq with explanatory variables and random effects on its coefficients: value, gradient and information against
// mpmath (nested, crossed, scratch route), a zero covariate against the model without terms bit for bit, and
// gas_pq(1, 1) against gas, whose kappa and xi are linear predictors; the log-densities of the units add up to the value.
#include "recursion_coef_models.hpp"

#include <laplace/engine/unit_values.hpp>

using namespace recursion_coef_test;

constexpr double coef_reference_bound = 2e-14;  // measured on gcc: 3.3e-15
constexpr double coef_twin_bound = 5e-14;       // measured on gcc: 1.7e-14

TEST_CASE("engine: gas_pq with coefficient terms against mpmath") {
  for (const bool crossed : {false, true})
    for (const int d : {0, 1}) {
      const std::string name = "pq_d" + std::to_string(d);
      const le::row_model m = le::build_row_model(pq_coef_spec(d, crossed), 2, 16);
      REQUIRE(m.rec.crossed == crossed);
      const model_reference ref = read_model(reference_file, name);
      check_inner<recursive_distribs>(name + (crossed ? " crossed" : " nested"), m, ref, coef_reference_bound);
      le::detail_scratch::force_scratch_route = true;
      check_inner<recursive_distribs>(name + " scratch", m, ref, coef_reference_bound);
      le::detail_scratch::force_scratch_route = false;
    }
}

TEST_CASE("engine: gas_pq with a zero coefficient covariate equals the model without terms") {
  for (const bool crossed : {false, true})
    for (const int start : {0, 1}) {
      std::vector<double> truth;
      le::row_model_spec s = gaspq_simulated_spec(6, 30, 2, 2, start, false, 19u, &truth);
      s.reduction.recursion.force_union = crossed;
      s.reduction.recursion.score_power = 0.5;
      check_zero_covariate<recursive_distribs>(crossed ? "gas_pq crossed" : "gas_pq nested", s, 2, truth);
    }
}

TEST_CASE("engine: gas_pq(1, 1) with coefficient terms equals gas with predictors on kappa and xi") {
  std::vector<double> x;
  auto [a, b] = gas_twin_specs(gas_simulated_spec(6, 40, true, 11u, &x, false), x);
  for (const bool reversed : {false, true}) {  // reversed: the units come in the opposite order of time
    if (reversed)
      for (auto* s : {&a, &b})
        for (double& t : s->reduction.recursion.order) t = -t;
    for (const bool crossed : {false, true}) {
      a.reduction.recursion.force_union = b.reduction.recursion.force_union = crossed;
      const double worst = worst_difference<recursive_distribs, recursive_distribs>(
          le::build_row_model(b, 2, 16), le::build_row_model(a, 2, 16), x);
      MESSAGE("gas_pq(1, 1) with coefficient terms against gas, ", std::string(crossed ? "crossed" : "nested"),
              std::string(reversed ? ", reversed: " : ": "), worst);
      CHECK(worst <= coef_twin_bound);
    }
  }
}

TEST_CASE("engine unit values: gas_pq with coefficient terms, the units add up to the value") {
  const le::row_model m = le::build_row_model(pq_coef_spec(1, false), 2, 16);
  std::vector<double> x(static_cast<std::size_t>(m.n_coordinates()), 0.1);
  const auto v = le::row_model_unit_law_values<recursive_distribs>(m, x);
  double f = 0.0;
  for (int i = 0; i < v.n_units; ++i) f -= v.weight[static_cast<std::size_t>(i)] * v.log_density[static_cast<std::size_t>(i)];
  const double value = outer4_test::run_list<recursive_distribs>(m, x, le::row_quantity::value).value;
  MESSAGE("sum of the units against the value: ", relative_to_one(f, value));
  CHECK(relative_to_one(f, value) <= coef_reference_bound);
}
