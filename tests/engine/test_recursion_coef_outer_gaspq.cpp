// The outer passes of orders 3 and 4 of gas_pq with coefficient terms: against mpmath (nested, crossed), against gas
// with predictors on kappa and xi on a panel whose series cross a grouping, and, with a zero covariate, against the
// model without terms bit for bit.
#include "recursion_coef_models.hpp"

using namespace recursion_coef_test;

constexpr double coef_outer_bound = 1e-13;  // measured on gcc: 1.1e-14 against mpmath, 4.4e-16 against gas

namespace {

std::vector<double> outer4(const le::row_model& m, const std::vector<double>& x) {
  std::vector<double> w1, w2, v1, v2;
  outer4_test::make_w_vectors(m.n_coordinates(), w1, w2);
  outer4_test::make_v_vectors(m.n_coordinates(), v1, v2);
  return outer4_test::run_outer_order4<recursive_distribs>(m, x, outer4_test::dense_outer_w(w1, w2), {v1, v2});
}

}  // namespace

TEST_CASE("engine: gas_pq with coefficient terms, outer passes against mpmath") {
  for (const bool crossed : {false, true})
    for (const int d : {0, 1}) {
      const std::string name = "pq_d" + std::to_string(d);
      const le::row_model m = le::build_row_model(pq_coef_spec(d, crossed), 2, 16);
      check_outer<recursive_distribs>(name + (crossed ? " crossed" : " nested"), m,
                                      read_model("engine_recursive_coef_outer.csv", name), coef_outer_bound);
    }
}

TEST_CASE("engine: gas_pq(1, 1) with coefficient terms equals gas with predictors, outer passes") {
  for (const bool panel : {false, true}) {
    std::vector<double> x;
    const auto [a, b] = panel ? gas_twin_specs(gas_crossed_spec(8, 12, 3, 8, true, 47u, &x, false), x)
                              : gas_twin_specs(gas_simulated_spec(6, 40, true, 11u, &x, false), x);
    const le::row_model ma = le::build_row_model(a, 2, 16), mb = le::build_row_model(b, 2, 16);
    REQUIRE(ma.rec.crossed == panel);
    REQUIRE(ma.information_row == mb.information_row);
    REQUIRE(ma.information_column == mb.information_column);
    const double inner = worst_difference<recursive_distribs, recursive_distribs>(mb, ma, x);
    const std::vector<double> oa = outer4(ma, x), ob = outer4(mb, x);
    const double outer = worst_relative(ob, oa);
    MESSAGE("gas_pq(1, 1) with coefficient terms against gas, ", std::string(panel ? "crossed panel" : "nested"), ": inner ", inner,
            ", outer ", outer);
    CHECK(inner <= 1e-13);
    CHECK(outer <= coef_outer_bound);
  }
}

TEST_CASE("engine: gas_pq with a zero coefficient covariate, outer passes of the model without terms") {
  for (const bool crossed : {false, true}) {
    std::vector<double> x;
    le::row_model_spec s = gaspq_simulated_spec(6, 30, 2, 2, 1, false, 19u, &x);
    s.reduction.recursion.force_union = crossed;
    check_zero_covariate_outer<recursive_distribs>(crossed ? "gas_pq crossed" : "gas_pq nested", s, 2, x);
  }
}
