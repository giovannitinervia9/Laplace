// Symmetric two-state Poisson hidden Markov chains (regime2) with small leaving probabilities or states whose posterior is 0 in double precision
// (tools/reference/engine_regime_extreme.py): inner and outer passes against mpmath, nested and union, plus the
// all-zero-density value case.
#include "regime_extreme_models.hpp"

#include <limits>
#include <string>
#include <vector>

namespace {
using namespace regime_extreme_test;
using List = regime_test::regime_distribs;

constexpr double inner_bound = 4e-14, outer_bound = 6e-13;  // gcc: at most 6.8e-15 and 5.4e-14; RTX 4060: 3.2e-13 for the outer one

void check_scalar_model(const std::string& name) {
  const model_reference ref = read_model(reference_file, name);
  for (const bool union_route : {false, true}) {
    const le::row_model m =
        le::build_row_model(extreme_scalar_spec(union_route), regime_test::poisson_mixture::n_params, 16);
    REQUIRE(m.rec.crossed == union_route);
    const std::string label = name + (union_route ? " union" : " nested");
    check_inner<List>(label, m, ref, inner_bound);
    check_outer<List>(label, m, ref, outer_bound);
  }
}
}  // namespace

TEST_CASE("engine regime extreme regime2: sym_leave2") { check_scalar_model("sym_leave2"); }

TEST_CASE("engine regime extreme regime2: sym_leave6") { check_scalar_model("sym_leave6"); }

TEST_CASE("engine regime extreme regime2: sym_zero_first") { check_scalar_model("sym_zero_first"); }

TEST_CASE("engine regime extreme regime2: sym_zero_last") { check_scalar_model("sym_zero_last"); }

TEST_CASE("engine regime extreme regime2: every density 0") {
  const model_reference ref = read_model(reference_file, "sym_zero_first");
  for (const bool union_route : {false, true}) {
    le::row_model_spec spec = extreme_scalar_spec(union_route);
    spec.y.assign(spec.y.size(), 0.5);  // off the support of every state
    const le::row_model m =
        le::build_row_model(spec, regime_test::poisson_mixture::n_params, 16);
    REQUIRE(m.rec.crossed == union_route);
    const le::row_assembly a = outer4_test::run_list<List>(m, ref.x0, le::row_quantity::value);
    CHECK(a.value == std::numeric_limits<double>::infinity());
  }
}
