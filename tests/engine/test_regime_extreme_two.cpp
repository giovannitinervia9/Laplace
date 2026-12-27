// Two-state Poisson hidden Markov chains with small leaving probabilities or states whose posterior is 0 in double precision
// (tools/reference/engine_regime_extreme.py): inner and outer passes against mpmath, nested and union, plus the
// all-zero-density value case.
#include "regime_extreme_models.hpp"

#include <limits>
#include <string>
#include <vector>

namespace {
using namespace regime_extreme_test;
using List = regime_test::regime_distribs;

constexpr double inner_bound = 1.5e-13, outer_bound = 4e-12;  // gcc: at most 2.6e-14 and 6.3e-13

void check_two_state_model(const std::string& name) {
  const model_reference ref = read_model(reference_file, name);
  for (const bool union_route : {false, true}) {
    const le::row_model m =
        le::build_row_model(extreme_spec(2, union_route), regime_test::poisson_mixture::n_params, 16);
    REQUIRE(m.rec.crossed == union_route);
    const std::string label = name + (union_route ? " union" : " nested");
    check_inner<List>(label, m, ref, inner_bound);
    check_outer<List>(label, m, ref, outer_bound);
  }
}
}  // namespace

TEST_CASE("engine regime extreme K = 2: k2_leave2") { check_two_state_model("k2_leave2"); }

TEST_CASE("engine regime extreme K = 2: k2_leave6") { check_two_state_model("k2_leave6"); }

TEST_CASE("engine regime extreme K = 2: k2_zero_first") { check_two_state_model("k2_zero_first"); }

TEST_CASE("engine regime extreme K = 2: k2_zero_last") { check_two_state_model("k2_zero_last"); }

TEST_CASE("engine regime extreme K = 2: every density 0") {
  const model_reference ref = read_model(reference_file, "k2_zero_first");
  for (const bool union_route : {false, true}) {
    le::row_model_spec spec = extreme_spec(2, union_route);
    spec.y.assign(spec.y.size(), 0.5);  // off the support of every state
    const le::row_model m =
        le::build_row_model(spec, regime_test::poisson_mixture::n_params, 16);
    REQUIRE(m.rec.crossed == union_route);
    const le::row_assembly a = outer4_test::run_list<List>(m, ref.x0, le::row_quantity::value);
    CHECK(a.value == std::numeric_limits<double>::infinity());
  }
}
