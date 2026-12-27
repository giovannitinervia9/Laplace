// Three-state Poisson hidden Markov chains with small leaving probabilities or a state whose posterior is 0 in double precision
// (tools/reference/engine_regime_extreme.py): inner and outer passes against mpmath, nested and union.
#include "regime_extreme_models.hpp"

#include <string>

namespace {
using namespace regime_extreme_test;
using List = regime_k_test::regime3_distribs;

constexpr double inner_bound = 1e-13, outer_bound = 1e-12;  // gcc: at most 1.7e-14 and 1.6e-13

void check_three_state_model(const std::string& name) {
  const model_reference ref = read_model(reference_file, name);
  for (const bool union_route : {false, true}) {
    const le::row_model m =
        le::build_row_model(extreme_spec(3, union_route), regime_k_test::poisson_mixture3::n_params, 16);
    REQUIRE(m.rec.crossed == union_route);
    const std::string label = name + (union_route ? " union" : " nested");
    check_inner<List>(label, m, ref, inner_bound);
    check_outer<List>(label, m, ref, outer_bound);
  }
}
}  // namespace

TEST_CASE("engine regime extreme K = 3: k3_leave2") { check_three_state_model("k3_leave2"); }

TEST_CASE("engine regime extreme K = 3: k3_leave6") { check_three_state_model("k3_leave6"); }

TEST_CASE("engine regime extreme K = 3: k3_zero") { check_three_state_model("k3_zero"); }

TEST_CASE("engine regime extreme K = 3: k3_far_first") { check_three_state_model("k3_far_first"); }

TEST_CASE("engine regime extreme K = 3: k3_far_last") { check_three_state_model("k3_far_last"); }
