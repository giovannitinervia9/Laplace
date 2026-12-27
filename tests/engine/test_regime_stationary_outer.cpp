// The outer passes of orders 3 and 4 of hidden Markov chains whose first state has the stationary law of the chain
// (row_recursion_start::stationary_law), against differences of the order-2 objects (outer4_test::check_order4_differences).
#include "recursion_outer4_common.hpp"
#include "regime_k_common.hpp"

using namespace regime_k_test;

namespace {
template <class List>
void check_outer(int K, bool united) {
  le::row_model_spec s = regime_k_spec(K, read_data("engine_regime_k" + std::to_string(K) + "_inner_data.csv"));
  s.reduction.recursion.start = le::row_recursion_start::stationary_law;
  s.reduction.recursion.force_union = united;
  const le::row_model m = le::build_row_model(s, 2 * K - 1);
  const inner_reference r = read_inner_reference("engine_regime_k" + std::to_string(K) + "_inner.csv", m.n_coordinates());
  outer4_test::check_order4_differences<List>("stationary law, K = " + std::to_string(K), united ? "union" : "nested", m,
                                              r.x);
}
}  // namespace

TEST_CASE("engine regime: the stationary law, 3 states, outer passes against differences") {
  check_outer<regime3_distribs>(3, false);
  check_outer<regime3_distribs>(3, true);
}

TEST_CASE("engine regime: the stationary law, 4 states, outer passes against differences") {
  check_outer<regime4_distribs>(4, false);
}
