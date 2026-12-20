// The outer passes of orders 3 and 4 of the two-state hidden Markov model (regime2 recursion step), against central
// differences of the order-2 objects (outer4_test::check_order4_differences): the third leaf derivatives T[v] against
// differences of the observed information, q_ab against differences of tr(W T[v_a]), T[v_a, v_b] against the dense
// product, and the order-3 output equal to the order-3 pass. These read the step's third and fourth derivatives,
// which are zero for gas and nonzero for regime2.
#include "recursion_outer4_common.hpp"
#include "regime_common.hpp"

TEST_CASE("engine regime2: outer passes of orders 3 and 4 against differences") {
  const auto m = regime_test::le::build_row_model(regime_test::regime_reference_spec(),
                                                  regime_test::poisson_mixture::n_params);
  const std::vector<double> x = {0.1, 0.25, 1.4, 0.35, 1.5, 0.1, -0.2, 0.05};
  outer4_test::check_order4_differences<regime_test::regime_distribs>("regime2 poisson", "0", m, x);
}
