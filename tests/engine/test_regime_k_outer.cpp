// The outer passes of orders 3 and 4 of hidden Markov chains of 3 and 4 states on the vector route (regime), against
// central differences of the order-2 objects (outer4_test::check_order4_differences): T[v] against differences of
// the observed information, q_ab against differences of tr(W T[v_a]), T[v_a, v_b] against the dense product, and
// the order-3 output equal to the order-3 pass. The chain of 2 states on the vector route against regime2's scalar
// route on the same model and point, every output.
#include "recursion_outer4_common.hpp"
#include "regime_k_common.hpp"

using namespace regime_k_test;

TEST_CASE("engine regime: 3 states, outer passes of orders 3 and 4 against differences") {
  const le::row_model m =
      le::build_row_model(regime_k_spec(3, read_data("engine_regime_k3_inner_data.csv")), poisson_mixture3::n_params);
  const inner_reference r = read_inner_reference("engine_regime_k3_inner.csv", m.n_coordinates());
  outer4_test::check_order4_differences<regime3_distribs>("regime K = 3", "0", m, r.x);
}

TEST_CASE("engine regime: 4 states, outer passes of orders 3 and 4 against differences") {
  const le::row_model m =
      le::build_row_model(regime_k_spec(4, read_data("engine_regime_k4_inner_data.csv")), poisson_mixture4::n_params);
  const inner_reference r = read_inner_reference("engine_regime_k4_inner.csv", m.n_coordinates());
  outer4_test::check_order4_differences<regime4_distribs>("regime K = 4", "0", m, r.x);
}

TEST_CASE("engine regime: 2 states, the vector route's outer passes equal regime2's scalar route") {
  const le::row_model mv = le::build_row_model(regime2_vector_spec(), regime_test::poisson_mixture::n_params);
  const le::row_model ms =
      le::build_row_model(regime_test::regime_reference_spec(), regime_test::poisson_mixture::n_params);
  REQUIRE(mv.n_coordinates() == ms.n_coordinates());
  REQUIRE(mv.information_row == ms.information_row);
  REQUIRE(mv.information_column == ms.information_column);
  const int N = mv.n_coordinates();
  const std::vector<double> x = {0.1, 0.25, 1.4, 0.35, 1.5, 0.1, -0.2, 0.05};
  std::vector<double> w1, w2, v1, v2;
  outer4_test::make_w_vectors(N, w1, w2);
  outer4_test::make_v_vectors(N, v1, v2);
  const std::vector<double> W = outer4_test::dense_outer_w(w1, w2);
  const std::vector<double> ov = outer4_test::run_outer_order4<regime_test::regime_distribs>(mv, x, W, {v1, v2});
  const std::vector<double> os = outer4_test::run_outer_order4<regime_test::regime_distribs>(ms, x, W, {v1, v2});
  REQUIRE(ov.size() == os.size());
  double worst = 0.0, scale = 0.0;
  for (std::size_t k = 0; k < ov.size(); ++k) {
    worst = std::max(worst, std::abs(ov[k] - os[k]));
    scale = std::max(scale, std::abs(os[k]));
  }
  MESSAGE("MEASURE regime K = 2 vector against scalar outer: max rel ", worst / scale);
  CHECK(worst <= 1e-14 * scale);
}
