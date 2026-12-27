// Order-4 outer passes of hidden Markov chains (recursion_step_kind::regime) with more than four independent
// directions, verified against the two-direction pass on every pair of directions: tau, T[v_a], T[v_a, v_b] and q_ab.
#include "recursion_outer4_common.hpp"
#include "regime_k_common.hpp"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

namespace {
using namespace regime_k_test;

constexpr double direction_bound = 1e-14;  // measured on gcc: 0 at one thread, 1.4e-15 at four

double slice_error(const double* got, const double* ref, int n) {
  double worst = 0.0, scale = 1.0;
  for (int k = 0; k < n; ++k) {
    CHECK(std::isfinite(got[k]));
    worst = std::max(worst, std::abs(got[k] - ref[k]));
    scale = std::max(scale, std::abs(ref[k]));
  }
  return worst / scale;
}

// The order-4 pass with A independent directions against the passes with two of them
template <class List>
void check_directions(const std::string& label, const le::row_model& m, const std::vector<double>& x, int A) {
  const int N = m.n_coordinates();
  const int info = m.view.information_size;
  std::vector<std::vector<double>> dirs(static_cast<std::size_t>(A), std::vector<double>(static_cast<std::size_t>(N)));
  for (int a = 0; a < A; ++a)
    for (int c = 0; c < N; ++c)
      dirs[static_cast<std::size_t>(a)][static_cast<std::size_t>(c)] =
          std::sin(1.0 + 0.7 * a + 1.3 * c + 0.11 * a * c);

  std::vector<double> w1, w2;
  outer4_test::make_w_vectors(N, w1, w2);
  const std::vector<double> W = outer4_test::dense_outer_w(w1, w2);

  const le::outer_pass_layout lo{N, A, info};
  const std::vector<double> many = outer4_test::run_outer_order4<List>(m, x, W, dirs);
  REQUIRE(static_cast<int>(many.size()) == lo.size(4));
  if (A > 4) REQUIRE(m.view.outer_route_taken == le::row_accumulator_route::scratch);

  const le::outer_pass_layout lo2{N, 2, info};
  double worst_tau = 0.0, worst_T = 0.0, worst_TT = 0.0, worst_q = 0.0;
  for (int a = 0; a < A; ++a) {
    for (int b = a + 1; b < A; ++b) {
      const std::vector<double> two = outer4_test::run_outer_order4<List>(
          m, x, W, {dirs[static_cast<std::size_t>(a)], dirs[static_cast<std::size_t>(b)]});
      REQUIRE(static_cast<int>(two.size()) == lo2.size(4));

      worst_tau = std::max(worst_tau, slice_error(many.data() + lo.tau(), two.data() + lo2.tau(), N));
      worst_T = std::max(
          worst_T, slice_error(many.data() + lo.third_direction(a), two.data() + lo2.third_direction(0), info));
      worst_T = std::max(
          worst_T, slice_error(many.data() + lo.third_direction(b), two.data() + lo2.third_direction(1), info));

      const int pairs[3][2] = {{a, a}, {a, b}, {b, b}};
      const int pairs2[3][2] = {{0, 0}, {0, 1}, {1, 1}};
      for (int p = 0; p < 3; ++p) {
        const int ab = le::packed_pair(pairs[p][0], pairs[p][1], A);
        const int ab2 = le::packed_pair(pairs2[p][0], pairs2[p][1], 2);
        worst_TT = std::max(worst_TT,
                            slice_error(many.data() + lo.third_pair(ab), two.data() + lo2.third_pair(ab2), N));
        worst_q = std::max(worst_q,
                           slice_error(many.data() + lo.fourth_pair(ab), two.data() + lo2.fourth_pair(ab2), 1));
      }
    }
  }

  MESSAGE(label << " (A=" << A << "): tau=" << worst_tau << ", T=" << worst_T << ", TT=" << worst_TT
                << ", q=" << worst_q);
  CHECK(worst_tau <= direction_bound);
  CHECK(worst_T <= direction_bound);
  CHECK(worst_TT <= direction_bound);
  CHECK(worst_q <= direction_bound);
}

}  // namespace

TEST_CASE("engine regime: 3 states, 10 directions against pairs of them") {
  const regime_data d = read_data("engine_regime_k3_inner_data.csv");
  const bool routes[2] = {false, true};
  const std::string names[2] = {"nested", "union"};
  for (int r_idx = 0; r_idx < 2; ++r_idx) {
    le::row_model_spec s = regime_k_spec(3, d);
    s.reduction.recursion.force_union = routes[r_idx];
    const le::row_model m = le::build_row_model(s, poisson_mixture3::n_params);
    const inner_reference ref = read_inner_reference("engine_regime_k3_inner.csv", m.n_coordinates());
    check_directions<regime3_distribs>("regime K = 3 " + names[r_idx], m, ref.x, 10);
  }
}

TEST_CASE("engine regime: 2 states, 10 directions against pairs of them") {
  const le::row_model m = le::build_row_model(regime2_vector_spec(), regime_test::poisson_mixture::n_params);
  const std::vector<double> x = {0.1, 0.25, 1.4, 0.35, 1.5, 0.1, -0.2, 0.05};
  check_directions<regime_test::regime_distribs>("regime K = 2", m, x, 10);
}

TEST_CASE("engine regime: 4 states, 5 directions against pairs of them") {
  const le::row_model m =
      le::build_row_model(regime_k_spec(4, read_data("engine_regime_k4_inner_data.csv")), poisson_mixture4::n_params);
  const inner_reference ref = read_inner_reference("engine_regime_k4_inner.csv", m.n_coordinates());
  check_directions<regime4_distribs>("regime K = 4", m, ref.x, 5);
}
