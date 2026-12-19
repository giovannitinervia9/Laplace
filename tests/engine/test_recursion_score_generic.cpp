// Tests for the scaled score u = K^{-d} dl/deta_G of recursive row models:
// mpmath reference (t, gamma, poisson), d = 0 equivalence to the scaled route at d = 1e-300,
// finite differences, expected-information host twin, inner fit, scratch vs stack route,
// refusals, and generic expected information (skewnormal).
// Host code: the kernels are launched by the library's functions.
// This unit: the generic expected information (skewnormal, generic_score_distribs).

#include "recursion_score_common.hpp"

using namespace score_test;

TEST_CASE("engine: recursion scaled score generic information") {
  const bool print_errors = std::getenv("LAPLACE_PRINT_ERRORS") != nullptr;
  const le::row_model_spec s = score_generic_spec(1.0);
  const le::row_model m = le::build_row_model(s, held_skewnormal::n_params, 16);
  const int N = m.n_coordinates();
  const std::vector<double> x = {0.3, -0.4, -0.2, 0.25, 0.6, 0.7};
  constexpr double h = 1e-5;

  const auto g = run_list<generic_score_distribs>(m, x, le::row_quantity::gradient);
  double worst_g = 0.0, scale_g = 0.0;
  for (int k = 0; k < N; ++k) {
    std::vector<double> xp = x, xm = x;
    xp[k] += h;
    xm[k] -= h;
    const double fp = run_list<generic_score_distribs>(m, xp, le::row_quantity::value).value;
    const double fm = run_list<generic_score_distribs>(m, xm, le::row_quantity::value).value;
    const double fd = (fp - fm) / (2.0 * h);
    worst_g = std::max(worst_g, std::fabs(g.gradient[k] - fd));
    scale_g = std::max(scale_g, std::fabs(g.gradient[k]));
  }
  REQUIRE(scale_g > 0.0);
  CHECK(worst_g / scale_g <= 1e-7);

  const auto H_asm = run_list<generic_score_distribs>(m, x, le::row_quantity::observed_information);
  const std::vector<double> H = dense_information(m, H_asm);
  double worst_h = 0.0, scale_h = 0.0;
  for (int k = 0; k < N; ++k) {
    std::vector<double> xp = x, xm = x;
    xp[k] += h;
    xm[k] -= h;
    const auto gp = run_list<generic_score_distribs>(m, xp, le::row_quantity::gradient);
    const auto gm = run_list<generic_score_distribs>(m, xm, le::row_quantity::gradient);
    for (int r = 0; r < N; ++r) {
      const double fd = (gp.gradient[r] - gm.gradient[r]) / (2.0 * h);
      const double entry = H[static_cast<std::size_t>(r) * N + k];
      worst_h = std::max(worst_h, std::fabs(entry - fd));
      scale_h = std::max(scale_h, std::fabs(entry));
    }
  }
  REQUIRE(scale_h > 0.0);
  CHECK(worst_h / scale_h <= 1e-5);
  if (print_errors) {
    MESSAGE("skewnormal d=1: gradient fd rel ", worst_g / scale_g, ", observed info fd rel ", worst_h / scale_h);
  }
}
