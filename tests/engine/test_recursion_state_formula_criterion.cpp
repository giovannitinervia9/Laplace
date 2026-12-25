// A filtered level read by a formula of several inputs: the marginal criterion's gradient and Hessian against central
// differences, and its start, which is the given x0 alone.
#include <laplace/engine/marginal_criterion.hpp>

#include "recursion_state_formula_models.hpp"

using namespace state_formula_test;
namespace lo = laplace::optimizers;

TEST_CASE("engine: a gas level in a formula of several inputs, criterion against differences") {
  const le::row_model_spec s = gas_formula_spec(0.0, false);
  const le::row_model m = le::build_row_model(s, 2, 16);
  // the globals are outer coordinates, so the inner problem is the two random effects alone
  const std::vector<le::penalty_term> pen = {group_gaussian_prior(s, 0, 0, 1.0)};
  const std::vector<le::penalty_hyperparameter> hyper = {{log_link()}};
  const std::vector<int> psi = {0, 1, 2, 3, 4, 5};
  lo::newton_optimizer<> nt;
  nt.stop_rule.tolerance = 1e-15;
  const std::vector<double> x0 = {0.3, -0.4, -0.2, 0.25, 0.3, 0.6, 0.0, 0.0};
  const std::vector<double> u0 = {std::log(0.4), 0.3, -0.4, -0.2, 0.25, 0.3, 0.6};
  le::laplace_marginal_criterion<recursive_distribs> crit(m, pen, hyper, psi, {}, x0, nt);
  // a parameter fed by a formula has no start from the data: the given x0 alone, with the reason; without x0, a refusal
  CHECK(crit.n_recursion_starts() == 0);
  CHECK(crit.recursion_start_refusal().find("a formula") != std::string::npos);
  CHECK_THROWS_AS(le::row_model_start_values<recursive_distribs>(m), le::row_model_start_refused);
  const int A = static_cast<int>(u0.size());
  auto at = [&](int a, double h) {
    lo::optimizer_vector u("u", A);
    for (int j = 0; j < A; ++j) u(j) = u0[static_cast<std::size_t>(j)];
    if (a >= 0) u(a) += h;
    return u;
  };
  lo::optimizer_vector g("g", A), shifted("shifted", A);
  lo::dense_curvature_matrix H("H", A, A), Hs("Hs", A, A);
  crit.value_gradient_curvature(at(-1, 0.0), g, H);
  // central differences at h and 2 h, combined so that the error is of order h^4
  constexpr double h = 1e-3;
  double err_g = 0.0, err_H = 0.0, scale_g = 0.0, scale_H = 0.0;
  for (int a = 0; a < A; ++a) {
    double dV = 0.0;
    std::vector<double> dg(static_cast<std::size_t>(A), 0.0);
    for (const auto& [step, weight] : {std::pair{h, 8.0}, {-h, -8.0}, {2.0 * h, -1.0}, {-2.0 * h, 1.0}}) {
      const double c = weight / (12.0 * h);
      dV += c * crit.value_gradient_curvature(at(a, step), shifted, Hs);
      for (int b = 0; b < A; ++b) dg[static_cast<std::size_t>(b)] += c * shifted(b);
    }
    err_g = std::max(err_g, std::fabs(g(a) - dV));
    scale_g = std::max(scale_g, std::fabs(g(a)));
    for (int b = 0; b < A; ++b) {
      err_H = std::max(err_H, std::fabs(H(a, b) - dg[static_cast<std::size_t>(b)]));
      scale_H = std::max(scale_H, std::fabs(H(a, b)));
    }
  }
  MESSAGE("gas_formula criterion: gradient ", err_g, " (scale ", scale_g, "), Hessian ", err_H, " (scale ", scale_H, ")");
  CHECK(err_g <= 1e-6 * (1.0 + scale_g));
  CHECK(err_H <= 1e-6 * (1.0 + scale_H));
  nt.max_iterations = 0;  // the report of a fit that takes no step carries the reason too
  CHECK(le::fit_marginal(crit, at(-1, 0.0), nt).recursion_start_refusal == crit.recursion_start_refusal());
}
