// The marginal criterion of recursions with coefficient terms: the variance of a random effect on kappa of a gas_pq,
// gradient and Hessian against central differences on every route of the latent inverse, and the same criterion as gas
// with a predictor on kappa.
#include <laplace/engine/marginal_criterion.hpp>

#include "recursion_coef_models.hpp"

using namespace recursion_coef_test;
namespace lo = laplace::optimizers;

TEST_CASE("engine: the criterion of a gas_pq with a random effect on kappa") {
  std::vector<double> x;
  const auto [a, b] = gas_twin_specs(gas_simulated_spec(8, 60, true, 11u, &x, false), x);
  const le::row_model ma = le::build_row_model(a, 2, 16), mb = le::build_row_model(b, 2, 16);
  // hyperparameters: the standard deviations of the effects on eta_0 and on kappa; psi: kappa_w
  const std::vector<le::penalty_term> pen = {group_gaussian_prior(b, 0, 0, 1.0), group_gaussian_prior(b, 1, 1, 1.0)};
  const std::vector<le::penalty_hyperparameter> hyper = {{log_link()}, {log_link()}};
  const std::vector<int> psi = {6};
  const std::vector<double> u0 = {std::log(0.3), std::log(0.15), 0.1};
  const int A = 3;
  lo::newton_optimizer<> nt;
  nt.stop_rule.tolerance = 1e-15;
  auto at = [&](int c, double h) {
    lo::optimizer_vector u("u", A);
    for (int j = 0; j < A; ++j) u(j) = u0[static_cast<std::size_t>(j)];
    if (c >= 0) u(c) += h;
    return u;
  };
  le::laplace_marginal_criterion<recursive_distribs> ca(ma, pen, hyper, psi, {}, x, nt);
  lo::optimizer_vector ga("ga", A);
  lo::dense_curvature_matrix Ha("Ha", A, A);
  const double Va = ca.value_gradient_curvature(at(-1, 0.0), ga, Ha);
  for (const auto route : {le::latent_inverse_route::dense, le::latent_inverse_route::selected}) {
    le::laplace_marginal_criterion<recursive_distribs> cb(mb, pen, hyper, psi, {}, x, nt);
    cb.set_latent_inverse_route(route);
    lo::optimizer_vector g("g", A), shifted("shifted", A);
    lo::dense_curvature_matrix H("H", A, A), Hs("Hs", A, A);
    const double V = cb.value_gradient_curvature(at(-1, 0.0), g, H);
    double twin = std::fabs(V - Va) / std::max(1.0, std::fabs(Va)), err_g = 0.0, err_H = 0.0, sg = 1.0, sH = 1.0;
    for (int c = 0; c < A; ++c) {
      twin = std::max(twin, std::fabs(g(c) - ga(c)) / std::max(1.0, std::fabs(ga(c))));
      sg = std::max(sg, std::fabs(g(c)));
      for (int e = 0; e < A; ++e) {
        twin = std::max(twin, std::fabs(H(c, e) - Ha(c, e)) / std::max(1.0, std::fabs(Ha(c, e))));
        sH = std::max(sH, std::fabs(H(c, e)));
      }
    }
    // central differences at h and 2 h, combined so that the error is of order h^4
    constexpr double h = 1e-3;
    for (int c = 0; c < A; ++c) {
      double dV = 0.0;
      std::vector<double> dg(static_cast<std::size_t>(A), 0.0);
      for (const auto& [step, weight] : {std::pair{h, 8.0}, {-h, -8.0}, {2.0 * h, -1.0}, {-2.0 * h, 1.0}}) {
        const double k = weight / (12.0 * h);
        dV += k * cb.value_gradient_curvature(at(c, step), shifted, Hs);
        for (int e = 0; e < A; ++e) dg[static_cast<std::size_t>(e)] += k * shifted(e);
      }
      err_g = std::max(err_g, std::fabs(g(c) - dV) / sg);
      for (int e = 0; e < A; ++e) err_H = std::max(err_H, std::fabs(H(c, e) - dg[static_cast<std::size_t>(e)]) / sH);
    }
    MESSAGE("criterion with a random effect on kappa: against gas ", twin, ", differences: gradient ", err_g,
            ", Hessian ", err_H);
    CHECK(twin <= 1e-12);  // measured on gcc: 1.4e-14
    CHECK(err_g <= 1e-8);   // 1.1e-9
    CHECK(err_H <= 5e-8);   // 6.6e-9
  }
}
