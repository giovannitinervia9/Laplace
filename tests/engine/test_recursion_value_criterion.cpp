// The marginal criterion and inner fit of recursions whose step coefficients are read from values of the model:
// the variance of a random effect on kappa of a gas_pq, gradient and Hessian against central differences on every
// route of the latent inverse and against gas, and the inner fit without a starting point against gas.
#include <laplace/engine/inner_fit.hpp>
#include <laplace/engine/marginal_criterion.hpp>

#include "recursion_value_models.hpp"

using namespace recursion_value_test;
namespace lo = laplace::optimizers;

TEST_CASE("engine: the criterion of a gas_pq whose kappa is a value with a random effect" *
          doctest::test_suite("slow")) {
  std::vector<double> x;
  const auto [a, unused] = gas_twin_specs(gas_simulated_spec(8, 60, true, 11u, &x, false), x);
  (void)unused;
  const le::row_model_spec b = gas_as_gas_pq(a);
  const le::row_model ma = le::build_row_model(a, 2, 16), mb = le::build_row_model(b, 2, 16);
  REQUIRE(mb.rec.has_term_values);
  // hyperparameters: the standard deviations of the effects on eta_0 and on kappa; psi: kappa_w
  const std::vector<le::penalty_term> pen = {group_gaussian_prior(a, 0, 0, 1.0), group_gaussian_prior(a, 1, 1, 1.0)};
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
    MESSAGE("criterion with a random effect on kappa value: against gas ", twin, ", differences: gradient ", err_g,
            ", Hessian ", err_H);
    CHECK(twin <= 1e-12);
    CHECK(err_g <= 1e-8);
    CHECK(err_H <= 5e-8);
  }
}

TEST_CASE("engine: the inner fit of a gas_pq whose coefficients are values equals that of gas") {
  std::vector<double> x;
  const le::row_model_spec a = gas_simulated_spec(6, 40, true, 11u, &x, true);
  const le::row_model ma = le::build_row_model(a, 2, 16), mb = le::build_row_model(gas_as_gas_pq(a), 2, 16);
  REQUIRE(mb.rec.has_term_values);
  lo::newton_optimizer<> nt;
  nt.stop_rule.tolerance = 1e-14;
  nt.stop_rule.resolution_multiple = 0.0;
  le::row_model_objective<recursive_distribs, lo::dense_curvature_matrix> oa(ma, {}), ob(mb, {});
  const auto ra = le::fit_inner(oa, nt), rb = le::fit_inner(ob, nt);
  REQUIRE(lo::optimizer_succeeded(ra.optimizer.status));
  REQUIRE(lo::optimizer_succeeded(rb.optimizer.status));
  CHECK(ra.starts == 4);
  CHECK(rb.starts == 4);
  const double value_diff = relative_to_one(rb.optimizer.value, ra.optimizer.value);
  double point_diff = 0.0;
  // without a penalty the intercept (coordinate 0) and the effects of the six groups (the last six) have a common constant
  // that the data do not determine: a search ends at any value of it, and only their sums are compared
  const int n = ma.n_coordinates(), groups = 6;
  auto seen = [&](const auto& point, int k) { return k == 0 ? 0.0 : point(k) + (k >= n - groups ? point(0) : 0.0); };
  for (int k = 0; k < n; ++k)
    point_diff = std::max(point_diff, relative_to_one(seen(rb.optimizer.point, k), seen(ra.optimizer.point, k)));
  MESSAGE("inner fit of gas_pq with values against gas: value ", value_diff, ", estimates ", point_diff);
  CHECK(value_diff <= 1e-9);
  CHECK(point_diff <= 1e-9);
}
