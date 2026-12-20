// The engine on a finite mixture (finite_mixture_distrib, piece 8a): the poisson mixture regression of
// mixture_common.hpp with a random intercept shared by the components. The inner objective's gradient and
// observed curvature against central differences, the Laplace criterion's gradient and Hessian (which read
// the outer passes of orders 3 and 4) against differences on the dense and selected inverse routes, and a
// marginal fit to convergence, which reports whether the inner fits needed the expected-information fallback.
#include <doctest/doctest.h>

#include "mixture_common.hpp"

namespace {
using namespace mixture_test;
using list = le::distrib_list<poisson_mixture>;
}  // namespace

TEST_CASE("engine mixture: poisson, the inner objective against differences") {
  const auto s = poisson_mixture_spec(400, 10, 811);
  const auto m = le::build_row_model(s, poisson_mixture::n_params, 7);
  const std::vector<le::penalty_term> pen = {engine_test::group_gaussian_prior(s, 0, -1, 0.5)};
  std::vector<double> x(m.n_coordinates(), 0.05);
  for (int j = 0; j < m.n_coordinates(); ++j) x[j] += 0.1 * ((j * 7) % 5 - 2);
  const auto c = check_objective<list>(m, pen, x, 1e-4);
  CHECK(c.grad_err <= 1e-8 * (1.0 + c.grad_scale));  // gcc: 7.6e-9 of 1456, 4.8e-9 of 683 (differences at h = 1e-4)
  CHECK(c.hess_err <= 1e-8 * (1.0 + c.hess_scale));
}

TEST_CASE("engine mixture: poisson, the criterion against differences, and a marginal fit") {
  const auto s = poisson_mixture_spec(400, 10, 811);
  const auto m = le::build_row_model(s, poisson_mixture::n_params, 7);
  const std::vector<le::penalty_term> pen = {engine_test::group_gaussian_prior(s, 0, 0, 1.0)};
  const std::vector<le::penalty_hyperparameter> hyper = {{engine_test::log_link()}};
  std::vector<double> x0(m.n_coordinates(), 0.0);
  // separated components: from nearly equal ones (the symmetric saddle) the inner line search fails
  const double start[5] = {0.1, 0.3, 1.5, -0.2, -0.5};
  for (int j = 0; j < 5; ++j) x0[j] = start[j];
  const std::vector<double> u0 = {std::log(0.5)};
  for (auto route : {le::latent_inverse_route::dense, le::latent_inverse_route::selected}) {
    const auto c = check_criterion<list>(m, pen, hyper, x0, u0, 1e-3, route);
    CHECK(c.grad_err <= 1e-9 * (1.0 + c.grad_scale));  // gcc: 1.2e-11 of 5.2, 2.6e-11 of 7.3
    CHECK(c.hess_err <= 1e-9 * (1.0 + c.hess_scale));
  }
  fit_and_report<list>(m, pen, hyper, x0, u0);
}
