// The derivative of the inner curvature along the criterion (laplace_marginal_criterion::curvature_derivative()) on a model
// with a latent class per group, against differences over refits.
// Host code: the kernels are launched by the library's functions.

#include "curvature_derivative_checks.hpp"
#include "latent_class_common.hpp"
#include "engine_models.hpp"

TEST_CASE("curvature derivative: a latent class per group") {
  using namespace curvature_derivative_test;
  using latent_class_test::p2_mixture;
  using criterion = le::laplace_marginal_criterion<latent_class_test::latent_list<p2_mixture>>;
  const auto s = latent_class_test::latent_reference_spec("p2");
  const auto m = le::build_row_model(s, p2_mixture::n_params);
  const std::vector<le::penalty_term> pen = {engine_test::group_gaussian_prior(s, 0, 0, 1.0)};
  auto make = [&](const std::vector<double>& x) {
    return std::make_unique<criterion>(m, pen, std::vector<le::penalty_hyperparameter>{{engine_test::log_link()}},
                                       std::vector<int>{1}, std::vector<int>{}, x, tight());
  };
  auto crit = make({0.4, 0.3, 2.2, 0.4, 0.0, -0.3, -0.2, -0.1, -0.8, 0.4, 1.0});
  const std::vector<double> u = {std::log(0.4), 0.3};
  REQUIRE(std::isfinite(crit->value(vec(u))));
  check_differences("latent class", *crit, u, 2e-3, make);
}
