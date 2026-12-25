// The derivative of the inner curvature along the criterion (laplace_marginal_criterion::curvature_derivative()) on a
// bivariate Gaussian response with group effects, without and with a lasso, against differences over refits.
// Host code: the kernels are launched by the library's functions.

#include <laplace/distrib/laplace1.hpp>

#include "curvature_derivative_checks.hpp"
#include "engine_models.hpp"
#include "vector_instances.hpp"
#include "vector_unit_common.hpp"

TEST_CASE("curvature derivative: a vector response, smooth and with a lasso") {
  using namespace curvature_derivative_test;
  namespace ld = laplace::distrib;
  using vector_unit_test::mvg1_t;
  using criterion = le::laplace_marginal_criterion<le::distrib_list<mvg1_t>>;
  auto v = vector_unit_test::make_model_mvgaussian1();
  v.spec.distrib_instance = le::make_row_distrib_instance(v.law);
  const auto m = le::build_row_model(v.spec, 5, 8);
  const auto effects = engine_test::univariate_prior(ld::gaussian1_distrib{}, v.spec.n_global, 16, 1, {0}, {1.0});
  const std::vector<double> u = {std::log(0.5)};
  for (const bool lasso : {false, true}) {
    std::vector<le::penalty_term> pen = {effects};
    if (lasso) pen.insert(pen.begin(), engine_test::univariate_prior(ld::laplace1_distrib{}, 1, 2, 2, {-1}, {1.0 / 25.0}));
    auto make = [&](const std::vector<double>& x) {
      auto c = std::make_unique<criterion>(m, pen, std::vector<le::penalty_hyperparameter>{{engine_test::log_link()}},
                                           std::vector<int>{}, std::vector<int>{}, x, tight());
      if (lasso) c->set_kink_correction(le::marginal_kink_correction::none);
      return c;
    };
    auto crit = make(std::vector<double>(static_cast<std::size_t>(m.n_coordinates()), 0.0));
    REQUIRE(std::isfinite(crit->value(vec(u))));
    MESSAGE("vector response: ", crit->coordinates_at_kinks().size(), " coordinates at their kink");
    check_differences(lasso ? "vector response, lasso" : "vector response", *crit, u, 1e-3, make);
  }
}
