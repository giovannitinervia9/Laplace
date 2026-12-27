// The unit law operations on a Gaussian copula: draws only. Each component's sample moments are those of its margin.
#include <doctest/doctest.h>

#include <laplace/distrib/elliptical_copula.hpp>
#include <laplace/distrib/gamma1.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/engine/unit_law_operations.hpp>
#include <laplace/pdmat/unstructured.hpp>

#include <cmath>
#include <stdexcept>
#include <vector>

TEST_CASE("engine unit law: a Gaussian copula") {
  namespace le = laplace::engine;
  namespace ld = laplace::distrib;
  using correlation = laplace::pdmat::unstructured_corr_pdmat;
  using law = ld::elliptical_copula_distrib<ld::mvgaussian1_distrib<correlation>, ld::gaussian1_distrib, ld::gamma1_distrib>;
  const correlation r(2);
  std::vector<double> par{1.0, 2.0, 3.0, 0.25};  // the mean and the sd of the first, the mean and phi of the second
  const double rho[3] = {1.0, 0.6, 1.0};
  par.resize(4 + static_cast<std::size_t>(r.n_params()));
  r.params_from_matrix(rho, par.data() + 4);

  const auto& ops = le::unit_law_operations_on<law>();
  const auto instance = le::make_row_distrib_instance(law(r, {0, 1}));
  CHECK(ops.abilities().draws);
  CHECK_FALSE(ops.abilities().means_and_variances);

  le::unit_law_rows u;
  u.n_units = 20000;
  for (int i = 0; i < u.n_units; ++i) u.parameters.insert(u.parameters.end(), par.begin(), par.end());
  const auto y = ops.unit_draws(instance, u, 5, 0);
  REQUIRE(y.size() == 40000);
  const double mean[2] = {1.0, 3.0}, sd[2] = {2.0, 1.5};
  double cross = 0.0;
  for (std::size_t k = 0; k < 2; ++k) {
    double m = 0.0;
    for (std::size_t i = 0; i < 20000; ++i) m += y[2 * i + k] / 20000.0;
    CHECK(std::fabs(m - mean[k]) <= 4.5 * sd[k] / std::sqrt(20000.0));
  }
  for (std::size_t i = 0; i < 20000; ++i) cross += (y[2 * i] - 1.0) / 2.0 * (y[2 * i + 1] - 3.0) / 1.5 / 20000.0;
  CHECK(cross > 0.5);  // near the correlation of the scores, 0.6
  CHECK(cross < 0.65);
  CHECK_THROWS_AS(ops.unit_means_and_variances(instance, u), std::invalid_argument);
}
