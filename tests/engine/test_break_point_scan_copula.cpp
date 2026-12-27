// The derivatives for each row of a model with a Gaussian copula: the expected information, which the law does
// not have, is refused; with the observed one the rows add up to the entries of the intercept of the predictor.
#include <doctest/doctest.h>

#include <laplace/engine/break_point_scan.hpp>
#include <laplace/engine/inner_fit.hpp>

#include "copula_instances.hpp"
#include "engine_models.hpp"

#include <cmath>
#include <cstddef>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace le = laplace::engine;
using copula_test_inst::copula_law;
using copula_test_inst::corr;
using copula_list = le::distrib_list<copula_law>;

// two Gaussian components: the predictors of mean, log sd, mean, log sd and of the correlation, one intercept each
le::row_model_spec copula_spec(const copula_law& law, int n) {
  engine_test::rng r(2026122604ULL);
  std::vector<double> y;
  for (int i = 0; i < n; ++i) {
    const double a = r.norm();
    y.push_back(1.0 + a);
    y.push_back(-0.5 + 0.6 * a + 0.8 * r.norm());
  }
  const std::vector<double> one(static_cast<std::size_t>(n), 1.0);
  le::row_model_spec s;
  s.n_predictors = 5;
  s.distrib = 0;
  s.response_dimension = 2;
  s.y = y;
  s.n_global = 5;
  for (int p = 0; p < 5; ++p) s.design.push_back(le::design_column(p, one, p));
  s.nodes = {engine_test::link_node(1), engine_test::link_node(3)};
  s.param_value = {0, 5, 2, 6, 4};
  s.distrib_instance = le::make_row_distrib_instance(law);
  return s;
}

}  // namespace

TEST_CASE("break-point scan: a Gaussian copula refuses the expected information") {
  constexpr int n = 40;
  const copula_law law(corr(2), {0, 0});
  const le::row_model model = le::build_row_model(le::with_row_effects(copula_spec(law, n), 0), 5, 16);
  const std::vector<double> x = {0.8, 0.1, -0.3, -0.1, 0.4};

  std::string message;
  try {
    (void)le::row_derivatives_of_predictor<copula_list>(model, x, le::row_quantity::expected_information);
  } catch (const std::invalid_argument& e) {
    message = e.what();
  }
  CHECK(message.find("row_derivatives_of_predictor") != std::string::npos);
  CHECK(message.find("no expected information") != std::string::npos);

  const le::predictor_row_derivatives rows =
      le::row_derivatives_of_predictor<copula_list>(model, x, le::row_quantity::observed_information);
  REQUIRE(rows.score.size() == static_cast<std::size_t>(n));
  double information = 0.0;
  for (std::size_t q = 0; q < rows.information.value.size(); ++q)
    if (rows.information.row[q] == 0 && rows.information.column[q] == 0) information += rows.information.value[q];
  const double score_sum = std::accumulate(rows.score.begin(), rows.score.end(), 0.0);
  const double curvature_sum = std::accumulate(rows.curvature.begin(), rows.curvature.end(), 0.0);
  CHECK(std::abs(score_sum + rows.gradient[0]) <= 1e-12 * (1.0 + std::abs(score_sum)));
  CHECK(std::abs(curvature_sum - information) <= 1e-12 * information);
  CHECK(information > 0.0);
}
