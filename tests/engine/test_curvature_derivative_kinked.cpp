// The derivative of the inner curvature along the criterion (laplace_marginal_criterion::curvature_derivative()) when a
// penalty has kinks: against differences over refits with the same indices at their kink, for a lasso, for differences of
// coordinates, and where the curvature is indefinite through an index at its kink.
// Host code: the kernels are launched by the library's functions.

#include <laplace/distrib/independent_product.hpp>
#include <laplace/distrib/laplace1.hpp>
#include <laplace/distrib/univariate_as_multivariate.hpp>
#include <laplace/penalty/linear_map_penalty.hpp>

#include "curvature_derivative_checks.hpp"
#include "engine_models.hpp"

#include <stdexcept>

namespace {

namespace ld = laplace::distrib;
using namespace engine_test;
using namespace curvature_derivative_test;
using criterion = le::laplace_marginal_criterion<engine_distribs>;

std::vector<double> lasso_start() {
  std::vector<double> x(9, 0.0);
  x[0] = 1.0;
  return x;
}
le::penalty_term ridge(int coordinate, int source, double tau) {
  return univariate_prior(ld::gaussian1_distrib{}, coordinate, 1, 1, {source}, {tau});
}

}  // namespace

TEST_CASE("curvature derivative: a lasso with coordinates at their kink") {
  const auto m = le::build_row_model(lasso_spec(300, 11), 2);
  const std::vector<le::penalty_term> pen = {
      univariate_prior(ld::laplace1_distrib{}, 1, 4, 1, {-1}, {1.0 / 25.0}), ridge(8, 0, 1.0)};
  const std::vector<double> u = {std::log(0.5), 1.0};
  auto make = [&](const std::vector<double>& start) {
    auto c = std::make_unique<criterion>(m, pen, std::vector<le::penalty_hyperparameter>{{log_link()}}, std::vector<int>{0},
                                         std::vector<int>{}, start, tight());
    c->set_kink_integral(le::marginal_kink_integral::orthant_sum);
    return c;
  };
  auto crit = make(lasso_start());
  REQUIRE(std::isfinite(crit->value(vec(u))));
  const auto kinks = crit->coordinates_at_kinks();
  REQUIRE(!kinks.empty());
  REQUIRE(kinks.size() < 4);
  check_differences("lasso", *crit, u, 5e-4, make);
  check_asked_against_silent("lasso", u, make, lasso_start());
}

TEST_CASE("curvature derivative: a fused map holds differences of coordinates at their kink") {
  static const std::vector<double> location = {-0.8, 0.01, 0.0};
  const auto m = le::build_row_model(lasso_spec(300, 11), 2);
  using uam = ld::univariate_as_multivariate<ld::laplace1_distrib>;
  using lasso1 = laplace::penalty::distrib_penalty<ld::independent_product_distrib<uam>>;
  using fused = laplace::penalty::linear_map_penalty<lasso1, laplace::penalty::difference_map<1>>;
  const fused map(lasso1(ld::independent_product_distrib<uam>({{}, 3, 1, nullptr}), location.data()),
                  laplace::penalty::difference_map<1>(4));
  const std::vector<le::penalty_term> pen = {le::make_penalty_term(map, {{1, 2, 3, 4}}, {-1}, {1.0 / 25.0}), ridge(1, -1, 2.0),
                                             ridge(8, 0, 1.0)};
  const std::vector<double> u = {std::log(0.5), 1.0};
  auto make = [&](const std::vector<double>& start) {
    auto c = std::make_unique<criterion>(m, pen, std::vector<le::penalty_hyperparameter>{{log_link()}}, std::vector<int>{0},
                                         std::vector<int>{}, start, tight());
    c->set_kink_integral(le::marginal_kink_integral::orthant_sum);
    return c;
  };
  auto crit = make(lasso_start());
  REQUIRE(std::isfinite(crit->value(vec(u))));
  REQUIRE(!crit->coordinates_at_kinks().empty());
  for (const auto& k : crit->coordinates_at_kinks()) CHECK(k.size() == 2);
  check_differences("fused", *crit, u, 5e-4, make);
}

// A Box-Cox response whose lasso coordinate b1 sits at its kink with an indefinite curvature (the model of
// test_box_cox_response.cpp, "the cubic correction with a lasso").
TEST_CASE("curvature derivative: a curvature that is indefinite through one index at its kink") {
  using list = le::response_distrib_list<ld::gaussian1_distrib>;
  const int n = 120, G = 12;
  std::vector<double> x(n), y(n), one(n, 1.0);
  for (int i = 0; i < n; ++i) {
    x[i] = -1.0 + 2.0 * static_cast<double>(i) / static_cast<double>(n - 1);
    y[i] = std::exp(0.4 + 0.3 * x[i] + 0.25 * std::sin(3.0 * static_cast<double>(i) + 1.0));
  }
  le::row_model_spec s;
  s.n_predictors = 3;
  s.n_global = 4;
  s.y = y;
  s.data_column = {y};
  s.n_groups = G, s.group_width = 1;
  for (int i = 0; i < n; ++i) s.group.push_back(i % G);
  s.design = {le::design_column(0, one, 0), le::design_column(0, x, 1), le::design_column(1, one, 2),
              le::design_column(2, one, 3)};
  s.design.push_back(le::design_group_effect(s, 0, one, 0));
  auto box_cox = [](le::pointwise_node_kind kind) {
    le::pointwise_node nd;
    nd.kind = kind;
    nd.input[0] = 2;
    nd.data_column = 0;
    return nd;
  };
  s.nodes = {link_node(1), box_cox(le::pointwise_node_kind::box_cox_of_data), box_cox(le::pointwise_node_kind::box_cox_log_jacobian)};
  s.param_value = {0, 3};
  s.response_value = 4;
  s.contribution_value = 5;
  const auto m = le::build_row_model(s, 2);
  const int N = m.n_coordinates();
  std::vector<double> x0(N, 0.0);
  x0[0] = 0.6, x0[1] = 0.35, x0[2] = -0.9, x0[3] = 0.3;
  const std::vector<le::penalty_term> pen = {group_gaussian_prior(s, 0, 0, 0.2),
                                             univariate_prior(ld::laplace1_distrib{}, 1, 1, 1, {-1}, {1.0 / 250.0})};
  auto make = [&](const std::vector<double>& start) {
    return std::make_unique<le::laplace_marginal_criterion<list>>(m, pen, std::vector<le::penalty_hyperparameter>{{log_link()}},
                                                                  std::vector<int>{}, std::vector<int>{}, start, tight());
  };
  auto crit = make(x0);
  const std::vector<double> u = {std::log(0.2)};
  REQUIRE(std::isfinite(crit->value(vec(u))));
  REQUIRE(crit->counts().kink_indefinite_points == 1);
  const auto kinks = crit->coordinates_at_kinks();
  REQUIRE(kinks.size() == 1);
  REQUIRE(kinks[0] == std::vector<int>{1});
  CHECK_THROWS_AS((void)crit->inverse_curvature_times(wave(N, 0.7)), std::invalid_argument);
  check_differences("indefinite", *crit, u, 1e-3, make);
}
