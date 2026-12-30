// The scores of the units with a vector response whose means read a smooth of a value or compiled formulas:
// bivariate Gaussian with a Legendre smooth and with growth and loading formulas.
#include "unit_scores_common.hpp"
#include "vector_instances.hpp"
#include "vector_unit_common.hpp"

#include <laplace/basis/legendre.hpp>

#include <cmath>
#include <cstddef>
#include <random>
#include <vector>

namespace {
namespace le = laplace::engine;
namespace lb = laplace::bijector;
namespace lbas = laplace::basis;
using unit_scores_test::check_scores;
using vector_unit_test::log_chol;
using vector_unit_test::make_link_node;
using vector_unit_test::mvg1_t;
using vector_unit_test::rand_normal;
using vector_unit_test::rand_uniform;
using vector_unit_test::vector_case;

constexpr double difference_bound = 1e-10;
constexpr double sum_bound = 2e-15;
}  // namespace

TEST_CASE("engine unit scores: a vector response with a smooth of a value") {
  std::mt19937_64 rng(2026122321ULL);
  constexpr int d = 2, P = 5, R = 4, n = 30, G = 5, J = 6;

  vector_case<mvg1_t> c;
  c.name = "mvg1_legendre_smooth";
  c.law = mvg1_t(log_chol(d));

  le::row_model_spec& s = c.spec;
  s.n_predictors = R;
  s.n_global = 2 * R + J;
  s.n_groups = G;
  s.group_width = 1;
  s.group.resize(n);
  s.response_dimension = d;
  s.y.resize(static_cast<std::size_t>(n) * d);
  std::vector<double> one(n, 1.0);
  std::vector<std::vector<double>> cov(R, std::vector<double>(n));

  for (int i = 0; i < n; ++i) {
    s.group[i] = i % G;
    for (int r = 0; r < R; ++r) cov[r][i] = rand_uniform(rng, -1.0, 1.0);
    s.y[static_cast<std::size_t>(i) * d] = 0.3 + 0.5 * cov[0][i] + 0.7 * rand_normal(rng);
    s.y[static_cast<std::size_t>(i) * d + 1] = 0.6 + 0.3 * cov[0][i] + 0.7 * rand_normal(rng);
  }

  for (int r = 0; r < R; ++r) {
    s.design.push_back(le::design_column(r, one, 2 * r));
    s.design.push_back(le::design_column(r, cov[r], 2 * r + 1));
  }
  s.design.push_back(le::design_group_effect(s, 0, one, 0));

  le::pointwise_node sm;
  sm.kind = le::pointwise_node_kind::smooth_of_value;
  sm.input[0] = 0;
  s.smooths.resize(1);
  s.smooths[0].coefficient_first = 2 * R;
  s.smooths[0].basis = le::smooth_basis_kind::legendre;
  s.smooths[0].legendre = lbas::make_legendre_basis(-3.0, 3.0, J - 1);

  s.nodes = {sm, make_link_node(R, lb::scalar_bijector::softplus(1.0))};
  s.param_value = {R, R + 1, 1, 2, 3};
  s.distrib = 0;
  s.distrib_instance = le::make_row_distrib_instance(c.law);

  c.model = le::build_row_model(s, P, 8);
  const int N = c.model.n_coordinates();
  c.x.resize(N);
  for (int j = 0; j < 2 * R; ++j) c.x[j] = rand_uniform(rng, -0.3, 0.3);
  for (int j = 0; j < J; ++j) c.x[2 * R + j] = rand_uniform(rng, -0.5, 0.5);
  for (int j = 2 * R + J; j < N; ++j) c.x[j] = rand_uniform(rng, -0.3, 0.3);

  (void)check_scores<le::distrib_list<mvg1_t>>(c.name, c.model, c.x, difference_bound, sum_bound);
}

TEST_CASE("engine unit scores: a vector response with formulas") {
  std::mt19937_64 rng(2026122301ULL);
  constexpr int d = 2, P = 5, R = 8, n = 40, G = 8;

  vector_case<mvg1_t> c;
  c.name = "mvg1_growth_loading";
  c.law = mvg1_t(log_chol(d));

  le::row_model_spec& s = c.spec;
  s.n_predictors = R;
  s.n_global = 2 * R;
  s.n_groups = G;
  s.group_width = 2;
  s.group.resize(n);
  s.weight.resize(n);
  s.response_dimension = d;
  s.y.resize(static_cast<std::size_t>(n) * d);
  std::vector<double> t(n), one(n, 1.0);
  std::vector<std::vector<double>> cov(R, std::vector<double>(n));

  for (int i = 0; i < n; ++i) {
    s.group[i] = i % G;
    s.weight[i] = rand_uniform(rng, 0.5, 2.0);
    t[i] = rand_uniform(rng, -1.0, 2.0);
    for (int r = 0; r < R; ++r) cov[r][i] = rand_uniform(rng, -1.0, 1.0);
    const double A = 1.5 + 0.2 * cov[0][i];
    const double xm = 0.3 + 0.2 * cov[1][i];
    const double mu0 = A / (1.0 + std::exp(-(t[i] - xm)));
    const double mu1 = 0.2 + 0.7 * A;
    s.y[static_cast<std::size_t>(i) * d] = mu0 + 0.6 * rand_normal(rng);
    s.y[static_cast<std::size_t>(i) * d + 1] = mu1 + 0.6 * rand_normal(rng);
  }
  s.data_column = {t};

  for (int r = 0; r < R; ++r) {
    s.design.push_back(le::design_column(r, one, 2 * r));
    s.design.push_back(le::design_column(r, cov[r], 2 * r + 1));
  }
  s.design.push_back(le::design_group_effect(s, 0, one, 0));  // random intercept on A
  s.design.push_back(le::design_group_effect(s, 3, one, 1));  // random intercept on m

  const int v0 = le::add_formula_node(s, "A * plogis((t - xm) / exp(ls))", {{"A", 0}, {"xm", 1}, {"ls", 2}},
                                      {{"t", 0}});
  const int v1 = le::add_formula_node(s, "m + lam * A", {{"m", 3}, {"lam", 4}, {"A", 0}});
  s.param_value = {v0, v1, 5, 6, 7};
  s.distrib = 0;
  s.distrib_instance = le::make_row_distrib_instance(c.law);

  c.model = le::build_row_model(s, P, 8);
  const int N = c.model.n_coordinates();
  c.x.resize(N);
  for (int j = 0; j < N; ++j) c.x[j] = rand_uniform(rng, -0.25, 0.25);
  c.x[0] = 1.5;  // A intercept
  c.x[4] = 0.0;  // ls intercept
  c.x[8] = 0.7;  // lam intercept

  (void)check_scores<le::distrib_list<mvg1_t>>(c.name, c.model, c.x, difference_bound, sum_bound);
}
