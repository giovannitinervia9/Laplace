// Tests of compiled formula nodes in vector-response models:
//   (a) twin comparison of mvstudent_t1 with a log link vs formula exp(a);
//   (b) finite-difference checks of row and outer passes on a growth and loading mvgaussian1 model.
#include <doctest/doctest.h>

#include "formula_models.hpp"
#include "vector_instances.hpp"
#include "vector_unit_checks.hpp"
#include "vector_wide_common.hpp"

#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

namespace {

namespace le = laplace::engine;
using namespace vector_unit_test;

constexpr double bound_twin = 1e-14;
constexpr double bound_fd = 2e-9;
constexpr double bound_exact = 1e-14;

}  // namespace

TEST_CASE("vector_formula: mvstudent_t1 log link vs exp(a) twin") {
  const auto c = make_model_mvstudent_t1();
  le::row_model_spec s = c.spec;
  const int n = static_cast<int>(c.spec.y.size());
  constexpr int d = 2;
  std::vector<double> y_packed(static_cast<std::size_t>(n) * d);
  for (int i = 0; i < n; ++i) {
    y_packed[static_cast<std::size_t>(i) * d] = c.spec.y[static_cast<std::size_t>(i)];
    y_packed[static_cast<std::size_t>(i) * d + 1] = c.spec.data_column[0][static_cast<std::size_t>(i)];
  }
  s.response_dimension = d;
  s.y = std::move(y_packed);
  s.data_column.clear();
  s.distrib_data.clear();
  s.distrib = 0;
  s.distrib_instance = le::make_row_distrib_instance(c.law);

  formula_node_test::check_twin<le::distrib_list<mvt1_t>>("mvstudent_t1_twin", s, 6, c.x, 4, true, bound_twin, false);
}

TEST_CASE("vector_formula: growth and loading mvgaussian1 FD") {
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

  check_rows_fd(c, bound_fd, bound_exact);
  check_outer_fd(c, 2026122302ULL, bound_fd, bound_exact);
  vector_wide_test::check_storages(c);
}
