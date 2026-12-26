// A lasso on the separate slopes of a cumulative logit ordinal model: the
// criterion with the cubic correction, its gradient and its Hessian against
// central differences.
#include "ordinal_fit_common.hpp"
#include "vector_kinked_common.hpp"

#include <cmath>
#include <vector>

TEST_CASE("engine ordinal kinked: a lasso on the separate slopes of a cumulative logit model" * doctest::test_suite("slow")) {
  using namespace vector_kinked_test;
  using ordinal_fit_test::draw_counts;
  using ordinal_fit_test::ord_distribs;
  using ordinal_fit_test::ord_t;

  constexpr int K = 3;
  constexpr int n = 200;
  constexpr int trials = 10;
  engine_test::rng r(2026122631ULL);
  const ord_t law(K, ld::ordinal_comparison::cumulative, lb::scalar_bijector_map::logit, false,
                  static_cast<double>(trials));

  std::vector<double> one(n, 1.0), x1(n), x2(n), z(n), y(static_cast<std::size_t>(n) * K, 0.0);
  for (int i = 0; i < n; ++i) {
    x1[static_cast<std::size_t>(i)] = 2.0 * r.unif() - 1.0;
    x2[static_cast<std::size_t>(i)] = 2.0 * r.unif() - 1.0;
    z[static_cast<std::size_t>(i)] = r.unif() - 0.5;
    const double eta1 = -0.8 + 0.5 * x1[static_cast<std::size_t>(i)] + 0.4 * z[static_cast<std::size_t>(i)];
    const double eta2 =
        0.9 + 0.7 * x1[static_cast<std::size_t>(i)] + 0.1 * x2[static_cast<std::size_t>(i)] +
        0.4 * z[static_cast<std::size_t>(i)];
    const std::vector<double> counts = draw_counts({eta1, eta2}, K, law, trials, r);
    for (int j = 0; j < K; ++j) y[static_cast<std::size_t>(i) * K + j] = counts[static_cast<std::size_t>(j)];
  }

  le::row_model_spec s;
  s.n_predictors = 2;
  s.distrib = 0;
  s.response_dimension = K;
  s.y = y;
  s.n_global = 7;
  s.design = {
      le::design_column(0, one, 0), le::design_column(0, x1, 1), le::design_column(0, x2, 2),
      le::design_column(0, z, 6),   le::design_column(1, one, 3), le::design_column(1, x1, 4),
      le::design_column(1, x2, 5),  le::design_column(1, z, 6),
  };
  s.param_value = {0, 1};
  s.distrib_instance = le::make_row_distrib_instance(law);

  const std::vector<double> x0 = {-0.8, 0.0, 0.0, 0.9, 0.0, 0.0, 0.0};
  check_kinked_model<ord_distribs>("cumulative logit", le::build_row_model(s, 2, 8), lasso_and_ridge(1.0 / 25.0, 6), x0,
                                   {std::log(0.5), 0.2}, 1.5e-8, 7.5e-9);
}
