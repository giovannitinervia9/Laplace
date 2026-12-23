// A lasso on the slopes of the two means of a bivariate Gaussian: the criterion with the cubic correction, its gradient
// and its Hessian against differences.
#include "vector_kinked_common.hpp"

namespace {
using namespace vector_kinked_test;

void check_gaussian(const char* name, bool missing) {
  constexpr int n = 200;
  engine_test::rng r(2026122361ULL);
  std::vector<double> one(n, 1.0), x1(n), x2(n), z(n), y(2 * n);
  for (int i = 0; i < n; ++i) {
    x1[i] = r.norm(), x2[i] = r.norm(), z[i] = r.unif() - 0.5;
    const double e0 = std::exp(-0.2 + 0.8 * z[i]) * r.norm(), e1 = 0.7 * r.norm();
    y[2 * i] = 1.0 + 0.8 * x1[i] + e0;
    y[2 * i + 1] = -0.3 - 0.5 * x2[i] + 0.4 * e0 + e1;
    if (missing && i % 5 == 1) y[2 * i] = std::nan("");
    if (missing && i % 5 == 2) y[2 * i + 1] = std::nan("");
  }
  le::row_model_spec s;
  s.n_predictors = 5;
  s.distrib = 0;
  s.response_dimension = 2;
  s.y = y;
  s.n_global = 10;
  s.design = {le::design_column(0, one, 0), le::design_column(0, x1, 1), le::design_column(0, x2, 2),
              le::design_column(1, one, 3), le::design_column(1, x1, 4), le::design_column(1, x2, 5),
              le::design_column(2, one, 6), le::design_column(2, z, 7),  le::design_column(3, one, 8),
              le::design_column(4, one, 9)};
  s.param_value = {0, 1, 2, 3, 4};
  s.distrib_instance = le::make_row_distrib_instance(mvg1_t(log_chol(2)));
  check_kinked_model<le::distrib_list<mvg1_t>>(name, le::build_row_model(s, 5, 8), lasso_and_ridge(1.0 / 25.0, 7),
                                               std::vector<double>(10, 0.0), {std::log(0.5), 1.0}, 1.5e-8, 7.5e-10);
}

}  // namespace

TEST_CASE("engine vector kinked: mvgaussian1, d = 2, a lasso on the slopes of both means") {
  check_gaussian("mvgaussian1", false);
}

TEST_CASE("engine vector kinked: mvgaussian1, d = 2, a lasso on the slopes of both means, missing components") {
  check_gaussian("mvgaussian1 missing", true);
}
