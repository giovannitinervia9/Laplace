// A lasso on the slopes of a bivariate Student t and of a multinomial: the criterion with the cubic correction, its
// gradient and its Hessian against differences.
#include "vector_kinked_common.hpp"

TEST_CASE("engine vector kinked: mvstudent_t1 with its shape through a log link, a lasso on the slopes of both locations") {
  using namespace vector_kinked_test;
  constexpr int n = 200;
  engine_test::rng r(2026122362ULL);
  std::vector<double> one(n, 1.0), x1(n), x2(n), z(n), y(2 * n);
  for (int i = 0; i < n; ++i) {
    x1[i] = r.norm(), x2[i] = r.norm(), z[i] = r.unif() - 0.5;
    double q = 0.0;
    for (int k = 0; k < 6; ++k) {
      const double e = r.norm();
      q += e * e;
    }
    const double w = std::sqrt(6.0 / q);
    const double e0 = w * std::exp(-0.2 + 0.8 * z[i]) * r.norm(), e1 = w * 0.7 * r.norm();
    y[2 * i] = 1.0 + 0.8 * x1[i] + e0;
    y[2 * i + 1] = -0.3 - 0.5 * x2[i] + 0.4 * e0 + e1;
  }
  le::row_model_spec s;
  s.n_predictors = 6;
  s.distrib = 0;
  s.response_dimension = 2;
  s.y = y;
  s.n_global = 11;
  s.design = {le::design_column(0, one, 0), le::design_column(0, x1, 1), le::design_column(0, x2, 2),
              le::design_column(1, one, 3), le::design_column(1, x1, 4), le::design_column(1, x2, 5),
              le::design_column(2, one, 6), le::design_column(2, z, 7),  le::design_column(3, one, 8),
              le::design_column(4, one, 9), le::design_column(5, one, 10)};
  s.nodes = {make_link_node(5, lb::scalar_bijector_map::log)};
  s.param_value = {0, 1, 2, 3, 4, 6};
  s.distrib_instance = le::make_row_distrib_instance(mvt1_t(log_chol(2)));
  std::vector<double> x0(11, 0.0);
  x0[0] = 1.0, x0[3] = -0.3, x0[10] = std::log(6.0);
  check_kinked_model<le::distrib_list<mvt1_t>>("mvstudent_t1", le::build_row_model(s, 6, 8), lasso_and_ridge(1.0 / 25.0, 7),
                                               x0, {std::log(0.5), 1.0}, 2.5e-8, 7.5e-10);  // 1.6e-8 on a card
}

TEST_CASE("engine vector kinked: multinomial with three categories, a lasso on the slopes of both predictors") {
  using namespace vector_kinked_test;
  constexpr int n = 200, trials = 10;
  engine_test::rng r(2026122363ULL);
  std::vector<double> one(n, 1.0), x1(n), x2(n), z(n), y(3 * n, 0.0);
  for (int i = 0; i < n; ++i) {
    x1[i] = r.norm(), x2[i] = r.norm(), z[i] = r.unif() - 0.5;
    const double w0 = std::exp(0.2 + 0.4 * x1[i] + 0.5 * z[i]), w1 = std::exp(-0.3 - 0.3 * x2[i]), w = 1.0 + w0 + w1;
    for (int t = 0; t < trials; ++t) {
      const double v = r.unif() * w;
      y[3 * i + (v < w0 ? 0 : v < w0 + w1 ? 1 : 2)] += 1.0;
    }
  }
  le::row_model_spec s;
  s.n_predictors = 2;
  s.distrib = 0;
  s.response_dimension = 3;
  s.y = y;
  s.n_global = 7;
  s.design = {le::design_column(0, one, 0), le::design_column(0, x1, 1), le::design_column(0, x2, 2),
              le::design_column(0, z, 6),   le::design_column(1, one, 3), le::design_column(1, x1, 4),
              le::design_column(1, x2, 5)};
  s.param_value = {0, 1};
  s.distrib_instance = le::make_row_distrib_instance(mult_t(3, static_cast<double>(trials)));
  check_kinked_model<le::distrib_list<mult_t>>("multinomial", le::build_row_model(s, 2, 8), lasso_and_ridge(1.0 / 25.0, 6),
                                               std::vector<double>(7, 0.0), {std::log(0.5), 0.2}, 1.5e-8, 7.5e-10);
}
