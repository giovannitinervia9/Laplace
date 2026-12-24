// A lasso on the slopes of the two means of a bivariate Gaussian with censored components: the criterion with the cubic
// correction, its gradient and its Hessian against differences.
#include "vector_kinked_common.hpp"

#include <laplace/distrib/mv_censored.hpp>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace vector_kinked_test;

using cens_t = ld::mv_censored_distrib<mvg1_t>;

void check_gaussian(const char* name) {
  const double inf = std::numeric_limits<double>::infinity();
  constexpr int n = 200;
  engine_test::rng r(2026122361ULL);
  std::vector<double> one(n, 1.0), x1(n), x2(n), z(n), y(2 * n), up0(n), up1(n);
  for (int i = 0; i < n; ++i) {
    x1[i] = r.norm(), x2[i] = r.norm(), z[i] = r.unif() - 0.5;
    const double e0 = std::exp(-0.2 + 0.8 * z[i]) * r.norm(), e1 = 0.7 * r.norm();
    y[2 * i] = 1.0 + 0.8 * x1[i] + e0;
    y[2 * i + 1] = -0.3 - 0.5 * x2[i] + 0.4 * e0 + e1;
    up0[i] = y[2 * i], up1[i] = y[2 * i + 1];
    if (i % 5 == 1 || i % 5 == 3) up0[i] = inf;                     // right-censored
    if (i % 5 == 2 || i % 5 == 3) up1[i] += 0.5, y[2 * i + 1] -= 0.4;  // in an interval
    if (i % 5 == 4 && i % 2 == 0) y[2 * i] = std::nan(""), up0[i] = inf;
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
  s.data_column = {up0, up1};
  s.distrib_data = {0, 1};
  s.distrib_instance = le::make_row_distrib_instance(cens_t(mvg1_t(log_chol(2))));
  check_kinked_model<le::distrib_list<cens_t>>(name, le::build_row_model(s, 5, 8), lasso_and_ridge(1.0 / 25.0, 7),
                                               std::vector<double>(10, 0.0), {std::log(0.5), 1.0}, 1.5e-8, 7.5e-10);
}

// d = 3, k censored components in the last unit and at most two in the others
le::row_model three_components(int k) {
  constexpr int n = 60, d = 3, P = 9;
  const double inf = std::numeric_limits<double>::infinity();
  engine_test::rng r(2026122362ULL);
  std::vector<double> y(d * n);
  std::vector<std::vector<double>> up(d, std::vector<double>(n));
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < d; ++j) {
      up[j][i] = y[d * i + j] = 0.3 + r.norm();
      if (i == n - 1 ? j < k : j < i % 3) up[j][i] = inf;
    }
  le::row_model_spec s;
  s.n_predictors = P;
  s.distrib = 0;
  s.response_dimension = d;
  s.y = y;
  s.n_global = P;
  for (int j = 0; j < P; ++j) {
    s.design.push_back(le::design_column(j, std::vector<double>(n, 1.0), j));
    s.param_value.push_back(j);
  }
  s.data_column = up;
  s.distrib_data = {0, 1, 2};
  s.distrib_instance = le::make_row_distrib_instance(cens_t(mvg1_t(log_chol(d))));
  return le::build_row_model(s, P, 8);
}

// what the default correction, cubic on the orthant sum, says of the model; empty when it is evaluated
std::string cubic_refusal(const le::row_model& m) {
  le::laplace_marginal_criterion<le::distrib_list<cens_t>> c(
      m, {engine_test::univariate_prior(ld::laplace1_distrib{}, 1, 1, 1, {-1}, {0.04})}, {}, {0}, {},
      std::vector<double>(9, 0.0), tight());
  c.set_kink_integral(le::marginal_kink_integral::orthant_sum);
  std::string message;
  try {
    const double v = c.value(vec({0.0}));  // outside CHECK, which would take the exception
    CHECK(std::isfinite(v));
  } catch (const std::invalid_argument& e) {
    message = e.what();
  }
  c.set_kink_correction(le::marginal_kink_correction::none);
  CHECK(std::isfinite(c.value(vec({0.0}))));
  return message;
}

}  // namespace

TEST_CASE("engine vector kinked: the cubic correction is refused with three censored components in a unit") {
  CHECK(cubic_refusal(three_components(2)) == "");
  const std::string message = cubic_refusal(three_components(3));
  INFO(message);
  CHECK(message.find("more than two censored components in a unit (unit 59 is the first)") != std::string::npos);
  CHECK(message.find("marginal_kink_correction::none") != std::string::npos);
}

TEST_CASE("engine vector kinked: censored mvgaussian1, d = 2, a lasso on the slopes of both means") {
  check_gaussian("censored mvgaussian1");
}
