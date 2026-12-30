// Fits of a bivariate Gaussian whose second component is censored, against the same likelihood written as the product of
// the density of the first component and a univariate censored regression of the second on it; the refusals.
#include "censored_vector_instances.hpp"
#include "vector_fit_common.hpp"

#include <laplace/distrib/censored.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/mv_censored.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace vector_fit_test;
using cens1_t = ld::mv_censored_distrib<mvg1_t>;
using cens2_t = ld::mv_censored_distrib<mvg2_t>;
using cens_list = le::distrib_list<cens1_t, cens2_t>;
using tobit_list = le::distrib_list<ld::censored_distrib<ld::gaussian1_distrib>>;

const double inf = std::numeric_limits<double>::infinity();

template <class D>
le::row_model intercept_model(const std::vector<double>& lower, const std::vector<double>& upper, int d, const D& law,
                              int index) {
  const int n = static_cast<int>(lower.size()) / d, P = d + d * (d + 1) / 2;
  le::row_model_spec s;
  s.n_predictors = P;
  s.distrib = index;
  s.response_dimension = d;
  s.y = lower;
  s.n_global = P;
  for (int r = 0; r < P; ++r) {
    s.design.push_back(le::design_column(r, std::vector<double>(n, 1.0), r));
    s.param_value.push_back(r);
  }
  for (int j = 0; j < d; ++j) {
    std::vector<double> c(n);
    for (int i = 0; i < n; ++i) c[i] = upper[static_cast<std::size_t>(i) * d + j];
    s.data_column.push_back(c);
    s.distrib_data.push_back(j);
  }
  s.distrib_instance = le::make_row_distrib_instance(law);
  return le::build_row_model(s, P, 8);
}

// `every`: the second component is censored in every unit
void check_against_regression(bool every, std::uint64_t seed) {
  constexpr int n = 160;
  engine_test::rng r(seed);
  std::vector<double> lower(2 * n), upper(2 * n), y1(n), lo(n), up(n);
  double m1 = 0.0, s11 = 0.0;
  for (int i = 0; i < n; ++i) {
    y1[i] = 0.4 + 0.8 * r.norm();
    const double y2 = -0.7 + 0.6 * y1[i] + 0.5 * r.norm();
    if (y2 < -1.2) lo[i] = -inf, up[i] = -1.2;
    else if (y2 > 0.2) lo[i] = 0.2, up[i] = inf;
    else if (every || i % 2 == 0) lo[i] = 0.4 * std::floor(y2 / 0.4), up[i] = lo[i] + 0.4;
    else lo[i] = up[i] = y2;
    if (i % 11 == 0) lo[i] = -inf, up[i] = inf;  // missing
    m1 += y1[i] / n;
    lower[2 * i] = upper[2 * i] = y1[i];
    lower[2 * i + 1] = i % 22 == 0 ? std::nan("") : lo[i];
    upper[2 * i + 1] = up[i];
  }
  for (int i = 0; i < n; ++i) s11 += (y1[i] - m1) * (y1[i] - m1) / n;

  le::row_model_spec s;
  s.n_predictors = 2;
  s.distrib = 0;
  s.y = lo;
  s.n_global = 3;
  const std::vector<double> one(n, 1.0);
  s.design = {le::design_column(0, one, 0), le::design_column(0, y1, 1), le::design_column(1, one, 2)};
  s.nodes = {make_link_node(1, lb::scalar_bijector_map::log)};
  s.param_value = {0, 2};
  s.data_column = {up};
  s.distrib_data = {0};
  s.distrib_instance = le::make_row_distrib_instance(ld::censored(ld::gaussian1_distrib{0.0, 1.0}));
  const le::row_model reg = le::build_row_model(s, 2, 8);
  le::row_model_objective<tobit_list, lo::sparse_curvature_matrix> o(reg, {});
  const auto f = le::fit_inner(o, vec({-0.7, 0.6, std::log(0.5)}), tight()).optimizer;
  REQUIRE(lo::optimizer_succeeded(f.status));
  const double a = f.point(0), b = f.point(1), v = std::exp(2 * f.point(2));
  const double value = f.value + 0.5 * n * (std::log(2 * std::numbers::pi * s11) + 1);
  const std::vector<double> S = {s11, b * s11, b * s11, v + b * b * s11};

  for (int k = 0; k < 2; ++k) {
    const le::row_model m = k == 0 ? intercept_model(lower, upper, 2, cens1_t(mvg1_t(log_chol(2))), 0)
                                   : intercept_model(lower, upper, 2, cens2_t(mvg2_t(log_chol(2))), 1);
    double obj = 0.0;
    const std::vector<double> est = fit_from_data<cens_list>(m, obj);
    std::vector<double> ref = {m1, a + b * m1};
    for (double t : log_chol_coordinates(k == 0 ? S : spd_inverse(S, 2), 2)) ref.push_back(t);
    double err = 0.0;
    for (int j = 0; j < 5; ++j) err = std::max(err, std::abs(est[j] - ref[j]) / (1.0 + std::abs(ref[j])));
    MESSAGE("form ", k, ": estimate error ", err, ", objective error ", std::abs(obj - value) / std::abs(value));
    CHECK(err <= 1e-13);
    CHECK(std::abs(obj - value) <= 1e-13 * std::abs(value));
  }
}

std::string refusal(const std::vector<double>& lower, const std::vector<double>& upper, int d) {
  try {
    intercept_model(lower, upper, d, cens1_t(mvg1_t(log_chol(d))), 0);
  } catch (const std::invalid_argument& e) {
    return e.what();
  }
  return "";
}

}  // namespace

TEST_CASE("engine vector: Gaussian fit with the second component censored in some units, against a censored regression") {
  check_against_regression(false, 2026122391ULL);
}

TEST_CASE("engine vector: Gaussian fit with the second component censored in every unit, against a censored regression") {
  check_against_regression(true, 2026122392ULL);
}

TEST_CASE("engine vector: records of a censored Gaussian refused when the model is built") {
  const double nan = std::nan("");
  CHECK(refusal({0, 1, 0, nan}, {0, 1, 0, 2}, 2).find("unit 1, component 1: the lower end is NaN") != std::string::npos);
  CHECK(refusal({0, 1, 0, 3}, {0, 1, 0, 2}, 2).find("unit 1, component 1: the lower end is above") != std::string::npos);
  CHECK(refusal({0, -inf, 1, -inf}, {0, inf, 1, inf}, 2).find("component 1 is missing in every unit") != std::string::npos);
  CHECK(refusal({0, 1, 2, 3, 0, 1, 2, 3}, {0, 1, 2, 3, 1, 2, 3, 4}, 4).find("unit 1 has 4 censored") != std::string::npos);
  CHECK(refusal({0, 1, 0, 3}, {0, 1, 0, inf}, 2) == "");

  // without the upper ends
  le::row_model_spec s;
  s.n_predictors = 5;
  s.response_dimension = 2;
  s.y = {0, 1, 2, 3};
  s.n_global = 5;
  for (int r = 0; r < 5; ++r) s.design.push_back(le::design_column(r, {1.0, 1.0}, r)), s.param_value.push_back(r);
  s.distrib_instance = le::make_row_distrib_instance(cens1_t(mvg1_t(log_chol(2))));
  std::string message;
  try {
    le::build_row_model(s, 5, 8);
  } catch (const std::invalid_argument& e) {
    message = e.what();
  }
  CHECK(message.find("needs 2 lower ends") != std::string::npos);

  // no expected information
  message.clear();
  const auto censored_model = intercept_model({0, 1, 0, 3}, {0, 1, 0, inf}, 2, cens1_t(mvg1_t(log_chol(2))), 0);
  try {
    le::row_model_objective<cens_list, lo::sparse_curvature_matrix> o(censored_model, {}, {}, le::row_curvature::expected);
  } catch (const std::invalid_argument& e) {
    message = e.what();
  }
  INFO(message);
  CHECK(message.find("censored") != std::string::npos);
}
