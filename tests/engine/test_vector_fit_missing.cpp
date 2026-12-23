// Fits of a bivariate Gaussian whose second component is missing in some units, against the closed form of a monotone
// pattern (Anderson 1957: the mean and variance of the first component from every unit, the regression of the second on
// the first from the complete ones), and the refusals of the laws that admit no missing component.
#include "vector_fit_common.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace vector_fit_test;
using gauss_list = le::distrib_list<mvg1_t, mvg2_t>;

constexpr double bound_estimate = 1e-13;
constexpr double bound_value = 5e-14;

template <class D>
le::row_model intercept_model(const std::vector<double>& y, int d, int P, const D& law, int index) {
  const int n = static_cast<int>(y.size()) / d;
  le::row_model_spec s;
  s.n_predictors = P;
  s.distrib = index;
  s.response_dimension = d;
  s.y = y;
  s.n_global = P;
  for (int r = 0; r < P; ++r) {
    s.design.push_back(le::design_column(r, std::vector<double>(n, 1.0), r));
    s.param_value.push_back(r);
  }
  s.distrib_instance = le::make_row_distrib_instance(law);
  return le::build_row_model(s, P, 8);
}

template <class D>
void check_refused(const char* name, const std::vector<double>& y, int d, int P, const D& law) {
  const le::row_model m = intercept_model(y, d, P, law, 0);
  std::string message;
  try {
    le::row_model_objective<le::distrib_list<D>, lo::sparse_curvature_matrix> o(m, {});
    o.value(vec(std::vector<double>(P, 0.5)));
  } catch (const std::invalid_argument& e) {
    message = e.what();
  }
  INFO(name, ": ", message);
  CHECK(message.find("missing component") != std::string::npos);
}

}  // namespace

TEST_CASE("engine vector: Gaussian fit with the second component missing in some units, against the closed form") {
  constexpr int n = 120;
  engine_test::rng r(2026122382ULL);
  std::vector<double> y(2 * n);
  double nc = 0, m1 = 0, c1 = 0, c2 = 0;
  for (int i = 0; i < n; ++i) {
    y[2 * i] = 0.4 + 0.8 * r.norm();
    y[2 * i + 1] = -0.7 + 0.6 * y[2 * i] + 0.5 * r.norm();
    m1 += y[2 * i] / n;
    if (i % 3 == 0) y[2 * i + 1] = std::nan("");
    else nc += 1, c1 += y[2 * i], c2 += y[2 * i + 1];
  }
  c1 /= nc, c2 /= nc;
  double s11 = 0, q11 = 0, q12 = 0, q22 = 0;
  for (int i = 0; i < n; ++i) {
    s11 += (y[2 * i] - m1) * (y[2 * i] - m1) / n;
    if (i % 3 == 0) continue;
    q11 += (y[2 * i] - c1) * (y[2 * i] - c1) / nc;
    q12 += (y[2 * i] - c1) * (y[2 * i + 1] - c2) / nc;
    q22 += (y[2 * i + 1] - c2) * (y[2 * i + 1] - c2) / nc;
  }
  const double b = q12 / q11, v = q22 - b * q12;
  const std::vector<double> S = {s11, b * s11, b * s11, v + b * b * s11};
  const double value = 0.5 * n * (std::log(2 * std::numbers::pi * s11) + 1) + 0.5 * nc * (std::log(2 * std::numbers::pi * v) + 1);

  for (int k = 0; k < 2; ++k) {
    const le::row_model m = k == 0 ? intercept_model(y, 2, 5, mvg1_t(log_chol(2)), 0) : intercept_model(y, 2, 5, mvg2_t(log_chol(2)), 1);
    double obj = 0.0;
    const std::vector<double> est = fit_from_data<gauss_list>(m, obj);
    std::vector<double> ref = {m1, c2 + b * (m1 - c1)};
    for (double t : log_chol_coordinates(k == 0 ? S : spd_inverse(S, 2), 2)) ref.push_back(t);
    double err = 0.0;
    for (int j = 0; j < 5; ++j) err = std::max(err, std::abs(est[j] - ref[j]) / (1.0 + std::abs(ref[j])));
    MESSAGE("form ", k, ": estimate error ", err, ", objective error ", std::abs(obj - value) / std::abs(value));
    CHECK(err <= bound_estimate);
    CHECK(std::abs(obj - value) <= bound_value * std::abs(value));

    // a unit without observed components changes nothing
    std::vector<double> y1 = y;
    y1.insert(y1.end(), {std::nan(""), std::nan("")});
    const le::row_model m_more = k == 0 ? intercept_model(y1, 2, 5, mvg1_t(log_chol(2)), 0) : intercept_model(y1, 2, 5, mvg2_t(log_chol(2)), 1);
    le::row_model_objective<gauss_list, lo::sparse_curvature_matrix> o(m_more, {});
    CHECK(std::abs(o.value(vec(est)) - obj) <= 1e-14 * std::abs(obj));
  }
}

TEST_CASE("engine vector: fits without x0 with a component observed in few units, against a fit from the estimates") {
  constexpr int n = 200;
  engine_test::rng r(2026122383ULL);
  std::vector<double> y(3 * n);
  for (int i = 0; i < n; ++i) {
    const double w = std::sqrt(5.0 / (std::pow(r.norm(), 2) + std::pow(r.norm(), 2) + std::pow(r.norm(), 2) + std::pow(r.norm(), 2) + std::pow(r.norm(), 2)));
    const double e0 = 30.0 * w * r.norm(), e1 = 0.02 * w * r.norm(), e2 = 5.0 * w * r.norm();
    y[3 * i] = 500.0 + e0;
    y[3 * i + 1] = i % 25 == 0 ? -7.0 + 0.0004 * e0 + e1 : std::nan("");  // 8 units
    y[3 * i + 2] = i % 3 == 1 ? std::nan("") : 40.0 + 0.1 * e0 + e2;
  }
  double obj1 = 0.0, obj2 = 0.0;
  const auto est1 = fit_from_data<gauss_list>(intercept_model(y, 3, 9, mvg1_t(log_chol(3)), 0), obj1);
  const auto est2 = fit_from_data<gauss_list>(intercept_model(y, 3, 9, mvg2_t(log_chol(3)), 1), obj2);
  CHECK(std::abs(obj1 - obj2) <= 1e-11 * std::abs(obj1));  // one law, two parametrizations
  for (int j = 0; j < 3; ++j) CHECK(std::abs(est1[j] - est2[j]) <= 1e-9 * std::abs(est1[j]));
  CHECK(std::abs(est1[1] + 7.0) < 0.2);
}

TEST_CASE("engine vector: a component missing in every unit is refused, an infinite value is not missing") {
  const double nan = std::nan(""), inf = std::numeric_limits<double>::infinity();
  std::string message;
  try {
    intercept_model({1.0, nan, 2.0, nan}, 2, 5, mvg1_t(log_chol(2)), 0);
  } catch (const std::invalid_argument& e) {
    message = e.what();
  }
  INFO(message);
  CHECK(message.find("component 1") != std::string::npos);
  CHECK_FALSE(intercept_model({1.0, inf, 2.0, 0.5}, 2, 5, mvg1_t(log_chol(2)), 0).view.has_missing);
  CHECK(intercept_model({1.0, nan, 2.0, 0.5}, 2, 5, mvg1_t(log_chol(2)), 0).view.has_missing);
}

TEST_CASE("engine vector: the multinomial and the Dirichlet refuse a missing component") {
  check_refused("multinomial", {1, 2, 3, 2, std::nan(""), 1}, 3, 2, mult_t(3, 6.0));
  check_refused("dirichlet", {0.2, 0.3, 0.5, 0.2, std::nan(""), 0.1}, 3, 3, dir_t(3));
}
