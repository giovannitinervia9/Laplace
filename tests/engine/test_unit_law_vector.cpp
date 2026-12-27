// The unit law operations on laws of several numbers: means and variances per component against their closed forms, and
// draws whose sample moments agree with them.
#include <doctest/doctest.h>

#include <laplace/distrib/multinomial.hpp>
#include <laplace/distrib/mvgaussian1.hpp>
#include <laplace/distrib/mvstudent_t1.hpp>
#include <laplace/engine/unit_law_operations.hpp>
#include <laplace/pdmat/unstructured.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace {

namespace le = laplace::engine;
namespace ld = laplace::distrib;
using matrix = laplace::pdmat::unstructured_pdmat<laplace::bijector::log_cholesky_bijector>;

le::unit_law_rows repeated(const std::vector<double>& parameters, int n) {
  le::unit_law_rows u;
  u.n_units = n;
  for (int i = 0; i < n; ++i) u.parameters.insert(u.parameters.end(), parameters.begin(), parameters.end());
  return u;
}

// n draws of one law: every sample mean within 4.5 standard errors of the mean, and the sample variances within 4.5 of
// theirs, taken from the sample's fourth moment
void check_draws(const std::vector<double>& y, const std::vector<double>& mean, const std::vector<double>& variance) {
  const std::size_t d = mean.size(), n = y.size() / d;
  for (std::size_t k = 0; k < d; ++k) {
    double m = 0.0, v = 0.0, q = 0.0;
    for (std::size_t i = 0; i < n; ++i) m += y[i * d + k] / static_cast<double>(n);
    for (std::size_t i = 0; i < n; ++i) {
      const double e = (y[i * d + k] - mean[k]) * (y[i * d + k] - mean[k]);
      v += e / static_cast<double>(n);
      q += e * e / static_cast<double>(n);
    }
    INFO("k = ", k, ", m = ", m, ", mean[k] = ", mean[k], ", v = ", v, ", variance[k] = ", variance[k]);
    CHECK(std::fabs(m - mean[k]) <= 4.5 * std::sqrt(variance[k] / static_cast<double>(n)));
    CHECK(std::fabs(v - variance[k]) <= 4.5 * std::sqrt((q - v * v) / static_cast<double>(n)));
  }
}

// a unit with these parameters, another with a NaN, a third like the first; then draws of the first
void check_vector_law(const le::unit_law_operations& ops, const le::row_distrib_instance& law,
                      const std::vector<double>& parameters, const std::vector<double>& mean,
                      const std::vector<double>& variance) {
  const std::size_t d = mean.size();
  le::unit_law_rows u = repeated(parameters, 3);
  u.parameters[parameters.size()] = std::numeric_limits<double>::quiet_NaN();
  const auto m = ops.unit_means_and_variances(law, u);
  const auto y = ops.unit_draws(law, u, 3, 0);
  REQUIRE(m.size() == 6 * d);
  REQUIRE(y.size() == 3 * d);
  for (std::size_t k = 0; k < d; ++k) {
    CHECK(m[k] == doctest::Approx(mean[k]).epsilon(1e-13));
    CHECK(m[d + k] == doctest::Approx(variance[k]).epsilon(1e-13));
    CHECK(m[4 * d + k] == m[k]);
    CHECK(m[5 * d + k] == m[d + k]);
    CHECK(m[2 * d + k] != m[2 * d + k]);
    CHECK(m[3 * d + k] != m[3 * d + k]);
    CHECK(y[d + k] != y[d + k]);
  }
  const int n = 20000;
  const auto all = ops.unit_draws(law, repeated(parameters, n), 11, 5);
  check_draws(all, mean, variance);
  // the same draws in two calls
  auto first = ops.unit_draws(law, repeated(parameters, 700), 11, 5);
  const auto second = ops.unit_draws(law, repeated(parameters, n - 700), 11, 705);
  first.insert(first.end(), second.begin(), second.end());
  CHECK(first == all);
}

const std::vector<double> covariance{1.44, 0.6, 0.81, -0.3, 0.1, 0.25};  // packed by rows of the lower triangle

}  // namespace

TEST_CASE("engine unit law: a Gaussian vector") {
  const matrix s(3);
  std::vector<double> par{1.0, -2.0, 0.5};
  par.resize(3 + static_cast<std::size_t>(s.n_params()));
  s.params_from_matrix(covariance.data(), par.data() + 3);
  check_vector_law(le::unit_law_operations_on<ld::mvgaussian1_distrib<matrix>>(),
                   le::make_row_distrib_instance(ld::mvgaussian1_distrib<matrix>(s)), par, {1.0, -2.0, 0.5},
                   {1.44, 0.81, 0.25});
}

TEST_CASE("engine unit law: a Student t vector") {
  const matrix s(3);
  std::vector<double> par{1.0, -2.0, 0.5};
  par.resize(3 + static_cast<std::size_t>(s.n_params()));
  s.params_from_matrix(covariance.data(), par.data() + 3);
  par.push_back(9.0);  // nu: the covariance is nu / (nu - 2) times the matrix
  const auto& ops = le::unit_law_operations_on<ld::mvstudent_t1_distrib<matrix>>();
  const auto law = le::make_row_distrib_instance(ld::mvstudent_t1_distrib<matrix>(s));
  check_vector_law(ops, law, par, {1.0, -2.0, 0.5}, {1.44 * 9 / 7, 0.81 * 9 / 7, 0.25 * 9 / 7});
  for (const double nu : {1.5, 2.0}) {
    par.back() = nu;
    const auto m = ops.unit_means_and_variances(law, repeated(par, 1));
    CHECK(m[0] == 1.0);
    for (std::size_t k = 3; k < 6; ++k) CHECK(m[k] == std::numeric_limits<double>::infinity());
  }
  par.back() = 1.0;
  for (const double v : ops.unit_means_and_variances(law, repeated(par, 1))) CHECK(v != v);
}

TEST_CASE("engine unit law: a multinomial") {
  // log(mu_a / mu_3) with mu = (0.2, 0.5, 0.3) and 7 trials
  const std::vector<double> par{std::log(0.2 / 0.3), std::log(0.5 / 0.3)};
  const auto& ops = le::unit_law_operations_on<ld::multinomial_distrib>();
  const auto law = le::make_row_distrib_instance(ld::multinomial_distrib(3, 7.0));
  check_vector_law(ops, law, par, {1.4, 3.5, 2.1}, {7 * 0.16, 7 * 0.25, 7 * 0.21});
  const auto y = ops.unit_draws(law, repeated(par, 50), 1, 0);
  for (std::size_t i = 0; i < 50; ++i) CHECK(y[3 * i] + y[3 * i + 1] + y[3 * i + 2] == 7.0);
}

TEST_CASE("engine unit law: a multinomial with the trials of each unit") {
  const std::vector<double> par{std::log(0.2 / 0.3), std::log(0.5 / 0.3)};
  const auto& ops = le::unit_law_operations_on<ld::multinomial_distrib>();
  const auto law = le::make_row_distrib_instance(ld::multinomial_distrib(3, 0.0));
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const std::vector<double> trials{1.0, 3.0, 50.0, 0.0, nan};
  le::unit_law_rows u = repeated(par, 5);
  u.data = trials;
  const auto m = ops.unit_means_and_variances(law, u);
  const auto y = ops.unit_draws(law, u, 9, 40);
  REQUIRE(m.size() == 30);
  REQUIRE(y.size() == 15);
  for (std::size_t i = 0; i < 3; ++i) {
    // the same unit under the law with these trials for every unit
    const auto one = le::make_row_distrib_instance(ld::multinomial_distrib(3, trials[i]));
    const auto draw = ops.unit_draws(one, repeated(par, 1), 9, 40 + i);
    const auto moments = ops.unit_means_and_variances(one, repeated(par, 1));
    for (std::size_t k = 0; k < 3; ++k) CHECK(y[3 * i + k] == draw[k]);
    for (std::size_t k = 0; k < 6; ++k) CHECK(m[6 * i + k] == doctest::Approx(moments[k]).epsilon(1e-14));
  }
  for (std::size_t k = 0; k < 3; ++k) {
    CHECK(y[9 + k] == 0.0);
    CHECK(y[12 + k] != y[12 + k]);
  }
  for (std::size_t k = 0; k < 6; ++k) {
    CHECK(m[18 + k] == 0.0);
    CHECK(m[24 + k] != m[24 + k]);
  }
}
