// The laws of the units with a vector response, against closed forms: Gaussian (complete, with missing and with censored
// components), Student t, Dirichlet.
#include "unit_values_common.hpp"
#include "vector_instances.hpp"
#include "vector_unit_common.hpp"

#include <laplace/distrib/mv_censored.hpp>

namespace {
using namespace unit_values_test;
using vector_unit_test::dir_t;
using vector_unit_test::mvg1_t;
using vector_unit_test::mvt1_t;
constexpr double bound = 1e-13;

// the lower Cholesky factor of a 2 x 2 matrix at its three coordinates
struct factor {
  double l11, l21, l22;
  explicit factor(const double* t) : l11(std::exp(t[0])), l21(t[1]), l22(std::exp(t[2])) {}
  double sd2() const { return std::hypot(l21, l22); }
  double quadratic(double r1, double r2) const {
    const double a = r1 / l11, b = (r2 - l21 * a) / l22;
    return a * a + b * b;
  }
  double log_det() const { return std::log(l11 * l22); }
};

// the case with its law held by the model, as the passes over a list need
template <class D>
vector_unit_test::vector_case<D> with_law(vector_unit_test::vector_case<D> c) {
  c.model.distrib_instance = le::make_row_distrib_instance(c.law);
  return c;
}
}  // namespace

TEST_CASE("engine unit values: bivariate Gaussian, complete and with missing components") {
  const auto complete = vector_unit_test::make_model_mvgaussian1();
  for (const bool missing : {false, true}) {
    const auto c = with_law(missing ? vector_unit_test::with_missing(complete) : complete);
    const auto law = [&](int i, const double* eta) {
      const factor L(eta + 2);
      const double y1 = c.spec.y[i], y2 = c.spec.data_column[0][i];
      double l = 0.0;
      if (!std::isnan(y1) && !std::isnan(y2)) l = -0.5 * L.quadratic(y1 - eta[0], y2 - eta[1]) - log_2pi - L.log_det();
      else if (!std::isnan(y1)) l = log_normal(y1, eta[0], L.l11);
      else if (!std::isnan(y2)) l = log_normal(y2, eta[1], L.sd2());
      return host_unit{{eta, eta + 5}, l};
    };
    check_units<le::distrib_list<mvg1_t>>(c.name, c.model, c.spec, c.x, law, bound);
  }
}

TEST_CASE("engine unit values: bivariate Gaussian with the second component censored") {
  using cens_t = ld::mv_censored_distrib<mvg1_t>;
  static_assert(le::detail_vector::has_unit_data_size<cens_t> && !le::detail_vector::has_unit_data_size<mvg1_t>);
  auto c = vector_unit_test::make_model_mvgaussian1();
  auto& s = c.spec;
  std::vector<double> &lower = s.data_column[0], u1 = s.y, u2 = lower;
  for (std::size_t i = 0; i < u2.size(); ++i) {
    if (i % 4 == 1) u2[i] = ld::distrib_infinity;
    if (i % 4 == 2) lower[i] = -ld::distrib_infinity;
    if (i % 4 == 3) u2[i] = lower[i] + 0.5;
  }
  const std::vector<double> low = lower;
  s.data_column.push_back(u1), s.data_column.push_back(u2);
  s.distrib_data = {0, 1, 2};
  s.distrib_instance = le::make_row_distrib_instance(cens_t(c.law));
  const le::row_model m = le::build_row_model(s, 5, 8);
  const auto law = [&](int i, const double* eta) {
    const factor L(eta + 2);
    const double r1 = s.y[i] - eta[0];
    if (low[i] == u2[i])
      return host_unit{{eta, eta + 5}, -0.5 * L.quadratic(r1, low[i] - eta[1]) - log_2pi - L.log_det()};
    const double mean = eta[1] + L.l21 * r1 / L.l11;  // of the second component given the first
    const auto tail = [&](double y) { return 0.5 * std::erfc((y - mean) / (L.l22 * std::sqrt(2.0))); };
    return host_unit{{eta, eta + 5}, log_normal(s.y[i], eta[0], L.l11) + std::log(tail(low[i]) - tail(u2[i]))};
  };
  check_units<le::distrib_list<cens_t>>("censored", m, s, c.x, law, bound);
}

TEST_CASE("engine unit values: bivariate Student t") {
  const auto c = with_law(vector_unit_test::make_model_mvstudent_t1());
  const auto law = [&](int i, const double* eta) {
    const factor L(eta + 2);
    const double nu = std::exp(eta[5]);
    const double q = L.quadratic(c.spec.y[i] - eta[0], c.spec.data_column[0][i] - eta[1]);
    // Gamma(nu / 2 + 1) / Gamma(nu / 2) = nu / 2, so the constant is that of 1 / (2 pi)
    return host_unit{{eta[0], eta[1], eta[2], eta[3], eta[4], nu},
                     -log_2pi - L.log_det() - 0.5 * (nu + 2.0) * std::log1p(q / nu)};
  };
  check_units<le::distrib_list<mvt1_t>>(c.name, c.model, c.spec, c.x, law, bound);
}

TEST_CASE("engine unit values: Dirichlet") {
  const auto c = with_law(vector_unit_test::make_model_dirichlet());
  const auto law = [&](int i, const double* eta) {
    const double phi = std::exp(eta[2]), e0 = std::exp(eta[0]), e1 = std::exp(eta[1]), t = 1.0 + e0 + e1;
    const double a[3] = {phi * e0 / t, phi * e1 / t, phi / t};
    const double y[3] = {c.spec.y[i], c.spec.data_column[0][i], c.spec.data_column[1][i]};
    double l = std::lgamma(phi);
    for (int j = 0; j < 3; ++j) l += (a[j] - 1.0) * std::log(y[j]) - std::lgamma(a[j]);
    return host_unit{{eta[0], eta[1], phi}, l};
  };
  check_units<le::distrib_list<dir_t>>(c.name, c.model, c.spec, c.x, law, bound);
}
