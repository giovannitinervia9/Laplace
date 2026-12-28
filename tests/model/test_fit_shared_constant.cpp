// fit() on models where an equation has a constant and reads the predictor of the mean, against a direct maximization of
// the log-likelihood written here.
#include "fit_common.hpp"

#include <functional>

using namespace fit_test;

namespace {

constexpr double bound_shared = 1e-10;

// Newton's method with differences of fourth order for the gradient and of second order for the second derivatives.
numbers maximum_of(const std::function<double(const numbers&)>& f, numbers x) {
  const std::size_t n = x.size();
  const auto at = [&](std::size_t i, double a, std::size_t j, double b) {
    numbers p = x;
    p[i] += a, p[j] += b;
    return f(p);
  };
  constexpr double h = 1e-3;
  double largest = 1.0;
  for (int step = 0; step < 50 && largest > 1e-10; ++step) {
    std::vector<numbers> a(n, numbers(n + 1));  // minus the second derivatives, and the gradient
    for (std::size_t i = 0; i < n; ++i) {
      a[i][n] = (8.0 * (at(i, h, i, 0) - at(i, -h, i, 0)) - (at(i, 2 * h, i, 0) - at(i, -2 * h, i, 0))) / (12.0 * h);
      for (std::size_t j = 0; j < n; ++j)
        a[i][j] = -(at(i, h, j, h) - at(i, h, j, -h) - at(i, -h, j, h) + at(i, -h, j, -h)) / (4.0 * h * h);
    }
    for (std::size_t k = 0; k < n; ++k)
      for (std::size_t i = 0; i < n; ++i) {
        if (i == k) continue;
        const double m = a[i][k] / a[k][k];
        for (std::size_t j = k; j <= n; ++j) a[i][j] -= m * a[k][j];
      }
    largest = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      const double d = a[i][n] / a[i][i];
      x[i] += d, largest = std::fmax(largest, std::fabs(d));
    }
  }
  REQUIRE(largest <= 1e-10);
  return x;
}

struct shared_data {
  numbers x, y, y2;
  lm::data_table table;
  explicit shared_data(double b) {  // log sigma = -1 + b mu
    et::rng r(57);
    for (int i = 0; i < 300; ++i) {
      x.push_back(2.0 * r.unif() - 1.0);
      const double mu = 0.3 + 0.8 * x.back(), z = r.norm(), rho = std::tanh(0.2 + b * mu);
      y.push_back(mu + std::exp(-1.0 + b * mu) * z);
      y2.push_back(rho * z + std::sqrt(1.0 - rho * rho) * r.norm());
    }
    table.add_column("x", x);
    table.add_column("y", y);
    table.add_column("y2", y2);
  }
  // of m0, m1, a and b, or of the first three with b = 1
  double scale_model(const numbers& p) const {
    double sum = 0.0;
    for (std::size_t i = 0; i < x.size(); ++i) {
      const double mu = p[0] + p[1] * x[i], s = p[2] + (p.size() > 3 ? p[3] : 1.0) * mu;
      const double z = (y[i] - mu) * std::exp(-s);
      sum -= s + 0.5 * z * z;
    }
    return sum;
  }
};

lm::term_sum line() { return lm::intercept_term() + lm::linear_term("x"); }
const lm::fit_options tight = {.method = lm::fit_method::penalized_likelihood, .inner_tolerance = 1e-12};

void check_line(const lm::fitted_model& f, const numbers& p) {
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  check_close("m0", coefficient(f, "eta", "intercept"), p[0], bound_shared);
  check_close("m1", coefficient(f, "eta", "x"), p[1], bound_shared);
}

}  // namespace

TEST_CASE("fit: the scale reads the predictor of the mean beside a constant of its own") {
  const shared_data d(1.0);
  lm::model_description m;
  const auto eta = m.value("eta", line());
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = eta;
  m.parameter("sigma") = lm::intercept_term() + eta;
  const lm::fitted_model f = lm::fit(m, d.table, tight);
  const numbers p = maximum_of([&](const numbers& q) { return d.scale_model(q); }, {0.3, 0.8, -1.0});
  check_line(f, p);
  check_close("a", coefficient(f, "sigma", "intercept"), p[2], bound_shared);
}

TEST_CASE("fit: the scale reads a multiple of the predictor of the mean beside a constant") {
  const shared_data d(0.5);
  lm::model_description m;
  const auto eta = m.value("eta", line());
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = eta;
  m.parameter("sigma") =
      lm::intercept_term() + lm::formula_term("b * e", {{"b", lm::intercept_term(), {}, 0.1}, {"e", eta}});
  const lm::fitted_model f = lm::fit(m, d.table, tight);
  const numbers p = maximum_of([&](const numbers& q) { return d.scale_model(q); }, {0.3, 0.8, -1.0, 0.5});
  check_line(f, p);
  check_close("a", coefficient(f, "sigma", "intercept"), p[2], bound_shared);
  check_close("b", coefficient(f, "sigma.b", "intercept"), p[3], bound_shared);
}

TEST_CASE("fit: the correlation of two responses reads the predictor of a mean beside a constant") {
  const shared_data d(0.5);
  lm::model_description m;
  const auto eta = m.value("eta", line());
  m.response(lm::column_response({"y", "y2"}), lm::mvgaussian_distrib());
  m.parameter("y.mu") = eta;
  m.parameter("correlation") = lm::intercept_term() + eta;
  const lm::fitted_model f = lm::fit(m, d.table, tight);
  // m0, m1, the mean of y2, the logarithms of the two standard deviations, a
  const numbers p = maximum_of(
      [&](const numbers& q) {
        double sum = 0.0;
        for (std::size_t i = 0; i < d.x.size(); ++i) {
          const double mu = q[0] + q[1] * d.x[i], rho = std::tanh(q[5] + mu);
          const double z = (d.y[i] - mu) * std::exp(-q[3]), w = (d.y2[i] - q[2]) * std::exp(-q[4]);
          sum -= q[3] + q[4] + 0.5 * std::log1p(-rho * rho) + 0.5 * (z * z - 2.0 * rho * z * w + w * w) / (1.0 - rho * rho);
        }
        return sum;
      },
      {0.3, 0.8, 0.0, -0.7, 0.0, 0.0});
  check_line(f, p);
  check_close("a", coefficient(f, "correlation", "intercept"), p[5], bound_shared);
}

// A curve has a straight line without a penalty, so the line of the mean only moves it: the model is that of a scale
// without the predictor of the mean, with the same fitted values and the same criterion. This asks that the constant of
// the scale and the line of the curve are integrated as m0 and m1 are: on the criterion, a and a + m0 are held fixed in two
// different integrals.
TEST_CASE("fit: the scale reads the predictor of the mean beside a smooth of the same column") {
  const shared_data d(0.5);
  const auto fitted = [&](bool with_predictor) {
    lm::model_description m;
    const auto eta = m.value("eta", line());
    m.response("y", lm::named_distrib("gaussian1"));
    m.parameter("mu") = eta;
    const lm::term_sum scale = lm::intercept_term().role(lm::integrated) +
                                lm::smooth_term("x", {.dimension = 6}).role(lm::integrated);
    m.parameter("sigma") = with_predictor ? scale + eta : scale;
    return lm::fit(m, d.table, {.inner_tolerance = 1e-12});
  };
  const lm::fitted_model with = fitted(true), without = fitted(false);
  REQUIRE(with.certificate().state == without.certificate().state);
  check_close("criterion", with.criterion().value, without.criterion().value, bound_shared);
  for (const char* parameter : {"mu", "sigma"}) {
    const numbers &a = with.row_table().numbers(parameter), &b = without.row_table().numbers(parameter);
    double worst = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) worst = std::fmax(worst, relative(a[i], b[i]));
    check_close(parameter, worst, 0.0, bound_shared);
  }
}
