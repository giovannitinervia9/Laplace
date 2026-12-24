// The criterion with two nearly collinear explanatory variables under a lasso, both coefficients near their
// kinks: its gradient against central differences of its value, and its value from calls that ask for
// different orders of derivatives, which integrate the orthants with different nodes.

#include <doctest/doctest.h>

#include <laplace/distrib/laplace1.hpp>
#include <laplace/engine/marginal_criterion.hpp>

#include "engine_models.hpp"

#include <cmath>
#include <vector>

namespace kinked_collinear_test {

namespace le = laplace::engine;
namespace lo = laplace::optimizers;
namespace ld = laplace::distrib;
using namespace engine_test;
using criterion = le::laplace_marginal_criterion<engine_distribs>;

lo::optimizer_vector point(double a, double b) {
  lo::optimizer_vector v("u", 2);
  v(0) = a, v(1) = b;
  return v;
}

// three variables, centred, orthogonal, of mean square one
std::vector<std::vector<double>> orthogonal_columns(int n) {
  rng r(5);
  std::vector<std::vector<double>> z(3, std::vector<double>(n));
  for (auto& q : z)
    for (auto& v : q) v = r.norm();
  auto dot = [&](const std::vector<double>& a, const std::vector<double>& b) {
    double s = 0;
    for (int i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
  };
  for (int j = 0; j < 3; ++j) {
    double m = 0;
    for (double v : z[j]) m += v / n;
    for (double& v : z[j]) v -= m;
    for (int p = 0; p < j; ++p) {
      const double c = dot(z[j], z[p]) / n;
      for (int i = 0; i < n; ++i) z[j][i] -= c * z[p][i];
    }
    const double s = std::sqrt(dot(z[j], z[j]) / n);
    for (double& v : z[j]) v /= s;
  }
  return z;
}

struct collinear_errors {
  double gradient = 0.0, value = 0.0;
  long near = 0;
};

// the largest errors over three settings of the slopes and the rate, in units of the slopes' posterior
// standard deviation; the criterion's coordinates are the intercept and log sigma, the correlation of the
// slopes given them is -r
collinear_errors worst_errors(double r, le::marginal_kink_correction correction) {
  const int n = 200;
  const auto z = orthogonal_columns(n);
  const double slope1[3] = {0.5, 0.8, 1.0}, slope2[3] = {0.6, 0.8, 0.3}, rate[3] = {2.0, 1.5, 1.0};
  collinear_errors w;
  for (int s = 0; s < 3; ++s) {
    const double sd = 1 / std::sqrt(n * (1 - r * r)), b1 = slope1[s] * sd, b2 = (r > 0 ? 1 : -1) * slope2[s] * sd;
    std::vector<double> x2(n), one(n, 1.0);
    le::row_model_spec m;
    m.n_predictors = 2, m.distrib = 0, m.n_global = 4;
    m.y.resize(n);
    for (int i = 0; i < n; ++i) {
      x2[i] = r * z[0][i] + std::sqrt(1 - r * r) * z[1][i];
      m.y[i] = 1.0 + b1 * z[0][i] + b2 * x2[i] + z[2][i];
    }
    m.design = {le::design_column(0, one, 0), le::design_column(0, z[0], 1), le::design_column(0, x2, 2),
                le::design_column(1, one, 3)};
    m.nodes = {link_node(1)};
    m.param_value = {0, 2};
    const auto model = le::build_row_model(m, 2);
    const auto lasso = univariate_prior(ld::laplace1_distrib{}, 1, 2, 1, {-1}, {sd / rate[s]});
    lo::newton_optimizer<> newton;
    newton.stop_rule.tolerance = 1e-15;
    criterion c(model, {lasso}, {}, {0, 3}, {}, std::vector<double>{1.0, 0, 0, 0}, newton);
    c.set_kink_integral(le::marginal_kink_integral::orthant_sum);
    c.set_kink_correction(correction);
    const double u[2] = {1.02, 0.05}, h = 1e-5;
    lo::optimizer_vector g("g", 2), g2("g2", 2);
    lo::dense_curvature_matrix H("H", 2, 2);
    const long before = c.counts().kink_coordinates_near;
    const double v = c.value_gradient(point(u[0], u[1]), g);
    w.near = c.counts().kink_coordinates_near - before;
    for (int a = 0; a < 2; ++a) {
      const double fd = (c.value(point(u[0] + (a == 0) * h, u[1] + (a == 1) * h)) -
                         c.value(point(u[0] - (a == 0) * h, u[1] - (a == 1) * h))) / (2 * h);
      w.gradient = std::fmax(w.gradient, std::fabs(g(a) - fd));
    }
    w.value = std::fmax(w.value, std::fabs(c.value_gradient_curvature(point(u[0], u[1]), g2, H) - v));
  }
  return w;
}

}  // namespace kinked_collinear_test

using namespace kinked_collinear_test;

TEST_CASE("kinked criterion: two nearly collinear explanatory variables under a lasso") {
  for (const auto correction : {le::marginal_kink_correction::none, le::marginal_kink_correction::cubic})
    for (const double r : {0.95, 0.99, 0.999, -0.99, -0.999}) {
      const auto w = worst_errors(r, correction);
      INFO("r = ", r, ", cubic correction: ", correction == le::marginal_kink_correction::cubic, "; gradient - differences ",
           w.gradient, ", value between two calls ", w.value);
      CHECK(w.near == 2);
      // the value is about 290 and the largest component of the gradient about 18
      CHECK(w.gradient <= 5e-8);
      CHECK(w.value <= 1e-12);
    }
}
