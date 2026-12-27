// The Laplace marginal criterion with random effects of a bivariate Student t law over a log-Cholesky matrix, the
// matrix and the degrees of freedom hyperparameters: gradient and Hessian against central differences, and large degrees
// of freedom against Gaussian effects.
#include <doctest/doctest.h>

#include <laplace/engine/marginal_criterion.hpp>
#include <laplace/pdmat/unstructured.hpp>
#include <laplace/penalty/distrib_penalty.hpp>

#include "engine_instances.hpp"
#include "engine_models.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <string>
#include <vector>

namespace mvstudent_effects_test {

namespace le = laplace::engine;
namespace lo = laplace::optimizers;
namespace ld = laplace::distrib;
using log_chol = laplace::pdmat::unstructured_pdmat<laplace::bijector::log_cholesky_bijector>;
using criterion = le::laplace_marginal_criterion<engine_test::engine_distribs>;

lo::optimizer_vector vec(const std::vector<double>& v) {
  lo::optimizer_vector x("u", v.size());
  for (std::size_t j = 0; j < v.size(); ++j) x(j) = v[j];
  return x;
}

// effects (u_g, v_g) of gauss2_spec with law M, whose hyperparameters are the outer coordinates 0, 1, ...
template <class M>
le::penalty_term effects(const le::row_model_spec& s) {
  const laplace::penalty::distrib_penalty<M> p{M(log_chol(2))};
  std::vector<std::vector<int>> replicates;
  for (int g = 0; g < s.n_groups; ++g) replicates.push_back({s.n_global + 2 * g, s.n_global + 2 * g + 1});
  std::vector<int> source;
  for (int k = 0; k < p.theta_size(); ++k) source.push_back(k);
  return le::make_penalty_term(p, replicates, source, std::vector<double>(source.size(), 1.0));
}

struct evaluation {
  double value;
  std::vector<double> gradient, hessian;
};

evaluation evaluate(criterion& c, const std::vector<double>& u) {
  const int A = static_cast<int>(u.size());
  lo::optimizer_vector g("g", A);
  lo::dense_curvature_matrix H("H", A, A);
  evaluation e;
  e.value = c.value_gradient_curvature(vec(u), g, H);
  for (int a = 0; a < A; ++a) {
    e.gradient.push_back(g(a));
    for (int b = 0; b < A; ++b) e.hessian.push_back(H(a, b));
  }
  return e;
}

template <class M>
void check_effects(const std::string& name, const std::vector<double>& matrix) {
  const auto s = engine_test::gauss2_spec(240, 24, 29u);
  const le::row_model m = le::build_row_model(s, 2);
  std::vector<double> x0(static_cast<std::size_t>(m.n_coordinates()), 0.0);
  x0[0] = 1.0, x0[1] = 0.5, x0[2] = -0.3, x0[3] = 0.8;
  lo::newton_optimizer<> tight;
  tight.stop_rule.tolerance = 1e-15;
  const le::penalty_hyperparameter free{}, log_scale{engine_test::log_link()};
  criterion c(m, {effects<M>(s)}, {free, free, free, log_scale}, {}, {}, x0, tight);
  std::vector<double> u = matrix;
  u.push_back(std::log(5.0));
  const evaluation e = evaluate(c, u);
  REQUIRE(std::isfinite(e.value));
  constexpr double h = 1e-5;
  double gradient_error = 0.0, hessian_error = 0.0;
  for (int a = 0; a < 4; ++a) {
    auto up = u, down = u;
    up[a] += h, down[a] -= h;
    const evaluation p = evaluate(c, up), q = evaluate(c, down);
    const double fd = (p.value - q.value) / (2.0 * h);
    gradient_error = std::max(gradient_error, std::abs(e.gradient[a] - fd) / std::max(1.0, std::abs(fd)));
    for (int b = 0; b < 4; ++b) {
      const double fh = (p.gradient[b] - q.gradient[b]) / (2.0 * h);
      hessian_error = std::max(hessian_error, std::abs(e.hessian[4 * a + b] - fh) / std::max(1.0, std::abs(fh)));
    }
  }
  INFO(name, ": gradient ", gradient_error, ", Hessian ", hessian_error);
  if (std::getenv("LAPLACE_PRINT_ERRORS") != nullptr)
    MESSAGE(name, ": gradient ", gradient_error, ", Hessian ", hessian_error);
  CHECK(gradient_error <= 1e-8);
  CHECK(hessian_error <= 1e-8);
}

TEST_CASE("engine: bivariate Student t effects, the criterion against differences") {
  check_effects<ld::mvstudent_t1_distrib<log_chol>>("scale matrix", {-0.7, 0.1, -1.6});
  check_effects<ld::mvstudent_t2_distrib<log_chol>>("inverse scale matrix", {0.7, -0.1, 1.6});
}

TEST_CASE("engine: bivariate Student t effects with large degrees of freedom are Gaussian effects") {
  const auto s = engine_test::gauss2_spec(240, 24, 29u);
  const le::row_model m = le::build_row_model(s, 2);
  std::vector<double> x0(static_cast<std::size_t>(m.n_coordinates()), 0.0), u = {-0.7, 0.1, -1.6};
  x0[0] = 1.0, x0[1] = 0.5, x0[2] = -0.3, x0[3] = 0.8;
  const le::penalty_hyperparameter free{}, log_scale{engine_test::log_link()};
  criterion gauss(m, {effects<ld::mvgaussian1_distrib<log_chol>>(s)}, {free, free, free}, {}, {}, x0);
  criterion student(m, {effects<ld::mvstudent_t1_distrib<log_chol>>(s)}, {free, free, free, log_scale}, {}, {}, x0);
  const evaluation g = evaluate(gauss, u);
  u.push_back(std::log(1e7));
  const evaluation t = evaluate(student, u);
  double gap = std::abs(t.value - g.value);
  for (int a = 0; a < 3; ++a) gap = std::max(gap, std::abs(t.gradient[a] - g.gradient[a]));
  if (std::getenv("LAPLACE_PRINT_ERRORS") != nullptr) MESSAGE("nu = 1e7, difference from Gaussian effects: ", gap);
  CHECK(gap <= 1e-5);
}

}  // namespace mvstudent_effects_test
