// The Laplace marginal criterion with non-Gaussian multivariate Student priors on blocks of
// three coordinates, exercising the grouped penalty derivative walks of orders 3 to 5 on the
// default path, on the orthant route with the cubic correction, and on the route of Expectation
// Propagation with the cubic correction.

#include <doctest/doctest.h>

#include <laplace/distrib/laplace1.hpp>
#include <laplace/distrib/mvstudent_t1.hpp>
#include <laplace/engine/marginal_criterion.hpp>
#include <laplace/pdmat/scaled_identity.hpp>
#include <laplace/penalty/distrib_penalty.hpp>

#include "../penalty/mvstudent_penalty_traits.hpp"
#include "engine_models.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace penalty_split_criterion_test {

// Bounds: 1.5 times the worst over gcc at 1 to 16 threads and CUDA. Gradient against central differences
// of the value 4.92e-9 (Expectation Propagation, cubic, 2 to 8 threads); Hessian against central differences
// of the gradient 2.24e-11 (default path, CUDA); value and gradient returned with the Hessian against
// value_gradient 4.12e-16.
constexpr double bound_fd = 7.4e-9;
constexpr double bound_hess_fd = 3.4e-11;
constexpr double bound_gap = 6.2e-16;

namespace le = laplace::engine;
namespace lo = laplace::optimizers;
namespace ld = laplace::distrib;
namespace lpen = laplace::penalty;
using namespace engine_test;
using criterion = le::laplace_marginal_criterion<engine_distribs>;
using mvt = ld::mvstudent_t1_distrib<laplace::pdmat::scaled_identity_pdmat>;

lo::newton_optimizer<> tight() {
  lo::newton_optimizer<> nt;
  nt.stop_rule.tolerance = 1e-15;
  return nt;
}

lo::optimizer_vector outer(std::vector<double> u) {
  lo::optimizer_vector v("u", u.size());
  for (std::size_t i = 0; i < u.size(); ++i) v(i) = u[i];
  return v;
}

le::penalty_term mvt_prior(std::vector<std::vector<int>> reps) {
  return le::make_penalty_term(lpen::distrib_penalty<mvt>{mvt(laplace::pdmat::scaled_identity_pdmat(3))},
                               std::move(reps), {0, -1}, {0.0, 4.0});
}

// value_gradient on the dense, selected and automatic routes against central differences of the value
// in each outer coordinate; returns the worst error relative to max(1, |g|)
double gradient_error(const char* what, criterion& c, const std::vector<double>& u, long& near) {
  const int A = static_cast<int>(u.size());
  const double h = 1e-5;
  std::vector<double> fd(A);
  for (int a = 0; a < A; ++a) {
    auto up = u, dn = u;
    up[a] += h, dn[a] -= h;
    fd[a] = (c.value(outer(up)) - c.value(outer(dn))) / (2 * h);
  }
  double worst = 0.0;
  const le::latent_inverse_route routes[3] = {le::latent_inverse_route::dense, le::latent_inverse_route::selected,
                                              le::latent_inverse_route::automatic};
  for (auto route : routes) {
    c.set_latent_inverse_route(route);
    auto bump = u;
    bump[0] += 0.01;
    c.value(outer(bump));  // leave the cached point, so that the route is applied
    const long near0 = c.counts().kink_coordinates_near;
    lo::optimizer_vector g("g", A);
    const double v = c.value_gradient(outer(u), g);
    near = c.counts().kink_coordinates_near - near0;
    REQUIRE(std::isfinite(v));
    for (int a = 0; a < A; ++a) {
      const double e = std::abs(g(a) - fd[a]) / std::max(1.0, std::abs(fd[a]));
      MESSAGE(std::string(what), ": route ", static_cast<int>(route), " coordinate ", a, " gradient ", g(a),
              " differences ", fd[a], " error ", e, " (near ", near, ")");
      worst = std::max(worst, e);
    }
  }
  return worst;
}

// value_gradient_curvature on the dense, selected and automatic routes against symmetrized central
// differences of the gradient; checks that the near and at-kink counts do not change along the stencil
double hessian_error(const char* what, criterion& c, const std::vector<double>& u,
                     const std::function<int(const std::vector<double>&)>& at_kink) {
  const int A = static_cast<int>(u.size());
  const double h = 1e-5;
  auto bump = u;
  bump[0] += 0.01;
  double v_u = 0.0;  // value_gradient's value at u
  auto eval_grad = [&](const std::vector<double>& pt, std::vector<double>& grad, long& near_out, int& z_out) {
    c.value(outer(bump));  // leave the cached point, so that the counts move
    const long near0 = c.counts().kink_coordinates_near;
    lo::optimizer_vector g("g", A);
    const double v = c.value_gradient(outer(pt), g);
    REQUIRE(std::isfinite(v));
    if (pt == u) v_u = v;
    near_out = c.counts().kink_coordinates_near - near0;
    z_out = at_kink(c.inner_point());
    grad.resize(A);
    for (int b = 0; b < A; ++b) grad[b] = g(b);
  };
  std::vector<double> gu;
  long near_u = 0;
  int z_u = 0;
  eval_grad(u, gu, near_u, z_u);
  std::vector<std::vector<double>> gp(A), gm(A);
  for (int a = 0; a < A; ++a) {
    auto up = u, dn = u;
    up[a] += h, dn[a] -= h;
    long near_p = 0, near_m = 0;
    int z_p = 0, z_m = 0;
    eval_grad(up, gp[a], near_p, z_p);
    eval_grad(dn, gm[a], near_m, z_m);
    MESSAGE(std::string(what), ": coordinate ", a, " near (u, +, -) ", near_u, ", ", near_p, ", ", near_m,
            ", at_kink (u, +, -) ", z_u, ", ", z_p, ", ", z_m);
    REQUIRE(near_p == near_u);
    REQUIRE(near_m == near_u);
    REQUIRE(z_p == z_u);
    REQUIRE(z_m == z_u);
  }
  std::vector<std::vector<double>> fd(A, std::vector<double>(A, 0.0));
  for (int a = 0; a < A; ++a)
    for (int b = 0; b < A; ++b) fd[a][b] = (gp[a][b] - gm[a][b]) / (2 * h);
  std::vector<std::vector<double>> fds(A, std::vector<double>(A, 0.0));
  for (int a = 0; a < A; ++a)
    for (int b = 0; b < A; ++b) fds[a][b] = 0.5 * (fd[a][b] + fd[b][a]);
  double worst = 0.0;
  const le::latent_inverse_route routes[3] = {le::latent_inverse_route::dense, le::latent_inverse_route::selected,
                                              le::latent_inverse_route::automatic};
  for (auto route : routes) {
    c.set_latent_inverse_route(route);
    c.value(outer(bump));  // leave the cached point, so that the route is applied
    lo::optimizer_vector g("g", A);
    lo::dense_curvature_matrix H("H", A, A);
    const double v = c.value_gradient_curvature(outer(u), g, H);
    REQUIRE(std::isfinite(v));
    // the value and the gradient that come with the Hessian (the cumulants to order 4, one call) against
    // value_gradient's (order 2): the gap of the two rules of the truncated cumulants
    double gap = std::abs(v - v_u) / std::max(1.0, std::abs(v_u));
    for (int b = 0; b < A; ++b) gap = std::max(gap, std::abs(g(b) - gu[b]) / std::max(1.0, std::abs(gu[b])));
    MESSAGE(std::string(what), ": route ", static_cast<int>(route), " gap of value and gradient with the Hessian ", gap);
    CHECK(gap <= bound_gap);
    for (int a = 0; a < A; ++a) {
      for (int b = 0; b < A; ++b) {
        const double e = std::abs(H(a, b) - fds[a][b]) / std::max(1.0, std::abs(fds[a][b]));
        MESSAGE(std::string(what), ": route ", static_cast<int>(route), " entry (", a, ", ", b, ") H ", H(a, b),
                " differences ", fds[a][b], " error ", e);
        CHECK(H(a, b) == H(b, a));
        worst = std::max(worst, e);
      }
    }
  }
  return worst;
}

int zeros_1_to_3(const std::vector<double>& x) {
  int z = 0;
  for (int j = 1; j <= 3; ++j) z += x[j] == 0.0;
  return z;
}

TEST_CASE("penalty split criterion: a Student prior on two blocks of three, default path") {
  const auto model = le::build_row_model(lasso_spec(300, 11), 2);
  std::vector<double> x0(9, 0.0);
  x0[0] = 1.0;
  const std::vector<double> u = {std::log(0.5)};
  criterion c(model, {mvt_prior({{1, 2, 3}, {4, 5, 6}})}, {le::penalty_hyperparameter{}}, {}, {0}, x0, tight());
  long near = 0;
  const double eg = gradient_error("Student prior on two blocks of three, default path", c, u, near);
  MESSAGE("Student prior on two blocks of three, default path: gradient error ", eg);
  CHECK(eg <= bound_fd);
  auto no_kink = [](const std::vector<double>&) { return 0; };
  const double eh = hessian_error("Student prior on two blocks of three, default path", c, u, no_kink);
  MESSAGE("Student prior on two blocks of three, default path: Hessian error ", eh);
  CHECK(eh <= bound_hess_fd);
}

TEST_CASE("penalty split criterion: a Student prior on a block of three beside a lasso, orthant route, cubic" *
          doctest::test_suite("slow")) {
  const auto model = le::build_row_model(lasso_spec(300, 11), 2);
  std::vector<double> x0(9, 0.0);
  x0[0] = 1.0;
  const std::vector<double> u = {std::log(0.5)};
  const auto lasso = univariate_prior(ld::laplace1_distrib{}, 1, 3, 1, {-1}, {1.0 / 25.0});
  criterion c(model, {lasso, mvt_prior({{4, 5, 6}})}, {le::penalty_hyperparameter{}}, {}, {0}, x0, tight());
  c.set_kink_integral(le::marginal_kink_integral::orthant_sum);
  c.set_kink_correction(le::marginal_kink_correction::none);
  const double v0 = c.value(outer(u));
  c.set_kink_correction(le::marginal_kink_correction::cubic);
  const double c3 = c.value(outer(u)) - v0;
  MESSAGE("Student prior beside a lasso, orthant route, cubic: C3 ", c3);
  CHECK(c3 != 0.0);
  long near = 0;
  const double eg = gradient_error("Student prior beside a lasso, orthant route, cubic", c, u, near);
  MESSAGE("Student prior beside a lasso, orthant route, cubic: gradient error ", eg, " near ", near);
  CHECK(near >= 1);
  CHECK(eg <= bound_fd);
  try {
    const double eh = hessian_error("Student prior beside a lasso, orthant route, cubic", c, u, zeros_1_to_3);
    MESSAGE("Student prior beside a lasso, orthant route, cubic: Hessian error ", eh);
    CHECK(eh <= bound_hess_fd);
  } catch (const std::logic_error& ex) {
    MESSAGE("Student prior beside a lasso, orthant route, cubic: Hessian refused: ", ex.what());
  }
}

TEST_CASE("penalty split criterion: a Student prior on a block of three beside a lasso, Expectation Propagation, cubic" *
          doctest::test_suite("slow")) {
  const auto model = le::build_row_model(lasso_spec(300, 11), 2);
  std::vector<double> x0(9, 0.0);
  x0[0] = 1.0;
  const std::vector<double> u = {std::log(0.5)};
  const auto lasso = univariate_prior(ld::laplace1_distrib{}, 1, 3, 1, {-1}, {1.0 / 4.0});
  criterion c(model, {lasso, mvt_prior({{4, 5, 6}})}, {le::penalty_hyperparameter{}}, {}, {0}, x0, tight());
  c.set_kink_integral(le::marginal_kink_integral::expectation_propagation);
  c.set_kink_correction(le::marginal_kink_correction::none);
  const double v0 = c.value(outer(u));
  c.set_kink_correction(le::marginal_kink_correction::cubic);
  const double c3 = c.value(outer(u)) - v0;
  MESSAGE("Student prior beside a lasso, EP, cubic: C3 ", c3);
  CHECK(c3 != 0.0);
  long near = 0;
  const double eg = gradient_error("Student prior beside a lasso, EP, cubic", c, u, near);
  MESSAGE("Student prior beside a lasso, EP, cubic: gradient error ", eg, " near ", near);
  CHECK(near >= 1);
  CHECK(eg <= bound_fd);
  const double eh = hessian_error("Student prior beside a lasso, EP, cubic", c, u, zeros_1_to_3);
  MESSAGE("Student prior beside a lasso, EP, cubic: Hessian error ", eh);
  CHECK(eh <= bound_hess_fd);
}

}  // namespace penalty_split_criterion_test
