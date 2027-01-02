// The Laplace marginal criterion with a kinked penalty where the observed curvature H is singular
// (more columns than rows, or equal columns): value, gradient and Hessian against differences,
// elastic-net limit, column scaling, route switching, cubic refusal, inverse refusal and fused map.

#include <doctest/doctest.h>

#include <laplace/distrib/enet.hpp>
#include <laplace/distrib/independent_product.hpp>
#include <laplace/distrib/poisson.hpp>
#include <laplace/distrib/student_t1.hpp>
#include <laplace/distrib/univariate_as_multivariate.hpp>
#include <laplace/engine/marginal_criterion.hpp>
#include <laplace/penalty/linear_map_penalty.hpp>

#include "engine_models.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace kinked_singular_test {

namespace le = laplace::engine;
namespace lo = laplace::optimizers;
namespace ld = laplace::distrib;
using namespace engine_test;

using criterion = le::laplace_marginal_criterion<le::distrib_list<ld::gaussian1_distrib, ld::poisson_distrib, ld::student_t1_distrib>>;

template <class D>
using uam_t = ld::univariate_as_multivariate<D>;
template <class... M>
using product_t = ld::independent_product_distrib<M...>;

// measured on gcc at 1 and 4 threads: 3.12e-9 at most, the error of the differences themselves
constexpr double error_of_differences = 5e-9;

enum : int { DIST_GAUSS = 0, DIST_POISSON = 1, DIST_STUDENT = 2 };

lo::newton_optimizer<> tight() {
  lo::newton_optimizer<> nt;
  nt.stop_rule.tolerance = 1e-15;
  return nt;
}

lo::optimizer_vector outer(const std::vector<double>& u) {
  lo::optimizer_vector v("u", u.size());
  for (std::size_t i = 0; i < u.size(); ++i) v(i) = u[i];
  return v;
}

// Predictor 0: intercept (0), X_1..X_p (1..p), z (p+1).
// gaussian1: predictor 1 intercept (p+2). poisson: mu = exp(predictor 0).
// student_t1: sigma = exp(predictor 1) (p+2), nu = exp(predictor 2) (p+3).
le::row_model_spec singular_spec(int distrib, int n, int p, std::uint64_t seed, double scale = 1.0, bool equal = false) {
  rng r(seed);
  std::vector<std::vector<double>> X(p, std::vector<double>(n));
  std::vector<double> z(n), one(n, 1.0);
  for (int j = 0; j < p; ++j)
    for (int i = 0; i < n; ++i) X[j][i] = r.norm();
  for (int i = 0; i < n; ++i) z[i] = r.norm();
  if (equal)
    for (int j = 1; j < p; ++j) X[j] = X[0];

  le::row_model_spec m;
  m.distrib = distrib;
  m.y.resize(n);
  for (int i = 0; i < n; ++i) {
    const double eta = 0.3 + 0.7 * X[0][i];
    if (distrib == DIST_POISSON) m.y[i] = std::floor(std::exp(eta) + r.unif());
    else m.y[i] = eta + r.norm();
  }
  for (int j = 0; j < p; ++j)
    for (int i = 0; i < n; ++i) X[j][i] *= scale;

  m.design.push_back(le::design_column(0, one, 0));
  for (int j = 0; j < p; ++j) m.design.push_back(le::design_column(0, X[j], j + 1));
  m.design.push_back(le::design_column(0, z, p + 1));

  if (distrib == DIST_GAUSS) {
    m.n_predictors = 2;
    m.n_global = p + 3;
    m.design.push_back(le::design_column(1, one, p + 2));
    m.nodes = {link_node(1)};
    m.param_value = {0, 2};
  } else if (distrib == DIST_POISSON) {
    m.n_predictors = 1;
    m.n_global = p + 2;
    m.nodes = {link_node(0)};
    m.param_value = {1};
  } else {
    m.n_predictors = 3;
    m.n_global = p + 4;
    m.design.push_back(le::design_column(1, one, p + 2));
    m.design.push_back(le::design_column(2, one, p + 3));
    m.nodes = {link_node(1), link_node(2)};
    m.param_value = {0, 3, 4};
  }
  return m;
}

int n_params_of(int distrib) { return distrib == DIST_GAUSS ? 2 : (distrib == DIST_POISSON ? 1 : 3); }

std::vector<int> outer_coords_of(int distrib, int p) {
  if (distrib == DIST_POISSON) return {0};
  return {0, p + 2};
}

std::vector<int> fixed_coords_of(int distrib, int p) {
  if (distrib == DIST_STUDENT) return {p + 3};
  return {};
}

std::vector<double> start_of(int distrib, int p, int n_coords) {
  std::vector<double> x0(n_coords, 0.0);
  if (distrib == DIST_STUDENT) x0[p + 3] = std::log(5.0);
  return x0;
}

std::vector<double> eval_point_of(int distrib) {
  if (distrib == DIST_POISSON) return {std::log(0.5), 0.25};
  return {std::log(0.5), 0.25, 0.1};
}

std::vector<le::penalty_term> lasso_and_ridge(int p, double rate) {
  return {univariate_prior(ld::laplace1_distrib{}, 1, p, 1, {-1}, {1.0 / rate}),
          univariate_prior(ld::gaussian1_distrib{}, p + 1, 1, 1, {0}, {1.0})};
}

std::vector<le::penalty_hyperparameter> one_scale() { return {le::penalty_hyperparameter{log_link()}}; }

double check_gradient_fd(const std::string& label, criterion& c, const std::vector<double>& u) {
  const int A = static_cast<int>(u.size());
  const double h = 1e-5;
  lo::optimizer_vector g("g", A);
  const double v = c.value_gradient(outer(u), g);
  REQUIRE(std::isfinite(v));
  double worst = 0.0;
  for (int a = 0; a < A; ++a) {
    auto up = u, dn = u;
    up[a] += h, dn[a] -= h;
    const double fd = (c.value(outer(up)) - c.value(outer(dn))) / (2.0 * h);
    const double err = std::fabs(g(a) - fd) / std::fmax(1.0, std::fabs(g(a)));
    MESSAGE(label, ": grad[", a, "] ", g(a), " fd ", fd, " rel err ", err);
    worst = std::fmax(worst, err);
  }
  return worst;
}

void check_derivatives(const std::string& label, int distrib, int n, int p, double rate, std::uint64_t seed,
                       const std::vector<double>& u) {
  const auto model = le::build_row_model(singular_spec(distrib, n, p, seed), n_params_of(distrib));
  const int A = static_cast<int>(u.size());
  criterion c(model, lasso_and_ridge(p, rate), one_scale(), outer_coords_of(distrib, p), fixed_coords_of(distrib, p),
              start_of(distrib, p, model.n_coordinates()), tight());

  const double v0 = c.value(outer(u));
  REQUIRE(std::isfinite(v0));
  CHECK(c.counts().kink_shifted_points >= 1);
  CHECK(c.kink_integral_in_use() == le::marginal_kink_integral::expectation_propagation);

  lo::optimizer_vector g("g", A), g2("g2", A);
  lo::dense_curvature_matrix H("H", A, A);
  const double v1 = c.value_gradient(outer(u), g);
  const double v2 = c.value_gradient_curvature(outer(u), g2, H);
  const double dv1 = std::fabs(v1 - v0) / std::fmax(1.0, std::fabs(v0));
  const double dv2 = std::fabs(v2 - v0) / std::fmax(1.0, std::fabs(v0));
  const double dv12 = std::fabs(v2 - v1) / std::fmax(1.0, std::fabs(v1));
  MESSAGE(label, ": V ", v0, ", shifted ", c.counts().kink_shifted_points, ", rel diffs (v1-v0, v2-v0, v2-v1) ", dv1,
          ", ", dv2, ", ", dv12);
  CHECK(dv1 <= 1e-13);
  CHECK(dv2 <= 1e-13);
  CHECK(dv12 <= 1e-13);

  const double h = 1e-5;
  double worst_g = 0.0;
  for (int a = 0; a < A; ++a) {
    auto up = u, dn = u;
    up[a] += h, dn[a] -= h;
    const double fd = (c.value(outer(up)) - c.value(outer(dn))) / (2.0 * h);
    const double err = std::fabs(g(a) - fd) / std::fmax(1.0, std::fabs(g(a)));
    MESSAGE(label, ": grad[", a, "] ", g(a), " fd ", fd, " rel err ", err);
    worst_g = std::fmax(worst_g, err);
  }
  CHECK(worst_g <= error_of_differences);

  std::vector<std::vector<double>> gp(A, std::vector<double>(A)), gm(A, std::vector<double>(A));
  for (int a = 0; a < A; ++a) {
    auto up = u, dn = u;
    up[a] += h, dn[a] -= h;
    lo::optimizer_vector tmp("tmp", A);
    REQUIRE(std::isfinite(c.value_gradient(outer(up), tmp)));
    for (int b = 0; b < A; ++b) gp[a][b] = tmp(b);
    REQUIRE(std::isfinite(c.value_gradient(outer(dn), tmp)));
    for (int b = 0; b < A; ++b) gm[a][b] = tmp(b);
  }
  double worst_h = 0.0;
  for (int a = 0; a < A; ++a)
    for (int b = 0; b < A; ++b) {
      CHECK(H(a, b) == H(b, a));
      const double fd = 0.5 * ((gp[a][b] - gm[a][b]) + (gp[b][a] - gm[b][a])) / (2.0 * h);
      const double err = std::fabs(H(a, b) - fd) / std::fmax(1.0, std::fabs(H(a, b)));
      MESSAGE(label, ": H(", a, ", ", b, ") ", H(a, b), " fd ", fd, " rel err ", err);
      worst_h = std::fmax(worst_h, err);
    }
  CHECK(worst_h <= error_of_differences);
}

TEST_CASE("kinked singular: value, gradient and Hessian against differences") {
  check_derivatives("gaussian1", DIST_GAUSS, 12, 20, 4.0, 11, {std::log(0.5), 0.25, 0.1});
  check_derivatives("poisson", DIST_POISSON, 12, 20, 2.0, 13, {std::log(0.5), 0.25});
  check_derivatives("student_t1", DIST_STUDENT, 15, 20, 4.0, 17, {std::log(0.5), 0.25, 0.8});  // sigma large enough for a log-density concave at every row
}

TEST_CASE("kinked singular: a curvature that is also indefinite is refused") {
  constexpr int n = 15, p = 20;
  const auto model = le::build_row_model(singular_spec(DIST_STUDENT, n, p, 17), 3);
  criterion c(model, lasso_and_ridge(p, 4.0), one_scale(), outer_coords_of(DIST_STUDENT, p), fixed_coords_of(DIST_STUDENT, p),
              start_of(DIST_STUDENT, p, model.n_coordinates()), tight());
  CHECK(c.value(outer(eval_point_of(DIST_STUDENT))) == std::numeric_limits<double>::infinity());
  CHECK(c.counts().kink_indefinite_refused == 1);
  CHECK(c.counts().kink_shifted_points == 0);
}

TEST_CASE("kinked singular: the limit of the elastic net") {
  constexpr int n = 12, p = 20;
  constexpr double rate = 4.0;
  const auto model = le::build_row_model(singular_spec(DIST_GAUSS, n, p, 11), 2);
  const auto u = eval_point_of(DIST_GAUSS);
  const auto oc = outer_coords_of(DIST_GAUSS, p);
  const auto x0 = start_of(DIST_GAUSS, p, model.n_coordinates());

  criterion c_lasso(model, lasso_and_ridge(p, rate), one_scale(), oc, {}, x0, tight());
  const double v_lasso = c_lasso.value(outer(u));
  CHECK(std::isfinite(v_lasso));
  CHECK(c_lasso.counts().kink_shifted_points >= 1);
  CHECK(c_lasso.kink_integral_in_use() == le::marginal_kink_integral::expectation_propagation);

  auto eval_enet = [&](double delta, long& shifted_out) {
    const double lambda = rate + delta;
    const double alpha = rate / lambda;
    const std::vector<le::penalty_term> pen = {
        univariate_prior(ld::enet_distrib{}, 1, p, 1, {-1, -1}, {lambda, alpha}),
        univariate_prior(ld::gaussian1_distrib{}, p + 1, 1, 1, {0}, {1.0})};
    criterion c(model, pen, one_scale(), oc, {}, x0, tight());
    const double v = c.value(outer(u));
    CHECK(std::isfinite(v));
    shifted_out = c.counts().kink_shifted_points;
    return v;
  };

  long shifted4 = 0, shifted5 = 0;
  const double v4 = eval_enet(1e-4, shifted4);
  const double v5 = eval_enet(1e-5, shifted5);
  const double d4 = std::fabs(v4 - v_lasso);
  const double d5 = std::fabs(v5 - v_lasso);
  const double ratio = d4 / d5;  // the differences fall as delta does
  MESSAGE("elastic net limit: V_lasso ", v_lasso, ", |V(1e-4) - V_lasso| ", d4, ", |V(1e-5) - V_lasso| ", d5,
          ", ratio ", ratio, ", shifted(1e-4) ", shifted4, ", shifted(1e-5) ", shifted5);
  CHECK(ratio >= 9.9);
  CHECK(ratio <= 10.1);
  CHECK(shifted5 == 0);
}

TEST_CASE("kinked singular: the units of the columns") {
  constexpr int n = 12, p = 20;
  const double scales[3] = {1e-3, 1.0, 1e3};
  const auto u = eval_point_of(DIST_GAUSS);
  const int A = static_cast<int>(u.size());

  double vals[3] = {};
  std::vector<std::vector<double>> grads(3, std::vector<double>(A));
  for (int s = 0; s < 3; ++s) {
    const double sc = scales[s];
    const auto model = le::build_row_model(singular_spec(DIST_GAUSS, n, p, 11, sc), 2);
    criterion c(model, lasso_and_ridge(p, 4.0 * sc), one_scale(), outer_coords_of(DIST_GAUSS, p), {},
                start_of(DIST_GAUSS, p, model.n_coordinates()), tight());
    lo::optimizer_vector g("g", A);
    vals[s] = c.value_gradient(outer(u), g);
    CHECK(std::isfinite(vals[s]));
    CHECK(c.counts().kink_shifted_points >= 1);
    CHECK(c.kink_integral_in_use() == le::marginal_kink_integral::expectation_propagation);
    for (int a = 0; a < A; ++a) grads[s][a] = g(a);
  }

  for (const int s : {0, 2}) {
    const double ev = std::fabs(vals[s] - vals[1]) / std::fmax(1.0, std::fabs(vals[1]));
    double eg = 0.0;
    for (int a = 0; a < A; ++a)
      eg = std::fmax(eg, std::fabs(grads[s][a] - grads[1][a]) / std::fmax(1.0, std::fabs(grads[1][a])));
    MESSAGE("scale ", scales[s], " vs 1: V rel diff ", ev, ", max grad rel diff ", eg);
    CHECK(ev <= 2e-14);
    CHECK(eg <= 2e-14);
  }
}

TEST_CASE("kinked singular: two equal columns take the other integral") {
  constexpr int n = 30, p = 2;
  const auto model = le::build_row_model(singular_spec(DIST_GAUSS, n, p, 23, 1.0, true), 2);
  const auto u = eval_point_of(DIST_GAUSS);
  const auto oc = outer_coords_of(DIST_GAUSS, p);
  const auto x0 = start_of(DIST_GAUSS, p, model.n_coordinates());

  criterion c(model, lasso_and_ridge(p, 20.0), one_scale(), oc, {}, x0, tight());
  CHECK(c.kink_integral_in_use() == le::marginal_kink_integral::orthant_sum);
  const double v = c.value(outer(u));
  MESSAGE("equal columns automatic: V ", v, ", shifted ", c.counts().kink_shifted_points);
  CHECK(std::isfinite(v));
  CHECK(c.counts().kink_shifted_points >= 1);
  CHECK(c.kink_integral_in_use() == le::marginal_kink_integral::expectation_propagation);

  criterion c_orth(model, lasso_and_ridge(p, 20.0), one_scale(), oc, {}, x0, tight());
  c_orth.set_kink_integral(le::marginal_kink_integral::orthant_sum);
  const double v_orth = c_orth.value(outer(u));
  MESSAGE("equal columns orthant_sum: V ", v_orth, ", indefinite_refused ", c_orth.counts().kink_indefinite_refused);
  CHECK(v_orth == std::numeric_limits<double>::infinity());
  CHECK(c_orth.counts().kink_indefinite_refused >= 1);

  c.set_kink_integral(le::marginal_kink_integral::automatic);
  CHECK(c.kink_integral_in_use() == le::marginal_kink_integral::orthant_sum);
}

TEST_CASE("kinked singular: cubic is refused") {
  constexpr int n = 12, p = 20;
  const auto model = le::build_row_model(singular_spec(DIST_GAUSS, n, p, 11), 2);
  criterion c(model, lasso_and_ridge(p, 4.0), one_scale(), outer_coords_of(DIST_GAUSS, p), {},
              start_of(DIST_GAUSS, p, model.n_coordinates()), tight());
  c.set_kink_integral(le::marginal_kink_integral::expectation_propagation);
  c.set_kink_correction(le::marginal_kink_correction::cubic);
  const double v = c.value(outer(eval_point_of(DIST_GAUSS)));
  MESSAGE("cubic on singular H: V ", v);
  CHECK(v == std::numeric_limits<double>::infinity());
}

TEST_CASE("kinked singular: the inverse of H") {
  constexpr int n = 12, p = 20;
  const auto model = le::build_row_model(singular_spec(DIST_GAUSS, n, p, 11), 2);
  criterion c(model, lasso_and_ridge(p, 4.0), one_scale(), outer_coords_of(DIST_GAUSS, p), {},
              start_of(DIST_GAUSS, p, model.n_coordinates()), tight());
  const double v = c.value(outer(eval_point_of(DIST_GAUSS)));
  CHECK(std::isfinite(v));
  CHECK(c.counts().kink_shifted_points >= 1);
  CHECK(c.kink_integral_in_use() == le::marginal_kink_integral::expectation_propagation);
  CHECK_THROWS_AS(c.inverse_curvature_entry(1, 1, le::inner_curvature_directions::all_free), std::invalid_argument);
}

TEST_CASE("kinked singular: a kink through a map") {
  constexpr int n = 5, p = 8;
  const auto model = le::build_row_model(singular_spec(DIST_GAUSS, n, p, 29), 2);
  using lasso1 = laplace::penalty::distrib_penalty<product_t<uam_t<ld::laplace1_distrib>>>;
  using fused = laplace::penalty::linear_map_penalty<lasso1, laplace::penalty::difference_map<1>>;
  const fused pen(lasso1(product_t<uam_t<ld::laplace1_distrib>>({{}, 7, 1, nullptr})),
                  laplace::penalty::difference_map<1>(8));
  const auto fused_term = le::make_penalty_term(pen, {{1, 2, 3, 4, 5, 6, 7, 8}}, {-1}, {1.0 / 6.0});
  const auto ridge_b1 = univariate_prior(ld::gaussian1_distrib{}, 1, 1, 1, {-1}, {1.0});
  const auto ridge_z = univariate_prior(ld::gaussian1_distrib{}, p + 1, 1, 1, {0}, {1.0});

  criterion c(model, {fused_term, ridge_b1, ridge_z}, one_scale(), outer_coords_of(DIST_GAUSS, p), {},
              start_of(DIST_GAUSS, p, model.n_coordinates()), tight());
  const auto u = eval_point_of(DIST_GAUSS);
  const double v = c.value(outer(u));
  MESSAGE("fused map: V ", v, ", shifted ", c.counts().kink_shifted_points, ", near ", c.counts().kink_coordinates_near,
          ", ep_calls ", c.counts().kink_ep_calls, ", not_pd ", c.counts().not_positive_definite,
          ", indefinite_refused ", c.counts().kink_indefinite_refused);
  if (c.counts().kink_shifted_points >= 1) {
    CHECK(std::isfinite(v));
    CHECK(c.kink_integral_in_use() == le::marginal_kink_integral::expectation_propagation);
    CHECK(check_gradient_fd("fused map", c, u) <= error_of_differences);
  }
}

}  // namespace kinked_singular_test
