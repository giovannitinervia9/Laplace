// The Laplace marginal criterion with kinked penalties on the route of Expectation Propagation. Tests of V_B and its
// gradient against mpmath references, equality with the orthant sum at k = 1, the route and correction switches and
// refusals, the gradient against central differences on the three latent inverse routes, and the absence of a limit
// on k under Expectation Propagation.

#include <doctest/doctest.h>

#include <laplace/distrib/bernoulli.hpp>
#include <laplace/distrib/enet.hpp>
#include <laplace/distrib/independent_product.hpp>
#include <laplace/distrib/laplace2.hpp>
#include <laplace/distrib/univariate_as_multivariate.hpp>
#include <laplace/penalty/linear_map_penalty.hpp>
#include <laplace/distrib/poisson.hpp>
#include <laplace/distrib/student_t1.hpp>
#include <laplace/distrib/powerexp.hpp>
#include <laplace/engine/marginal_criterion.hpp>
#include <laplace/pdmat/scaled_identity.hpp>
#include <laplace/penalty/nonconvex_penalty.hpp>

#include "engine_models.hpp"

#include <array>
#include <cmath>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#ifndef LAPLACE_REFERENCE_DIR
#error "LAPLACE_REFERENCE_DIR must point to tests/data/reference"
#endif

namespace kinked_ep_test {

// Bounds. Measured on gcc at 8 threads: value 3.3e-16 and gradient 8.4e-16 relative against mpmath, and 0 between
// the two routes at k = 1. The comparisons with central differences are measured at every thread count from 1 to
// 16, since the differences' own error (the value's rounding over 2h) follows the order of the sums: the gradient
// against differences of the value 3.43e-9 (0.41e-9 to 3.43e-9 with the thread count, the gradient unchanged).
// The first, second and fourth take 1e-13, the bound of the orthant route's references in
// test_kinked_criterion.cpp, since the order of the sums follows the number of threads; the third 1.5 times.
constexpr double bound_ep_value = 1e-13;
constexpr double bound_ep_dpsi = 1e-13;
constexpr double bound_ep_fd = 5.2e-9;
constexpr double bound_k1 = 1e-13;
// The Hessian (gcc, 8 threads): d2V/dpsi2 against mpmath 2.8e-16 relative (1e-13, as above); against central
// differences of the gradient, at 1 to 16 threads, 1.85e-9 (the differences' own error; 1.5 times); the value and gradient returned
// with the Hessian against value_gradient()'s 6.4e-16 (6e-14, the bound of the orthant route's gap).
constexpr double bound_ep_d2 = 1e-13;
constexpr double bound_ep_hess_fd = 2.8e-9;
constexpr double bound_ep_gap = 6e-14;
// The cubic correction under Expectation Propagation (gcc, 8 threads): V_B + C3 3.3e-16 and C3 alone 2.9e-15
// relative to max(1, |C3|) against mpmath, d(V_B + C3)/dpsi 8.4e-16 (1e-13, as above); the gradient against
// differences of the value, at 1 to 16 threads, 5.83e-9 (the differences' own error; 1.5 times).
constexpr double bound_ep_c3_value = 1e-13;
constexpr double bound_ep_c3_dpsi = 1e-13;
constexpr double bound_ep_c3_fd = 8.8e-9;
// The Hessian of V_B + C3 (gcc, 8 threads): d2(V_B + C3)/dpsi2 against mpmath 2.8e-16 relative (1e-13); against
// central differences of the gradient, a Student prior beside a lasso of scale 1/25 and 1/4 and the gamma model with
// a logistic curve, at 1 to 16 threads, 4.51e-10 (1.5 times).
constexpr double bound_ep_c3_d2 = 1e-13;
constexpr double bound_ep_c3_hess_fd = 1.5e-9;  // measured 6.84e-10 at 4 threads (gcc)

namespace le = laplace::engine;
namespace lo = laplace::optimizers;
namespace ld = laplace::distrib;
using namespace engine_test;
using criterion = le::laplace_marginal_criterion<engine_distribs>;

// the message of the std::invalid_argument thrown by f, or "" when none is thrown
template <class F>
std::string refusal(F&& f) {
  try {
    f();
  } catch (const std::invalid_argument& e) {
    return e.what();
  }
  return "";
}

bool contains(const std::string& s, const char* part) { return s.find(part) != std::string::npos; }

using kinked_distribs = le::distrib_list<ld::gaussian1_distrib, ld::poisson_distrib, ld::bernoulli_distrib>;
using kinked_criterion = le::laplace_marginal_criterion<kinked_distribs>;

struct reference_case {
  std::string name, family;
  int n = 0, p = 0, k_near = 0;
  double psi = 0, log_sigma = 0, lambda = 0, v_b = 0, dv = 0, v_exact = 0, c3 = 0, d2 = 0;
  std::vector<double> bhat, y;
  std::vector<std::vector<double>> x;  // per slope, n each
};

std::vector<std::string> split(const std::string& line, char sep) {
  std::vector<std::string> out;
  std::stringstream ss(line);
  std::string f;
  while (std::getline(ss, f, sep)) out.push_back(f);
  return out;
}

std::map<std::string, reference_case> read_cases() {
  std::map<std::string, reference_case> cases;
  std::ifstream fc(std::string(LAPLACE_REFERENCE_DIR) + "/engine_kinked_criterion.csv");
  std::string line;
  while (std::getline(fc, line)) {
    if (line.empty() || line[0] == '#') continue;
    const auto f = split(line, ',');
    reference_case c;
    c.name = f[0], c.family = f[1], c.n = std::stoi(f[2]), c.p = std::stoi(f[3]);
    c.psi = std::stod(f[4]), c.log_sigma = std::stod(f[5]), c.lambda = std::stod(f[6]), c.k_near = std::stoi(f[7]);
    for (const auto& b : split(f[8], '|')) c.bhat.push_back(std::stod(b));
    c.v_b = std::stod(f[9]);
    c.v_exact = f[10] == "nan" ? std::nan("") : std::stod(f[10]);
    c.c3 = std::stod(f[11]);
    c.d2 = std::stod(f[12]);
    c.x.assign(c.p, {});
    cases[c.name] = c;
  }
  std::ifstream fd(std::string(LAPLACE_REFERENCE_DIR) + "/engine_kinked_criterion_data.csv");
  while (std::getline(fd, line)) {
    if (line.empty() || line[0] == '#') continue;
    const auto f = split(line, ',');
    auto& c = cases.at(f[0]);
    c.y.push_back(std::stod(f[2]));
    for (int k = 0; k < c.p; ++k) c.x[k].push_back(std::stod(f[3 + k]));
  }
  return cases;
}

std::map<std::string, reference_case> read_ep_cases() {
  std::map<std::string, reference_case> cases;
  std::ifstream fc(std::string(LAPLACE_REFERENCE_DIR) + "/engine_kinked_ep.csv");
  std::string line;
  while (std::getline(fc, line)) {
    if (line.empty() || line[0] == '#') continue;
    const auto f = split(line, ',');
    reference_case c;
    c.name = f[0], c.family = f[1], c.n = std::stoi(f[2]), c.p = std::stoi(f[3]);
    c.psi = std::stod(f[4]), c.log_sigma = std::stod(f[5]), c.lambda = std::stod(f[6]), c.k_near = std::stoi(f[7]);
    for (const auto& b : split(f[8], '|')) c.bhat.push_back(std::stod(b));
    c.v_b = std::stod(f[9]);
    c.dv = std::stod(f[10]);
    c.d2 = std::stod(f[11]);
    c.x.assign(c.p, {});
    cases[c.name] = c;
  }
  std::ifstream fd(std::string(LAPLACE_REFERENCE_DIR) + "/engine_kinked_ep_data.csv");
  while (std::getline(fd, line)) {
    if (line.empty() || line[0] == '#') continue;
    const auto f = split(line, ',');
    auto& c = cases.at(f[0]);
    c.y.push_back(std::stod(f[2]));
    for (int k = 0; k < c.p; ++k) c.x[k].push_back(std::stod(f[3 + k]));
  }
  return cases;
}

std::map<std::string, std::array<double, 3>> read_ep_c3() {
  std::map<std::string, std::array<double, 3>> out;
  std::ifstream fc(std::string(LAPLACE_REFERENCE_DIR) + "/engine_kinked_ep_c3.csv");
  std::string line;
  while (std::getline(fc, line)) {
    if (line.empty() || line[0] == '#') continue;
    const auto f = split(line, ',');
    out[f[0]] = {std::stod(f[1]), std::stod(f[2]), std::stod(f[3])};
  }
  return out;
}

le::row_model_spec reference_spec(const reference_case& c) {
  le::row_model_spec m;
  const bool gauss = c.family == "gauss";
  m.n_predictors = gauss ? 2 : 1;
  m.distrib = gauss ? 0 : (c.family == "poisson" ? 1 : 2);
  m.n_global = c.p + (gauss ? 2 : 1);
  m.y = c.y;
  const std::vector<double> one(c.n, 1.0);
  m.design.push_back(le::design_column(0, one, 0));
  for (int k = 0; k < c.p; ++k) m.design.push_back(le::design_column(0, c.x[k], k + 1));
  if (gauss) {
    m.design.push_back(le::design_column(1, one, c.p + 1));
    m.nodes = {link_node(1)};
    m.param_value = {0, 2};
  } else {
    le::pointwise_node nd = link_node(0);
    if (c.family == "bernoulli") nd.link = laplace::bijector::scalar_bijector{laplace::bijector::scalar_bijector_map::logit};
    m.nodes = {nd};
    m.param_value = {1};
  }
  return m;
}

struct reference_model {
  le::row_model model;
  std::vector<le::penalty_term> pen;
  std::vector<int> fixed;
  std::vector<double> x0;
  explicit reference_model(const reference_case& c)
      : model(le::build_row_model(reference_spec(c), c.family == "gauss" ? 2 : 1)) {
    pen = {univariate_prior(ld::laplace1_distrib{}, 1, c.p, 1, {-1}, {1.0 / c.lambda})};
    x0.assign(model.n_coordinates(), 0.0);
    x0[0] = c.psi;
    if (c.family == "gauss") fixed = {c.p + 1}, x0[c.p + 1] = c.log_sigma;
  }
};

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

struct gradient_model {
  le::row_model model;
  std::vector<double> x0;
  explicit gradient_model(std::uint64_t seed) : model(le::build_row_model(lasso_spec(300, seed), 2)), x0(9, 0.0) {
    x0[0] = 1.0;
  }
};

le::penalty_term ridge_on_c1() { return univariate_prior(ld::gaussian1_distrib{}, 8, 1, 1, {0}, {1.0}); }
std::vector<le::penalty_hyperparameter> one_scale() { return {le::penalty_hyperparameter{log_link()}}; }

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
      MESSAGE(std::string(what), ": route ", static_cast<int>(route), " coordinate ", a, " gradient ", g(a), " differences ", fd[a],
              " error ", e, " (near ", near, ")");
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
    CHECK(gap <= bound_ep_gap);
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

int zeros_1_to_4(const std::vector<double>& x) {
  int z = 0;
  for (int j = 1; j <= 4; ++j) z += x[j] == 0.0;
  return z;
}

TEST_CASE("kinked criterion, Expectation Propagation: V_B and its gradient against mpmath") {
  const auto cases = read_ep_cases();
  REQUIRE(cases.size() == 2);
  for (const auto& [name, c] : cases) {
    INFO(name);
    reference_model rm(c);
    kinked_criterion crit(rm.model, rm.pen, {}, {0}, rm.fixed, rm.x0, tight());
    CHECK(crit.kink_integral_in_use() == le::marginal_kink_integral::expectation_propagation);
    CHECK(crit.kink_correction_in_use() == le::marginal_kink_correction::none);
    const double v = crit.value(outer({c.psi}));
    CHECK(crit.counts().kink_coordinates_near == c.k_near);
    CHECK(crit.counts().kink_ep_calls >= 1);
    CHECK(crit.counts().kink_ep_not_converged == 0);
    CHECK(crit.counts().kink_ep_sweeps >= crit.counts().kink_ep_calls);
    CHECK(crit.counts().kink_orthants == 0);
    const double err_v = std::abs(v - c.v_b) / std::max(1.0, std::abs(c.v_b));
    MESSAGE(name, ": V_B ", v, " reference ", c.v_b, " error ", err_v);
    CHECK(err_v <= bound_ep_value);

    lo::optimizer_vector g("g", 1);
    crit.value_gradient(outer({c.psi}), g);
    const double err_g = std::abs(g(0) - c.dv) / std::max(1.0, std::abs(c.dv));
    MESSAGE(name, ": dV/dpsi ", g(0), " reference ", c.dv, " error ", err_g);
    CHECK(err_g <= bound_ep_dpsi);

    const double h = 1e-5;
    const double fd = (crit.value(outer({c.psi + h})) - crit.value(outer({c.psi - h}))) / (2 * h);
    const double err_fd = std::abs(g(0) - fd) / std::max(1.0, std::abs(fd));
    MESSAGE(name, ": dV/dpsi (differences) ", g(0), " reference ", fd, " error ", err_fd);
    CHECK(err_fd <= bound_ep_fd);

    lo::dense_curvature_matrix H("H", 1, 1);
    crit.value_gradient_curvature(outer({c.psi}), g, H);
    const double err_d2 = std::abs(H(0, 0) - c.d2) / std::max(1.0, std::abs(c.d2));
    MESSAGE(name, ": d2V/dpsi2 ", H(0, 0), " reference ", c.d2, " error ", err_d2);
    CHECK(err_d2 <= bound_ep_d2);
  }
}

TEST_CASE("kinked criterion, Expectation Propagation: equal to the orthant sum at k = 1") {
  const auto cases = read_cases();
  int found = 0;
  for (const auto& [name, c] : cases) {
    if (c.k_near != 1) continue;
    ++found;
    INFO(name);
    reference_model rm(c);
    kinked_criterion orth(rm.model, rm.pen, {}, {0}, rm.fixed, rm.x0, tight());
    orth.set_kink_correction(le::marginal_kink_correction::none);
    orth.set_kink_integral(le::marginal_kink_integral::orthant_sum);
    kinked_criterion ep(rm.model, rm.pen, {}, {0}, rm.fixed, rm.x0, tight());
    ep.set_kink_correction(le::marginal_kink_correction::none);
    ep.set_kink_integral(le::marginal_kink_integral::expectation_propagation);

    const double v_orth = orth.value(outer({c.psi}));
    const double v_ep = ep.value(outer({c.psi}));
    const double err_v = std::abs(v_ep - v_orth) / std::max(1.0, std::abs(v_orth));
    MESSAGE(name, ": V_B ", v_ep, " reference ", v_orth, " error ", err_v);
    CHECK(err_v <= bound_k1);

    lo::optimizer_vector g_orth("g_orth", 1), g_ep("g_ep", 1);
    orth.value_gradient(outer({c.psi}), g_orth);
    ep.value_gradient(outer({c.psi}), g_ep);
    const double err_g = std::abs(g_ep(0) - g_orth(0)) / std::max(1.0, std::abs(g_orth(0)));
    MESSAGE(name, ": dV/dpsi ", g_ep(0), " reference ", g_orth(0), " error ", err_g);
    CHECK(err_g <= bound_k1);

    CHECK(ep.counts().kink_ep_calls >= 1);
    CHECK(ep.counts().kink_orthants == 0);
    CHECK(orth.counts().kink_ep_calls == 0);
  }
  REQUIRE(found == 2);
}

TEST_CASE("kinked criterion, Expectation Propagation: the route and the correction in use") {
  gradient_model gm(11);
  const auto lasso = univariate_prior(ld::laplace1_distrib{}, 1, 4, 1, {-1}, {1.0 / 25.0});
  criterion c(gm.model, {lasso, ridge_on_c1()}, one_scale(), {0}, {}, gm.x0, tight());

  // default: K = 4 exceeds the default orthant limit 3
  CHECK(c.kink_integral_in_use() == le::marginal_kink_integral::expectation_propagation);
  CHECK(c.kink_correction_in_use() == le::marginal_kink_correction::none);

  // raising the orthant limit to 4 switches to orthant_sum and cubic; lowering back to 3 restores EP and none
  c.set_kink_orthant_limit(4);
  CHECK(c.kink_integral_in_use() == le::marginal_kink_integral::orthant_sum);
  CHECK(c.kink_correction_in_use() == le::marginal_kink_correction::cubic);
  c.set_kink_orthant_limit(3);
  CHECK(c.kink_integral_in_use() == le::marginal_kink_integral::expectation_propagation);
  CHECK(c.kink_correction_in_use() == le::marginal_kink_correction::none);

  // explicit orthant_sum selects cubic under automatic correction; automatic integral restores EP
  c.set_kink_integral(le::marginal_kink_integral::orthant_sum);
  CHECK(c.kink_integral_in_use() == le::marginal_kink_integral::orthant_sum);
  CHECK(c.kink_correction_in_use() == le::marginal_kink_correction::cubic);
  c.set_kink_integral(le::marginal_kink_integral::automatic);
  CHECK(c.kink_integral_in_use() == le::marginal_kink_integral::expectation_propagation);
  CHECK(c.kink_correction_in_use() == le::marginal_kink_correction::none);

  // cubic correction under EP is reported in use and evaluated by value, value_gradient and
  // value_gradient_curvature
  const std::vector<double> u = {std::log(0.5), 1.0};
  c.set_kink_correction(le::marginal_kink_correction::cubic);
  CHECK(c.kink_correction_in_use() == le::marginal_kink_correction::cubic);
  CHECK(std::isfinite(c.value(outer(u))));
  lo::optimizer_vector g("g", 2);
  CHECK(std::isfinite(c.value_gradient(outer(u), g)));
  lo::dense_curvature_matrix H("H", 2, 2);
  CHECK(std::isfinite(c.value_gradient_curvature(outer(u), g, H)));

  // none under EP evaluates value and value_gradient_curvature finitely
  c.set_kink_correction(le::marginal_kink_correction::none);
  CHECK(std::isfinite(c.value(outer(u))));
  {
    double v_hess = std::numeric_limits<double>::quiet_NaN();
    const auto msg = refusal([&] { v_hess = c.value_gradient_curvature(outer(u), g, H); });
    INFO(msg);
    CHECK(msg.empty());
    CHECK(std::isfinite(v_hess));
  }

  // without a kinked penalty the route is orthant_sum and the correction is none
  criterion r(gm.model, {ridge_on_c1()}, one_scale(), {0}, {}, gm.x0, tight());
  CHECK(r.kink_integral_in_use() == le::marginal_kink_integral::orthant_sum);
  CHECK(r.kink_correction_in_use() == le::marginal_kink_correction::none);
}

TEST_CASE("kinked criterion, Expectation Propagation: the gradient against differences on the three latent routes") {
  gradient_model gm(11);
  const std::vector<double> u = {std::log(0.5), 1.0};
  {
    const auto lasso = univariate_prior(ld::laplace1_distrib{}, 1, 4, 1, {-1}, {1.0 / 25.0});
    criterion c(gm.model, {lasso, ridge_on_c1()}, one_scale(), {0}, {}, gm.x0, tight());
    long near = 0;
    const double e = gradient_error("lasso EP", c, u, near);
    MESSAGE("lasso EP: error ", e, " near ", near);
    CHECK(near >= 1);
    CHECK(e <= bound_ep_fd);
  }
  {
    const auto lasso = univariate_prior(ld::laplace1_distrib{}, 1, 4, 1, {-1}, {1.0 / 4.0});
    criterion c(gm.model, {lasso, ridge_on_c1()}, one_scale(), {0}, {}, gm.x0, tight());
    long near = 0;
    const double e = gradient_error("lasso EP (scale 1/4)", c, u, near);
    MESSAGE("lasso EP (scale 1/4): error ", e, " near ", near);
    CHECK(near >= 1);
    CHECK(e <= bound_ep_fd);
  }
}

TEST_CASE("kinked criterion, Expectation Propagation: no limit on k") {
  gradient_model gm(11);
  const std::vector<double> u = {std::log(0.5), 1.0};
  const auto lasso = univariate_prior(ld::laplace1_distrib{}, 1, 4, 1, {-1}, {1.0 / 25.0});
  {
    criterion c(gm.model, {lasso, ridge_on_c1()}, one_scale(), {0}, {}, gm.x0, tight());
    c.set_kink_integral(le::marginal_kink_integral::orthant_sum);
    c.set_kink_orthant_limit(0);
    CHECK(c.value(outer(u)) == std::numeric_limits<double>::infinity());
    CHECK(c.counts().kink_limit_exceeded == 1);
  }
  {
    criterion c(gm.model, {lasso, ridge_on_c1()}, one_scale(), {0}, {}, gm.x0, tight());
    c.set_kink_integral(le::marginal_kink_integral::expectation_propagation);
    c.set_kink_orthant_limit(0);
    CHECK(std::isfinite(c.value(outer(u))));
    CHECK(c.counts().kink_coordinates_near >= 1);
    CHECK(c.counts().kink_limit_exceeded == 0);
  }
}

TEST_CASE("kinked criterion, Expectation Propagation: the Hessian of V_B against differences of the gradient on the three latent routes") {
  gradient_model gm(11);
  const std::vector<double> u = {std::log(0.5), 1.0};
  {
    const auto lasso = univariate_prior(ld::laplace1_distrib{}, 1, 4, 1, {-1}, {1.0 / 25.0});
    criterion c(gm.model, {lasso, ridge_on_c1()}, one_scale(), {0}, {}, gm.x0, tight());
    const double e = hessian_error("lasso EP", c, u, zeros_1_to_4);
    MESSAGE("lasso EP: Hessian error ", e);
    CHECK(e <= bound_ep_hess_fd);
  }
  {
    const auto lasso = univariate_prior(ld::laplace1_distrib{}, 1, 4, 1, {-1}, {1.0 / 4.0});
    criterion c(gm.model, {lasso, ridge_on_c1()}, one_scale(), {0}, {}, gm.x0, tight());
    const double e = hessian_error("lasso EP (scale 1/4)", c, u, zeros_1_to_4);
    MESSAGE("lasso EP (scale 1/4): Hessian error ", e);
    CHECK(e <= bound_ep_hess_fd);
  }
  {
    const auto lasso = univariate_prior(ld::laplace1_distrib{}, 1, 4, 1, {-1}, {1.0 / 25.0});
    criterion c(gm.model, {lasso, ridge_on_c1()}, one_scale(), {0}, {}, gm.x0, tight());
    c.set_kink_orthant_limit(0);
    const double e1 = hessian_error("lasso EP (limit 0, psi = 1)", c, u, zeros_1_to_4);
    MESSAGE("lasso EP (limit 0, psi = 1): Hessian error ", e1);
    CHECK(e1 <= bound_ep_hess_fd);
    const std::vector<double> u0 = {std::log(0.5), 0.0};
    const double e0 = hessian_error("lasso EP (limit 0, psi = 0)", c, u0, zeros_1_to_4);
    MESSAGE("lasso EP (limit 0, psi = 0): Hessian error ", e0);
    CHECK(e0 <= bound_ep_hess_fd);
  }
}

TEST_CASE("kinked criterion, Expectation Propagation: V_B + C3 and its gradient against mpmath") {
  const auto cases = read_ep_cases();
  const auto c3ref = read_ep_c3();
  REQUIRE(cases.size() == 2);
  REQUIRE(c3ref.size() == 2);
  for (const auto& [name, c] : cases) {
    INFO(name);
    reference_model rm(c);
    kinked_criterion crit(rm.model, rm.pen, {}, {0}, rm.fixed, rm.x0, tight());
    kinked_criterion crit0(rm.model, rm.pen, {}, {0}, rm.fixed, rm.x0, tight());
    crit.set_kink_correction(le::marginal_kink_correction::cubic);
    CHECK(crit.kink_integral_in_use() == le::marginal_kink_integral::expectation_propagation);
    CHECK(crit.kink_correction_in_use() == le::marginal_kink_correction::cubic);
    const auto& r = c3ref.at(name);

    const double v = crit.value(outer({c.psi}));
    const double v_ref = c.v_b + r[0];
    const double err_v = std::abs(v - v_ref) / std::max(1.0, std::abs(v_ref));
    MESSAGE(name, ": V_B + C3 ", v, " reference ", v_ref, " error ", err_v);
    CHECK(err_v <= bound_ep_c3_value);

    const double c3 = v - crit0.value(outer({c.psi}));
    const double err_c3 = std::abs(c3 - r[0]) / std::max(1.0, std::abs(r[0]));
    MESSAGE(name, ": C3 ", c3, " reference ", r[0], " error ", err_c3);
    CHECK(err_c3 <= bound_ep_c3_value);

    lo::optimizer_vector g("g", 1);
    crit.value_gradient(outer({c.psi}), g);
    const double err_g = std::abs(g(0) - r[1]) / std::max(1.0, std::abs(r[1]));
    MESSAGE(name, ": d(V_B + C3)/dpsi ", g(0), " reference ", r[1], " error ", err_g);
    CHECK(err_g <= bound_ep_c3_dpsi);

    const double h = 1e-5;
    const double fd = (crit.value(outer({c.psi + h})) - crit.value(outer({c.psi - h}))) / (2 * h);
    const double err_fd = std::abs(g(0) - fd) / std::max(1.0, std::abs(fd));
    MESSAGE(name, ": d(V_B + C3)/dpsi (differences) ", g(0), " reference ", fd, " error ", err_fd);
    CHECK(err_fd <= bound_ep_c3_fd);

    CHECK(crit.counts().kink_ep_not_converged == 0);
  }
}

TEST_CASE("kinked criterion, Expectation Propagation: the gradient of V_B + C3 against differences on the three latent routes" *
          doctest::test_suite("slow")) {
  long near = 0;
  {
    gradient_model gm(11);
    const std::vector<double> u = {std::log(0.5), 1.0};
    const auto lasso = univariate_prior(ld::laplace1_distrib{}, 1, 4, 1, {-1}, {1.0 / 25.0});
    const auto student = univariate_prior(ld::student_t1_distrib{}, 8, 1, 1, {0, -1}, {1.0, 4.0});
    criterion c(gm.model, {lasso, student}, one_scale(), {0}, {}, gm.x0, tight());
    c.set_kink_correction(le::marginal_kink_correction::none);
    const double v0 = c.value(outer(u));
    c.set_kink_correction(le::marginal_kink_correction::cubic);
    const double c3 = c.value(outer(u)) - v0;
    MESSAGE("Student prior beside the lasso, EP, cubic: C3 ", c3);
    CHECK(c3 != 0.0);
    const double e = gradient_error("Student prior beside the lasso, EP, cubic", c, u, near);
    MESSAGE("Student prior beside the lasso, EP, cubic: error ", e, " near ", near);
    CHECK(near >= 1);
    CHECK(e <= bound_ep_c3_fd);
  }
  {
    gradient_model gm(11);
    const std::vector<double> u = {std::log(0.5), 1.0};
    const auto lasso = univariate_prior(ld::laplace1_distrib{}, 1, 4, 1, {-1}, {1.0 / 4.0});
    const auto student = univariate_prior(ld::student_t1_distrib{}, 8, 1, 1, {0, -1}, {1.0, 4.0});
    criterion c(gm.model, {lasso, student}, one_scale(), {0}, {}, gm.x0, tight());
    c.set_kink_orthant_limit(0);
    c.set_kink_correction(le::marginal_kink_correction::none);
    const double v0 = c.value(outer(u));
    c.set_kink_correction(le::marginal_kink_correction::cubic);
    const double c3 = c.value(outer(u)) - v0;
    MESSAGE("Student prior beside the lasso, EP, cubic, scale 1/4, limit 0: C3 ", c3);
    CHECK(c3 != 0.0);
    const double e = gradient_error("Student prior beside the lasso, EP, cubic, scale 1/4, limit 0", c, u, near);
    MESSAGE("Student prior beside the lasso, EP, cubic, scale 1/4, limit 0: error ", e, " near ", near);
    CHECK(near >= 1);
    CHECK(e <= bound_ep_c3_fd);
  }
#ifdef LAPLACE_TEST_HAS_FORMULA
  {
    le::row_model model = le::build_row_model(gamma_spec(300, 6, 5), 2);
    std::vector<double> x0(model.n_coordinates(), 0.0);
    x0[0] = 3.0, x0[1] = 5.0, x0[2] = std::log(1.5), x0[3] = -2.0;
    const auto lasso = univariate_prior(ld::laplace1_distrib{}, 4, 3, 1, {-1}, {1.0 / 20.0});
    const auto ridge = univariate_prior(ld::gaussian1_distrib{}, 7, 3, 1, {-1}, {0.3});
    criterion c(model, {lasso, ridge}, {}, {1, 3}, {}, x0, tight());
    c.set_kink_integral(le::marginal_kink_integral::expectation_propagation);
    const std::vector<double> u = {5.0, -2.0};
    c.set_kink_correction(le::marginal_kink_correction::none);
    const double v0 = c.value(outer(u));
    c.set_kink_correction(le::marginal_kink_correction::cubic);
    const double c3 = c.value(outer(u)) - v0;
    MESSAGE("gamma, logistic curve, EP, cubic: C3 ", c3);
    CHECK(c3 != 0.0);
    const double e = gradient_error("gamma, logistic curve, EP, cubic", c, u, near);
    MESSAGE("gamma, logistic curve, EP, cubic: error ", e, " near ", near);
    CHECK(near >= 1);
    CHECK(e <= bound_ep_c3_fd);
  }
#endif
}

TEST_CASE("kinked criterion, Expectation Propagation: the cubic correction leaves the orthant route unchanged") {
  gradient_model gm(11);
  const std::vector<double> u = {std::log(0.5), 1.0};
  const auto lasso = univariate_prior(ld::laplace1_distrib{}, 1, 4, 1, {-1}, {1.0 / 25.0});
  const auto student = univariate_prior(ld::student_t1_distrib{}, 8, 1, 1, {0, -1}, {1.0, 4.0});
  criterion c1(gm.model, {lasso, student}, one_scale(), {0}, {}, gm.x0, tight());
  criterion c2(gm.model, {lasso, student}, one_scale(), {0}, {}, gm.x0, tight());
  c1.set_kink_integral(le::marginal_kink_integral::orthant_sum);
  c1.set_kink_orthant_limit(4);
  c1.set_kink_correction(le::marginal_kink_correction::cubic);
  c2.set_kink_integral(le::marginal_kink_integral::orthant_sum);
  c2.set_kink_orthant_limit(4);
  c2.set_kink_correction(le::marginal_kink_correction::cubic);
  CHECK(c1.value(outer(u)) == c2.value(outer(u)));
  lo::optimizer_vector g1("g1", 2), g2("g2", 2);
  (void)c1.value_gradient(outer(u), g1);
  (void)c2.value_gradient(outer(u), g2);
  CHECK(g1(0) == g2(0));
  CHECK(g1(1) == g2(1));
}

TEST_CASE("kinked criterion, Expectation Propagation: d2(V_B + C3)/dpsi2 against mpmath") {
  const auto cases = read_ep_cases();
  const auto c3ref = read_ep_c3();
  REQUIRE(cases.size() == 2);
  REQUIRE(c3ref.size() == 2);
  for (const auto& [name, c] : cases) {
    INFO(name);
    reference_model rm(c);
    kinked_criterion crit(rm.model, rm.pen, {}, {0}, rm.fixed, rm.x0, tight());
    crit.set_kink_correction(le::marginal_kink_correction::cubic);
    lo::optimizer_vector g("g", 1);
    lo::dense_curvature_matrix H("H", 1, 1);
    const double v = crit.value_gradient_curvature(outer({c.psi}), g, H);
    const auto& r = c3ref.at(name);
    const double err_d2 = std::abs(H(0, 0) - r[2]) / std::max(1.0, std::abs(r[2]));
    MESSAGE(name, ": d2(V_B + C3)/dpsi2 ", H(0, 0), " reference ", r[2], " error ", err_d2);
    CHECK(err_d2 <= bound_ep_c3_d2);

    kinked_criterion crit2(rm.model, rm.pen, {}, {0}, rm.fixed, rm.x0, tight());
    crit2.set_kink_correction(le::marginal_kink_correction::cubic);
    lo::optimizer_vector g2("g2", 1);
    const double v2 = crit2.value_gradient(outer({c.psi}), g2);
    const double gap = std::max(std::abs(v - v2) / std::max(1.0, std::abs(v2)),
                                std::abs(g(0) - g2(0)) / std::max(1.0, std::abs(g2(0))));
    MESSAGE(name, ": gap of value and gradient with the Hessian ", gap);
    CHECK(gap <= bound_ep_gap);

    CHECK(crit.counts().kink_ep_not_converged == 0);
  }
}

TEST_CASE("kinked criterion, Expectation Propagation: the Hessian of V_B + C3 against differences of the gradient on the three latent routes" *
          doctest::test_suite("slow")) {
  {
    gradient_model gm(11);
    const std::vector<double> u = {std::log(0.5), 1.0};
    const auto lasso = univariate_prior(ld::laplace1_distrib{}, 1, 4, 1, {-1}, {1.0 / 25.0});
    const auto student = univariate_prior(ld::student_t1_distrib{}, 8, 1, 1, {0, -1}, {1.0, 4.0});
    criterion c(gm.model, {lasso, student}, one_scale(), {0}, {}, gm.x0, tight());
    c.set_kink_correction(le::marginal_kink_correction::cubic);
    const double e = hessian_error("Student prior beside the lasso, EP, cubic", c, u, zeros_1_to_4);
    MESSAGE("Student prior beside the lasso, EP, cubic: Hessian error ", e);
    CHECK(e <= bound_ep_c3_hess_fd);
  }
  {
    gradient_model gm(11);
    const std::vector<double> u = {std::log(0.5), 1.0};
    const auto lasso = univariate_prior(ld::laplace1_distrib{}, 1, 4, 1, {-1}, {1.0 / 4.0});
    const auto student = univariate_prior(ld::student_t1_distrib{}, 8, 1, 1, {0, -1}, {1.0, 4.0});
    criterion c(gm.model, {lasso, student}, one_scale(), {0}, {}, gm.x0, tight());
    c.set_kink_orthant_limit(0);
    c.set_kink_correction(le::marginal_kink_correction::cubic);
    const double e = hessian_error("Student prior beside the lasso, EP, cubic, scale 1/4, limit 0", c, u, zeros_1_to_4);
    MESSAGE("Student prior beside the lasso, EP, cubic, scale 1/4, limit 0: Hessian error ", e);
    CHECK(e <= bound_ep_c3_hess_fd);
  }
#ifdef LAPLACE_TEST_HAS_FORMULA
  {
    le::row_model model = le::build_row_model(gamma_spec(300, 6, 5), 2);
    std::vector<double> x0(model.n_coordinates(), 0.0);
    x0[0] = 3.0, x0[1] = 5.0, x0[2] = std::log(1.5), x0[3] = -2.0;
    const auto lasso = univariate_prior(ld::laplace1_distrib{}, 4, 3, 1, {-1}, {1.0 / 20.0});
    const auto ridge = univariate_prior(ld::gaussian1_distrib{}, 7, 3, 1, {-1}, {0.3});
    criterion c(model, {lasso, ridge}, {}, {1, 3}, {}, x0, tight());
    c.set_kink_integral(le::marginal_kink_integral::expectation_propagation);
    c.set_kink_correction(le::marginal_kink_correction::cubic);
    const std::vector<double> u = {5.0, -2.0};
    auto none = [](const std::vector<double>&) { return 0; };
    const double e = hessian_error("gamma, logistic curve, EP, cubic", c, u, none);
    MESSAGE("gamma, logistic curve, EP, cubic: Hessian error ", e);
    CHECK(e <= bound_ep_c3_hess_fd);
  }
#endif
}

}  // namespace kinked_ep_test
