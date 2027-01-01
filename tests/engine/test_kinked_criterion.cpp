// The Laplace marginal criterion with penalties that have kinks (route B: the coordinates near a kink
// integrated by orthants, V_B, and the cubic correction C3). Tests of the refusals at construction, of the
// orthant limit's setter, of the value and the gradient with and without C3, and of the Hessian of V_B.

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

namespace kinked_criterion_test {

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

TEST_CASE("kinked criterion: refusals at construction and of the setters") {
  const auto s = lasso_spec(200, 7);
  const auto m = le::build_row_model(s, 2);
  const std::vector<double> x0(9, 0.0);
  const std::vector<int> psi = {0};  // the intercept on the criterion
  const double scale = 0.1;
  // a lasso on the six slopes, rate 1/scale, fixed: admitted
  const auto lasso = univariate_prior(ld::laplace1_distrib{}, 1, 6, 1, {-1}, {scale});
  CHECK(refusal([&] { criterion c(m, {lasso}, {}, psi, {}, x0); }).empty());

  // radial kinks: a group lasso (mvpowerexp1 of shape 1/2 over sigma^2 I)
  {
    using pe = ld::mvpowerexp1_distrib<laplace::pdmat::scaled_identity_pdmat>;
    laplace::pdmat::scaled_identity_pdmat I(6);
    const auto group = le::make_penalty_term(laplace::penalty::distrib_penalty<pe>{pe(I)}, {{1, 2, 3, 4, 5, 6}},
                                             {-1, -1}, {std::log(0.1), 0.5});
    const auto msg = refusal([&] { criterion c(m, {group}, {}, psi, {}, x0); });
    INFO(msg);
    CHECK(contains(msg, "radial kinks"));
  }
  // a kink of infinite slope: powerexp per coordinate
  {
    const auto pe = univariate_prior(ld::powerexp_distrib{}, 1, 6, 1, {-1, -1}, {1.0, 0.5});
    const auto msg = refusal([&] { criterion c(m, {pe}, {}, psi, {}, x0); });
    INFO(msg);
    CHECK(contains(msg, "infinite slope"));
  }
  // an unnormalizable kinked penalty: SCAD
  {
    const auto scad = le::make_penalty_term(laplace::penalty::scad_penalty{6}, {{1, 2, 3, 4, 5, 6}}, {-1, -1}, {1.0, 3.7});
    const auto msg = refusal([&] { criterion c(m, {scad}, {}, psi, {}, x0); });
    INFO(msg);
    CHECK(contains(msg, "unnormalizable"));
  }
  // an estimated hyperparameter of a kinked penalty
  {
    const auto est = univariate_prior(ld::laplace1_distrib{}, 1, 6, 1, {0}, {scale});
    const auto msg = refusal([&] { criterion c(m, {est}, {le::penalty_hyperparameter{log_link()}}, psi, {}, x0); });
    INFO(msg);
    CHECK(contains(msg, "must be fixed"));
  }
  // the expected information with a kinked penalty
  {
    criterion c(m, {lasso}, {}, psi, {}, x0);
    const auto msg = refusal([&] { c.set_determinant_information(le::marginal_determinant_information::expected); });
    INFO(msg);
    CHECK(contains(msg, "expected information"));
    // the orthant limit: 0 to 4
    for (int k = 0; k <= 4; ++k) CHECK(refusal([&] { c.set_kink_orthant_limit(k); }).empty());
    CHECK(contains(refusal([&] { c.set_kink_orthant_limit(-1); }), "0 to 4"));
    CHECK(contains(refusal([&] { c.set_kink_orthant_limit(5); }), "0 to 4"));
  }
  // without kinks the expected information stays admitted
  {
    const auto ridge = univariate_prior(ld::gaussian1_distrib{}, 1, 6, 1, {-1}, {1.0});
    criterion c(m, {ridge}, {}, psi, {}, x0);
    CHECK(refusal([&] { c.set_determinant_information(le::marginal_determinant_information::expected); }).empty());
  }
}

// ------------------------------------------------- models of the references
// (tools/reference/engine_kinked_criterion.py): eta = b0 + sum_k b_k x_k, b0 held at psi (the outer
// coordinate), slopes b_1 .. b_p under laplace1 of rate lambda, the Gaussian's log sigma c0 fixed

using kinked_distribs = le::distrib_list<ld::gaussian1_distrib, ld::poisson_distrib, ld::bernoulli_distrib>;
using kinked_criterion = le::laplace_marginal_criterion<kinked_distribs>;

struct reference_case {
  std::string name, family;
  int n = 0, p = 0, k_near = 0;
  double psi = 0, log_sigma = 0, lambda = 0, v_b = 0, v_exact = 0, c3 = 0, d2 = 0;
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

TEST_CASE("kinked criterion: V_B and V_B + C3 against mpmath, and their gradients and Hessians in psi") {
  const auto cases = read_cases();
  REQUIRE(cases.size() == 6);
  for (const auto& [name, c] : cases) {
    INFO(name);
    reference_model rm(c);
    kinked_criterion crit(rm.model, rm.pen, {}, {0}, rm.fixed, rm.x0, tight());
    crit.set_kink_correction(le::marginal_kink_correction::none);
    const double v = crit.value(outer({c.psi}));
    double db = 0.0;
    for (int k = 0; k < c.p; ++k) db = std::max(db, std::abs(crit.inner_point()[k + 1] - c.bhat[k]));
    const double err = std::abs(v - c.v_b);
    MESSAGE(name, ": V_B ", v, " reference ", c.v_b, " error ", err, ", |b^ - ref| ", db, ", near ",
            crit.counts().kink_coordinates_near, " (reference ", c.k_near, "), exact V ", c.v_exact,
            ", V_B - V ", v - c.v_exact);
    CHECK(crit.counts().kink_coordinates_near == c.k_near);
    CHECK(err <= 1e-13 * std::max(1.0, std::abs(c.v_b)));  // measured 3.4e-16 relative on gcc and CUDA
    // the gradient in psi against central differences of the value
    lo::optimizer_vector g("g", 1);
    crit.value_gradient(outer({c.psi}), g);
    const double h = 1e-5;
    const double fd = (crit.value(outer({c.psi + h})) - crit.value(outer({c.psi - h}))) / (2 * h);
    MESSAGE(name, ": dV/dpsi ", g(0), " differences ", fd, " error ", std::abs(g(0) - fd));
    CHECK(std::abs(g(0) - fd) <= 1e-8 * std::max(1.0, std::abs(fd)));  // measured 4.6e-10 relative on gcc, 2.2e-10 on CUDA
    lo::dense_curvature_matrix H("H", 1, 1);
    crit.value_gradient_curvature(outer({c.psi}), g, H);
    const double eh = std::abs(H(0, 0) - c.d2);
    MESSAGE(name, ": d2V/dpsi2 ", H(0, 0), " reference ", c.d2, " error ", eh);
    CHECK(eh <= 1e-13 * std::max(1.0, std::abs(c.d2)));  // measured 4.4e-16 relative, gcc and CUDA
    // the cubic correction (the default): V_B + C3, C3 = E_t[T[d, d, d]] / 6 by quadrature in the reference
    kinked_criterion cub(rm.model, rm.pen, {}, {0}, rm.fixed, rm.x0, tight());
    const double v3 = cub.value(outer({c.psi}));
    const double e3 = std::abs(v3 - (c.v_b + c.c3));
    MESSAGE(name, ": V_B + C3 ", v3, " reference ", c.v_b + c.c3, " (C3 ", c.c3, ") error ", e3);
    CHECK(e3 <= 1e-13 * std::max(1.0, std::abs(c.v_b)));  // measured 3.4e-16 relative on gcc and CUDA
    cub.value_gradient(outer({c.psi}), g);
    const double fd3 = (cub.value(outer({c.psi + h})) - cub.value(outer({c.psi - h}))) / (2 * h);
    MESSAGE(name, ": dV/dpsi with C3 ", g(0), " differences ", fd3, " error ", std::abs(g(0) - fd3));
    CHECK(std::abs(g(0) - fd3) <= 1e-8 * std::max(1.0, std::abs(fd3)));  // measured 5.4e-10 relative on gcc and CUDA
    if (c.k_near > 0) {
      // the Hessian of V_B + C3 against central differences of its exact gradient
      cub.value_gradient_curvature(outer({c.psi}), g, H);
      lo::optimizer_vector gp("gp", 1), gm("gm", 1);
      cub.value_gradient(outer({c.psi + h}), gp);
      cub.value_gradient(outer({c.psi - h}), gm);
      const double fdh = (gp(0) - gm(0)) / (2 * h);
      const double eh3 = std::abs(H(0, 0) - fdh) / std::max(1.0, std::abs(fdh));
      MESSAGE(name, ": d2V/dpsi2 with C3 ", H(0, 0), " differences ", fdh, " error ", eh3);
      CHECK(eh3 <= 5e-11);  // measured 1.8e-11 relative on gcc (poisson_k1)
    } else {
      cub.value_gradient_curvature(outer({c.psi}), g, H);
      const double eh3 = std::abs(H(0, 0) - c.d2);
      MESSAGE(name, ": d2V/dpsi2 with C3 ", H(0, 0), " reference ", c.d2, " error ", eh3);
      CHECK(eh3 <= 1e-13 * std::max(1.0, std::abs(c.d2)));
    }
  }
}

// ------------------------------------------------- the gradient on the lasso model of engine_models.hpp
// mu = b0 + sum_k b_k x_k (k = 1 .. 6), log sigma = c0 + c1 w: two modelled parameters per unit. Outer
// vector u = (log tau, b0): tau the scale of a Gaussian prior on c1 (an estimated hyperparameter), b0 on
// the criterion. The kinked penalty acts on b1 .. b4 (true values 0.8, 0, 0, -0.5).

template <class D>
using uam_t = ld::univariate_as_multivariate<D>;
template <class... M>
using product_t = ld::independent_product_distrib<M...>;

struct gradient_model {
  le::row_model model;
  std::vector<double> x0;
  explicit gradient_model(std::uint64_t seed) : model(le::build_row_model(lasso_spec(300, seed), 2)), x0(9, 0.0) {
    x0[0] = 1.0;
  }
};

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

// the offsets s_j - c_j of the kink functionals at the inner minimum, in units of eps (|c_j| + sum |a_jq x_q|),
// computed as the engine computes them; returns how many sit within 64 of those units (the engine's Z)
int at_kink_count(const char* what, const std::vector<double>& x, const std::vector<std::vector<double>>& a,
                  const std::vector<double>& loc) {
  int z = 0;
  for (std::size_t j = 0; j < a.size(); ++j) {
    double s = 0.0, scale = std::abs(loc[j]);
    for (std::size_t q = 0; q < a[j].size(); ++q) s += a[j][q] * x[q], scale += std::abs(a[j][q] * x[q]);
    const double units = std::abs(s - loc[j]) / (std::numeric_limits<double>::epsilon() * scale);
    MESSAGE(std::string(what), ": functional ", j, " offset ", s - loc[j], " = ", units, " units");
    z += units <= 64.0;
  }
  return z;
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
    CHECK(gap <= 6e-14);  // measured 3.5e-14 (gcc, 1 to 16 threads), 1.5e-14 (CUDA)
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

le::penalty_term ridge_on_c1() { return univariate_prior(ld::gaussian1_distrib{}, 8, 1, 1, {0}, {1.0}); }
std::vector<le::penalty_hyperparameter> one_scale() { return {le::penalty_hyperparameter{log_link()}}; }

TEST_CASE("kinked criterion: the gradient against differences, lasso, elastic net, diagonal and fused maps") {
  gradient_model gm(11);
  const std::vector<double> u = {std::log(0.5), 1.0};
  // measured up to 2.4e-9 on gcc, 2.6e-9 on CUDA (with and without C3); the differences (h = 1e-5) carry about eps V / h = 8e-9 of rounding
  const double bound = 2e-8;
  long near = 0;
  {
    const auto lasso = univariate_prior(ld::laplace1_distrib{}, 1, 4, 1, {-1}, {1.0 / 25.0});
    criterion c(gm.model, {lasso, ridge_on_c1()}, one_scale(), {0}, {}, gm.x0, tight());
    c.set_kink_integral(le::marginal_kink_integral::orthant_sum);  // the exact route, whatever K
    CHECK(gradient_error("lasso", c, u, near) <= bound);
    CHECK(near >= 1);
    c.set_kink_correction(le::marginal_kink_correction::none);
    CHECK(gradient_error("lasso without C3", c, u, near) <= bound);
  }
  {
    // the lasso far from its kinks: N empty
    const auto lasso = univariate_prior(ld::laplace1_distrib{}, 1, 2, 3, {-1}, {1.0 / 0.5});  // b1, b4
    criterion c(gm.model, {lasso, ridge_on_c1()}, one_scale(), {0}, {}, gm.x0, tight());
    c.set_kink_integral(le::marginal_kink_integral::orthant_sum);  // the exact route, whatever K
    CHECK(gradient_error("lasso far from its kinks", c, u, near) <= bound);
    CHECK(near == 0);
  }
  {
    const auto enet = univariate_prior(ld::enet_distrib{}, 1, 4, 1, {-1, -1}, {25.0, 0.7});
    criterion c(gm.model, {enet, ridge_on_c1()}, one_scale(), {0}, {}, gm.x0, tight());
    c.set_kink_integral(le::marginal_kink_integral::orthant_sum);  // the exact route, whatever K
    CHECK(gradient_error("elastic net", c, u, near) <= bound);
    CHECK(near >= 1);

  }
  {
    // a diagonal map with a location and unequal weights: kinks at b_j = mu0_j / w_j
    static const std::vector<double> wts = {0.5, 2.0, 1.3, 0.8}, mu0 = {0.4, -0.1, 0.05, 0.3};
    using lasso2 = laplace::penalty::distrib_penalty<product_t<uam_t<ld::laplace2_distrib>>>;
    using diag = laplace::penalty::linear_map_penalty<lasso2, laplace::penalty::diagonal_map>;
    const diag pen(lasso2(product_t<uam_t<ld::laplace2_distrib>>({{}, 4, 1, nullptr}), mu0.data()),
                   laplace::penalty::diagonal_map(wts.data(), 4));
    const auto term = le::make_penalty_term(pen, {{1, 2, 3, 4}}, {-1}, {25.0});
    criterion c(gm.model, {term, ridge_on_c1()}, one_scale(), {0}, {}, gm.x0, tight());
    c.set_kink_integral(le::marginal_kink_integral::orthant_sum);  // the exact route, whatever K
    CHECK(gradient_error("diagonal map with a location", c, u, near) <= bound);
    CHECK(near >= 1);
    // Z is read off the fit: at least one functional at its kink, found within the rounding of the map
    std::vector<std::vector<double>> a(4, std::vector<double>(9, 0.0));
    for (int j = 0; j < 4; ++j) a[j][1 + j] = wts[j];
    CHECK(at_kink_count("diagonal", c.inner_point(), a, mu0) >= 1);
  }
  {
    // first differences b_{k+1} - b_k over b1 .. b4, with a location on the differences
    static const std::vector<double> mu0 = {-0.8, 0.01, 0.0};
    using lasso1 = laplace::penalty::distrib_penalty<product_t<uam_t<ld::laplace1_distrib>>>;
    using fused = laplace::penalty::linear_map_penalty<lasso1, laplace::penalty::difference_map<1>>;
    const fused pen(lasso1(product_t<uam_t<ld::laplace1_distrib>>({{}, 3, 1, nullptr}), mu0.data()),
                    laplace::penalty::difference_map<1>(4));
    const auto term = le::make_penalty_term(pen, {{1, 2, 3, 4}}, {-1}, {1.0 / 25.0});
    // the fused penalty is intrinsic along the constant: a ridge on b1 makes the prior proper
    const auto ridge_b1 = univariate_prior(ld::gaussian1_distrib{}, 1, 1, 1, {-1}, {2.0});
    criterion c(gm.model, {term, ridge_b1, ridge_on_c1()}, one_scale(), {0}, {}, gm.x0, tight());
    c.set_kink_integral(le::marginal_kink_integral::orthant_sum);  // the exact route, whatever K
    CHECK(gradient_error("fused map with a location", c, u, near) <= bound);
    CHECK(near >= 1);
    std::vector<std::vector<double>> a(3, std::vector<double>(9, 0.0));
    for (int j = 0; j < 3; ++j) a[j][1 + j] = -1.0, a[j][2 + j] = 1.0;
    CHECK(at_kink_count("fused", c.inner_point(), a, mu0) >= 1);
  }
}

TEST_CASE("kinked criterion: the Hessian of V_B against differences of the gradient, lasso, elastic net, diagonal and fused maps") {
  gradient_model gm(11);
  const std::vector<double> u = {std::log(0.5), 1.0};
  const double bound = 1.3e-9;  // measured 7.8e-10 (gcc), 8.8e-10 (CUDA)
  {
    const auto lasso = univariate_prior(ld::laplace1_distrib{}, 1, 4, 1, {-1}, {1.0 / 25.0});
    criterion c(gm.model, {lasso, ridge_on_c1()}, one_scale(), {0}, {}, gm.x0, tight());
    c.set_kink_integral(le::marginal_kink_integral::orthant_sum);  // the exact route, whatever K
    c.set_kink_correction(le::marginal_kink_correction::none);
    CHECK(hessian_error("lasso", c, u, zeros_1_to_4) <= bound);
    c.set_kink_correction(le::marginal_kink_correction::cubic);
    const double e = hessian_error("lasso, cubic", c, u, zeros_1_to_4);
    MESSAGE("lasso, cubic: Hessian error ", e);
    CHECK(e <= bound);  // measured 3.5e-10 (gcc)
  }
  {
    // the lasso far from its kinks: N empty
    const auto lasso = univariate_prior(ld::laplace1_distrib{}, 1, 2, 3, {-1}, {1.0 / 0.5});  // b1, b4
    criterion c(gm.model, {lasso, ridge_on_c1()}, one_scale(), {0}, {}, gm.x0, tight());
    c.set_kink_integral(le::marginal_kink_integral::orthant_sum);  // the exact route, whatever K
    CHECK(hessian_error("lasso far from its kinks, cubic", c, u, zeros_1_to_4) <= bound);
    c.set_kink_correction(le::marginal_kink_correction::none);
    CHECK(hessian_error("lasso far from its kinks, none", c, u, zeros_1_to_4) <= bound);
  }
  {
    const auto enet = univariate_prior(ld::enet_distrib{}, 1, 4, 1, {-1, -1}, {25.0, 0.7});
    criterion c(gm.model, {enet, ridge_on_c1()}, one_scale(), {0}, {}, gm.x0, tight());
    c.set_kink_integral(le::marginal_kink_integral::orthant_sum);  // the exact route, whatever K
    c.set_kink_correction(le::marginal_kink_correction::none);
    CHECK(hessian_error("elastic net", c, u, zeros_1_to_4) <= bound);
  }
  {
    // a diagonal map with a location and unequal weights: kinks at b_j = mu0_j / w_j
    static const std::vector<double> wts = {0.5, 2.0, 1.3, 0.8}, mu0 = {0.4, -0.1, 0.05, 0.3};
    using lasso2 = laplace::penalty::distrib_penalty<product_t<uam_t<ld::laplace2_distrib>>>;
    using diag = laplace::penalty::linear_map_penalty<lasso2, laplace::penalty::diagonal_map>;
    const diag pen(lasso2(product_t<uam_t<ld::laplace2_distrib>>({{}, 4, 1, nullptr}), mu0.data()),
                   laplace::penalty::diagonal_map(wts.data(), 4));
    const auto term = le::make_penalty_term(pen, {{1, 2, 3, 4}}, {-1}, {25.0});
    criterion c(gm.model, {term, ridge_on_c1()}, one_scale(), {0}, {}, gm.x0, tight());
    c.set_kink_integral(le::marginal_kink_integral::orthant_sum);  // the exact route, whatever K
    c.set_kink_correction(le::marginal_kink_correction::none);
    std::vector<std::vector<double>> a(4, std::vector<double>(9, 0.0));
    for (int j = 0; j < 4; ++j) a[j][1 + j] = wts[j];
    auto at_kink = [&](const std::vector<double>& x) { return at_kink_count("diagonal", x, a, mu0); };
    CHECK(hessian_error("diagonal map with a location", c, u, at_kink) <= bound);
  }
  {
    // first differences b_{k+1} - b_k over b1 .. b4, with a location on the differences
    static const std::vector<double> mu0 = {-0.8, 0.01, 0.0};
    using lasso1 = laplace::penalty::distrib_penalty<product_t<uam_t<ld::laplace1_distrib>>>;
    using fused = laplace::penalty::linear_map_penalty<lasso1, laplace::penalty::difference_map<1>>;
    const fused pen(lasso1(product_t<uam_t<ld::laplace1_distrib>>({{}, 3, 1, nullptr}), mu0.data()),
                    laplace::penalty::difference_map<1>(4));
    const auto term = le::make_penalty_term(pen, {{1, 2, 3, 4}}, {-1}, {1.0 / 25.0});
    // the fused penalty is intrinsic along the constant: a ridge on b1 makes the prior proper
    const auto ridge_b1 = univariate_prior(ld::gaussian1_distrib{}, 1, 1, 1, {-1}, {2.0});
    criterion c(gm.model, {term, ridge_b1, ridge_on_c1()}, one_scale(), {0}, {}, gm.x0, tight());
    c.set_kink_integral(le::marginal_kink_integral::orthant_sum);  // the exact route, whatever K
    c.set_kink_correction(le::marginal_kink_correction::none);
    std::vector<std::vector<double>> a(3, std::vector<double>(9, 0.0));
    for (int j = 0; j < 3; ++j) a[j][1 + j] = -1.0, a[j][2 + j] = 1.0;
    auto at_kink = [&](const std::vector<double>& x) { return at_kink_count("fused", x, a, mu0); };
    CHECK(hessian_error("fused map with a location", c, u, at_kink) <= bound);
  }
}

// C3 by itself: the value with the correction less the value without it
double cubic_term(criterion& c, const std::vector<double>& u) {
  c.set_kink_correction(le::marginal_kink_correction::none);
  const double v0 = c.value(outer(u));
  c.set_kink_correction(le::marginal_kink_correction::cubic);
  return c.value(outer(u)) - v0;
}

TEST_CASE(
    "kinked criterion: the cubic correction beside a smooth non-quadratic penalty and through a nonlinear node, and "
    "the Hessian of V_B on the same models" *
    doctest::test_suite("slow")) {
  const double bound = 2e-8;  // measured up to 1.3e-9 on gcc, 4.0e-9 on CUDA; rounding of the differences as above
  long near = 0;
  {
    // the lasso model with a Student t prior (nu = 4) on c1, its scale estimated: the penalty's third and
    // fourth derivatives and the derivative in its scale of the third enter C3
    gradient_model gm(11);
    const std::vector<double> u = {std::log(0.5), 1.0};
    const auto lasso = univariate_prior(ld::laplace1_distrib{}, 1, 4, 1, {-1}, {1.0 / 25.0});
    const auto student = univariate_prior(ld::student_t1_distrib{}, 8, 1, 1, {0, -1}, {1.0, 4.0});
    criterion c(gm.model, {lasso, student}, one_scale(), {0}, {}, gm.x0, tight());
    c.set_kink_integral(le::marginal_kink_integral::orthant_sum);  // the exact route, whatever K
    const double c3 = cubic_term(c, u);
    MESSAGE("Student prior beside the lasso: C3 ", c3);
    CHECK(c3 != 0.0);
    CHECK(gradient_error("Student prior beside the lasso", c, u, near) <= bound);
    CHECK(near >= 1);
    {
      const double e = hessian_error("Student prior beside the lasso, cubic", c, u, zeros_1_to_4);
      MESSAGE("Student prior beside the lasso, cubic: Hessian error ", e);
      CHECK(e <= 9e-10);  // measured 3.0e-10 (gcc)
    }
    c.set_kink_correction(le::marginal_kink_correction::none);
    CHECK(hessian_error("Student prior beside the lasso", c, u, zeros_1_to_4) <=
          4.5e-10);  // measured 3.0e-10 (gcc), 3.0e-10 (CUDA)
  }
#ifdef LAPLACE_TEST_HAS_FORMULA
  {
    // the gamma model: mean through the logistic curve, a lasso on three of the group effects u_g, the curve's
    // midpoint and the log scale of phi on the criterion
    le::row_model model = le::build_row_model(gamma_spec(300, 6, 5), 2);
    std::vector<double> x0(model.n_coordinates(), 0.0);
    x0[0] = 3.0, x0[1] = 5.0, x0[2] = std::log(1.5), x0[3] = -2.0;
    const auto lasso = univariate_prior(ld::laplace1_distrib{}, 4, 3, 1, {-1}, {1.0 / 20.0});  // u_0 .. u_2: at most three near
    const auto ridge = univariate_prior(ld::gaussian1_distrib{}, 7, 3, 1, {-1}, {0.3});  // u_3 .. u_5, against the intercept
    criterion c(model, {lasso, ridge}, {}, {1, 3}, {}, x0, tight());
    c.set_kink_integral(le::marginal_kink_integral::orthant_sum);  // the exact route, whatever K
    const std::vector<double> u = {5.0, -2.0};
    const double c3 = cubic_term(c, u);
    MESSAGE("gamma, logistic curve, lasso on three group effects: C3 ", c3);
    CHECK(c3 != 0.0);
    CHECK(gradient_error("gamma, logistic curve", c, u, near) <= bound);
    CHECK(near >= 1);
    auto zeros_4_to_6 = [](const std::vector<double>& x) {
      int z = 0;
      for (int j = 4; j <= 6; ++j) z += x[j] == 0.0;
      return z;
    };
    {
      const double e = hessian_error("gamma, logistic curve, cubic", c, u, zeros_4_to_6);
      MESSAGE("gamma, logistic curve, cubic: Hessian error ", e);
      CHECK(e <= 1.5e-9);  // measured 7.2e-11 at 1 thread, 7.1e-10 at 4 (gcc)
    }
    c.set_kink_correction(le::marginal_kink_correction::none);
    CHECK(hessian_error("gamma, logistic curve", c, u, zeros_4_to_6) <=
          7e-10);  // measured 4.4e-10 (gcc), 3.9e-10 (CUDA)
  }
#endif
}

// V along psi across every change of the near set or of the pruned set: each change is bracketed by
// bisection to a width of 2^-40 and V compared on its two sides (a jump would remain at that width)
void check_continuity(const char* what, criterion& c, const std::vector<double>& u) {
  c.set_kink_orthant_limit(4);  // all four slopes may come near along the scan
  auto signature = [&](double psi) {
    c.value(outer({u[0] + 0.01, psi}));  // leave the cached point, so that the counts move
    const auto n0 = c.counts().kink_coordinates_near, p0 = c.counts().kink_coordinates_pruned;
    const double val = c.value(outer({u[0], psi}));
    REQUIRE(std::isfinite(val));
    return std::make_tuple(c.counts().kink_coordinates_near - n0, c.counts().kink_coordinates_pruned - p0, val);
  };
  const int steps = 40;
  const double h = 2.0 / steps;
  int changes = 0;
  double worst = 0.0;
  for (int i = 0; i < steps; ++i) {
    double a = i * h, b = a + h;
    auto [na, pa, va] = signature(a);
    auto [nb, pb, vb] = signature(b);
    if (na == nb && pa == pb) continue;
    ++changes;
    for (int it = 0; it < 40; ++it) {
      const double mid = 0.5 * (a + b);
      auto [nm, pm, vm] = signature(mid);
      if (nm == na && pm == pa) a = mid, va = vm;
      else b = mid, vb = vm, nb = nm, pb = pm;
    }
    const double jump = std::abs(vb - va) / std::max(1.0, std::abs(va));
    MESSAGE(what, ": change at psi ", a, ": near ", na, " -> ", nb, ", pruned ", pa, " -> ", pb, ", relative jump ", jump);
    worst = std::max(worst, jump);
  }
  CHECK(changes >= 2);
  CHECK(worst <= 1e-12);  // measured 2.1e-14 under none and under cubic on gcc and CUDA
}

TEST_CASE("kinked criterion: the orthant limit, continuity across the near set, a held kinked coordinate") {
  gradient_model gm(11);
  const std::vector<double> u = {std::log(0.5), 1.0};
  const auto lasso = univariate_prior(ld::laplace1_distrib{}, 1, 4, 1, {-1}, {1.0 / 25.0});
  criterion c(gm.model, {lasso, ridge_on_c1()}, one_scale(), {0}, {}, gm.x0, tight());
  c.set_kink_integral(le::marginal_kink_integral::orthant_sum);  // the exact route, whatever K
  const double v3 = c.value(outer(u));
  const long k = c.counts().kink_coordinates_near;
  REQUIRE(k >= 1);
  REQUIRE(std::isfinite(v3));
  // a limit below k: +inf and one count; back at the default, the same value
  c.set_kink_orthant_limit(static_cast<int>(k) - 1);
  CHECK(c.value(outer(u)) == std::numeric_limits<double>::infinity());
  CHECK(c.counts().kink_limit_exceeded == 1);
  c.set_kink_orthant_limit(static_cast<int>(k));
  CHECK(std::abs(c.value(outer(u)) - v3) <= 1e-12 * std::abs(v3));  // measured 1.6e-16: the fit starts from its own end
  c.set_kink_correction(le::marginal_kink_correction::none);  // the scan under cubic is in the slow suite
  check_continuity("none", c, u);
  // a held coordinate under a kink: the composite inner fit refuses it
  const auto msg = refusal([&] { criterion h2(gm.model, {lasso, ridge_on_c1()}, one_scale(), {0, 1}, {}, gm.x0); });
  MESSAGE("held kinked coordinate: ", msg);
  CHECK(!msg.empty());
}

TEST_CASE("kinked criterion: continuity across the near set with the cubic correction" * doctest::test_suite("slow")) {
  gradient_model gm(11);
  const std::vector<double> u = {std::log(0.5), 1.0};
  const auto lasso = univariate_prior(ld::laplace1_distrib{}, 1, 4, 1, {-1}, {1.0 / 25.0});
  criterion c(gm.model, {lasso, ridge_on_c1()}, one_scale(), {0}, {}, gm.x0, tight());
  c.set_kink_integral(le::marginal_kink_integral::orthant_sum);  // the exact route, whatever K
  check_continuity("cubic", c, u);
}

TEST_CASE("kinked criterion: four coordinates near their kinks, the limit raised to 4" * doctest::test_suite("slow")) {
  gradient_model gm(11);
  const std::vector<double> u = {std::log(0.5), 1.0};
  long near = 0;
  {
    // a lasso on b2 .. b6, four of them zero in the data: k = 4, b4 pruned
    const auto lasso = univariate_prior(ld::laplace1_distrib{}, 2, 5, 1, {-1}, {1.0 / 25.0});
    criterion c(gm.model, {lasso, ridge_on_c1()}, one_scale(), {0}, {}, gm.x0, tight());
    c.set_kink_integral(le::marginal_kink_integral::orthant_sum);  // the exact route, whatever K
    c.set_kink_orthant_limit(4);
    CHECK(gradient_error("k = 4", c, u, near) <= 2e-8);  // measured up to 5.2e-9 on gcc, 3.6e-9 on CUDA (with C3)
    CHECK(near == 4);
    c.set_kink_correction(le::marginal_kink_correction::none);
    auto zeros_2_to_6 = [](const std::vector<double>& x) {
      int z = 0;
      for (int j = 2; j <= 6; ++j) z += x[j] == 0.0;
      return z;
    };
    c.set_kink_correction(le::marginal_kink_correction::cubic);
    {
      const double e = hessian_error("k = 4, cubic", c, u, zeros_2_to_6);
      MESSAGE("k = 4, cubic: Hessian error ", e);
      CHECK(e <= 2.5e-9);  // measured 7.1e-10 (gcc)
    }
    c.set_kink_correction(le::marginal_kink_correction::none);
    CHECK(hessian_error("k = 4", c, u, zeros_2_to_6) <= 2.5e-9);  // measured 7.6e-10 (gcc), 1.6e-9 (CUDA)
  }
  {
    // at rate 200 all five sit at their kink: k = 5 is above every admitted limit, +inf and one count
    const auto lasso = univariate_prior(ld::laplace1_distrib{}, 2, 5, 1, {-1}, {1.0 / 200.0});
    criterion c(gm.model, {lasso, ridge_on_c1()}, one_scale(), {0}, {}, gm.x0, tight());
    c.set_kink_integral(le::marginal_kink_integral::orthant_sum);  // the exact route, whatever K
    c.set_kink_orthant_limit(4);
    CHECK(c.value(outer(u)) == std::numeric_limits<double>::infinity());
    CHECK(c.counts().kink_limit_exceeded == 1);
  }
}

}  // namespace kinked_criterion_test
