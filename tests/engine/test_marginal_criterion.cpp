// The Laplace marginal criterion of the engine (engine/marginal_criterion.hpp)
// on the models of engine_models.hpp, away from its optimum:
//   - its exact gradient against central differences of its value, and its
//     exact Hessian against central differences of the exact gradient, over
//     hyperparameters of penalties (through their bijectors) and coordinates
//     estimated on the criterion (each evaluation runs a tight inner fit from
//     the inner minimum at the centre);
//   - so the passes of order three and four (engine/outer_rows.hpp) and the
//     chain rule to order four through a link, a logistic curve fed by a
//     link and a distrib of three parameters are checked through it;
//   - and the penalties' own share: priors that are not Gaussian (Student t,
//     pseudo-Huber), whose third and fourth derivatives in beta and mixed
//     derivatives in (beta, theta) enter, a hyperparameter shared by two
//     penalties, a covariance over the effects of two predictors, and the
//     covariance and precision forms of one prior;
//   - on every model of check_criterion, the selected inverse (latent_inverse_route::selected)
//     against the dense one, and the automatic route (selected for the gradient and the
//     Hessian, reported as such): the same value, gradient and Hessian up to rounding;
//   - the criterion with the expected information in its determinant
//     (marginal_determinant_information::expected) through the same checks, and its refusal:
//     an expected information that is not positive definite or not finite gives +inf, counted.
// Host code: the kernels are launched by the library's functions.

#include <doctest/doctest.h>

#include <laplace/bijector/log_cholesky.hpp>
#include <laplace/distrib/pseudohuber.hpp>
#include <laplace/engine/marginal_criterion.hpp>
#include <laplace/pdmat/unstructured.hpp>

#include "engine_models.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <vector>

namespace {

namespace le = laplace::engine;
namespace lo = laplace::optimizers;
namespace ld = laplace::distrib;
namespace lp = laplace::pdmat;
namespace lpen = laplace::penalty;
using namespace engine_test;

lo::newton_optimizer<> tight() {
  lo::newton_optimizer<> nt;
  nt.stop_rule.tolerance = 1e-15;
  return nt;
}

lo::optimizer_vector vec(const std::vector<double>& v) {
  lo::optimizer_vector x("u", v.size());
  for (std::size_t j = 0; j < v.size(); ++j) x(j) = v[j];
  return x;
}

le::penalty_hyperparameter log_scale() { return {log_link()}; }
le::penalty_hyperparameter free_scale() { return {}; }

struct criterion_check {
  double grad_err = 0.0, grad_scale = 0.0, hess_err = 0.0, hess_scale = 0.0, value = 0.0;
  double route_value_err = 0.0, route_grad_err = 0.0, route_hess_err = 0.0;  // selected against dense
  std::vector<double> gradient;
};

criterion_check check_criterion(const le::row_model_spec& s, int P, const std::vector<le::penalty_term>& pen,
                                const std::vector<le::penalty_hyperparameter>& hyper, std::vector<int> psi,
                                std::vector<double> x0, const std::vector<double>& u0, double h,
                                le::marginal_determinant_information info = le::marginal_determinant_information::observed) {
  const auto m = le::build_row_model(s, P, 7);
  le::laplace_marginal_criterion<engine_distribs> crit(m, pen, hyper, psi, {}, x0, tight());
  crit.set_determinant_information(info);
  crit.set_latent_inverse_route(le::latent_inverse_route::dense);  // the reference of the routes below
  const int A = crit.n_outer();
  REQUIRE(A == static_cast<int>(u0.size()));
  lo::optimizer_vector g("g", A);
  lo::dense_curvature_matrix H("H", A, A);
  criterion_check c;
  c.value = crit.value_gradient_curvature(vec(u0), g, H);
  REQUIRE(std::isfinite(c.value));
  std::vector<double> g0(g.data(), g.data() + A), H0(A * A);
  c.gradient = g0;
  for (int a = 0; a < A; ++a)
    for (int b = 0; b < A; ++b) H0[a + A * b] = H(a, b);
  const std::vector<double> xhat0 = crit.inner_point();
  // the other routes: the same inner fits, so the derivatives differ by rounding only. Selected once with
  // the Hessian (its traces from the derivative of the selected inverse) and once with the gradient only; automatic (the
  // default) with the gradient, then the Hessian
  {
    le::laplace_marginal_criterion<engine_distribs> cs(m, pen, hyper, psi, {}, x0, tight()),
        cg(m, pen, hyper, psi, {}, x0, tight());
    cs.set_latent_inverse_route(le::latent_inverse_route::selected);
    cg.set_latent_inverse_route(le::latent_inverse_route::selected);
    cs.set_determinant_information(info);
    cg.set_determinant_information(info);
    lo::dense_curvature_matrix Hs("Hs", A, A);
    const double vs = cs.value_gradient_curvature(vec(u0), g, Hs);
    CHECK(crit.counts().latent_inverse_used == le::latent_inverse_route::dense);
    CHECK(cs.counts().latent_inverse_used == le::latent_inverse_route::selected);
    // the selected Hessian's traces from the derivative of the selected inverse, never the dense fallback
    CHECK(cs.counts().dense_trace_evaluations == 0);
    CHECK(crit.counts().dense_trace_evaluations == 1);
    c.route_value_err = std::abs(vs - c.value);
    for (int a = 0; a < A; ++a) {
      c.route_grad_err = std::max(c.route_grad_err, std::abs(g(a) - g0[a]));
      for (int b = 0; b < A; ++b) c.route_hess_err = std::max(c.route_hess_err, std::abs(Hs(a, b) - H0[a + A * b]));
    }
    (void)cg.value_gradient(vec(u0), g);
    CHECK(cg.counts().latent_inverse_used == le::latent_inverse_route::selected);
    for (int a = 0; a < A; ++a) c.route_grad_err = std::max(c.route_grad_err, std::abs(g(a) - g0[a]));
    // automatic (the default): selected for a gradient, then for the Hessian at the same point
    le::laplace_marginal_criterion<engine_distribs> ca(m, pen, hyper, psi, {}, x0, tight());
    ca.set_determinant_information(info);
    (void)ca.value_gradient(vec(u0), g);
    CHECK(ca.counts().latent_inverse_used == le::latent_inverse_route::selected);
    for (int a = 0; a < A; ++a) c.route_grad_err = std::max(c.route_grad_err, std::abs(g(a) - g0[a]));
    const double va = ca.value_gradient_curvature(vec(u0), g, Hs);
    CHECK(ca.counts().latent_inverse_used == le::latent_inverse_route::selected);
    CHECK(ca.counts().dense_trace_evaluations == 0);
    c.route_value_err = std::max(c.route_value_err, std::abs(va - c.value));
    for (int a = 0; a < A; ++a) {
      c.route_grad_err = std::max(c.route_grad_err, std::abs(g(a) - g0[a]));
      for (int b = 0; b < A; ++b) c.route_hess_err = std::max(c.route_hess_err, std::abs(Hs(a, b) - H0[a + A * b]));
    }
  }
  // central differences at steps h and h / 2, extrapolated (Richardson): error O(h^4)
  for (int a = 0; a < A; ++a) {
    double dv[2];
    std::vector<double> dg[2];
    for (int k = 0; k < 2; ++k) {
      const double hk = k == 0 ? h : 0.5 * h;
      std::vector<double> up = u0, um = u0;
      up[a] += hk, um[a] -= hk;
      // every evaluation starts its inner fit at the inner minimum of u0: from the last point, the
      // inner residual (about the square of the distance) is not a smooth function of u
      le::laplace_marginal_criterion<engine_distribs> cp(m, pen, hyper, psi, {}, xhat0, tight()),
          cm(m, pen, hyper, psi, {}, xhat0, tight());
      cp.set_determinant_information(info);
      cm.set_determinant_information(info);
      const double vp = cp.value_gradient(vec(up), g);
      std::vector<double> gp(g.data(), g.data() + A);
      const double vm = cm.value_gradient(vec(um), g);
      dv[k] = (vp - vm) / (2.0 * hk);
      dg[k].resize(A);
      for (int b = 0; b < A; ++b) dg[k][b] = (gp[b] - g(b)) / (2.0 * hk);
    }
    c.grad_err = std::max(c.grad_err, std::abs((4.0 * dv[1] - dv[0]) / 3.0 - g0[a]));
    c.grad_scale = std::max(c.grad_scale, std::abs(g0[a]));
    for (int b = 0; b < A; ++b) {
      c.hess_err = std::max(c.hess_err, std::abs((4.0 * dg[1][b] - dg[0][b]) / 3.0 - H0[b + A * a]));
      c.hess_scale = std::max(c.hess_scale, std::abs(H0[b + A * a]));
    }
  }
  MESSAGE("V ", c.value, ": gradient error ", c.grad_err, " of ", c.grad_scale, ", Hessian error ", c.hess_err, " of ",
          c.hess_scale, "; selected route against dense: value ", c.route_value_err, ", gradient ", c.route_grad_err,
          ", Hessian ", c.route_hess_err);
  return c;
}

void check_bounds(const criterion_check& c) {
  CHECK(c.grad_err <= 1e-8 * (1.0 + c.grad_scale));
  CHECK(c.hess_err <= 1e-8 * (1.0 + c.hess_scale));
  CHECK(c.route_value_err <= 1e-12 * (1.0 + std::abs(c.value)));
  CHECK(c.route_grad_err <= 1e-10 * (1.0 + c.grad_scale));
  CHECK(c.route_hess_err <= 1e-10 * (1.0 + c.hess_scale));
}

}  // namespace

TEST_CASE("engine marginal criterion: Gaussian with a group prior, log tau and the scale's coefficients") {
  const auto s = gauss_spec(400, 10, 31);
  const std::vector<double> x0(s.n_global + s.n_groups, 0.0);
  check_bounds(check_criterion(s, 2, {group_gaussian_prior(s, 0, 0, 1.0)}, {log_scale()}, {2, 3}, x0, {-0.5, -0.2, 0.6}, 1e-3));
}

#ifdef LAPLACE_TEST_HAS_FORMULA
TEST_CASE("engine marginal criterion: gamma with a logistic curve fed by a link, log tau and log phi") {
  const auto s = gamma_spec(400, 10, 32);
  std::vector<double> x0(s.n_global + s.n_groups, 0.0);
  x0[0] = 2.7, x0[1] = 4.6, x0[2] = std::log(1.2);
  check_bounds(check_criterion(s, 2, {group_gaussian_prior(s, 0, 0, 1.0)}, {log_scale()}, {3}, x0, {-1.0, -1.8}, 1e-3));
}
#endif

TEST_CASE("engine marginal criterion: Student t, separable, log nu on the criterion") {
  const auto s = student_spec(300, 33);
  std::vector<double> x0 = {0.9, 0.4, -0.2, 0.6, 0.0};
  check_bounds(check_criterion(s, 3, {}, {}, {4}, x0, {std::log(4.0)}, 1e-3));
}

// Priors that are not Gaussian on the group effects: their derivatives of order three and four in
// the effects enter tau, dH and Q, and the mixed ones in (effect, theta) enter s, E and tau^(a).
TEST_CASE("engine marginal criterion: a Student t prior on the group effects, log sigma and log nu") {
  const auto s = gauss_spec(400, 10, 34);
  const std::vector<double> x0(s.n_global + s.n_groups, 0.0);
  const auto pen = univariate_prior(ld::student_t1_distrib{}, s.n_global, s.n_groups, 1, {0, 1}, {1.0, 4.0});
  check_bounds(check_criterion(s, 2, {pen}, {log_scale(), log_scale()}, {2}, x0, {std::log(0.4), std::log(3.0), -0.2}, 1e-3));
}

TEST_CASE("engine marginal criterion: a pseudo-Huber prior on the group effects, log sigma and log nu") {
  const auto s = gauss_spec(400, 10, 35);
  const std::vector<double> x0(s.n_global + s.n_groups, 0.0);
  const auto pen = univariate_prior(ld::pseudohuber_distrib{}, s.n_global, s.n_groups, 1, {0, 1}, {1.0, 1.0});
  check_bounds(check_criterion(s, 2, {pen}, {log_scale(), log_scale()}, {}, x0, {std::log(0.5), std::log(0.7)}, 1e-3));
}

// One hyperparameter read by two penalties: the intercepts of mu and of log sigma share tau.
TEST_CASE("engine marginal criterion: a hyperparameter shared by two penalties") {
  const auto s = gauss2_spec(500, 12, 36);
  const std::vector<double> x0(s.n_global + 2 * s.n_groups, 0.0);
  const std::vector<le::penalty_term> pen = {group_gaussian_prior(s, 0, 0, 1.0), group_gaussian_prior(s, 1, 0, 1.0)};
  check_bounds(check_criterion(s, 2, pen, {log_scale()}, {2}, x0, {std::log(0.3), -0.2}, 1e-3));
}

// A covariance label: (u_g, v_g), the group effects of two predictors, ~ N(0, Sigma), Sigma unstructured
// through its log-Cholesky parameters (three outer coordinates on the free scale).
TEST_CASE("engine marginal criterion: a covariance over the effects of two predictors") {
  const auto s = gauss2_spec(500, 12, 37);
  const std::vector<double> x0(s.n_global + 2 * s.n_groups, 0.0);
  using chol = lp::unstructured_pdmat<laplace::bijector::log_cholesky_bijector>;
  chol S;
  S.dim = 2, S.b = laplace::bijector::log_cholesky_bijector{2};
  using mvg = ld::mvgaussian1_distrib<chol>;
  std::vector<std::vector<int>> reps;
  for (int g = 0; g < s.n_groups; ++g) reps.push_back({s.n_global + 2 * g, s.n_global + 2 * g + 1});
  const auto pen = le::make_penalty_term(lpen::distrib_penalty<mvg>{mvg(S)}, reps, {0, 1, 2});
  check_bounds(check_criterion(s, 2, {pen}, {free_scale(), free_scale(), free_scale()}, {}, x0, {-0.7, 0.1, -1.5}, 1e-3));
}

// Two crossed groupings: the effects of grouping A (u_g, v_g) and of grouping B (a_h) share units, so
// the information holds a block for every pair (g, h) met, outside the arrowhead; the passes of order
// three and four and the inner pattern run on that layout. Priors N(0, tau_u^2), N(0, tau_v^2) and
// N(0, tau_a^2), three hyperparameters, and the coefficient c0 on the criterion.
TEST_CASE("engine marginal criterion: two crossed groupings") {
  const auto s = crossed_spec(600, 8, 6, 39);
  const int G = s.n_groups, H = s.crossed[0].n_groups;
  const std::vector<double> x0(s.n_global + 2 * G + H, 0.0);
  const int a0 = s.n_global + 2 * G;
  const std::vector<le::penalty_term> pen = {
      univariate_prior(ld::gaussian1_distrib{}, s.n_global, G, 2, {0}, {1.0}),
      univariate_prior(ld::gaussian1_distrib{}, s.n_global + 1, G, 2, {1}, {1.0}),
      univariate_prior(ld::gaussian1_distrib{}, a0, H, 1, {2}, {1.0})};
  check_bounds(check_criterion(s, 2, pen, {log_scale(), log_scale(), log_scale()}, {2}, x0,
                               {std::log(0.5), std::log(0.25), std::log(0.4), -0.2}, 1e-3));
}

// The covariance form (mvgaussian1, Sigma = e^(2 theta) I) and the precision form (mvgaussian2,
// Q = e^(2 theta) I) of one prior: the same criterion at opposite theta.
TEST_CASE("engine marginal criterion: covariance and precision forms of a group prior") {
  const auto s = gauss_spec(400, 10, 38);
  const std::vector<double> x0(s.n_global + s.n_groups, 0.0);
  lp::scaled_identity_pdmat I;
  I.dim = 1;
  std::vector<std::vector<int>> reps;
  for (int g = 0; g < s.n_groups; ++g) reps.push_back({s.n_global + g});
  using mv1 = ld::mvgaussian1_distrib<lp::scaled_identity_pdmat>;
  using mv2 = ld::mvgaussian2_distrib<lp::scaled_identity_pdmat>;
  const auto p1 = le::make_penalty_term(lpen::distrib_penalty<mv1>{mv1(I)}, reps, {0});
  const auto p2 = le::make_penalty_term(lpen::distrib_penalty<mv2>{mv2(I)}, reps, {0});
  const auto c1 = check_criterion(s, 2, {p1}, {free_scale()}, {2}, x0, {-0.6, -0.2}, 1e-3);
  const auto c2 = check_criterion(s, 2, {p2}, {free_scale()}, {2}, x0, {0.6, -0.2}, 1e-3);
  check_bounds(c1);
  check_bounds(c2);
  CHECK(std::abs(c1.value - c2.value) <= 1e-10 * std::abs(c1.value));
  CHECK(std::abs(c1.gradient[0] + c2.gradient[0]) <= 1e-8 * (1.0 + std::abs(c1.gradient[0])));
  CHECK(std::abs(c1.gradient[1] - c2.gradient[1]) <= 1e-8 * (1.0 + std::abs(c1.gradient[1])));
}

namespace {

struct reml_reference {
  std::vector<double> u;  // the prototype's optimum, in the engine's outer vector
  double criterion;       // the prototype's REML criterion there, maximized
  double constant;        // what the prototype leaves out: the engine's V is constant - criterion
};

// the criterion at the prototype's optimum, then a complete fit from a start against that optimum
void check_reml_fit(const engine_test::prototype_fit& pf, const std::vector<le::penalty_hyperparameter>& hyper, int P,
                    const reml_reference& ref, const std::vector<double>& u0) {
  const auto m = le::build_row_model(pf.spec, P);
  const int A = static_cast<int>(ref.u.size());
  const double V_ref = ref.constant - ref.criterion;
  {
    le::laplace_marginal_criterion<engine_distribs> crit(m, pf.penalties, hyper, pf.held, {}, pf.x0, tight());
    lo::optimizer_vector g("g", A);
    const double V = crit.value_gradient(vec(ref.u), g);
    double gmax = 0.0;
    for (int a = 0; a < A; ++a) gmax = std::max(gmax, std::abs(g(a)));
    MESSAGE("at the prototype's optimum: V - V_ref ", V - V_ref, ", max |gradient| ", gmax);
    CHECK(std::abs(V - V_ref) <= 1e-10 * std::abs(V_ref));
    CHECK(gmax <= 1e-5);
  }
  le::laplace_marginal_criterion<engine_distribs> crit(m, pf.penalties, hyper, pf.held, {}, pf.x0, tight());
  lo::newton_optimizer<> outer;
  outer.stop_rule.tolerance = 1e-12;
  const auto r = le::fit_marginal(crit, vec(u0), outer);
  REQUIRE(lo::optimizer_succeeded(r.optimizer.status));
  double du = 0.0;
  for (int a = 0; a < A; ++a) du = std::max(du, std::abs(r.optimizer.point(a) - ref.u[a]));
  MESSAGE("complete fit: V - V_ref ", r.optimizer.value - V_ref, " in ", r.optimizer.iterations,
          " outer iterations, ", r.counts.inner_fits, " inner fits, max |u - u_ref| ", du);
  CHECK(r.optimizer.value <= V_ref + 1e-10 * std::abs(V_ref));
  CHECK(du <= 1e-5);
}

}  // namespace

// The Gaussian model of prototipi/kokkos_fit/lk.cpp (kokkos_fit_model in engine_models.hpp) on its first
// 2000 rows; the reference is lk.cpp's REML fit (outer vector log tau, log lambda, the two coefficients
// of log sigma). The constant: lk.cpp's log-density leaves out -log(2 pi) / 2 per row (2000 rows); its
// criterion leaves out the normalizing constants of the priors, (G + 8)/2 log(2 pi) (8 the rank of the
// smooth's penalty: with the last column dropped, a straight line is the one direction it leaves
// unpenalized), and the engine's V has -(q/2) log(2 pi) with q = 11 + G integrated coordinates.
TEST_CASE("engine marginal criterion: the Gaussian model of the kokkos_fit prototype, against its REML fit") {
  auto pf = kokkos_fit_model(LAPLACE_REFERENCE_DIR "/../engine/kokkos_fit_2000.csv", 0.0, 0.0, 0.0, 0.0);
  pf.penalties[0].theta_source = {0}, pf.penalties[1].theta_source = {1};
  const double l2pi = std::log(2.0 * std::numbers::pi);
  const reml_reference ref{{-0.91756492601312334, -4.8811529834528038, -0.98602388660648632, 0.27445795123482364},
                           883.02825304724297, 1000.0 * l2pi - 1.5 * l2pi};
  check_reml_fit(pf, {log_scale(), free_scale()}, 2, ref, {0.0, 0.0, 0.0, 0.0});
}

#ifdef LAPLACE_TEST_HAS_FORMULA
// Model C of prototipi/node_dispatch/hy4_main.cpp (lk3_gamma_model): the reference is its REML fit by the
// engine of lk3.cpp (outer vector log tau and the coefficient of log phi), whose outer gradient there is
// 2e-6 and 4e-6; the start is that fit's, log tau = log 15, c0 = -2. The constant: the prior's
// normalizing constant G/2 log(2 pi), which lk3.cpp leaves out, against -(q/2) log(2 pi), q = 3 + G.
TEST_CASE("engine marginal criterion: the gamma model with a logistic curve of the lk3 prototype, against its REML fit") {
  auto pf = lk3_gamma_model(LAPLACE_REFERENCE_DIR "/../engine/lk3_gamma_2000.csv", 0.0, -2.0);
  pf.penalties[0].theta_source = {0};
  const reml_reference ref{{3.6755854596987816, -2.947691401829033}, -9180.7283168838385,
                           -1.5 * std::log(2.0 * std::numbers::pi)};
  check_reml_fit(pf, {log_scale()}, 2, ref, {std::log(15.0), -2.0});
}

// An inner fit that ends stalled is a failure of the criterion: V = +inf, counted in inner_failures and in
// inner_stalls, its status in last_inner_failure. The stall is made by an inner Newton that cannot certify
// any point (tolerance 0, no rule at the resolution of f in its stop rule nor at a stall) on the
// gamma model with a logistic curve, whose objective is not quadratic: it runs until its step falls below
// the rounding of x. With the tests' inner options the same point is finite.
TEST_CASE("engine marginal criterion: an inner fit that stalled makes the criterion +inf") {
  const auto s = gamma_spec(400, 10, 32);
  const auto m = le::build_row_model(s, 2);
  const std::vector<le::penalty_term> pen = {group_gaussian_prior(s, 0, 0, 1.0)};
  std::vector<double> x0(s.n_global + s.n_groups, 0.0);
  x0[0] = 2.7, x0[1] = 4.6, x0[2] = std::log(1.2);
  lo::newton_optimizer<> uncertified;
  uncertified.stop_rule.tolerance = 0.0;
  uncertified.stop_rule.resolution_multiple = 0.0;
  uncertified.stall_resolution_multiple = 0.0;
  le::laplace_marginal_criterion<engine_distribs> crit(m, pen, {log_scale()}, {3}, {}, x0, uncertified);
  const double v = crit.value(vec({-1.0, -1.8}));
  const auto& c = crit.counts();
  MESSAGE("uncertified inner fit: V ", v, ", inner failures ", c.inner_failures, ", stalls ", c.inner_stalls,
          ", last status ", static_cast<int>(c.last_inner_failure));
  REQUIRE(c.inner_stalls == 1);
  CHECK(v == std::numeric_limits<double>::infinity());
  CHECK(c.inner_failures == 1);
  CHECK(c.last_inner_failure == lo::optimizer_status::stalled);
  le::laplace_marginal_criterion<engine_distribs> ok(m, pen, {log_scale()}, {3}, {}, x0, tight());
  CHECK(std::isfinite(ok.value(vec({-1.0, -1.8}))));
  CHECK(ok.counts().inner_stalls == 0);
  CHECK(ok.counts().inner_failures == 0);
}
#endif

// beta_regularity read by the engine: the Gaussian group prior of gauss_spec declared C^r in beta for r = 1, 2, 3
// (its derivatives are those of the smooth law, only the declaration changes). Each phase asks one order of every
// penalty: the inner Newton and the criterion's value 2, its gradient 3, its Hessian 4. A level below the
// declared regularity gives the numbers of the smooth prior bit for bit; a level above it is refused, naming the
// order, and so is the evaluator asked for an order above it. Below 2 the penalty is refused by the smooth inner
// objective and goes to the non-smooth part of the composite one (which refuses it without a proximal operator).
namespace regularity_test {
using uam = ld::univariate_as_multivariate<ld::gaussian1_distrib>;
template <int R>
struct capped_prior : lpen::distrib_penalty<uam> {
  using lpen::distrib_penalty<uam>::distrib_penalty;
  static constexpr int beta_regularity = R;
};
template <int R>
le::penalty_term capped_group_prior(const le::row_model_spec& s, double tau) {
  std::vector<std::vector<int>> reps;
  for (int g = 0; g < s.n_groups; ++g) reps.push_back({s.n_global + g * s.group_width});
  return le::make_penalty_term(capped_prior<R>(uam(ld::gaussian1_distrib{})), reps, {0}, {tau});
}
}  // namespace regularity_test

TEST_CASE("engine marginal criterion: each level asks its order in beta of the penalties' beta_regularity") {
  using namespace regularity_test;
  const auto s = gauss_spec(400, 10, 31);
  const auto m = le::build_row_model(s, 2);
  const std::vector<double> x0(s.n_global + s.n_groups, 0.0);
  const auto u = vec({-0.5});
  le::laplace_marginal_criterion<engine_distribs> smooth(m, {group_gaussian_prior(s, 0, 0, 1.0)}, {log_scale()}, {}, {}, x0, tight());
  le::laplace_marginal_criterion<engine_distribs> c3(m, {capped_group_prior<3>(s, 1.0)}, {log_scale()}, {}, {}, x0, tight());
  le::laplace_marginal_criterion<engine_distribs> c2(m, {capped_group_prior<2>(s, 1.0)}, {log_scale()}, {}, {}, x0, tight());
  lo::optimizer_vector g("g", 1), g3("g3", 1);
  lo::dense_curvature_matrix H("H", 1, 1);
  const double v = smooth.value_gradient(u, g);
  CHECK(std::isfinite(v));
  CHECK(c2.value(u) == v);
  CHECK(c3.value_gradient(u, g3) == v);
  CHECK(g3(0) == g(0));
  CHECK_THROWS_WITH_AS(c2.value_gradient(u, g3), doctest::Contains("asks order 3 in beta"), std::invalid_argument);
  CHECK_THROWS_WITH_AS(c3.value_gradient_curvature(u, g3, H), doctest::Contains("asks order 4 in beta"), std::invalid_argument);
  CHECK(std::isfinite(smooth.value_gradient_curvature(u, g, H)));
  CHECK_THROWS_WITH_AS(le::laplace_marginal_criterion<engine_distribs>(m, {capped_group_prior<1>(s, 1.0)}, {log_scale()}, {}, {}, x0),
                       doctest::Contains("beta_regularity 1"), std::invalid_argument);
  CHECK_THROWS_WITH_AS((le::row_model_objective<engine_distribs, lo::dense_curvature_matrix>(m, {capped_group_prior<1>(s, 1.0)}, {1.0})),
                       doctest::Contains("asks order 2 in beta"), std::invalid_argument);
  // the composite objective splits by regularity: the C^1 prior (a Gaussian, so with a proximal operator) goes
  // to the non-smooth part, the C^2 one to the smooth part
  using composite = le::row_model_composite_objective<engine_distribs, lo::dense_curvature_matrix>;
  const composite c1obj(m, {capped_group_prior<1>(s, 1.0)}, {1.0}), c2obj(m, {capped_group_prior<2>(s, 1.0)}, {1.0});
  CHECK(c1obj.kinked().terms().size() == 1);
  CHECK(c1obj.smooth().penalties().terms().empty());
  CHECK(c2obj.kinked().terms().empty());
  CHECK(c2obj.smooth().penalties().terms().size() == 1);
  // the evaluator itself: order 2 of a C^2 prior answers, order 3 is refused
  const auto e = capped_group_prior<2>(s, 1.0).penalty->clone();
  const double tau = 1.0, b = 0.3;
  e->set_theta(&tau);
  std::vector<double> out(e->tensor_size(3), 0.0);
  CHECK_NOTHROW(e->derivative(2, 0, nullptr, &b, out.data()));
  CHECK_THROWS_WITH_AS(e->derivative(3, 0, nullptr, &b, out.data()), doctest::Contains("3 > 2"), std::invalid_argument);
}

// The expected information in the determinant (marginal_determinant_information::expected): the gradient and
// Hessian of V_E against central differences of its value and gradient, on the dense, selected and automatic
// routes, over a Gaussian with a group prior and the scale's coefficients, a gamma whose mean is a logistic
// curve fed by a link (the nodes to order three in the expected pass), and a Student t of three parameters with
// log nu on the criterion.
TEST_CASE("engine marginal criterion: the expected information in the determinant, against differences") {
  const auto ex = le::marginal_determinant_information::expected;
  {
    const auto s = gauss_spec(400, 10, 31);
    const std::vector<double> x0(s.n_global + s.n_groups, 0.0);
    const auto co = check_criterion(s, 2, {group_gaussian_prior(s, 0, 0, 1.0)}, {log_scale()}, {2, 3}, x0, {-0.5, -0.2, 0.6}, 1e-3);
    const auto ce =
        check_criterion(s, 2, {group_gaussian_prior(s, 0, 0, 1.0)}, {log_scale()}, {2, 3}, x0, {-0.5, -0.2, 0.6}, 1e-3, ex);
    check_bounds(ce);
    MESSAGE("Gaussian: V ", co.value, " observed, ", ce.value, " expected");
    // the latent block is the mean's, on the identity link, where the observed information of a unit is its
    // expected one: V_E = V, computed by the other formulas
    CHECK(std::abs(ce.value - co.value) <= 1e-12 * std::abs(co.value));
  }
#ifdef LAPLACE_TEST_HAS_FORMULA
  {
    const auto s = gamma_spec(400, 10, 32);
    std::vector<double> x0(s.n_global + s.n_groups, 0.0);
    x0[0] = 2.7, x0[1] = 4.6, x0[2] = std::log(1.2);
    check_bounds(check_criterion(s, 2, {group_gaussian_prior(s, 0, 0, 1.0)}, {log_scale()}, {3}, x0, {-1.0, -1.8}, 1e-3, ex));
  }
#endif
  {
    const auto s = student_spec(300, 33);
    std::vector<double> x0 = {0.9, 0.4, -0.2, 0.6, 0.0};
    check_bounds(check_criterion(s, 3, {}, {}, {4}, x0, {std::log(4.0)}, 1e-3, ex));
  }
}

namespace expected_test {

// gaussian1 whose expected information (and its derivatives) is multiplied by a factor of the instance: -1
// makes I_E negative definite in the global block, NaN makes it not finite; the log-density is gaussian1's
struct scaled_info_gaussian : ld::gaussian1_distrib {
  double factor = 1.0;
  LAPLACE_HD scaled_info_gaussian at_unit(const double* th, const double*) const {
    scaled_info_gaussian d = *this;
    d.mu = th[0], d.sigma = th[1];
    return d;
  }
  std::array<double, 2> param_values() const { return {mu, sigma}; }
  LAPLACE_HD ld::sym_tensor<2, 2> expected_info() const {
    auto I = ld::gaussian1_distrib::expected_info();
    for (int k = 0; k < ld::sym_tensor<2, 2>::size; ++k) I[k] *= factor;
    return I;
  }
  LAPLACE_HD ld::expected_info_tensor<2, 1> expected_info_d1() const {
    auto I = ld::gaussian1_distrib::expected_info_d1();
    for (int p = 0; p < 3; ++p)
      for (int k = 0; k < ld::sym_tensor<2, 1>::size; ++k) I.pair[p][k] *= factor;
    return I;
  }
  LAPLACE_HD ld::expected_info_tensor<2, 2> expected_info_d2() const {
    auto I = ld::gaussian1_distrib::expected_info_d2();
    for (int p = 0; p < 3; ++p)
      for (int k = 0; k < ld::sym_tensor<2, 2>::size; ++k) I.pair[p][k] *= factor;
    return I;
  }
};
using scaled_list = le::distrib_list<scaled_info_gaussian>;

}  // namespace expected_test

// Where I_E is not positive definite or not finite the criterion is +inf and the point is counted in
// expected_not_positive_definite (not in not_positive_definite); with the factor 1 the law is gaussian1 and
// the criterion equals the engine's own under expected, within rounding: the engine's law runs a small model on one
// thread, this one on all of them, and the sums take another order. Setting the information again drops the
// cached evaluation; the default (observed) is unchanged by the law's factor.
TEST_CASE("engine marginal criterion: an expected information not positive definite or not finite gives +inf, counted") {
  using namespace expected_test;
  const auto ex = le::marginal_determinant_information::expected;
  auto s = gauss_spec(400, 10, 31);
  const std::vector<double> x0(s.n_global + s.n_groups, 0.0);
  const auto u = vec({-0.5});
  const std::vector<le::penalty_term> pen = {group_gaussian_prior(s, 0, 0, 1.0)};
  const auto m0 = le::build_row_model(s, 2);
  le::laplace_marginal_criterion<engine_distribs> ref(m0, pen, {log_scale()}, {}, {}, x0, tight());
  const double v_obs = ref.value(u);
  ref.set_determinant_information(ex);
  const double v_exp = ref.value(u);
  CHECK(std::isfinite(v_exp));
  CHECK(v_exp != v_obs);
  for (const double f : {1.0, -1.0, std::numeric_limits<double>::quiet_NaN()}) {
    s.distrib_instance = le::make_row_distrib_instance(scaled_info_gaussian{{0.0, 1.0}, f});
    s.distrib = 0;
    const auto m = le::build_row_model(s, 2);
    le::laplace_marginal_criterion<scaled_list> c(m, pen, {log_scale()}, {}, {}, x0, tight());
    // observed: the factor enters only through the inner Newton's fallback to the expected information on an
    // indefinite step, which moves the path and not the minimum
    CHECK(std::abs(c.value(u) - v_obs) <= (f == 1.0 ? 1e-14 : 1e-12) * std::abs(v_obs));
    c.set_determinant_information(ex);
    lo::optimizer_vector g("g", 1);
    const double v = c.value_gradient(u, g);
    MESSAGE("factor ", f, ": V ", v, ", expected not positive definite ", c.counts().expected_not_positive_definite,
            ", observed not positive definite ", c.counts().not_positive_definite);
    if (f == 1.0) {
      CHECK(std::abs(v - v_exp) <= 1e-14 * std::abs(v_exp));
      CHECK(c.counts().expected_not_positive_definite == 0);
    } else {
      CHECK(v == std::numeric_limits<double>::infinity());
      CHECK(std::isnan(g(0)));
      CHECK(c.counts().expected_not_positive_definite == 1);
    }
    CHECK(c.counts().not_positive_definite == 0);
    c.set_determinant_information(le::marginal_determinant_information::observed);
    CHECK(std::abs(c.value(u) - v_obs) <= 1e-12 * std::abs(v_obs));
  }
}

#ifdef LAPLACE_TEST_HAS_FORMULA
// A marginal fit under the expected information: the outer Newton reaches a point where the gradient of V_E
// vanishes, from the same start as the observed fit.
TEST_CASE("engine marginal criterion: a marginal fit with the expected information") {
  const auto s = gamma_spec(400, 10, 32);
  std::vector<double> x0(s.n_global + s.n_groups, 0.0);
  x0[0] = 2.7, x0[1] = 4.6, x0[2] = std::log(1.2);
  const auto m = le::build_row_model(s, 2, 7);
  const std::vector<le::penalty_term> pen = {group_gaussian_prior(s, 0, 0, 1.0)};
  lo::newton_optimizer<> outer;
  outer.stop_rule.tolerance = 1e-12;
  double tau[2];
  for (int k = 0; k < 2; ++k) {
    le::laplace_marginal_criterion<engine_distribs> crit(m, pen, {log_scale()}, {3}, {}, x0, tight());
    if (k == 1) crit.set_determinant_information(le::marginal_determinant_information::expected);
    const auto r = le::fit_marginal(crit, vec({-1.0, -1.8}), outer);
    REQUIRE(lo::optimizer_succeeded(r.optimizer.status));
    lo::optimizer_vector g("g", 2);
    (void)crit.value_gradient(r.optimizer.point, g);
    tau[k] = r.optimizer.point(0);
    MESSAGE((k == 0 ? "observed" : "expected"), ": log tau ", r.optimizer.point(0), ", log phi ", r.optimizer.point(1), " in ",
            r.optimizer.iterations, " outer iterations, gradient (", g(0), ", ", g(1), "), outer passes ",
            r.counts.outer_passes[0], " + ", r.counts.outer_passes[1], ", seconds passes ", r.counts.seconds_passes);
    CHECK(std::abs(g(0)) <= 1e-6);
    CHECK(std::abs(g(1)) <= 1e-6);
  }
  CHECK(tau[0] != tau[1]);
}
#endif
