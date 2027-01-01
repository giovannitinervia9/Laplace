// End-to-end evaluation and fitting with precise units using break-point position panels.

#include <laplace/bijector/scalar.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/mvgaussian1.hpp>
#include <laplace/engine/break_point_fit.hpp>
#include <laplace/engine/break_point_positions.hpp>
#include <laplace/engine/break_point_positions_fourth.hpp>
#include <laplace/engine/break_point_subjects.hpp>
#include <laplace/math/normal.hpp>
#include <laplace/pdmat/diagonal.hpp>
#include <laplace/penalty/distrib_penalty.hpp>

#include "break_point_panels_cases.hpp"
#include "break_point_slopes.hpp"

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

namespace {

using namespace break_point_slopes_test;

constexpr double value_bound = 3e-9;     // measured 5.4e-10
constexpr double gradient_bound = 2e-8;  // measured 4.3e-9
constexpr double fit_bound = 3e-9;       // measured 5.6e-10
constexpr double coarse_bound = 1e-3;     // measured 3.2e-4

// G subjects of 12 Gaussian units with K changes of slope whose positions alone are random.
problem precise(int seed, int G, int K, double ratio) {
  problem p;
  le::row_model_spec& s = p.spec;
  std::mt19937_64 gen(static_cast<std::uint64_t>(seed));
  const auto uniform = [&]() { return (static_cast<double>(gen() >> 11) + 0.5) * 0x1.0p-53; };
  const auto normal = [&]() { return laplace::math::Phi_inv(uniform()); };
  const double sigma = 5.0 * ratio;
  host_vector z;
  host_vector one;
  for (int g = 0; g < G; ++g) {
    double psi0 = 0.0;
    double psi1 = 0.0;
    if (K == 1) {
      psi0 = 0.5 + 0.08 * normal();
    } else {
      do {
        psi0 = 0.33 + 0.08 * normal();
        psi1 = 0.7 + 0.08 * normal();
      } while (!(psi0 < psi1));
    }
    for (int j = 1; j <= 12; ++j) {
      const double x = static_cast<double>(j) / 12.0;
      double y = 1.0 + 5.0 * std::max(x - psi0, 0.0);
      if (K == 2) {
        y += -6.0 * std::max(x - psi1, 0.0);
      }
      z.push_back(x);
      one.push_back(1.0);
      s.y.push_back(y + sigma * normal());
      s.group.push_back(g);
    }
  }
  s.n_predictors = 2;
  s.n_global = K == 2 ? 7 : 5;
  s.n_groups = G;
  s.group_width = K;
  s.design = {le::design_column(0, one, 0), le::design_column(0, z, 1), le::design_column(1, one, s.n_global - 1)};
  le::pointwise_node node;
  node.kind = le::pointwise_node_kind::link;
  node.input[0] = 1;
  node.link = lb::scalar_bijector{lb::scalar_bijector_map::log};
  s.nodes = {node};
  s.param_value = {0, 2};
  le::break_point_term t;
  t.kind = le::break_point_kind::slope;
  t.z = z;
  t.n_break_points = K;
  if (K == 1) {
    t.group_effect = {-1, 0};
    t.constants = {{0, 2, {}}, {1, 3, {}}};
  } else {
    t.group_effect = {-1, 0, -1, 1};
    t.constants = {{0, 2, {}}, {1, 3, {}}, {2, 4, {}}, {3, 5, {}}};
  }
  p.terms = {t};
  std::vector<std::vector<int>> columns(static_cast<std::size_t>(G));
  for (int g = 0; g < G; ++g) {
    if (K == 1) {
      columns[static_cast<std::size_t>(g)] = {s.n_global + g};
    } else {
      columns[static_cast<std::size_t>(g)] = {s.n_global + 2 * g, s.n_global + 2 * g + 1};
    }
  }
  const std::vector<int> theta_idx = K == 1 ? std::vector<int>{0} : std::vector<int>{0, 1};
  p.laws = {le::make_penalty_term(lpen::distrib_penalty<law>{law(lpd::diagonal_pdmat(K))}, columns, theta_idx)};
  p.n_hyperparameters = K;
  if (K == 1) {
    p.start = {std::log(0.08), 1.0, 0.0, 5.0, 0.5, std::log(sigma)};
  } else {
    p.start = {std::log(0.08), std::log(0.08), 1.0, 0.0, 5.0, 0.33, -6.0, 0.7, std::log(sigma)};
  }
  return p;
}

// Minus the marginal log-likelihood evaluated on finer panels of 14 nodes each.
double finer(const problem& p, const std::vector<double>& u) {
  namespace bp = break_point_panels_test;
  const int K = p.terms[0].n_break_points;
  const int G = p.spec.n_groups;
  constexpr int n = 12;
  const double sigma = std::exp(u.back());
  const double var = sigma * sigma;
  const int p0 = 2 + 2 * K;
  const int packed = p0 * (p0 + 1) / 2;
  std::vector<double> work(le::break_point_positions_work_size(n), 0.0);
  double total = 0.0;
  for (int g = 0; g < G; ++g) {
    bp::panel_case c;
    c.kind = 0;
    c.K = K;
    c.z0 = 0.0;
    const std::size_t first = static_cast<std::size_t>(g * n);
    c.z.assign(p.terms[0].z.begin() + static_cast<std::ptrdiff_t>(first),
               p.terms[0].z.begin() + static_cast<std::ptrdiff_t>(first + n));
    c.y.assign(p.spec.y.begin() + static_cast<std::ptrdiff_t>(first),
               p.spec.y.begin() + static_cast<std::ptrdiff_t>(first + n));
    c.variance.assign(n, var);
    c.mean.assign(u.begin() + K, u.begin() + K + p0);
    c.covariance.assign(static_cast<std::size_t>(packed), 0.0);
    c.covariance[3 * 4 / 2 + 3] = std::exp(2.0 * u[0]);
    if (K == 2) {
      c.covariance[5 * 6 / 2 + 5] = std::exp(2.0 * u[1]);
    }
    const bp::panels pan = bp::divided(c, 14, 0.7);
    bp::choice ch;
    bp::choose(c, pan, false, ch);
    const le::break_point_subject b = bp::view(c);
    double lp = le::break_point_positions_log_density(b, ch.nodes, pan.per_panel, work.data());
    if (K == 2) {
      lp -= le::break_point_positions_log_order_probability(b, ch.nodes + 2, pan.per_panel);
    }
    total -= lp;
  }
  return total;
}

}  // namespace

TEST_CASE("break_point_panels: two changes of slope with precise units" * doctest::test_suite("slow")) {
  if constexpr (on_device) return;
  const problem p = precise(0, 4, 2, 0.01);
  const le::row_model model = le::build_row_model(p.spec, 2, 4);
  le::break_point_subjects<distribs> c(
      model, p.terms, p.laws, std::vector<le::penalty_hyperparameter>(static_cast<std::size_t>(p.n_hyperparameters)),
      fitted::options(histories));
  const auto u = search::view(p.start);
  c.place_points(u);
  const double val = c.value(u);
  const double ref_val = finer(p, p.start);
  const double val_err = std::abs(val - ref_val);

  laplace::optimizers::optimizer_vector g("g", p.start.size());
  (void)c.value_gradient(u, g);
  constexpr double step = 1e-5;
  std::vector<double> grad(p.start.size(), 0.0);
  std::vector<double> ref_grad(p.start.size(), 0.0);
  for (std::size_t i = 0; i < p.start.size(); ++i) {
    grad[i] = g(i);
    host_vector up = p.start;
    host_vector down = p.start;
    up[i] += step;
    down[i] -= step;
    ref_grad[i] = (finer(p, up) - finer(p, down)) / (2.0 * step);
  }
  const double grad_err = break_point_panels_test::worst(grad, ref_grad);
  MESSAGE("MEASURE two_slopes value " << val_err << " gradient " << grad_err);
  CHECK(val_err < value_bound);
  CHECK(grad_err < gradient_bound);
}

TEST_CASE("break_point_panels: a fit with precise units") {
  if constexpr (on_device) return;
  const problem p = precise(0, 12, 1, 0.01);
  const fitted f(p, histories, by_likelihood());
  const double ref_ll = -finer(p, f.r.estimate);
  const double ll_err = std::abs(f.r.log_likelihood - ref_ll);
  MESSAGE("MEASURE precise_fit log_likelihood " << ll_err << " | " << f.r.message);
  CHECK(f.r.converged);
  CHECK(f.r.doubtful.empty());
  CHECK(ll_err < fit_bound);
}

TEST_CASE("break_point_panels: the coarse rule serves the search from the starts alone") {
  if constexpr (on_device) return;
  const problem p = precise(0, 4, 1, 0.04);
  const le::row_model model = le::build_row_model(p.spec, 2, 4);
  le::break_point_subjects<distribs> c(
      model, p.terms, p.laws, std::vector<le::penalty_hyperparameter>(static_cast<std::size_t>(p.n_hyperparameters)),
      fitted::options(histories));
  const auto at = [&](const std::vector<double>& u) {
    c.place_points(search::view(u));
    return c.value(search::view(u));
  };
  const double fine = at(p.start);
  c.set_coarse_panels(true);
  const double coarse = at(p.start);
  MESSAGE("MEASURE coarse_rule value " << std::abs(coarse - fine));
  CHECK(coarse != fine);
  CHECK(std::abs(coarse - fine) < coarse_bound);

  le::break_point_fit_options o = by_likelihood();
  o.level_intervals = false;
  const auto r = le::fit_break_points(c, {p.start}, o);
  CHECK(r.converged);
  CHECK(-r.log_likelihood == at(r.estimate));  // by the fine rule, which the fit leaves in place
  CHECK(r.maxima.at(0) <= r.log_likelihood + 1e-9);
  c.set_coarse_panels(false);
  CHECK(-r.log_likelihood == at(r.estimate));
}

TEST_CASE("break_point_panels: a subject too precise for the quadrature") {
  if constexpr (on_device) return;
  // Far from zero the numbers are farther apart than the position is uncertain, and no panel can be narrow enough.
  problem p = precise(0, 4, 1, 2e-7);
  for (double& z : p.terms[0].z) z += 0x1.0p30;
  p.start[4] += 0x1.0p30;
  le::break_point_fit_options o = by_likelihood();
  o.level_intervals = false;
  for (const int a : {0, 2, 3, 4, 5}) o.held.push_back({a, p.start[static_cast<std::size_t>(a)]});
  const fitted f(p, histories, o);
  MESSAGE("MEASURE too_precise doubtful " << f.r.doubtful.size() << " | " << f.r.message);
  CHECK_FALSE(f.r.converged);
  CHECK_FALSE(f.r.doubtful.empty());
  CHECK(says(f.r.message, "does not reach its accuracy"));
}
