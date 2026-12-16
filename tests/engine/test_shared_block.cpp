// Shared coordinate blocks (row_grouping::block) and the position table
// (row_model_view::has_position_table) of the engine:
//   - a Bradley-Terry model with two groupings reading one block of team abilities,
//     including self-pairs: coordinate count, sorted unique (row, column) layout,
//     observed information and gradient against a dense twin, the inner objective
//     against central differences, the Laplace criterion's gradient and Hessian on
//     both the dense and selected inverse routes, and the self-pair contribution;
//   - the position table forced on a crossed Gaussian model against the arithmetic
//     layout, on the row kernels and on the Laplace marginal criterion;
//   - refusals of invalid block references and mismatched dimensions.
// Host code: the kernels are launched by the library's functions.

#include <doctest/doctest.h>

#include <laplace/distrib/bernoulli.hpp>
#include <laplace/engine/marginal_criterion.hpp>

#include "engine_models.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <map>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

namespace le = laplace::engine;
namespace lo = laplace::optimizers;
namespace ld = laplace::distrib;
using namespace engine_test;

using discrete_distribs = le::distrib_list<ld::bernoulli_distrib>;
enum : int { BERNOULLI = 0 };

lo::optimizer_vector vec(const std::vector<double>& v) {
  lo::optimizer_vector x("v", v.size());
  for (std::size_t j = 0; j < v.size(); ++j) x(j) = v[j];
  return x;
}

lo::newton_optimizer<> tight() {
  lo::newton_optimizer<> nt;
  nt.stop_rule.tolerance = 1e-15;
  return nt;
}

le::pointwise_node node(int input, laplace::bijector::scalar_bijector_map map) {
  le::pointwise_node nd;
  nd.kind = le::pointwise_node_kind::link;
  nd.input[0] = input;
  nd.link = laplace::bijector::scalar_bijector{map};
  return nd;
}

double logistic(double eta) { return 1.0 / (1.0 + std::exp(-eta)); }

// Bradley-Terry model: n_games ordinary games (w != l) followed by n_self self-pairs (w == l).
// First grouping holds the winner w(g); the crossed grouping holds the loser l(g) and reads
// grouping 0's block (block = 0). Coordinates: alpha, then z_0 .. z_{A-1}.
le::row_model_spec bt_spec(int A, int n_games, int n_self, std::uint64_t seed) {
  rng r(seed);
  const int n = n_games + n_self;
  const double alpha = 0.3;
  std::vector<double> z(A);
  for (int a = 0; a < A; ++a) z[a] = 0.8 * r.norm();

  le::row_model_spec m;
  m.n_predictors = 1;
  m.distrib = BERNOULLI;
  m.n_global = 1;
  m.n_groups = A;
  m.group_width = 1;
  m.group.resize(n);
  m.crossed.resize(1);
  m.crossed[0].n_groups = A;
  m.crossed[0].width = 1;
  m.crossed[0].block = 0;
  m.crossed[0].group.resize(n);
  m.y.resize(n);

  for (int g = 0; g < n_games; ++g) {
    const int w = static_cast<int>(r.next() % A);
    int l = static_cast<int>(r.next() % A);
    while (l == w) l = static_cast<int>(r.next() % A);
    m.group[g] = w;
    m.crossed[0].group[g] = l;
    const double p = logistic(alpha + z[w] - z[l]);
    m.y[g] = r.unif() < p ? 1.0 : 0.0;
  }
  for (int g = n_games; g < n; ++g) {
    const int w = static_cast<int>(r.next() % A);
    m.group[g] = w;
    m.crossed[0].group[g] = w;
    const double p = logistic(alpha);
    m.y[g] = r.unif() < p ? 1.0 : 0.0;
  }

  const std::vector<double> one(n, 1.0), minus_one(n, -1.0);
  m.design = {le::design_column(0, one, 0), le::design_group_effect(m, 0, one, 0),
              le::design_crossed_effect(m, 1, 0, minus_one, 0)};
  m.nodes = {node(0, laplace::bijector::scalar_bijector_map::logit)};
  m.param_value = {1};
  return m;
}

std::vector<double> bt_point(int A) {
  std::vector<double> x(1 + A);
  x[0] = 0.2;
  for (int a = 0; a < A; ++a) x[1 + a] = 0.1 * ((a % 5) - 2);
  return x;
}

Kokkos::View<double*, le::row_model_view::mem> to_device(const std::vector<double>& x) {
  Kokkos::View<double*, Kokkos::HostSpace> h("x_host", x.size());
  for (std::size_t j = 0; j < x.size(); ++j) h(j) = x[j];
  return Kokkos::create_mirror_view_and_copy(le::row_model_view::mem(), h);
}

std::vector<double> scatter_information(const le::row_model& m, const std::vector<double>& info) {
  const int N = m.n_coordinates();
  std::vector<double> H(static_cast<std::size_t>(N) * N, 0.0);
  for (int q = 0; q < m.view.information_size; ++q) {
    const int r = m.information_row[q], c = m.information_column[q];
    H[r + static_cast<std::size_t>(N) * c] += info[q];
    if (r != c) H[c + static_cast<std::size_t>(N) * r] += info[q];
  }
  return H;
}

struct derivative_check {
  double value = 0.0, grad_err = 0.0, grad_scale = 0.0, hess_err = 0.0, hess_scale = 0.0;
};

// The inner objective at x: its gradient against central differences of the value, its observed
// curvature against central differences of the gradient (steps h and h / 2, Richardson).
template <class Curvature>
derivative_check check_objective(const le::row_model& m, const std::vector<le::penalty_term>& pen,
                                 const std::vector<double>& x, double h) {
  const int N = m.n_coordinates();
  le::row_model_objective<discrete_distribs, Curvature> o(m, pen, {}, le::row_curvature::observed);
  lo::optimizer_vector g("g", N);
  Curvature H("H", N, N);
  const double v0 = o.value_gradient_curvature(vec(x), g, H);
  std::vector<double> g0(g.data(), g.data() + N);
  std::vector<double> H0(static_cast<std::size_t>(N) * N, 0.0);
  if constexpr (std::is_same_v<Curvature, lo::dense_curvature_matrix>) {
    for (int a = 0; a < N; ++a)
      for (int b = 0; b < N; ++b) H0[a + static_cast<std::size_t>(N) * b] = H(a, b);
  } else {
    for (int c = 0; c < H.n; ++c)
      for (int p = H.col_ptr[c]; p < H.col_ptr[c + 1]; ++p) {
        const int r = H.row_idx[p];
        H0[r + static_cast<std::size_t>(N) * c] = H.values[p];
        if (r != c) H0[c + static_cast<std::size_t>(N) * r] = H.values[p];
      }
  }
  derivative_check c;
  c.value = v0;
  for (int a = 0; a < N; ++a) {
    double dv[2];
    std::vector<double> dg[2];
    for (int k = 0; k < 2; ++k) {
      const double hk = k == 0 ? h : 0.5 * h;
      std::vector<double> xp = x, xm = x;
      xp[a] += hk, xm[a] -= hk;
      const double vp = o.value_gradient(vec(xp), g);
      std::vector<double> gp(g.data(), g.data() + N);
      const double vm = o.value_gradient(vec(xm), g);
      dv[k] = (vp - vm) / (2.0 * hk);
      dg[k].resize(N);
      for (int b = 0; b < N; ++b) dg[k][b] = (gp[b] - g(b)) / (2.0 * hk);
    }
    c.grad_err = std::max(c.grad_err, std::abs((4.0 * dv[1] - dv[0]) / 3.0 - g0[a]));
    c.grad_scale = std::max(c.grad_scale, std::abs(g0[a]));
    for (int b = 0; b < N; ++b) {
      c.hess_err = std::max(c.hess_err, std::abs((4.0 * dg[1][b] - dg[0][b]) / 3.0 - H0[b + static_cast<std::size_t>(N) * a]));
      c.hess_scale = std::max(c.hess_scale, std::abs(H0[b + static_cast<std::size_t>(N) * a]));
    }
  }
  return c;
}

// The Laplace criterion at u0 on the chosen latent inverse route: its gradient and Hessian against
// central differences of the value and of the gradient, starting each inner fit at the minimum of u0.
derivative_check check_criterion(const le::row_model& m, const std::vector<le::penalty_term>& pen,
                                 const std::vector<le::penalty_hyperparameter>& hyper, const std::vector<int>& psi,
                                 const std::vector<double>& x0, const std::vector<double>& u0, double h,
                                 le::latent_inverse_route route) {
  le::laplace_marginal_criterion<discrete_distribs> crit(m, pen, hyper, psi, {}, x0, tight());
  crit.set_latent_inverse_route(route);
  const int A = crit.n_outer();
  REQUIRE(A == static_cast<int>(u0.size()));
  lo::optimizer_vector g("g", A);
  lo::dense_curvature_matrix H("H", A, A);
  const double v0 = crit.value_gradient_curvature(vec(u0), g, H);
  REQUIRE(std::isfinite(v0));
  std::vector<double> g0(g.data(), g.data() + A), H0(static_cast<std::size_t>(A) * A);
  for (int a = 0; a < A; ++a)
    for (int b = 0; b < A; ++b) H0[a + static_cast<std::size_t>(A) * b] = H(a, b);
  const std::vector<double> xhat0 = crit.inner_point();
  derivative_check c;
  c.value = v0;
  for (int a = 0; a < A; ++a) {
    double dv[2];
    std::vector<double> dg[2];
    for (int k = 0; k < 2; ++k) {
      const double hk = k == 0 ? h : 0.5 * h;
      std::vector<double> up = u0, um = u0;
      up[a] += hk, um[a] -= hk;
      le::laplace_marginal_criterion<discrete_distribs> cp(m, pen, hyper, psi, {}, xhat0, tight()),
          cm(m, pen, hyper, psi, {}, xhat0, tight());
      cp.set_latent_inverse_route(route);
      cm.set_latent_inverse_route(route);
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
      c.hess_err = std::max(c.hess_err, std::abs((4.0 * dg[1][b] - dg[0][b]) / 3.0 - H0[b + static_cast<std::size_t>(A) * a]));
      c.hess_scale = std::max(c.hess_scale, std::abs(H0[b + static_cast<std::size_t>(A) * a]));
    }
  }
  MESSAGE("criterion V ", v0, " (route ", static_cast<int>(route), "): gradient error ", c.grad_err, " of ", c.grad_scale,
          ", Hessian error ", c.hess_err, " of ", c.hess_scale);
  return c;
}

}  // namespace

TEST_CASE("engine shared block: a reader grouping owns no coordinates") {
  const int A = 12;
  const auto s = bt_spec(A, 60, 6, 101);
  const auto m = le::build_row_model(s, 1, 7);
  CHECK(m.n_coordinates() == 1 + A);
  CHECK(m.view.has_position_table);
  REQUIRE(static_cast<int>(m.information_row.size()) == m.view.information_size);
  REQUIRE(static_cast<int>(m.information_column.size()) == m.view.information_size);
  for (int q = 0; q < m.view.information_size; ++q) {
    const int r = m.information_row[q], c = m.information_column[q];
    CHECK(c >= 0);
    CHECK(r >= c);
    CHECK(r < m.n_coordinates());
    if (q > 0) {
      const int pr = m.information_row[q - 1], pc = m.information_column[q - 1];
      CHECK((pc < c || (pc == c && pr < r)));
    }
  }
}

TEST_CASE("engine shared block: the information against a dense twin") {
  const int A = 12, N = 1 + A;
  const auto s = bt_spec(A, 60, 6, 101);
  const auto m = le::build_row_model(s, 1, 7);
  const auto x = bt_point(A);
  const auto xd = to_device(x);

  le::row_assembly obs, grad;
  le::assemble_row_model<discrete_distribs>(m, xd, le::row_quantity::observed_information, obs);
  le::assemble_row_model<discrete_distribs>(m, xd, le::row_quantity::gradient, grad);
  const auto H_ker = scatter_information(m, obs.information);

  std::vector<double> g_twin(N, 0.0), H_twin(static_cast<std::size_t>(N) * N, 0.0);
  const int n = static_cast<int>(s.y.size());
  for (int g = 0; g < n; ++g) {
    std::vector<double> d(N, 0.0);
    d[0] = 1.0;
    const int w = s.group[g], l = s.crossed[0].group[g];
    if (w != l) d[1 + w] += 1.0, d[1 + l] -= 1.0;
    double eta = 0.0;
    for (int j = 0; j < N; ++j) eta += d[j] * x[j];
    const double p = logistic(eta), r = p - s.y[g], wt = p * (1.0 - p);
    for (int a = 0; a < N; ++a) {
      g_twin[a] += r * d[a];
      for (int b = 0; b < N; ++b) H_twin[a + static_cast<std::size_t>(N) * b] += wt * d[a] * d[b];
    }
  }

  double worst = 0.0;
  for (int a = 0; a < N; ++a) {
    const double eg1 = std::abs(grad.gradient[a] - g_twin[a]);
    const double eg2 = std::abs(obs.gradient[a] - g_twin[a]);
    worst = std::max({worst, eg1, eg2});
    CHECK(eg1 <= 1e-13 * (1.0 + std::abs(g_twin[a])));
    CHECK(eg2 <= 1e-13 * (1.0 + std::abs(g_twin[a])));
    for (int b = 0; b < N; ++b) {
      const std::size_t idx = a + static_cast<std::size_t>(N) * b;
      const double eh = std::abs(H_ker[idx] - H_twin[idx]);
      worst = std::max(worst, eh);
      CHECK(eh <= 1e-13 * (1.0 + std::abs(H_twin[idx])));
    }
  }
  MESSAGE("largest error against dense twin: ", worst);
}

TEST_CASE("engine shared block: the inner objective against differences") {
  const int A = 12;
  const auto s = bt_spec(A, 60, 6, 101);
  const auto m = le::build_row_model(s, 1, 7);
  const auto x = bt_point(A);
  const std::vector<le::penalty_term> pen = {univariate_prior(ld::gaussian1_distrib{}, 1, A, 1, {-1}, {0.8})};

  const auto cs = check_objective<lo::sparse_curvature_matrix>(m, pen, x, 1e-3);
  MESSAGE("sparse objective: gradient error ", cs.grad_err, " of ", cs.grad_scale, ", curvature error ", cs.hess_err,
          " of ", cs.hess_scale);
  CHECK(cs.grad_err <= 1e-8 * (1.0 + cs.grad_scale));
  CHECK(cs.hess_err <= 1e-8 * (1.0 + cs.hess_scale));

  const auto cd = check_objective<lo::dense_curvature_matrix>(m, pen, x, 1e-3);
  MESSAGE("dense objective: gradient error ", cd.grad_err, " of ", cd.grad_scale, ", curvature error ", cd.hess_err,
          " of ", cd.hess_scale);
  CHECK(cd.grad_err <= 1e-8 * (1.0 + cd.grad_scale));
  CHECK(cd.hess_err <= 1e-8 * (1.0 + cd.hess_scale));
}

TEST_CASE("engine shared block: the criterion's gradient and Hessian in log tau, dense and selected inverse") {
  const int A = 12;
  const auto s = bt_spec(A, 60, 6, 101);
  const auto m = le::build_row_model(s, 1, 7);
  const std::vector<le::penalty_term> pen = {univariate_prior(ld::gaussian1_distrib{}, 1, A, 1, {0}, {1.0})};
  const std::vector<le::penalty_hyperparameter> hyper = {{log_link()}};
  const std::vector<double> x0(m.n_coordinates(), 0.0), u0 = {std::log(0.8)};

  const auto cd = check_criterion(m, pen, hyper, {}, x0, u0, 1e-3, le::latent_inverse_route::dense);
  CHECK(cd.grad_err <= 1e-8 * (1.0 + cd.grad_scale));
  CHECK(cd.hess_err <= 1e-8 * (1.0 + cd.hess_scale));

  const auto cs = check_criterion(m, pen, hyper, {}, x0, u0, 1e-3, le::latent_inverse_route::selected);
  CHECK(cs.grad_err <= 1e-8 * (1.0 + cs.grad_scale));
  CHECK(cs.hess_err <= 1e-8 * (1.0 + cs.hess_scale));

  CHECK(std::abs(cd.value - cs.value) <= 1e-12 * std::abs(cd.value));
}

TEST_CASE("engine shared block: a self-pair game adds to alpha only") {
  const int A = 12, N = 1 + A, n_self = 6;
  const auto s_with = bt_spec(A, 60, n_self, 101);
  const auto s_without = bt_spec(A, 60, 0, 101);
  const auto m_with = le::build_row_model(s_with, 1, 7);
  const auto m_without = le::build_row_model(s_without, 1, 7);
  const auto x = bt_point(A);
  const auto xd = to_device(x);

  le::row_assembly a_with, a_without;
  le::assemble_row_model<discrete_distribs>(m_with, xd, le::row_quantity::observed_information, a_with);
  le::assemble_row_model<discrete_distribs>(m_without, xd, le::row_quantity::observed_information, a_without);
  const auto H_with = scatter_information(m_with, a_with.information);
  const auto H_without = scatter_information(m_without, a_without.information);

  for (int r = 0; r < N; ++r)
    for (int c = 0; c < N; ++c) {
      if (r == 0 && c == 0) continue;
      const std::size_t idx = r + static_cast<std::size_t>(N) * c;
      CHECK(std::abs(H_with[idx] - H_without[idx]) <= 1e-14 * (1.0 + std::abs(H_without[idx])));
    }
  const double p0 = logistic(x[0]);
  const double expected = static_cast<double>(n_self) * p0 * (1.0 - p0);
  const double diff = H_with[0] - H_without[0];
  CHECK(std::abs(diff - expected) <= 1e-13 * expected);
}

// The two layouts run the same arithmetic per row. On the host the sums go in the same order and agree bit for
// bit; on CUDA the order of the atomic accumulation changes from run to run (18 to 21 of the exact checks failed in
// each of 4 runs of the CUDA build of d3ca6b2, 2026-12-15), so there the relative difference is bounded instead.
static constexpr bool layout_on_device = !std::is_same_v<Kokkos::DefaultExecutionSpace, Kokkos::DefaultHostExecutionSpace>;
// worst 1.421e-14 on the CUDA build of the outer passes' stack frames change (2026-12-16; 20 further runs reached
// 1.044e-14, and 20 runs of the build of d3ca6b2 9.33e-15), times 1.5
static constexpr double bound_layout_device = 2.2e-14;
static double worst_layout = 0.0;
static bool same_layout(double a, double b) {
  const double r = std::abs(a - b) / std::max(1.0, std::abs(b));
  worst_layout = std::max(worst_layout, r);
  return layout_on_device ? r <= bound_layout_device : a == b;
}

TEST_CASE("engine shared block: the position table on the crossed model is the arithmetic layout") {
  const auto s_arith = crossed_spec(300, 6, 5, 14);
  auto s_table = s_arith;
  s_table.force_position_table = true;
  const auto m_arith = le::build_row_model(s_arith, 2, 7);
  const auto m_table = le::build_row_model(s_table, 2, 7);
  CHECK(!m_arith.view.has_position_table);
  CHECK(m_table.view.has_position_table);
  REQUIRE(m_arith.n_coordinates() == m_table.n_coordinates());

  std::vector<double> x = {0.8, 0.3, -0.1, 0.5};
  for (int g = 0; g < 6; ++g) x.push_back(0.1 * (g % 4) - 0.15), x.push_back(0.05 * (g % 3) - 0.05);
  for (int h = 0; h < 5; ++h) x.push_back(0.08 * (h % 3) - 0.1);
  const auto xd = to_device(x);

  auto check_quantity = [&](le::row_quantity q) {
    le::row_assembly a_arith, a_table;
    le::assemble_row_model<engine_distribs>(m_arith, xd, q, a_arith);
    le::assemble_row_model<engine_distribs>(m_table, xd, q, a_table);
    CHECK(same_layout(a_arith.value, a_table.value));
    REQUIRE(a_arith.gradient.size() == a_table.gradient.size());
    for (std::size_t j = 0; j < a_arith.gradient.size(); ++j) CHECK(same_layout(a_arith.gradient[j], a_table.gradient[j]));

    std::map<std::pair<int, int>, double> map_arith, map_table;
    for (int k = 0; k < m_arith.view.information_size; ++k)
      map_arith[{m_arith.information_row[k], m_arith.information_column[k]}] = a_arith.information[k];
    for (int k = 0; k < m_table.view.information_size; ++k)
      map_table[{m_table.information_row[k], m_table.information_column[k]}] = a_table.information[k];
    for (const auto& [key, val] : map_table) {
      REQUIRE(map_arith.count(key) == 1);
      CHECK(same_layout(map_arith.at(key), val));
    }
    for (const auto& [key, val] : map_arith)
      if (map_table.count(key) == 0) CHECK(val == 0.0);
  };
  check_quantity(le::row_quantity::observed_information);
  check_quantity(le::row_quantity::expected_information);

  const int G = s_arith.n_groups, H = s_arith.crossed[0].n_groups;
  const std::vector<double> x0(s_arith.n_global + 2 * G + H, 0.0);
  const int a0 = s_arith.n_global + 2 * G;
  const std::vector<le::penalty_term> pen = {
      univariate_prior(ld::gaussian1_distrib{}, s_arith.n_global, G, 2, {0}, {1.0}),
      univariate_prior(ld::gaussian1_distrib{}, s_arith.n_global + 1, G, 2, {1}, {1.0}),
      univariate_prior(ld::gaussian1_distrib{}, a0, H, 1, {2}, {1.0})};
  const std::vector<le::penalty_hyperparameter> hyper = {{log_link()}, {log_link()}, {log_link()}};
  const std::vector<int> psi = {2};
  const std::vector<double> u = {std::log(0.5), std::log(0.25), std::log(0.4), -0.2};

  le::laplace_marginal_criterion<engine_distribs> c_arith(m_arith, pen, hyper, psi, {}, x0, tight());
  le::laplace_marginal_criterion<engine_distribs> c_table(m_table, pen, hyper, psi, {}, x0, tight());
  lo::optimizer_vector g_arith("ga", u.size()), g_table("gt", u.size());
  const double v_arith = c_arith.value_gradient(vec(u), g_arith);
  const double v_table = c_table.value_gradient(vec(u), g_table);
  CHECK(same_layout(v_arith, v_table));
  for (std::size_t a = 0; a < u.size(); ++a) CHECK(same_layout(g_arith(a), g_table(a)));
  std::printf("MEASURE layout worst relative difference %.3e\n", worst_layout);
}

TEST_CASE("engine shared block: refusals") {
  {
    auto s = bt_spec(6, 20, 0, 102);
    s.crossed[0].block = 1;
    CHECK_THROWS_AS((void)le::build_row_model(s, 1, 7), std::invalid_argument);
  }
  {
    auto s = bt_spec(6, 20, 0, 102);
    s.crossed[0].block = 5;
    CHECK_THROWS_AS((void)le::build_row_model(s, 1, 7), std::invalid_argument);
  }
  {
    auto s = bt_spec(6, 20, 0, 102);
    s.crossed[0].block = 0;
    s.crossed[0].width = 2;
    CHECK_THROWS_AS((void)le::build_row_model(s, 1, 7), std::invalid_argument);
  }
}
