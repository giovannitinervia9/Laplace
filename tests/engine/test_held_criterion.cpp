// The marginal criterion with many coefficients on it: value, gradient and
// Hessian against a dense reference and against differences, by each route of the inverse.
// Host code: the kernels are launched by the library's functions.

#include "engine_models.hpp"
#include "fit_accessor_checks.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <numbers>
#include <string>
#include <vector>

namespace {

using namespace engine_test;
using namespace fit_accessor_test;
using criterion = le::laplace_marginal_criterion<engine_distribs>;

constexpr double bound_value = 5e-15;
constexpr double bound_routes = 5e-15;
constexpr double bound_differences = 1e-10;

// mu = X b with an intercept, the last column a group when `groups` > 0; log sigma is the last global coordinate
le::row_model_spec mean_spec(const std::vector<std::vector<double>>& x, const std::vector<double>& y, int groups) {
  le::row_model_spec s;
  const int p = static_cast<int>(x.size());
  const std::vector<double> one(y.size(), 1.0);
  s.n_predictors = 2;
  s.distrib = GAUSS;
  s.n_global = p + 1;
  s.y = y;
  for (int j = 0; j < p; ++j) s.design.push_back(le::design_column(0, x[j], j));
  s.design.push_back(le::design_column(1, one, p));
  if (groups > 0) {
    s.n_groups = groups, s.group_width = 1;
    for (std::size_t i = 0; i < y.size(); ++i) s.group.push_back(static_cast<int>(i) % groups);
    s.design.push_back(le::design_group_effect(s, 0, one, 0));
  }
  s.nodes = {link_node(1)};
  s.param_value = {0, 2};
  return s;
}

struct many_fixture {
  le::row_model model;
  std::vector<le::penalty_term> penalties;
  std::vector<le::penalty_hyperparameter> hyper;
  std::vector<double> b;
};

many_fixture many_model(int variables, int groups, int rows, std::uint64_t seed) {
  engine_test::rng r(seed);
  std::vector<std::vector<double>> x(static_cast<std::size_t>(variables),
                                     std::vector<double>(static_cast<std::size_t>(rows), 1.0));
  for (int j = 1; j < variables; ++j)
    for (int i = 0; i < rows; ++i) x[j][i] = r.norm();
  std::vector<double> b(static_cast<std::size_t>(variables), 0.5);
  const double inv_sqrt = 1.0 / std::sqrt(static_cast<double>(variables));
  for (int j = 1; j < variables; ++j) b[j] = 0.4 * (j % 2 == 0 ? 1.0 : -1.0) * inv_sqrt;
  std::vector<double> u_group(static_cast<std::size_t>(groups));
  for (double& ug : u_group) ug = 0.5 * r.norm();
  std::vector<double> y(static_cast<std::size_t>(rows), 0.0);
  for (int i = 0; i < rows; ++i) {
    double mu = u_group[static_cast<std::size_t>(i % groups)];
    for (int j = 0; j < variables; ++j) mu += b[j] * x[j][i];
    y[i] = mu + 0.8 * r.norm();
  }
  const auto s = mean_spec(x, y, groups);
  return {le::build_row_model(s, 2), {group_gaussian_prior(s, 0, 0, 1.0)}, {{log_link()}}, std::move(b)};
}

double dense_value(criterion& c, const std::vector<char>& keep) {
  const double F = c.inner_value();
  const int n = static_cast<int>(keep.size());
  const matrix I = dense(c.log_likelihood_information());
  const matrix S = dense(c.penalty_curvature());
  std::vector<int> id;
  for (int j = 0; j < n; ++j)
    if (keep[static_cast<std::size_t>(j)]) id.push_back(j);
  const int q = static_cast<int>(id.size());
  std::vector<double> L(static_cast<std::size_t>(q) * q, 0.0);
  double logdet = 0.0;
  for (int j = 0; j < q; ++j) {
    double diag = I[id[j] + static_cast<std::size_t>(n) * id[j]] + S[id[j] + static_cast<std::size_t>(n) * id[j]];
    for (int k = 0; k < j; ++k) diag -= L[j + static_cast<std::size_t>(q) * k] * L[j + static_cast<std::size_t>(q) * k];
    REQUIRE(diag > 0.0);
    const double ljj = std::sqrt(diag);
    L[j + static_cast<std::size_t>(q) * j] = ljj;
    logdet += 2.0 * std::log(ljj);
    for (int i = j + 1; i < q; ++i) {
      double sum = I[id[i] + static_cast<std::size_t>(n) * id[j]] + S[id[i] + static_cast<std::size_t>(n) * id[j]];
      for (int k = 0; k < j; ++k) sum -= L[i + static_cast<std::size_t>(q) * k] * L[j + static_cast<std::size_t>(q) * k];
      L[i + static_cast<std::size_t>(q) * j] = sum / ljj;
    }
  }
  return F + 0.5 * logdet - 0.5 * q * std::log(2.0 * std::numbers::pi);
}

void check_many(const std::string& what, int variables, int groups, int rows, const std::vector<int>& psi) {
  INFO(what);
  const auto data = many_model(variables, groups, rows, 31);
  const int N = data.model.n_coordinates();
  const std::vector<double> zeros(static_cast<std::size_t>(N), 0.0);
  std::vector<char> keep(static_cast<std::size_t>(N), 1);
  for (int c : psi) keep[static_cast<std::size_t>(c)] = 0;

  std::vector<double> u;
  u.reserve(1 + psi.size());
  u.push_back(std::log(0.4));
  for (int c : psi) u.push_back(c == variables ? -0.2 : data.b[static_cast<std::size_t>(c)] + 0.03);
  const int A = static_cast<int>(u.size());

  auto make = [&](const std::vector<int>& outer, const std::vector<double>& start) {
    return std::make_unique<criterion>(data.model, data.penalties, data.hyper, outer, std::vector<int>{}, start, tight());
  };

  const le::latent_inverse_route routes[3] = {
      le::latent_inverse_route::dense,
      le::latent_inverse_route::selected,
      le::latent_inverse_route::automatic,
  };
  const std::string route_names[3] = {"dense", "selected", "automatic"};

  std::vector<double> g_dense, H_dense, g_sel, H_sel, x_mode;
  for (int r = 0; r < 3; ++r) {
    auto c = make(psi, zeros);
    c->set_latent_inverse_route(routes[r]);
    lo::optimizer_vector g("g", A);
    lo::dense_curvature_matrix H("H", A, A);
    const double v = c->value_gradient_curvature(vec(u), g, H);
    REQUIRE(std::isfinite(v));
    const double v_ref = dense_value(*c, keep);
    const double err_v = std::abs(v - v_ref) / std::max(1.0, std::abs(v_ref));
    MESSAGE(what, ": ", route_names[r], " value error ", err_v);
    CHECK(err_v <= bound_value);

    std::vector<double> gv(static_cast<std::size_t>(A));
    std::vector<double> Hv(static_cast<std::size_t>(A) * A);
    for (int a = 0; a < A; ++a) {
      gv[a] = g(a);
      for (int b = 0; b < A; ++b) Hv[a + static_cast<std::size_t>(A) * b] = H(a, b);
    }

    if (r == 0) {
      g_dense = std::move(gv);
      H_dense = std::move(Hv);
    } else {
      const double err_g = difference(gv, g_dense) / largest(g_dense);
      const double err_h = difference(Hv, H_dense) / largest(H_dense);
      MESSAGE(what, ": ", route_names[r], " gradient against dense ", err_g);
      MESSAGE(what, ": ", route_names[r], " Hessian against dense ", err_h);
      CHECK(err_g <= bound_routes);
      CHECK(err_h <= bound_routes);
      if (r == 1) {
        CHECK(c->counts().dense_trace_fallbacks == 0);
        x_mode = c->inner_point();
        g_sel = std::move(gv);
        H_sel = std::move(Hv);
      }
    }
  }

  const int coords[3] = {0, 1, A - 1};
  const double h = 2e-3;
  double err_g_fd = 0.0, err_h_fd = 0.0;
  for (int a : coords) {
    double dv[2];
    std::vector<double> dg[2];
    for (int k = 0; k < 2; ++k) {
      const double hk = k == 0 ? h : 0.5 * h;
      auto up = u, um = u;
      up[static_cast<std::size_t>(a)] += hk;
      um[static_cast<std::size_t>(a)] -= hk;
      auto cp = make(psi, x_mode);
      auto cm = make(psi, x_mode);
      cp->set_latent_inverse_route(le::latent_inverse_route::selected);
      cm->set_latent_inverse_route(le::latent_inverse_route::selected);
      lo::optimizer_vector gp("gp", A), gm("gm", A);
      const double vp = cp->value_gradient(vec(up), gp);
      const double vm = cm->value_gradient(vec(um), gm);
      REQUIRE(std::isfinite(vp));
      REQUIRE(std::isfinite(vm));
      dv[k] = (vp - vm) / (2.0 * hk);
      dg[k].resize(static_cast<std::size_t>(A));
      for (int b = 0; b < A; ++b) dg[k][b] = (gp(b) - gm(b)) / (2.0 * hk);
    }
    const double g_fd = (4.0 * dv[1] - dv[0]) / 3.0;
    err_g_fd = std::max(err_g_fd, std::abs(g_fd - g_sel[static_cast<std::size_t>(a)]));
    for (int b = 0; b < A; ++b) {
      const double h_fd = (4.0 * dg[1][b] - dg[0][b]) / 3.0;
      err_h_fd = std::max(err_h_fd, std::abs(h_fd - H_sel[b + static_cast<std::size_t>(A) * a]));
    }
  }
  err_g_fd /= largest(g_sel);
  err_h_fd /= largest(H_sel);
  MESSAGE(what, ": selected gradient against differences ", err_g_fd);
  MESSAGE(what, ": selected Hessian against differences ", err_h_fd);
  CHECK(err_g_fd <= bound_differences);
  CHECK(err_h_fd <= bound_differences);
}

}  // namespace

TEST_CASE("marginal criterion: twelve coefficients on it beside a random intercept") {
  std::vector<int> psi;
  for (int j = 1; j <= 12; ++j) psi.push_back(j);
  psi.push_back(14);
  check_many("twelve on criterion", 14, 12, 240, psi);
}

TEST_CASE("marginal criterion: seventy coefficients on it") {
  std::vector<int> psi;
  for (int j = 0; j < 70; ++j) psi.push_back(j);
  check_many("seventy on criterion", 72, 20, 400, psi);
}

TEST_CASE("marginal criterion: seventy coefficients integrated, three on it") {
  // The free block is wide enough for the supernodal factor.
  check_many("seventy integrated", 72, 20, 400, {0, 1, 2});
}

TEST_CASE("marginal criterion: every coefficient on it, without effects and penalties") {
  // the maximum likelihood fit of a regression: no coordinate is free, the pattern of the inner curvature is a diagonal
  // of ones, and the criterion is minus the log-likelihood with its own derivatives
  engine_test::rng r(47);
  const int variables = 6, rows = 150;
  std::vector<std::vector<double>> x(variables, std::vector<double>(rows, 1.0));
  std::vector<double> y(rows, 0.0), u;
  for (int j = 1; j < variables; ++j)
    for (double& v : x[j]) v = r.norm();
  for (int j = 0; j < variables; ++j) u.push_back(0.4 - 0.15 * j);
  for (int i = 0; i < rows; ++i) {
    for (int j = 0; j < variables; ++j) y[i] += u[j] * x[j][i];
    y[i] += 0.8 * r.norm();
  }
  u.push_back(-0.1);
  const auto m = le::build_row_model(mean_spec(x, y, 0), 2);
  const int N = m.n_coordinates();
  REQUIRE(N == variables + 1);
  std::vector<int> psi;
  for (int j = 0; j < N; ++j) psi.push_back(j);

  // the reference: the objective that holds nothing
  le::row_model_objective<engine_distribs, lo::dense_curvature_matrix> free(m, std::vector<le::penalty_term>{}, {},
                                                                             le::row_curvature::observed);
  lo::optimizer_vector g0("g0", N);
  lo::dense_curvature_matrix H0("H0", N, N);
  const double v0 = free.observed_value_gradient_curvature(vec(u), g0, H0);

  // ... and the objective that holds everything
  le::row_model_objective<engine_distribs, lo::sparse_curvature_matrix> held(m, std::vector<le::penalty_term>{}, {},
                                                                              le::row_curvature::observed, psi);
  lo::optimizer_vector g("g", N);
  lo::sparse_curvature_matrix D("D", N, N);
  (void)held.observed_value_gradient_curvature(vec(u), g, D);
  CHECK(D.row_idx == psi);
  CHECK(D.values == std::vector<double>(static_cast<std::size_t>(N), 1.0));

  for (auto route : {le::latent_inverse_route::dense, le::latent_inverse_route::selected, le::latent_inverse_route::automatic}) {
    criterion c(m, std::vector<le::penalty_term>{}, std::vector<le::penalty_hyperparameter>{}, psi, std::vector<int>{},
                std::vector<double>(static_cast<std::size_t>(N), 0.0), tight());
    c.set_latent_inverse_route(route);
    lo::dense_curvature_matrix H("H", N, N);
    const double v = c.value_gradient_curvature(vec(u), g, H);
    double eg = 0.0, eh = 0.0, sg = 0.0, sh = 0.0;
    for (int a = 0; a < N; ++a) {
      eg = std::max(eg, std::abs(g(a) - g0(a))), sg = std::max(sg, std::abs(g0(a)));
      for (int b = 0; b < N; ++b)
        eh = std::max(eh, std::abs(H(a, b) - H0(a, b))), sh = std::max(sh, std::abs(H0(a, b)));
    }
    MESSAGE("route ", static_cast<int>(route), ": value ", std::abs(v - v0) / std::abs(v0), ", gradient ", eg / sg,
            ", Hessian ", eh / sh);
    CHECK(std::abs(v - v0) <= bound_value * std::abs(v0));
    CHECK(eg <= bound_routes * sg);
    CHECK(eh <= bound_routes * sh);
  }
}
