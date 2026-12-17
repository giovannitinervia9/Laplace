// Tests for laplace_marginal_criterion on recursive row models (gas(1, 1) with Student t):
// mpmath reference (d = 0 and d = 1 across dense, selected, and automatic routes),
// central finite differences (hyperparameter only and with outer coordinates psi),
// a lasso penalty on kappa (orthant sum and expectation propagation),
// outer optimization from two starts, and refusals.
// Host code: the kernels are launched by the library's functions.

#include <doctest/doctest.h>

#include <laplace/distrib/laplace1.hpp>
#include <laplace/engine/marginal_criterion.hpp>

#include "recursion_models.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace le = laplace::engine;
namespace lo = laplace::optimizers;
namespace ld = laplace::distrib;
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

std::string route_label(le::latent_inverse_route r) {
  switch (r) {
    case le::latent_inverse_route::dense:
      return "dense";
    case le::latent_inverse_route::selected:
      return "selected";
    case le::latent_inverse_route::automatic:
      return "automatic";
  }
  return "unknown";
}

// Reference gas(1, 1) Student t (nu = 5) specification on the three-series criterion dataset.
le::row_model_spec criterion_reference_spec(double d) {
  std::ifstream f(std::string(LAPLACE_REFERENCE_DIR) + "/engine_recursive_criterion_data.csv");
  if (!f.good()) throw std::runtime_error("cannot read engine_recursive_criterion_data.csv");
  std::string line;
  std::getline(f, line);
  std::vector<int> ser;
  std::vector<double> t, y, z, w;
  while (std::getline(f, line)) {
    if (line.empty()) continue;
    const auto c = engine_test::detail::split_csv(line);
    ser.push_back(std::stoi(c[0]));
    t.push_back(std::stod(c[1]));
    y.push_back(engine_test::detail::parse_hex(c[2]));
    z.push_back(engine_test::detail::parse_hex(c[3]));
    w.push_back(engine_test::detail::parse_hex(c[4]));
  }
  const int n = static_cast<int>(y.size());
  const std::vector<double> one(n, 1.0);
  le::row_model_spec s;
  s.n_predictors = 4;
  s.y = y;
  s.n_global = 6;
  s.group = ser;
  s.n_groups = 3;
  s.group_width = 1;
  s.design = {le::design_column(0, one, 0), le::design_column(0, z, 1), le::design_column(1, one, 2),
              le::design_column(1, w, 3),   le::design_column(2, one, 4), le::design_column(3, one, 5)};
  s.design.push_back(le::design_group_effect(s, 0, one, 0));
  le::pointwise_node sig;
  sig.kind = le::pointwise_node_kind::link;
  sig.input[0] = 1;
  sig.link = log_link();
  s.nodes = {sig};  // value 4
  s.param_value = {0, 4};
  s.distrib_instance = le::make_row_distrib_instance(
      ld::fixed<ld::coord_of<ld::student_t1_distrib>("nu")>(ld::student_t1_distrib{0, 1, 5}, 5.0));
  s.reduction.kind = le::row_reduction_kind::recursion;
  s.reduction.recursion.series = ser;
  s.reduction.recursion.order = t;
  s.reduction.recursion.state_predictor = 0;
  s.reduction.recursion.step_value = {2, 3};
  s.reduction.recursion.score_power = d;
  return s;
}

// Copy of gas_simulated_spec with a weak score coefficient (kappa = 0.02) so kappa sits near its kink.
le::row_model_spec gas_simulated_weak_kappa_spec(int n_series, int T, bool group_effect, std::uint64_t seed,
                                                 std::vector<double>* truth = nullptr) {
  constexpr double b0 = 0.3;
  constexpr double b1 = -0.4;
  constexpr double g0 = -0.2;
  constexpr double g1 = 0.25;
  constexpr double kappa = 0.02;
  constexpr double xi = 0.7;

  rng r(seed);
  std::vector<double> u_group;
  if (group_effect) {
    u_group.resize(n_series);
    for (int g = 0; g < n_series; ++g) u_group[g] = 0.3 * r.norm();
  }
  if (truth != nullptr) {
    *truth = {b0, b1, g0, g1, kappa, xi};
    if (group_effect) truth->insert(truth->end(), u_group.begin(), u_group.end());
  }

  const int n = n_series * T;
  std::vector<int> ser;
  std::vector<double> ord, y, z, w;
  ser.reserve(n);
  ord.reserve(n);
  y.reserve(n);
  z.reserve(n);
  w.reserve(n);

  for (int s_idx = 0; s_idx < n_series; ++s_idx) {
    double f = 0.0;
    const double ug = group_effect ? u_group[s_idx] : 0.0;
    for (int t = 0; t < T; ++t) {
      const double zv = r.norm();
      const double wv = r.norm();
      const double mu = b0 + b1 * zv + ug + f;
      const double sigma = std::exp(g0 + g1 * wv);
      const double e = r.norm() / std::sqrt(2.0 * r.gamma(2.5) / 5.0);
      const double yv = mu + sigma * e;
      const double res = yv - mu;
      const double score = 6.0 * res / (5.0 * sigma * sigma + res * res);
      f = kappa * score + xi * f;
      ser.push_back(s_idx);
      ord.push_back(static_cast<double>(t));
      y.push_back(yv);
      z.push_back(zv);
      w.push_back(wv);
    }
  }

  const std::vector<double> one(n, 1.0);
  le::row_model_spec s;
  s.n_predictors = 4;
  s.y = y;
  s.n_global = 6;
  if (group_effect) {
    s.group = ser;
    s.n_groups = n_series;
    s.group_width = 1;
  }
  s.design = {le::design_column(0, one, 0), le::design_column(0, z, 1), le::design_column(1, one, 2),
              le::design_column(1, w, 3),   le::design_column(2, one, 4), le::design_column(3, one, 5)};
  if (group_effect) s.design.push_back(le::design_group_effect(s, 0, one, 0));
  le::pointwise_node sig;
  sig.kind = le::pointwise_node_kind::link;
  sig.input[0] = 1;
  sig.link = log_link();
  s.nodes = {sig};  // value 4
  s.param_value = {0, 4};
  s.distrib_instance = le::make_row_distrib_instance(
      ld::fixed<ld::coord_of<ld::student_t1_distrib>("nu")>(ld::student_t1_distrib{0, 1, 5}, 5.0));
  s.reduction.kind = le::row_reduction_kind::recursion;
  s.reduction.recursion.series = ser;
  s.reduction.recursion.order = ord;
  s.reduction.recursion.state_predictor = 0;
  s.reduction.recursion.step_value = {2, 3};
  return s;
}

void check_recursion_differences(const std::string& label, const le::row_model& m,
                                 const std::vector<le::penalty_term>& pen,
                                 const std::vector<le::penalty_hyperparameter>& hyper, const std::vector<int>& psi,
                                 const std::vector<double>& x0, const std::vector<double>& u0) {
  constexpr double h = 1e-4;
  const int A = static_cast<int>(u0.size());
  const std::array<le::latent_inverse_route, 3> routes = {
      le::latent_inverse_route::dense, le::latent_inverse_route::selected, le::latent_inverse_route::automatic};

  std::array<double, 3> v_route{};
  std::array<std::vector<double>, 3> g_route;
  std::array<std::vector<double>, 3> h_route;
  std::vector<double> xhat0;

  for (std::size_t r = 0; r < routes.size(); ++r) {
    le::laplace_marginal_criterion<recursive_distribs> crit(m, pen, hyper, psi, {}, x0, tight());
    crit.set_latent_inverse_route(routes[r]);
    lo::optimizer_vector g("g", A);
    lo::dense_curvature_matrix H("H", A, A);
    v_route[r] = crit.value_gradient_curvature(vec(u0), g, H);
    REQUIRE(std::isfinite(v_route[r]));
    g_route[r].assign(g.data(), g.data() + A);
    h_route[r].resize(static_cast<std::size_t>(A) * A);
    for (int a = 0; a < A; ++a)
      for (int b = 0; b < A; ++b) h_route[r][static_cast<std::size_t>(a) + A * b] = H(a, b);
    if (r == 0) xhat0 = crit.inner_point();
  }

  // Central differences of value (for gradient) and of gradient (for Hessian) at step h.
  std::vector<double> fd_g(A, 0.0);
  std::vector<double> fd_h(static_cast<std::size_t>(A) * A, 0.0);
  for (int a = 0; a < A; ++a) {
    std::vector<double> up = u0, um = u0;
    up[a] += h;
    um[a] -= h;
    le::laplace_marginal_criterion<recursive_distribs> cp(m, pen, hyper, psi, {}, xhat0, tight());
    le::laplace_marginal_criterion<recursive_distribs> cm(m, pen, hyper, psi, {}, xhat0, tight());
    lo::optimizer_vector gp("gp", A), gm("gm", A);
    const double vp = cp.value_gradient(vec(up), gp);
    const double vm = cm.value_gradient(vec(um), gm);
    REQUIRE(std::isfinite(vp));
    REQUIRE(std::isfinite(vm));
    fd_g[a] = (vp - vm) / (2.0 * h);
    for (int b = 0; b < A; ++b) fd_h[static_cast<std::size_t>(b) + A * a] = (gp(b) - gm(b)) / (2.0 * h);
  }

  double grad_scale = 0.0, hess_scale = 0.0;
  for (int a = 0; a < A; ++a) {
    grad_scale = std::max(grad_scale, std::abs(g_route[0][a]));
    for (int b = 0; b < A; ++b)
      hess_scale = std::max(hess_scale, std::abs(h_route[0][static_cast<std::size_t>(a) + A * b]));
  }

  double route_v_err = 0.0, route_g_err = 0.0, route_h_err = 0.0;
  for (std::size_t r = 0; r < routes.size(); ++r) {
    double grad_err = 0.0, hess_err = 0.0;
    for (int a = 0; a < A; ++a) {
      grad_err = std::max(grad_err, std::abs(g_route[r][a] - fd_g[a]));
      for (int b = 0; b < A; ++b) {
        const std::size_t idx = static_cast<std::size_t>(a) + A * b;
        hess_err = std::max(hess_err, std::abs(h_route[r][idx] - fd_h[idx]));
      }
    }
    MESSAGE(label, " (", route_label(routes[r]), "): V ", v_route[r], ", grad err ", grad_err, " (scale ", grad_scale,
            "), hess err ", hess_err, " (scale ", hess_scale, ")");
    CHECK(grad_err <= 1e-7 * (1.0 + grad_scale));  // worst measured 2.3e-8 relative (psi = g0, g1)
    CHECK(hess_err <= 1e-7 * (1.0 + hess_scale));  // worst measured 2.0e-8 relative
    if (r > 0) {
      route_v_err = std::max(route_v_err, std::abs(v_route[r] - v_route[0]));
      for (int a = 0; a < A; ++a) {
        route_g_err = std::max(route_g_err, std::abs(g_route[r][a] - g_route[0][a]));
        for (int b = 0; b < A; ++b) {
          const std::size_t idx = static_cast<std::size_t>(a) + A * b;
          route_h_err = std::max(route_h_err, std::abs(h_route[r][idx] - h_route[0][idx]));
        }
      }
    }
  }
  MESSAGE(label, " routes vs dense: V err ", route_v_err, ", grad err ", route_g_err, ", hess err ", route_h_err);
  CHECK(route_v_err <= 1e-10 * (1.0 + std::abs(v_route[0])));
  CHECK(route_g_err <= 1e-10 * (1.0 + grad_scale));
  CHECK(route_h_err <= 1e-10 * (1.0 + hess_scale));
}

}  // namespace

TEST_CASE("engine: recursion criterion against mpmath") {
  if (!engine_test::recursion_outer_on_host) {
    MESSAGE("skipped: the outer passes of a recursion run on the host only");
    return;
  }
  double ref_V[2] = {};
  double ref_dV[2] = {};
  double ref_d2V[2] = {};
  std::array<std::array<double, 9>, 2> ref_xhat{};
  int count_V[2] = {0, 0}, count_dV[2] = {0, 0}, count_d2V[2] = {0, 0}, count_x[2] = {0, 0};

  {
    std::ifstream f(std::string(LAPLACE_REFERENCE_DIR) + "/engine_recursive_criterion.csv");
    REQUIRE(f.good());
    std::string line;
    std::getline(f, line);
    while (std::getline(f, line)) {
      if (line.empty()) continue;
      const auto c = engine_test::detail::split_csv(line);
      const int d = std::stoi(c[0]);
      REQUIRE((d == 0 || d == 1));
      const std::string& kind = c[1];
      const int i = std::stoi(c[2]);
      const double val = engine_test::detail::parse_hex(c[3]) + engine_test::detail::parse_hex(c[4]);
      if (kind == "V") {
        ref_V[d] = val;
        ++count_V[d];
      } else if (kind == "dV") {
        ref_dV[d] = val;
        ++count_dV[d];
      } else if (kind == "d2V") {
        ref_d2V[d] = val;
        ++count_d2V[d];
      } else if (kind == "xhat") {
        REQUIRE((i >= 0 && i < 9));
        ref_xhat[d][static_cast<std::size_t>(i)] = val;
        ++count_x[d];
      }
    }
  }
  for (int d = 0; d < 2; ++d) {
    REQUIRE(count_V[d] == 1);
    REQUIRE(count_dV[d] == 1);
    REQUIRE(count_d2V[d] == 1);
    REQUIRE(count_x[d] == 9);
  }

  const std::vector<double> x_start = {0.3, -0.4, -0.2, 0.25, 0.1, 0.5, 0.0, 0.0, 0.0};
  const double u0 = std::log(0.4);
  const std::array<le::latent_inverse_route, 3> routes = {
      le::latent_inverse_route::dense, le::latent_inverse_route::selected, le::latent_inverse_route::automatic};

  for (int d = 0; d < 2; ++d) {
    const auto s = criterion_reference_spec(static_cast<double>(d));
    const auto m = le::build_row_model(s, 2);
    const std::vector<le::penalty_term> pen = {group_gaussian_prior(s, 0, 0, 1.0)};
    const std::vector<le::penalty_hyperparameter> hyper = {{log_link()}};

    for (const auto route : routes) {
      le::laplace_marginal_criterion<recursive_distribs> crit(m, pen, hyper, {}, {}, x_start, tight());
      crit.set_latent_inverse_route(route);
      lo::optimizer_vector g("g", 1);
      lo::dense_curvature_matrix H("H", 1, 1);
      const double v = crit.value_gradient_curvature(vec({u0}), g, H);
      REQUIRE(std::isfinite(v));
      const auto& xhat = crit.inner_point();
      REQUIRE(xhat.size() == 9);

      const double err_v = std::abs(v - ref_V[d]);
      const double err_g = std::abs(g(0) - ref_dV[d]);
      const double err_h = std::abs(H(0, 0) - ref_d2V[d]);
      double err_x = 0.0;
      for (int i = 0; i < 9; ++i) {
        const double ei = std::abs(xhat[static_cast<std::size_t>(i)] - ref_xhat[d][static_cast<std::size_t>(i)]);
        err_x = std::max(err_x, ei);
        CHECK(ei <= 1e-13 * std::max(1.0, std::abs(ref_xhat[d][static_cast<std::size_t>(i)])));
      }
      MESSAGE("d=", d, " route=", route_label(route), ": |V - ref|=", err_v, " (ref ", ref_V[d], "), |V' - ref|=", err_g,
              " (ref ", ref_dV[d], "), |V'' - ref|=", err_h, " (ref ", ref_d2V[d], "), max |xhat - ref|=", err_x);
      CHECK(err_v <= 1e-13 * std::max(1.0, std::abs(ref_V[d])));  // worst measured 4.3e-13 absolute (d = 1, V near 40)
      CHECK(err_g <= 1e-12 * std::max(1.0, std::abs(ref_dV[d])));  // worst measured 2.4e-13 (d = 1)
      CHECK(err_h <= 1e-11 * std::max(1.0, std::abs(ref_d2V[d])));  // worst measured 2.8e-12 (d = 1)
    }
  }
}

TEST_CASE("engine: recursion criterion against differences") {
  if (!engine_test::recursion_outer_on_host) {
    MESSAGE("skipped: the outer passes of a recursion run on the host only");
    return;
  }
  std::vector<double> truth;
  const auto s = gas_simulated_spec(6, 40, true, 24, &truth);
  std::vector<double> x0 = truth;
  for (int g = 0; g < s.n_groups; ++g) x0[static_cast<std::size_t>(s.n_global + g)] = 0.0;
  const auto m = le::build_row_model(s, 2);
  const std::vector<le::penalty_term> pen = {group_gaussian_prior(s, 0, 0, 1.0)};
  const std::vector<le::penalty_hyperparameter> hyper = {{log_link()}};

  check_recursion_differences("u=(log tau)", m, pen, hyper, {}, x0, {std::log(0.3)});
  check_recursion_differences("u=(log tau, g0, g1)", m, pen, hyper, {2, 3}, x0, {std::log(0.3), -0.2, 0.25});
}

TEST_CASE("engine: recursion criterion with a lasso on kappa") {
  if (!engine_test::recursion_outer_on_host) {
    MESSAGE("skipped: the outer passes of a recursion run on the host only");
    return;
  }
  std::vector<double> truth;
  const auto s = gas_simulated_weak_kappa_spec(6, 40, true, 24, &truth);
  std::vector<double> x0 = truth;
  for (int g = 0; g < s.n_groups; ++g) x0[static_cast<std::size_t>(s.n_global + g)] = 0.0;
  const auto m = le::build_row_model(s, 2);
  const std::vector<le::penalty_term> pen = {
      group_gaussian_prior(s, 0, 0, 1.0),
      univariate_prior(ld::laplace1_distrib{}, 4, 1, 1, {-1}, {0.05}),
      univariate_prior(ld::gaussian1_distrib{}, 5, 1, 1, {-1}, {0.5}),
  };
  const std::vector<le::penalty_hyperparameter> hyper = {{log_link()}};
  const std::vector<double> u0 = {std::log(0.3)};
  constexpr double h = 1e-4;

  // On a recursive model the cubic correction is refused at evaluation, whether set or reached by automatic on the
  // orthant route; none is set explicitly below
  for (const auto corr : {le::marginal_kink_correction::cubic, le::marginal_kink_correction::automatic}) {
    le::laplace_marginal_criterion<recursive_distribs> crit(m, pen, hyper, {}, {}, x0, tight());
    crit.set_kink_correction(corr);
    crit.set_kink_integral(le::marginal_kink_integral::orthant_sum);
    CHECK(crit.kink_correction_in_use() == le::marginal_kink_correction::cubic);
    lo::optimizer_vector g("g", 1);
    CHECK_THROWS_WITH_AS(crit.value(vec(u0)), doctest::Contains("recursion"), std::invalid_argument);
    CHECK_THROWS_WITH_AS(crit.value_gradient(vec(u0), g), doctest::Contains("recursion"), std::invalid_argument);
  }

  auto check_kink_route = [&](const std::string& label, le::marginal_kink_integral integral, int orthant_limit) {
    le::laplace_marginal_criterion<recursive_distribs> crit(m, pen, hyper, {}, {}, x0, tight());
    crit.set_kink_integral(integral);
    crit.set_kink_correction(le::marginal_kink_correction::none);
    if (orthant_limit >= 0) crit.set_kink_orthant_limit(orthant_limit);
    lo::optimizer_vector g0("g0", 1);
    lo::dense_curvature_matrix H0("H0", 1, 1);
    const double v0 = crit.value_gradient_curvature(vec(u0), g0, H0);
    REQUIRE(std::isfinite(v0));
    const std::vector<double> xhat0 = crit.inner_point();
    const bool kappa_at_zero = (xhat0[4] == 0.0);

    le::laplace_marginal_criterion<recursive_distribs> cp(m, pen, hyper, {}, {}, xhat0, tight());
    le::laplace_marginal_criterion<recursive_distribs> cm(m, pen, hyper, {}, {}, xhat0, tight());
    cp.set_kink_integral(integral);
    cm.set_kink_integral(integral);
    cp.set_kink_correction(le::marginal_kink_correction::none);
    cm.set_kink_correction(le::marginal_kink_correction::none);
    if (orthant_limit >= 0) {
      cp.set_kink_orthant_limit(orthant_limit);
      cm.set_kink_orthant_limit(orthant_limit);
    }
    lo::optimizer_vector gp("gp", 1), gm("gm", 1);
    const double vp = cp.value_gradient(vec({u0[0] + h}), gp);
    const double vm = cm.value_gradient(vec({u0[0] - h}), gm);
    REQUIRE(std::isfinite(vp));
    REQUIRE(std::isfinite(vm));

    const double fd_g = (vp - vm) / (2.0 * h);
    const double fd_h = (gp(0) - gm(0)) / (2.0 * h);
    const double err_g = std::abs(g0(0) - fd_g);
    const double err_h = std::abs(H0(0, 0) - fd_h);
    MESSAGE(label, ": V=", v0, ", grad err=", err_g, " (g=", g0(0), "), hess err=", err_h, " (H=", H0(0, 0),
            "), kappa_hat=", xhat0[4], ", kappa_at_zero=", kappa_at_zero);
    CHECK(err_g <= 5e-7 * (1.0 + std::abs(g0(0))));
    CHECK(err_h <= 5e-7 * (1.0 + std::abs(H0(0, 0))));  // worst measured 1.6e-8 relative
  };

  check_kink_route("orthant_sum", le::marginal_kink_integral::orthant_sum, -1);
  check_kink_route("expectation_propagation", le::marginal_kink_integral::expectation_propagation, 0);
}

TEST_CASE("engine: recursion criterion optimizer from two starts") {
  if (!engine_test::recursion_outer_on_host) {
    MESSAGE("skipped: the outer passes of a recursion run on the host only");
    return;
  }
  std::vector<double> truth;
  const auto s = gas_simulated_spec(6, 40, true, 24, &truth);
  std::vector<double> x0 = truth;
  for (int g = 0; g < s.n_groups; ++g) x0[static_cast<std::size_t>(s.n_global + g)] = 0.0;
  const auto m = le::build_row_model(s, 2);
  const std::vector<le::penalty_term> pen = {group_gaussian_prior(s, 0, 0, 1.0)};
  const std::vector<le::penalty_hyperparameter> hyper = {{log_link()}};

  lo::newton_optimizer<> outer;
  outer.stop_rule.tolerance = 1e-12;

  le::laplace_marginal_criterion<recursive_distribs> crit1(m, pen, hyper, {}, {}, x0, tight());
  le::laplace_marginal_criterion<recursive_distribs> crit2(m, pen, hyper, {}, {}, x0, tight());
  const auto r1 = lo::minimize(outer, crit1, vec({std::log(0.1)}));
  const auto r2 = lo::minimize(outer, crit2, vec({std::log(1.0)}));
  REQUIRE(lo::optimizer_succeeded(r1.status));
  REQUIRE(lo::optimizer_succeeded(r2.status));

  const double du = std::abs(r1.point(0) - r2.point(0));
  MESSAGE("two starts: u1=", r1.point(0), " (", r1.iterations, " iters), u2=", r2.point(0), " (", r2.iterations,
          " iters), |u1 - u2|=", du);
  CHECK(du <= 1e-6);
}

TEST_CASE("engine: recursion criterion refusals") {
  std::vector<double> truth;
  const auto s = gas_simulated_spec(3, 10, true, 24, &truth);
  std::vector<double> x0 = truth;
  for (int g = 0; g < s.n_groups; ++g) x0[static_cast<std::size_t>(s.n_global + g)] = 0.0;
  const auto m = le::build_row_model(s, 2);
  const std::vector<le::penalty_term> pen = {group_gaussian_prior(s, 0, 0, 1.0)};
  const std::vector<le::penalty_hyperparameter> hyper = {{log_link()}};

  le::laplace_marginal_criterion<recursive_distribs> crit(m, pen, hyper, {}, {}, x0, tight());
  CHECK_THROWS_AS(crit.set_determinant_information(le::marginal_determinant_information::expected),
                  std::invalid_argument);
}
