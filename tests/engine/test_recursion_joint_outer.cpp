// Tests for the order-3 and order-4 outer passes and the Laplace marginal criterion of gas_joint
// recursive row models (Student t, nu = 5): mpmath reference (nested and crossed routes), central
// finite differences, K = 1 identity with gas_pq, nested vs crossed and scratch vs stack route
// agreement, and the marginal criterion against central differences on a simulated panel with a random intercept.
// Host code: the kernels are launched by the library's functions.

#include <doctest/doctest.h>

#include <laplace/engine/marginal_criterion.hpp>
#include <laplace/engine/outer_rows.hpp>

#include "recursion_models.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {

namespace le = laplace::engine;
namespace lo = laplace::optimizers;
namespace ld = laplace::distrib;
using namespace engine_test;

constexpr double outer_reference_bound = 1e-13;   // tau, T, TT, q against mpmath, relative to max(1, |ref|)
constexpr double identity_bound = 5e-15;          // K = 1 gas_joint against gas_pq, relative to max(1, |ref|)
constexpr double fd_tau_bound = 3e-7;
constexpr double fd_T_bound = 5e-7;
constexpr double fd_q_bound = 1e-6;
constexpr double route_bound = 2e-13;             // nested against crossed, scratch against stack
// DAX model with a scaled joint score, F, g, H, tau, T, TT, q against mpmath: worst 3.5e-14 at d = 0.5, 1.3e-11 at
// d = 1 (TT; H 2.5e-13), as the joint score itself is less accurate at d = 1 (test_recursion_joint_score.cpp)
constexpr double scaled_reference_bound_half = 1e-13;
constexpr double scaled_reference_bound_one = 5e-11;
constexpr double criterion_fd_bound = 2e-5;     // V', V'' against differences, h = 5e-5: the error is the O(h^2)
                                                  // truncation (it falls by 4.00 when h is halved), worst 5.1e-6

std::vector<double> perturbed_point(const std::vector<double>& truth) {
  rng r(5);
  std::vector<double> x = truth;
  for (double& v : x) v += 0.05 * r.norm();
  return x;
}

void make_w_vectors(int N, std::vector<double>& w1, std::vector<double>& w2) {
  w1.resize(static_cast<std::size_t>(N));
  w2.resize(static_cast<std::size_t>(N));
  for (int c = 0; c < N; ++c) {
    w1[static_cast<std::size_t>(c)] = static_cast<double>(c + 1) / static_cast<double>(N) * 0.3;
    w2[static_cast<std::size_t>(c)] = (c % 2 == 0 ? 1.0 : -1.0) * 0.2;
  }
}

void make_v_vectors(int N, std::vector<double>& v1, std::vector<double>& v2) {
  v1.resize(static_cast<std::size_t>(N));
  v2.resize(static_cast<std::size_t>(N));
  for (int c = 0; c < N; ++c) {
    v1[static_cast<std::size_t>(c)] = 0.1 + 0.05 * static_cast<double>(c);
    v2[static_cast<std::size_t>(c)] = (c % 2 == 0 ? 1.0 : -1.0) * 0.15;
  }
}

std::vector<double> dense_outer_w(const std::vector<double>& w1, const std::vector<double>& w2) {
  const int N = static_cast<int>(w1.size());
  std::vector<double> W(static_cast<std::size_t>(N) * N, 0.0);
  for (int r = 0; r < N; ++r)
    for (int c = 0; c < N; ++c)
      W[static_cast<std::size_t>(r) * N + c] =
          w1[static_cast<std::size_t>(r)] * w1[static_cast<std::size_t>(c)] +
          w2[static_cast<std::size_t>(r)] * w2[static_cast<std::size_t>(c)];
  return W;
}

Kokkos::View<double*, le::row_model_view::mem> pack_information(const le::row_model& m,
                                                                const std::vector<double>& W_dense) {
  const int N = m.n_coordinates();
  const std::size_t n_pos = m.information_row.size();
  Kokkos::View<double*, le::row_model_view::mem> Wd("W", n_pos);
  auto h = Kokkos::create_mirror_view(Wd);
  for (std::size_t q = 0; q < n_pos; ++q) {
    const int r = m.information_row[q], c = m.information_column[q];
    h(q) = W_dense[static_cast<std::size_t>(r) * N + c];
  }
  Kokkos::deep_copy(Wd, h);
  return Wd;
}

Kokkos::View<double**, Kokkos::LayoutLeft, le::row_model_view::mem> pack_directions(
    int N, const std::vector<std::vector<double>>& dirs) {
  const int A = static_cast<int>(dirs.size());
  Kokkos::View<double**, Kokkos::LayoutLeft, le::row_model_view::mem> V("V", N, A);
  auto h = Kokkos::create_mirror_view(V);
  for (int a = 0; a < A; ++a)
    for (int c = 0; c < N; ++c) h(c, a) = dirs[static_cast<std::size_t>(a)][static_cast<std::size_t>(c)];
  Kokkos::deep_copy(V, h);
  return V;
}

template <class List>
std::vector<double> run_outer_tau(const le::row_model& m, const std::vector<double>& x,
                                  const std::vector<double>& W_dense) {
  const int N = m.n_coordinates();
  Kokkos::View<double*, le::row_model_view::mem> xd("x", N);
  auto hx = Kokkos::create_mirror_view(xd);
  for (int k = 0; k < N; ++k) hx(k) = x[static_cast<std::size_t>(k)];
  Kokkos::deep_copy(xd, hx);
  const auto Wd = pack_information(m, W_dense);
  Kokkos::View<double**, Kokkos::LayoutLeft, le::row_model_view::mem> V("V", N, 1);
  std::vector<double> out;
  le::assemble_outer_row_model<List>(m, 3, xd, Wd, V, 0, out);
  return out;
}

template <class List>
std::vector<double> run_outer_order4(const le::row_model& m, const std::vector<double>& x,
                                     const std::vector<double>& W_dense,
                                     const std::vector<std::vector<double>>& dirs) {
  const int N = m.n_coordinates();
  const int A = static_cast<int>(dirs.size());
  Kokkos::View<double*, le::row_model_view::mem> xd("x", N);
  auto hx = Kokkos::create_mirror_view(xd);
  for (int k = 0; k < N; ++k) hx(k) = x[static_cast<std::size_t>(k)];
  Kokkos::deep_copy(xd, hx);
  const auto Wd = pack_information(m, W_dense);
  const auto Vd = pack_directions(N, dirs);
  std::vector<double> out;
  le::assemble_outer_row_model<List>(m, 4, xd, Wd, Vd, A, out);
  return out;
}

template <class List>
le::row_assembly run_list(const le::row_model& m, const std::vector<double>& x, le::row_quantity q) {
  Kokkos::View<double*, le::row_model_view::mem> xd("x", x.size());
  auto h = Kokkos::create_mirror_view(xd);
  for (std::size_t k = 0; k < x.size(); ++k) h(k) = x[k];
  Kokkos::deep_copy(xd, h);
  le::row_assembly a;
  le::assemble_row_model<List>(m, xd, q, a);
  return a;
}

double trace_w_layout(const le::row_model& m, const std::vector<double>& W_dense, const double* mat) {
  const int N = m.n_coordinates();
  double tr = 0.0;
  for (std::size_t q = 0; q < m.information_row.size(); ++q) {
    const int r = m.information_row[q], c = m.information_column[q];
    const double wq = W_dense[static_cast<std::size_t>(r) * N + c];
    tr += wq * mat[q] * (r != c ? 2.0 : 1.0);
  }
  return tr;
}

// Sets the hook that forces the scratch route for its lifetime, and clears it when leaving the scope.
struct forced_scratch_guard {
  forced_scratch_guard() { le::detail_scratch::force_scratch_route = true; }
  ~forced_scratch_guard() { le::detail_scratch::force_scratch_route = false; }
  forced_scratch_guard(const forced_scratch_guard&) = delete;
  forced_scratch_guard& operator=(const forced_scratch_guard&) = delete;
};

struct x0_csv {
  std::map<std::tuple<std::string, int>, double> x0;
};

x0_csv read_x0_csv(const std::string& filename) {
  x0_csv out;
  std::ifstream f(std::string(LAPLACE_REFERENCE_DIR) + "/" + filename);
  REQUIRE(f.good());
  std::string line;
  std::getline(f, line);
  while (std::getline(f, line)) {
    if (line.empty()) continue;
    const auto c = detail::split_csv(line);
    if (c[2] != "x0") continue;
    const double v = detail::parse_hex(c[5]) + detail::parse_hex(c[6]);
    const int i = std::stoi(c[3]);
    out.x0[{c[0], i}] = v;
  }
  return out;
}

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

// Reference gas_joint (j1_cross_stationary filter) Student t (nu = 5) specification on the three-series criterion
// dataset.
// The criterion's model: the simulated 6 x 40 panel of joint_simulated_spec shape 0 (Student t, mu and log sigma
// filtered, cross loadings) with a random intercept per series on the location; x0 is the truth with zero effects.
le::row_model_spec joint_criterion_spec(std::vector<double>* x0) {
  std::vector<double> truth;
  le::row_model_spec s = engine_test::joint_simulated_spec(6, 40, 0, 7, &truth);
  s.group = s.reduction.recursion.series;
  s.n_groups = 6;
  s.group_width = 1;
  const std::vector<double> one(s.y.size(), 1.0);
  s.design.push_back(le::design_group_effect(s, 0, one, 0));
  *x0 = truth;
  x0->resize(truth.size() + 6, 0.0);
  return s;
}

void check_recursion_differences(const std::string& label, const le::row_model& m,
                                 const std::vector<le::penalty_term>& pen,
                                 const std::vector<le::penalty_hyperparameter>& hyper, const std::vector<int>& psi,
                                 const std::vector<double>& x0, const std::vector<double>& u0) {
  constexpr double h = 5e-5;
  const int A = static_cast<int>(u0.size());
  const std::array<le::latent_inverse_route, 3> routes = {
      le::latent_inverse_route::dense, le::latent_inverse_route::selected, le::latent_inverse_route::automatic};

  std::array<double, 3> v_route{};
  std::array<std::vector<double>, 3> g_route;
  std::array<std::vector<double>, 3> h_route;
  std::vector<double> xhat0;

  for (std::size_t r = 0; r < routes.size(); ++r) {
    le::laplace_marginal_criterion<joint_distribs> crit(m, pen, hyper, psi, {}, x0, tight());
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
    le::laplace_marginal_criterion<joint_distribs> cp(m, pen, hyper, psi, {}, xhat0, tight());
    le::laplace_marginal_criterion<joint_distribs> cm(m, pen, hyper, psi, {}, xhat0, tight());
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
    CHECK(grad_err <= criterion_fd_bound * (1.0 + grad_scale));
    CHECK(hess_err <= criterion_fd_bound * (1.0 + hess_scale));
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
  CHECK(route_v_err <= 1e-12 * (1.0 + std::abs(v_route[0])));
  CHECK(route_g_err <= 1e-12 * (1.0 + grad_scale));
  CHECK(route_h_err <= 1e-12 * (1.0 + hess_scale));
}

void check_joint_outer_differences(const std::string& label, const le::row_model& m, const std::vector<double>& x) {
  constexpr double h = 1e-5;
  const int N = m.n_coordinates();
  const int n_pos = static_cast<int>(m.information_row.size());
  std::vector<double> w1, w2, v1, v2;
  make_w_vectors(N, w1, w2);
  make_v_vectors(N, v1, v2);
  const std::vector<double> W_dense = dense_outer_w(w1, w2);
  const std::vector<std::vector<double>> dirs = {v1, v2};

  const le::outer_pass_layout lo{N, 2, m.view.information_size};
  const std::vector<double> out = run_outer_order4<joint_distribs>(m, x, W_dense, dirs);
  REQUIRE(static_cast<int>(out.size()) == lo.size(4));

  const std::vector<double> tau3 = run_outer_tau<joint_distribs>(m, x, W_dense);
  REQUIRE(static_cast<int>(tau3.size()) == N);
  for (int c = 0; c < N; ++c) CHECK(out[static_cast<std::size_t>(c)] == tau3[static_cast<std::size_t>(c)]);

  // tau against central differences of tr(W H(x)) along each coordinate
  double worst_tau = 0.0, scale_tau = 0.0;
  for (int c = 0; c < N; ++c) {
    std::vector<double> xp = x, xm = x;
    xp[static_cast<std::size_t>(c)] += h;
    xm[static_cast<std::size_t>(c)] -= h;
    const auto Hp = run_list<joint_distribs>(m, xp, le::row_quantity::observed_information);
    const auto Hm = run_list<joint_distribs>(m, xm, le::row_quantity::observed_information);
    const double tr_p = trace_w_layout(m, W_dense, Hp.information.data());
    const double tr_m = trace_w_layout(m, W_dense, Hm.information.data());
    const double fd = (tr_p - tr_m) / (2.0 * h);
    const double got = tau3[static_cast<std::size_t>(c)];
    worst_tau = std::max(worst_tau, std::fabs(got - fd));
    scale_tau = std::max(scale_tau, std::fabs(got));
  }
  REQUIRE(scale_tau > 0.0);
  CHECK(worst_tau <= fd_tau_bound * scale_tau);
  MESSAGE(label, " tau: fd max rel ", worst_tau / scale_tau);

  // T[v_a] against central differences of H along v_a
  double worst_T = 0.0, scale_T = 0.0;
  for (int a = 0; a < 2; ++a) {
    std::vector<double> xp = x, xm = x;
    for (int c = 0; c < N; ++c) {
      xp[static_cast<std::size_t>(c)] += h * dirs[static_cast<std::size_t>(a)][static_cast<std::size_t>(c)];
      xm[static_cast<std::size_t>(c)] -= h * dirs[static_cast<std::size_t>(a)][static_cast<std::size_t>(c)];
    }
    const auto Hp = run_list<joint_distribs>(m, xp, le::row_quantity::observed_information);
    const auto Hm = run_list<joint_distribs>(m, xm, le::row_quantity::observed_information);
    const int td = lo.third_direction(a);
    for (int q = 0; q < n_pos; ++q) {
      const double fd = (Hp.information[static_cast<std::size_t>(q)] - Hm.information[static_cast<std::size_t>(q)]) /
                        (2.0 * h);
      const double got = out[static_cast<std::size_t>(td + q)];
      worst_T = std::max(worst_T, std::fabs(got - fd));
      scale_T = std::max(scale_T, std::fabs(got));
    }
  }
  REQUIRE(scale_T > 0.0);
  CHECK(worst_T <= fd_T_bound * scale_T);
  MESSAGE(label, " T: fd max rel ", worst_T / scale_T);

  // q_ab against central differences of tr(W T[v_a](x)) along v_b
  std::vector<std::vector<double>> out_p(2), out_m(2);
  for (int b = 0; b < 2; ++b) {
    std::vector<double> xp = x, xm = x;
    for (int c = 0; c < N; ++c) {
      xp[static_cast<std::size_t>(c)] += h * dirs[static_cast<std::size_t>(b)][static_cast<std::size_t>(c)];
      xm[static_cast<std::size_t>(c)] -= h * dirs[static_cast<std::size_t>(b)][static_cast<std::size_t>(c)];
    }
    out_p[static_cast<std::size_t>(b)] = run_outer_order4<joint_distribs>(m, xp, W_dense, dirs);
    out_m[static_cast<std::size_t>(b)] = run_outer_order4<joint_distribs>(m, xm, W_dense, dirs);
  }
  double worst_q = 0.0, scale_q = 0.0;
  for (int a = 0; a < 2; ++a) {
    for (int b = a; b < 2; ++b) {
      const int ab = le::packed_pair(a, b, 2);
      const int td = lo.third_direction(a);
      const double tr_p = trace_w_layout(m, W_dense, out_p[static_cast<std::size_t>(b)].data() + td);
      const double tr_m = trace_w_layout(m, W_dense, out_m[static_cast<std::size_t>(b)].data() + td);
      const double fd = (tr_p - tr_m) / (2.0 * h);
      const double got = out[static_cast<std::size_t>(lo.fourth_pair(ab))];
      worst_q = std::max(worst_q, std::fabs(got - fd));
      scale_q = std::max(scale_q, std::fabs(got));
    }
  }
  REQUIRE(scale_q > 0.0);
  CHECK(worst_q <= fd_q_bound * scale_q);
  MESSAGE(label, " q: fd max rel ", worst_q / scale_q);

  // T[v_a, v_b] against dense T[v_a] * v_b
  double worst_TT = 0.0, scale_TT = 0.0;
  for (int a = 0; a < 2; ++a) {
    std::vector<double> T_dense(static_cast<std::size_t>(N) * N, 0.0);
    const int td = lo.third_direction(a);
    for (int q = 0; q < n_pos; ++q) {
      const int r = m.information_row[static_cast<std::size_t>(q)];
      const int c = m.information_column[static_cast<std::size_t>(q)];
      const double v = out[static_cast<std::size_t>(td + q)];
      T_dense[static_cast<std::size_t>(r) * N + c] = v;
      T_dense[static_cast<std::size_t>(c) * N + r] = v;
    }
    for (int b = a; b < 2; ++b) {
      const int ab = le::packed_pair(a, b, 2);
      const int tp = lo.third_pair(ab);
      for (int c = 0; c < N; ++c) {
        double ref = 0.0;
        for (int s = 0; s < N; ++s)
          ref += T_dense[static_cast<std::size_t>(c) * N + s] *
                 dirs[static_cast<std::size_t>(b)][static_cast<std::size_t>(s)];
        const double got = out[static_cast<std::size_t>(tp + c)];
        worst_TT = std::max(worst_TT, std::fabs(got - ref));
        scale_TT = std::max(scale_TT, std::fabs(got));
      }
    }
  }
  REQUIRE(scale_TT > 0.0);
  CHECK(worst_TT <= 1e-14 * scale_TT);
  MESSAGE(label, " TT: max rel ", worst_TT / scale_TT);
}

}  // namespace

TEST_CASE("engine: gas_joint outer passes against mpmath") {
  std::map<std::tuple<std::string, std::string, int>, double> ref_vec;
  std::map<std::tuple<std::string, std::string, int>, double> ref_tau;
  std::map<std::tuple<std::string, std::string, int, int>, double> ref_T;
  std::map<std::tuple<std::string, std::string, int, int>, double> ref_TT;
  std::map<std::tuple<std::string, std::string, int>, double> ref_q;
  {
    std::ifstream f(std::string(LAPLACE_REFERENCE_DIR) + "/engine_recursive_joint_outer.csv");
    REQUIRE(f.good());
    std::string line;
    std::getline(f, line);
    while (std::getline(f, line)) {
      if (line.empty()) continue;
      const auto c = detail::split_csv(line);
      const double v = detail::parse_hex(c[5]) + detail::parse_hex(c[6]);
      const int i = std::stoi(c[3]);
      const int j = std::stoi(c[4]);
      if (c[2] == "tau") ref_tau[{c[0], c[1], i}] = v;
      else if (c[2] == "T") ref_T[{c[0], c[1], i, j}] = v;
      else if (c[2] == "TT") ref_TT[{c[0], c[1], i, j}] = v;
      else if (c[2] == "q") ref_q[{c[0], c[1], i}] = v;
      else ref_vec[{c[0], c[2], i}] = v;
    }
  }

  const x0_csv joint_x0 = read_x0_csv("engine_recursive_joint.csv");
  const std::string dstr("0");

  for (const char* model : {"j1_cross_stationary", "j3_driver_given", "j5_cross_persistence"}) {
    const std::string mname(model);
    for (const bool crossed : {false, true}) {
      const std::string rlabel = crossed ? "crossed" : "nested";
      const le::row_model_spec s = joint_reference_spec(mname, crossed);
      const le::row_model m = le::build_row_model(s, 2, 16);
      CHECK(m.rec.crossed == crossed);
      const int N = m.n_coordinates();

      std::vector<double> x0(static_cast<std::size_t>(N));
      std::vector<double> w1(static_cast<std::size_t>(N)), w2(static_cast<std::size_t>(N));
      std::vector<double> v1(static_cast<std::size_t>(N)), v2(static_cast<std::size_t>(N));
      for (int c = 0; c < N; ++c) {
        x0[static_cast<std::size_t>(c)] = joint_x0.x0.at({mname, c});
        w1[static_cast<std::size_t>(c)] = ref_vec.at({mname, "w1", c});
        w2[static_cast<std::size_t>(c)] = ref_vec.at({mname, "w2", c});
        v1[static_cast<std::size_t>(c)] = ref_vec.at({mname, "v1", c});
        v2[static_cast<std::size_t>(c)] = ref_vec.at({mname, "v2", c});
      }
      const std::vector<double> W_dense = dense_outer_w(w1, w2);
      const std::vector<std::vector<double>> dirs = {v1, v2};

      const le::outer_pass_layout lo{N, 2, m.view.information_size};
      const std::vector<double> tau3 = run_outer_tau<joint_distribs>(m, x0, W_dense);
      REQUIRE(static_cast<int>(tau3.size()) == N);
      const std::vector<double> out = run_outer_order4<joint_distribs>(m, x0, W_dense, dirs);
      REQUIRE(static_cast<int>(out.size()) == lo.size(4));

      double worst_tau3 = 0.0, worst_tau4 = 0.0;
      for (int c = 0; c < N; ++c) {
        const double r = ref_tau.at({mname, dstr, c});
        const double g3 = tau3[static_cast<std::size_t>(c)];
        const double g4 = out[static_cast<std::size_t>(lo.tau() + c)];
        CHECK(g3 == g4);
        const double rel3 = std::fabs(g3 - r) / std::max(1.0, std::fabs(r));
        const double rel4 = std::fabs(g4 - r) / std::max(1.0, std::fabs(r));
        worst_tau3 = std::max(worst_tau3, rel3);
        worst_tau4 = std::max(worst_tau4, rel4);
        CHECK(rel3 <= outer_reference_bound);
        CHECK(rel4 <= outer_reference_bound);
      }

      double worst_T = 0.0;
      const int n_pos = static_cast<int>(m.information_row.size());
      for (int a = 0; a < 2; ++a) {
        const int td = lo.third_direction(a);
        for (int q = 0; q < n_pos; ++q) {
          const int row = m.information_row[static_cast<std::size_t>(q)];
          const int col = m.information_column[static_cast<std::size_t>(q)];
          const double r = ref_T.at({mname, dstr, a, row * N + col});
          const double got = out[static_cast<std::size_t>(td + q)];
          const double rel = std::fabs(got - r) / std::max(1.0, std::fabs(r));
          worst_T = std::max(worst_T, rel);
          CHECK(rel <= outer_reference_bound);
        }
      }

      double worst_TT = 0.0;
      for (int ab = 0; ab < 3; ++ab) {
        const int tp = lo.third_pair(ab);
        for (int c = 0; c < N; ++c) {
          const double r = ref_TT.at({mname, dstr, ab, c});
          const double got = out[static_cast<std::size_t>(tp + c)];
          const double rel = std::fabs(got - r) / std::max(1.0, std::fabs(r));
          worst_TT = std::max(worst_TT, rel);
          CHECK(rel <= outer_reference_bound);
        }
      }

      double worst_q = 0.0;
      for (int ab = 0; ab < 3; ++ab) {
        const double r = ref_q.at({mname, dstr, ab});
        const double got = out[static_cast<std::size_t>(lo.fourth_pair(ab))];
        const double rel = std::fabs(got - r) / std::max(1.0, std::fabs(r));
        worst_q = std::max(worst_q, rel);
        CHECK(rel <= outer_reference_bound);
      }

      MESSAGE(mname, " d=", dstr, " ", rlabel, ": tau3=", worst_tau3, ", tau4=", worst_tau4, ", T=", worst_T,
              ", TT=", worst_TT, ", q=", worst_q);
    }
  }
}

TEST_CASE("engine: gas_joint outer passes against differences" * doctest::test_suite("slow")) {
  for (const int shape : {0, 1}) {
    std::vector<double> truth;
    const le::row_model_spec s_base = joint_simulated_spec(6, 40, shape, 7, &truth);
    for (const bool crossed : {false, true}) {
      le::row_model_spec s = s_base;
      s.reduction.recursion.force_union = crossed;
      const le::row_model m = le::build_row_model(s, 2, 16);
      CHECK(m.rec.crossed == crossed);
      const std::string label =
          "gas_joint(shape=" + std::to_string(shape) + ") " + std::string(crossed ? "crossed" : "nested");
      check_joint_outer_differences(label, m, truth);
    }
  }
}

TEST_CASE("engine: gas_joint with K = 1 outer passes equal gas_pq") {
  const x0_csv gaspq_x0 = read_x0_csv("engine_recursive_gaspq.csv");
  const std::pair<const char*, double> d_cases[] = {{"0", 0.0}, {"1", 1.0}};

  for (const char* model : {"p2q1_free", "p2q2_shared_level"}) {
    const std::string mname(model);
    for (const auto& dc : d_cases) {
      const std::string dstr(dc.first);
      const double dval = dc.second;
      const le::row_model_spec s_pq = gaspq_reference_spec(mname, dval);
      le::row_model_spec s_jt = s_pq;
      const int p = s_pq.reduction.recursion.score_lags;
      const int q = s_pq.reduction.recursion.state_lags;
      s_jt.reduction.recursion.step = 2;
      s_jt.reduction.recursion.score_lags = 1;
      s_jt.reduction.recursion.state_lags = 1;
      s_jt.reduction.recursion.step_slot.clear();
      s_jt.reduction.recursion.filtered_predictors = {s_pq.reduction.recursion.state_predictor};
      s_jt.reduction.recursion.driver_predictors.clear();
      s_jt.reduction.recursion.terms.clear();
      for (int i = 0; i < p; ++i) {
        s_jt.reduction.recursion.terms.push_back(
            {0, le::row_recursion_source::score, 0, i + 1,
             s_pq.reduction.recursion.step_slot[static_cast<std::size_t>(i)]});
      }
      for (int j = 0; j < q; ++j) {
        s_jt.reduction.recursion.terms.push_back(
            {0, le::row_recursion_source::level, 0, j + 1,
             s_pq.reduction.recursion.step_slot[static_cast<std::size_t>(p + j)]});
      }
      if (s_pq.reduction.recursion.level_slot >= 0) {
        s_jt.reduction.recursion.level_slots = {s_pq.reduction.recursion.level_slot};
      }
      s_jt.reduction.recursion.level_slot = -1;
      if (s_pq.reduction.recursion.start == le::row_recursion_start::free) {
        s_jt.reduction.recursion.start_slots = {s_pq.reduction.recursion.start_slot};
      }
      s_jt.reduction.recursion.start_slot = -1;

      const le::row_model m_pq = le::build_row_model(s_pq, 2, 16);
      const le::row_model m_jt = le::build_row_model(s_jt, 2, 16);
      const int N = m_pq.n_coordinates();
      REQUIRE(m_jt.n_coordinates() == N);
      REQUIRE(m_jt.information_row == m_pq.information_row);
      REQUIRE(m_jt.information_column == m_pq.information_column);

      std::vector<double> x0(static_cast<std::size_t>(N));
      for (int c = 0; c < N; ++c) x0[static_cast<std::size_t>(c)] = gaspq_x0.x0.at({mname, c});
      std::vector<double> w1, w2, v1, v2;
      make_w_vectors(N, w1, w2);
      make_v_vectors(N, v1, v2);
      const std::vector<double> W_dense = dense_outer_w(w1, w2);
      const std::vector<std::vector<double>> dirs = {v1, v2};

      const std::vector<double> tau_pq = run_outer_tau<joint_distribs>(m_pq, x0, W_dense);
      const std::vector<double> tau_jt = run_outer_tau<joint_distribs>(m_jt, x0, W_dense);
      REQUIRE(tau_jt.size() == tau_pq.size());
      double worst3 = 0.0;
      for (std::size_t i = 0; i < tau_pq.size(); ++i) {
        const double rel = std::fabs(tau_jt[i] - tau_pq[i]) / std::max(1.0, std::fabs(tau_pq[i]));
        worst3 = std::max(worst3, rel);
        CHECK(rel <= identity_bound);
      }

      const std::vector<double> out_pq = run_outer_order4<joint_distribs>(m_pq, x0, W_dense, dirs);
      const std::vector<double> out_jt = run_outer_order4<joint_distribs>(m_jt, x0, W_dense, dirs);
      REQUIRE(out_jt.size() == out_pq.size());
      double worst4 = 0.0;
      for (std::size_t i = 0; i < out_pq.size(); ++i) {
        const double rel = std::fabs(out_jt[i] - out_pq[i]) / std::max(1.0, std::fabs(out_pq[i]));
        worst4 = std::max(worst4, rel);
        CHECK(rel <= identity_bound);
      }

      MESSAGE("gas_joint(K=1) vs gas_pq outer ", mname, " d=", dstr, ": order3=", worst3, ", order4=", worst4);
    }
  }
}

TEST_CASE("engine: gas_joint outer nested and crossed routes agree, scratch equals stack") {
  for (const int shape : {0, 1}) {
    std::vector<double> truth;
    const le::row_model_spec s_nested = joint_simulated_spec(6, 40, shape, 7, &truth);
    le::row_model_spec s_crossed = s_nested;
    s_crossed.reduction.recursion.force_union = true;

    const le::row_model m_nested = le::build_row_model(s_nested, 2, 16);
    const le::row_model m_crossed = le::build_row_model(s_crossed, 2, 16);
    CHECK(!m_nested.rec.crossed);
    CHECK(m_crossed.rec.crossed);
    REQUIRE(m_nested.view.information_size == m_crossed.view.information_size);

    const int N = m_nested.n_coordinates();
    const int n_pos = m_nested.view.information_size;
    std::map<std::pair<int, int>, int> crossed_pos;
    for (int q = 0; q < n_pos; ++q)
      crossed_pos[{m_crossed.information_row[static_cast<std::size_t>(q)],
                   m_crossed.information_column[static_cast<std::size_t>(q)]}] = q;
    std::vector<int> nested_to_crossed(static_cast<std::size_t>(n_pos));
    for (int q = 0; q < n_pos; ++q) {
      const auto it = crossed_pos.find({m_nested.information_row[static_cast<std::size_t>(q)],
                                        m_nested.information_column[static_cast<std::size_t>(q)]});
      REQUIRE(it != crossed_pos.end());
      nested_to_crossed[static_cast<std::size_t>(q)] = it->second;
    }

    const std::vector<double> x = perturbed_point(truth);
    std::vector<double> w1, w2, v1, v2;
    make_w_vectors(N, w1, w2);
    make_v_vectors(N, v1, v2);
    const std::vector<double> W_dense = dense_outer_w(w1, w2);
    const std::vector<std::vector<double>> dirs = {v1, v2};

    const std::vector<double> stack_nested = run_outer_order4<joint_distribs>(m_nested, x, W_dense, dirs);
    CHECK(m_nested.view.outer_route_taken == le::row_accumulator_route::stack);

    const std::vector<double> stack_crossed = run_outer_order4<joint_distribs>(m_crossed, x, W_dense, dirs);
    CHECK(m_crossed.view.outer_route_taken == le::row_accumulator_route::stack);

    const le::outer_pass_layout lo{N, 2, n_pos};
    REQUIRE(static_cast<int>(stack_nested.size()) == lo.size(4));
    REQUIRE(static_cast<int>(stack_crossed.size()) == lo.size(4));
    double worst_route = 0.0;
    auto check_pair = [&](double vn, double vc) {
      const double rel = std::fabs(vc - vn) / std::max(1.0, std::fabs(vn));
      worst_route = std::max(worst_route, rel);
      CHECK(rel <= route_bound);
    };
    for (int c = 0; c < N; ++c)
      check_pair(stack_nested[static_cast<std::size_t>(lo.tau() + c)],
                 stack_crossed[static_cast<std::size_t>(lo.tau() + c)]);
    for (int a = 0; a < 2; ++a) {
      const int td = lo.third_direction(a);
      for (int q = 0; q < n_pos; ++q)
        check_pair(stack_nested[static_cast<std::size_t>(td + q)],
                   stack_crossed[static_cast<std::size_t>(td + nested_to_crossed[static_cast<std::size_t>(q)])]);
    }
    for (int ab = 0; ab < 3; ++ab) {
      const int tp = lo.third_pair(ab);
      for (int c = 0; c < N; ++c)
        check_pair(stack_nested[static_cast<std::size_t>(tp + c)],
                   stack_crossed[static_cast<std::size_t>(tp + c)]);
      check_pair(stack_nested[static_cast<std::size_t>(lo.fourth_pair(ab))],
                 stack_crossed[static_cast<std::size_t>(lo.fourth_pair(ab))]);
    }

    std::vector<double> scratch_nested, scratch_crossed;
    {
      forced_scratch_guard guard;
      scratch_nested = run_outer_order4<joint_distribs>(m_nested, x, W_dense, dirs);
      CHECK(m_nested.view.outer_route_taken == le::row_accumulator_route::scratch);
      scratch_crossed = run_outer_order4<joint_distribs>(m_crossed, x, W_dense, dirs);
      CHECK(m_crossed.view.outer_route_taken == le::row_accumulator_route::scratch);
    }

    REQUIRE(scratch_nested.size() == stack_nested.size());
    REQUIRE(scratch_crossed.size() == stack_crossed.size());
    double worst_scratch_nested = 0.0, worst_scratch_crossed = 0.0;
    for (std::size_t i = 0; i < stack_nested.size(); ++i) {
      // not ==: the outer passes add through a ScatterView, whose thread reduction order differs between RangePolicy
      // (stack) and TeamPolicy (scratch)
      const double rn = std::fabs(scratch_nested[i] - stack_nested[i]) / std::max(1.0, std::fabs(stack_nested[i]));
      const double rc = std::fabs(scratch_crossed[i] - stack_crossed[i]) / std::max(1.0, std::fabs(stack_crossed[i]));
      worst_scratch_nested = std::max(worst_scratch_nested, rn);
      worst_scratch_crossed = std::max(worst_scratch_crossed, rc);
      CHECK(rn <= route_bound);
      CHECK(rc <= route_bound);
    }
    MESSAGE("gas_joint outer (shape=", shape, ") nested vs crossed max rel: ", worst_route,
            ", scratch vs stack nested: ", worst_scratch_nested, ", crossed: ", worst_scratch_crossed);
  }
}

TEST_CASE("engine: gas_joint criterion against differences") {
  std::vector<double> x0;
  const auto s = joint_criterion_spec(&x0);
  const auto m = le::build_row_model(s, 2);
  const std::vector<le::penalty_term> pen = {group_gaussian_prior(s, 0, 0, 1.0)};
  const std::vector<le::penalty_hyperparameter> hyper = {{log_link()}};

  check_recursion_differences("u=(log tau)", m, pen, hyper, {}, x0, {std::log(0.3)});
  check_recursion_differences("u=(log tau, g0, g1)", m, pen, hyper, {2, 3}, x0, {std::log(0.3), -0.2, 0.25});
}


// The DAX-shaped model with the joint score I^(-d) s over (log sigma, log nu), d = 1 and 0.5
// (tools/reference/engine_recursive_joint_scaled.py)
TEST_CASE("engine: gas_joint with a scaled joint score against mpmath") {
  std::map<std::tuple<std::string, std::string, int, int>, double> ref;
  {
    std::ifstream f(std::string(LAPLACE_REFERENCE_DIR) + "/engine_recursive_joint_scaled.csv");
    REQUIRE(f.good());
    std::string line;
    std::getline(f, line);
    while (std::getline(f, line)) {
      if (line.empty()) continue;
      const auto c = detail::split_csv(line);
      ref[{c[1], c[2], std::stoi(c[3]), std::stoi(c[4])}] = detail::parse_hex(c[5]) + detail::parse_hex(c[6]);
    }
  }
  auto rel = [](double got, double r) { return std::fabs(got - r) / std::max(1.0, std::fabs(r)); };
  for (const std::string dstr : {"1", "0.5"}) {
    const double scaled_reference_bound = dstr == "1" ? scaled_reference_bound_one : scaled_reference_bound_half;
    for (const bool crossed : {false, true}) {
      const le::row_model m = le::build_row_model(dax_reference_spec(std::stod(dstr), crossed), 3, 16);
      CHECK(m.rec.crossed == crossed);
      const int N = m.n_coordinates();
      REQUIRE(N == 11);
      std::vector<double> x0(11), w1(11), w2(11), v1(11), v2(11);
      for (int c = 0; c < N; ++c) {
        x0[static_cast<std::size_t>(c)] = ref.at({"-", "x0", c, 0});
        w1[static_cast<std::size_t>(c)] = ref.at({"-", "w1", c, 0});
        w2[static_cast<std::size_t>(c)] = ref.at({"-", "w2", c, 0});
        v1[static_cast<std::size_t>(c)] = ref.at({"-", "v1", c, 0});
        v2[static_cast<std::size_t>(c)] = ref.at({"-", "v2", c, 0});
      }
      const auto va = run_list<joint_distribs>(m, x0, le::row_quantity::value);
      const auto ga = run_list<joint_distribs>(m, x0, le::row_quantity::gradient);
      const auto Ha = run_list<joint_distribs>(m, x0, le::row_quantity::observed_information);
      const std::vector<double> Hd = dense_information(m, Ha);
      double wF = rel(va.value, ref.at({dstr, "F", 0, 0})), wg = 0.0, wH = 0.0;
      for (int c = 0; c < N; ++c) wg = std::max(wg, rel(ga.gradient[static_cast<std::size_t>(c)], ref.at({dstr, "g", c, 0})));
      for (int r = 0; r < N; ++r)
        for (int c = 0; c <= r; ++c)
          wH = std::max(wH, rel(Hd[static_cast<std::size_t>(r * N + c)], ref.at({dstr, "H", r, c})));
      CHECK(wF <= scaled_reference_bound);
      CHECK(wg <= scaled_reference_bound);
      CHECK(wH <= scaled_reference_bound);

      const std::vector<double> W_dense = dense_outer_w(w1, w2);
      const le::outer_pass_layout lo{N, 2, m.view.information_size};
      const std::vector<double> out = run_outer_order4<joint_distribs>(m, x0, W_dense, {v1, v2});
      double wt = 0.0, wT = 0.0, wTT = 0.0, wq = 0.0;
      for (int c = 0; c < N; ++c) wt = std::max(wt, rel(out[static_cast<std::size_t>(lo.tau() + c)], ref.at({dstr, "tau", c, 0})));
      const int n_pos = static_cast<int>(m.information_row.size());
      for (int a = 0; a < 2; ++a)
        for (int q = 0; q < n_pos; ++q) {
          const int row = m.information_row[static_cast<std::size_t>(q)];
          const int col = m.information_column[static_cast<std::size_t>(q)];
          wT = std::max(wT, rel(out[static_cast<std::size_t>(lo.third_direction(a) + q)], ref.at({dstr, "T", a, row * N + col})));
        }
      for (int ab = 0; ab < 3; ++ab) {
        for (int c = 0; c < N; ++c)
          wTT = std::max(wTT, rel(out[static_cast<std::size_t>(lo.third_pair(ab) + c)], ref.at({dstr, "TT", ab, c})));
        wq = std::max(wq, rel(out[static_cast<std::size_t>(lo.fourth_pair(ab))], ref.at({dstr, "q", ab, 0})));
      }
      CHECK(wt <= scaled_reference_bound);
      CHECK(wT <= scaled_reference_bound);
      CHECK(wTT <= scaled_reference_bound);
      CHECK(wq <= scaled_reference_bound);
      MESSAGE("dax d=", dstr, crossed ? " crossed" : " nested", ": F=", wF, ", g=", wg, ", H=", wH, ", tau=", wt,
              ", T=", wT, ", TT=", wTT, ", q=", wq);
    }
  }
}

TEST_CASE("engine: gas_joint with a scaled joint score, outer passes and criterion against differences") {
  const std::vector<double> x0 = {0.3, -0.4, -0.2, 0.25, 1.8, 0.1, 0.5, 0.1, 0.4, 0.05, 0.03};
  for (const double d : {1.0, 0.5}) {
    const le::row_model m = le::build_row_model(dax_reference_spec(d), 3, 16);
    check_joint_outer_differences("dax d=" + std::to_string(d), m, x0);
  }
  // criterion at d = 0.5 on a 6 x 40 panel with a random intercept on eta_0, from near the inner mode: on the
  // 2 x 5 data and on smaller panels (3 x 8, 4 x 10) the inner Newton fit fails at d = 0.5 and 1 (log nu runs
  // off), and on this panel it fails at d = 1
  const le::row_model_spec s = dax_reference_spec(0.5, false, true, "engine_recursive_joint_scaled_data.csv");
  const le::row_model mg = le::build_row_model(s, 3, 16);
  const std::vector<double> xg = {0.320, -0.432, -0.080, -0.053, 9.436, -0.0097, 0.443, 1.145, 0.966,
                                  -0.066, 1.347,  0.242,  -0.182, -0.088, 0.053,   -0.122, 0.096};
  REQUIRE(mg.n_coordinates() == static_cast<int>(xg.size()));
  const std::vector<le::penalty_term> pen = {group_gaussian_prior(s, 0, 0, 1.0)};
  const std::vector<le::penalty_hyperparameter> hyper = {{log_link()}};
  check_recursion_differences("dax d=0.5 criterion", mg, pen, hyper, {}, xg, {std::log(0.4)});
}
