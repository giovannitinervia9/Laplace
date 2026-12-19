// Shared helpers of test_recursion_joint_outer*.cpp. The checks are templates on the distrib list: the gas_joint models of
// the outer passes and of the criterion name distrib index 0 (Student t, nu held), the DAX models index 2 (Student
// t), and each unit compiles one distrib.
#pragma once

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
#include <type_traits>
#include <utility>
#include <vector>

namespace joint_outer_test {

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

constexpr bool on_host = std::is_same_v<le::row_model_view::exec, Kokkos::DefaultHostExecutionSpace>;
// Two routes or orders give the same bits on the host; on the device the atomics reorder the sums, so the values
// are compared to a relative bound there (the worst is printed by report_device_equal).
constexpr double device_equal_bound = 1e-13;   // relative to max(1, |a|)
inline double device_equal_worst = 0.0;
inline void check_same_value(double a, double b) {
  if constexpr (on_host) {
    CHECK(a == b);
  } else {
    const double rel = std::fabs(a - b) / std::max(1.0, std::fabs(a));
    device_equal_worst = std::max(device_equal_worst, rel);
    CHECK(rel <= device_equal_bound);
  }
}
inline void report_device_equal(const std::string& label) {
  if constexpr (!on_host) MESSAGE(label, std::string(" device equality worst rel "), device_equal_worst);
  device_equal_worst = 0.0;
}
// DAX model with a scaled joint score, F, g, H, tau, T, TT, q against mpmath: worst 3.5e-14 at d = 0.5, 1.3e-11 at
// d = 1 (TT; H 2.5e-13), as the joint score itself is less accurate at d = 1 (test_recursion_joint_score.cpp)
constexpr double scaled_reference_bound_half = 1e-13;
constexpr double scaled_reference_bound_one = 5e-11;
constexpr double criterion_fd_bound = 2e-5;     // V', V'' against differences, h = 5e-5: the error is the O(h^2)
                                                  // truncation (it falls by 4.00 when h is halved), worst 5.1e-6

inline std::vector<double> perturbed_point(const std::vector<double>& truth) {
  rng r(5);
  std::vector<double> x = truth;
  for (double& v : x) v += 0.05 * r.norm();
  return x;
}

inline void make_w_vectors(int N, std::vector<double>& w1, std::vector<double>& w2) {
  w1.resize(static_cast<std::size_t>(N));
  w2.resize(static_cast<std::size_t>(N));
  for (int c = 0; c < N; ++c) {
    w1[static_cast<std::size_t>(c)] = static_cast<double>(c + 1) / static_cast<double>(N) * 0.3;
    w2[static_cast<std::size_t>(c)] = (c % 2 == 0 ? 1.0 : -1.0) * 0.2;
  }
}

inline void make_v_vectors(int N, std::vector<double>& v1, std::vector<double>& v2) {
  v1.resize(static_cast<std::size_t>(N));
  v2.resize(static_cast<std::size_t>(N));
  for (int c = 0; c < N; ++c) {
    v1[static_cast<std::size_t>(c)] = 0.1 + 0.05 * static_cast<double>(c);
    v2[static_cast<std::size_t>(c)] = (c % 2 == 0 ? 1.0 : -1.0) * 0.15;
  }
}

inline std::vector<double> dense_outer_w(const std::vector<double>& w1, const std::vector<double>& w2) {
  const int N = static_cast<int>(w1.size());
  std::vector<double> W(static_cast<std::size_t>(N) * N, 0.0);
  for (int r = 0; r < N; ++r)
    for (int c = 0; c < N; ++c)
      W[static_cast<std::size_t>(r) * N + c] =
          w1[static_cast<std::size_t>(r)] * w1[static_cast<std::size_t>(c)] +
          w2[static_cast<std::size_t>(r)] * w2[static_cast<std::size_t>(c)];
  return W;
}

inline Kokkos::View<double*, le::row_model_view::mem> pack_information(const le::row_model& m,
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

inline Kokkos::View<double**, Kokkos::LayoutLeft, le::row_model_view::mem> pack_directions(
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

inline double trace_w_layout(const le::row_model& m, const std::vector<double>& W_dense, const double* mat) {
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

inline x0_csv read_x0_csv(const std::string& filename) {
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

inline lo::newton_optimizer<> tight() {
  lo::newton_optimizer<> nt;
  nt.stop_rule.tolerance = 1e-15;
  return nt;
}

inline lo::optimizer_vector vec(const std::vector<double>& v) {
  lo::optimizer_vector x("u", v.size());
  for (std::size_t j = 0; j < v.size(); ++j) x(j) = v[j];
  return x;
}

inline std::string route_label(le::latent_inverse_route r) {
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
inline le::row_model_spec joint_criterion_spec(std::vector<double>* x0) {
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

template <class List>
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
    le::laplace_marginal_criterion<List> crit(m, pen, hyper, psi, {}, x0, tight());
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
    le::laplace_marginal_criterion<List> cp(m, pen, hyper, psi, {}, xhat0, tight());
    le::laplace_marginal_criterion<List> cm(m, pen, hyper, psi, {}, xhat0, tight());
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

template <class List>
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
  const std::vector<double> out = run_outer_order4<List>(m, x, W_dense, dirs);
  REQUIRE(static_cast<int>(out.size()) == lo.size(4));

  const std::vector<double> tau3 = run_outer_tau<List>(m, x, W_dense);
  REQUIRE(static_cast<int>(tau3.size()) == N);
  for (int c = 0; c < N; ++c) check_same_value(out[static_cast<std::size_t>(c)], tau3[static_cast<std::size_t>(c)]);
  report_device_equal(label + " order 3 against order 4");

  // tau against central differences of tr(W H(x)) along each coordinate
  double worst_tau = 0.0, scale_tau = 0.0;
  for (int c = 0; c < N; ++c) {
    std::vector<double> xp = x, xm = x;
    xp[static_cast<std::size_t>(c)] += h;
    xm[static_cast<std::size_t>(c)] -= h;
    const auto Hp = run_list<List>(m, xp, le::row_quantity::observed_information);
    const auto Hm = run_list<List>(m, xm, le::row_quantity::observed_information);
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
    const auto Hp = run_list<List>(m, xp, le::row_quantity::observed_information);
    const auto Hm = run_list<List>(m, xm, le::row_quantity::observed_information);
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
    out_p[static_cast<std::size_t>(b)] = run_outer_order4<List>(m, xp, W_dense, dirs);
    out_m[static_cast<std::size_t>(b)] = run_outer_order4<List>(m, xm, W_dense, dirs);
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

// The DAX models name distrib 2 of joint_distribs, Student t with nu free.
using dax_distribs = only_distrib<ld::student_t1_distrib>;

}  // namespace joint_outer_test
