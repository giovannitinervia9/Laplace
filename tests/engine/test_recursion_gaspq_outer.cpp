// Tests for the order-3 and order-4 outer passes and the Laplace marginal criterion of gas_pq
// recursive row models (Student t, nu = 5): mpmath reference (nested and crossed routes),
// gas_pq(1, 1) identity with gas, central finite differences, nested vs crossed and scratch vs
// stack route agreement, marginal criterion against mpmath and central differences, and refusals.
// Host code: the kernels are launched by the library's functions.

#include <doctest/doctest.h>

#include <laplace/engine/marginal_criterion.hpp>
#include <laplace/engine/outer_rows.hpp>

#include "recursion_models.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

namespace le = laplace::engine;
namespace lo = laplace::optimizers;
namespace ld = laplace::distrib;
using namespace engine_test;

constexpr double outer_reference_bound = 3e-14;   // tau, T, TT, q against mpmath, relative to max(1, |ref|)
constexpr double identity_bound = 5e-15;          // gas_pq(1, 1) against gas, relative to max(1, |ref|)
constexpr double fd_tau_bound = 1e-7;             // tau against differences of tr(W H), relative to the scale
constexpr double fd_T_bound = 3e-8;               // T against differences of H, relative to the scale
constexpr double fd_q_bound = 2e-8;               // q against differences of tr(W T[v_a]), relative to the scale;
                                                  // worst 1.32e-8 on CUDA (gas_pq(3, 1))
constexpr double route_bound = 2e-13;             // nested against crossed, relative to max(1, |ref|)
constexpr double criterion_V_bound = 5e-14;       // V against mpmath, relative to max(1, |ref|)
constexpr double criterion_dV_bound = 5e-12;
constexpr double criterion_d2V_bound = 1e-11;
constexpr double criterion_xhat_bound = 1e-14;

constexpr bool on_host = std::is_same_v<le::row_model_view::exec, Kokkos::DefaultHostExecutionSpace>;
// Two routes or orders give the same bits on the host; on the device the atomics reorder the sums, so the values
// are compared to a relative bound there (the worst is printed by report_device_equal).
constexpr double device_equal_bound = 1e-13;   // relative to max(1, |a|)
double device_equal_worst = 0.0;
void check_same_value(double a, double b) {
  if constexpr (on_host) {
    CHECK(a == b);
  } else {
    const double rel = std::fabs(a - b) / std::max(1.0, std::fabs(a));
    device_equal_worst = std::max(device_equal_worst, rel);
    CHECK(rel <= device_equal_bound);
  }
}
void report_device_equal(const std::string& label) {
  if constexpr (!on_host) MESSAGE(label, std::string(" device equality worst rel "), device_equal_worst);
  device_equal_worst = 0.0;
}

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

struct gaspq_csv {
  std::map<std::tuple<std::string, int>, double> x0;
};

gaspq_csv read_gaspq_csv() {
  gaspq_csv out;
  std::ifstream f(std::string(LAPLACE_REFERENCE_DIR) + "/engine_recursive_gaspq.csv");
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

// Reference gas_pq(2, 1) Student t (nu = 5) specification on the three-series criterion dataset.
le::row_model_spec gaspq_criterion_spec(double d) {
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
  const std::vector<double> one(static_cast<std::size_t>(n), 1.0);
  le::row_model_spec s;
  s.n_predictors = 2;
  s.y = y;
  s.n_global = 7;
  s.group = ser;
  s.n_groups = 3;
  s.group_width = 1;
  s.design = {le::design_column(0, one, 0), le::design_column(0, z, 1), le::design_column(1, one, 2),
              le::design_column(1, w, 3)};
  s.design.push_back(le::design_group_effect(s, 0, one, 0));
  le::pointwise_node sig;
  sig.kind = le::pointwise_node_kind::link;
  sig.input[0] = 1;
  sig.link = log_link();
  s.nodes = {sig};  // value 2
  s.param_value = {0, 2};
  s.distrib_instance = le::make_row_distrib_instance(
      ld::fixed<ld::coord_of<ld::student_t1_distrib>("nu")>(ld::student_t1_distrib{0, 1, 5}, 5.0));
  s.reduction.kind = le::row_reduction_kind::recursion;
  s.reduction.recursion.series = ser;
  s.reduction.recursion.order = t;
  s.reduction.recursion.step = 1;
  s.reduction.recursion.score_lags = 2;
  s.reduction.recursion.state_lags = 1;
  s.reduction.recursion.step_slot = {4, 5, 6};
  s.reduction.recursion.state_predictor = 0;
  s.reduction.recursion.score_power = d;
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
    CHECK(grad_err <= 5e-8 * (1.0 + grad_scale));
    CHECK(hess_err <= 5e-8 * (1.0 + hess_scale));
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

void check_gaspq_outer_differences(const std::string& label, const le::row_model& m, const std::vector<double>& x) {
  constexpr double h = 1e-5;
  const int N = m.n_coordinates();
  const int n_pos = static_cast<int>(m.information_row.size());
  std::vector<double> w1, w2, v1, v2;
  make_w_vectors(N, w1, w2);
  make_v_vectors(N, v1, v2);
  const std::vector<double> W_dense = dense_outer_w(w1, w2);
  const std::vector<std::vector<double>> dirs = {v1, v2};

  const le::outer_pass_layout lo{N, 2, m.view.information_size};
  const std::vector<double> out = run_outer_order4<recursive_distribs>(m, x, W_dense, dirs);
  REQUIRE(static_cast<int>(out.size()) == lo.size(4));

  const std::vector<double> tau3 = run_outer_tau<recursive_distribs>(m, x, W_dense);
  REQUIRE(static_cast<int>(tau3.size()) == N);
  for (int c = 0; c < N; ++c) check_same_value(out[static_cast<std::size_t>(c)], tau3[static_cast<std::size_t>(c)]);
  report_device_equal(label + " order 3 against order 4");

  // tau against central differences of tr(W H(x)) along each coordinate
  double worst_tau = 0.0, scale_tau = 0.0;
  for (int c = 0; c < N; ++c) {
    std::vector<double> xp = x, xm = x;
    xp[static_cast<std::size_t>(c)] += h;
    xm[static_cast<std::size_t>(c)] -= h;
    const auto Hp = run_list<recursive_distribs>(m, xp, le::row_quantity::observed_information);
    const auto Hm = run_list<recursive_distribs>(m, xm, le::row_quantity::observed_information);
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
    const auto Hp = run_list<recursive_distribs>(m, xp, le::row_quantity::observed_information);
    const auto Hm = run_list<recursive_distribs>(m, xm, le::row_quantity::observed_information);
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
    out_p[static_cast<std::size_t>(b)] = run_outer_order4<recursive_distribs>(m, xp, W_dense, dirs);
    out_m[static_cast<std::size_t>(b)] = run_outer_order4<recursive_distribs>(m, xm, W_dense, dirs);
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

TEST_CASE("engine: gas_pq outer passes against mpmath") {
  std::map<std::tuple<std::string, std::string, int>, double> ref_vec;
  std::map<std::tuple<std::string, std::string, int>, double> ref_tau;
  std::map<std::tuple<std::string, std::string, int, int>, double> ref_T;
  std::map<std::tuple<std::string, std::string, int, int>, double> ref_TT;
  std::map<std::tuple<std::string, std::string, int>, double> ref_q;
  {
    std::ifstream f(std::string(LAPLACE_REFERENCE_DIR) + "/engine_recursive_gaspq_outer.csv");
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

  const gaspq_csv x0_csv = read_gaspq_csv();
  const std::pair<const char*, double> d_cases[] = {{"0", 0.0}, {"1", 1.0}};

  for (const char* model : {"p2q1_free", "p2q2_shared_level", "p4q4_free"}) {
    const std::string mname(model);
    for (const auto& dc : d_cases) {
      const std::string dstr(dc.first);
      const double dval = dc.second;
      for (const bool crossed : {false, true}) {
        const std::string rlabel = crossed ? "crossed" : "nested";
        const le::row_model_spec s = gaspq_reference_spec(mname, dval, crossed);
        const le::row_model m = le::build_row_model(s, 2, 16);
        CHECK(m.rec.crossed == crossed);
        const int N = m.n_coordinates();

        std::vector<double> x0(static_cast<std::size_t>(N));
        std::vector<double> w1(static_cast<std::size_t>(N)), w2(static_cast<std::size_t>(N));
        std::vector<double> v1(static_cast<std::size_t>(N)), v2(static_cast<std::size_t>(N));
        for (int c = 0; c < N; ++c) {
          x0[static_cast<std::size_t>(c)] = x0_csv.x0.at({mname, c});
          w1[static_cast<std::size_t>(c)] = ref_vec.at({mname, "w1", c});
          w2[static_cast<std::size_t>(c)] = ref_vec.at({mname, "w2", c});
          v1[static_cast<std::size_t>(c)] = ref_vec.at({mname, "v1", c});
          v2[static_cast<std::size_t>(c)] = ref_vec.at({mname, "v2", c});
        }
        const std::vector<double> W_dense = dense_outer_w(w1, w2);
        const std::vector<std::vector<double>> dirs = {v1, v2};

        const le::outer_pass_layout lo{N, 2, m.view.information_size};
        const std::vector<double> tau3 = run_outer_tau<recursive_distribs>(m, x0, W_dense);
        REQUIRE(static_cast<int>(tau3.size()) == N);
        const std::vector<double> out = run_outer_order4<recursive_distribs>(m, x0, W_dense, dirs);
        REQUIRE(static_cast<int>(out.size()) == lo.size(4));

        double worst_tau3 = 0.0, worst_tau4 = 0.0;
        for (int c = 0; c < N; ++c) {
          const double r = ref_tau.at({mname, dstr, c});
          const double g3 = tau3[static_cast<std::size_t>(c)];
          const double g4 = out[static_cast<std::size_t>(lo.tau() + c)];
          check_same_value(g3, g4);
          const double rel3 = std::fabs(g3 - r) / std::max(1.0, std::fabs(r));
          const double rel4 = std::fabs(g4 - r) / std::max(1.0, std::fabs(r));
          worst_tau3 = std::max(worst_tau3, rel3);
          worst_tau4 = std::max(worst_tau4, rel4);
          CHECK(rel3 <= outer_reference_bound);
          CHECK(rel4 <= outer_reference_bound);
        }
        report_device_equal(mname + " d=" + dstr + " tau3 against tau4");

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
}

TEST_CASE("engine: gas_pq(1, 1) outer passes equal gas") {
  const gaspq_csv x0_csv = read_gaspq_csv();
  const std::string mname("p1q1_free");
  const std::pair<const char*, double> d_cases[] = {{"0", 0.0}, {"1", 1.0}};

  for (const auto& dc : d_cases) {
    const std::string dstr(dc.first);
    const double dval = dc.second;
    const le::row_model m_pq = le::build_row_model(gaspq_reference_spec(mname, dval), 2, 16);
    const le::row_model m_gas = le::build_row_model(start_reference_spec("free", dval), 2, 16);
    const int N = m_pq.n_coordinates();
    REQUIRE(m_gas.n_coordinates() == N);
    REQUIRE(m_pq.information_row == m_gas.information_row);
    REQUIRE(m_pq.information_column == m_gas.information_column);

    std::vector<double> x0(static_cast<std::size_t>(N));
    for (int c = 0; c < N; ++c) x0[static_cast<std::size_t>(c)] = x0_csv.x0.at({mname, c});
    std::vector<double> w1, w2, v1, v2;
    make_w_vectors(N, w1, w2);
    make_v_vectors(N, v1, v2);
    const std::vector<double> W_dense = dense_outer_w(w1, w2);
    const std::vector<std::vector<double>> dirs = {v1, v2};

    const std::vector<double> tau_pq = run_outer_tau<recursive_distribs>(m_pq, x0, W_dense);
    const std::vector<double> tau_gas = run_outer_tau<recursive_distribs>(m_gas, x0, W_dense);
    REQUIRE(tau_pq.size() == tau_gas.size());
    double worst3 = 0.0;
    for (std::size_t i = 0; i < tau_gas.size(); ++i) {
      const double rel = std::fabs(tau_pq[i] - tau_gas[i]) / std::max(1.0, std::fabs(tau_gas[i]));
      worst3 = std::max(worst3, rel);
      CHECK(rel <= identity_bound);
    }

    const std::vector<double> out_pq = run_outer_order4<recursive_distribs>(m_pq, x0, W_dense, dirs);
    const std::vector<double> out_gas = run_outer_order4<recursive_distribs>(m_gas, x0, W_dense, dirs);
    REQUIRE(out_pq.size() == out_gas.size());
    double worst4 = 0.0;
    for (std::size_t i = 0; i < out_gas.size(); ++i) {
      const double rel = std::fabs(out_pq[i] - out_gas[i]) / std::max(1.0, std::fabs(out_gas[i]));
      worst4 = std::max(worst4, rel);
      CHECK(rel <= identity_bound);
    }

    MESSAGE("gas_pq(1,1) vs gas outer d=", dstr, ": order3=", worst3, ", order4=", worst4);
  }
}

TEST_CASE("engine: gas_pq outer passes against differences" * doctest::test_suite("slow")) {
  struct cfg_t {
    int p, q;
    std::uint64_t seed;
  };
  const cfg_t cases[] = {{2, 2, 41}, {3, 1, 43}};
  for (const auto& cfg : cases) {
    std::vector<double> truth;
    const le::row_model_spec s_base = gaspq_simulated_spec(6, 40, cfg.p, cfg.q, 1, false, cfg.seed, &truth);
    const std::vector<double> x = perturbed_point(truth);
    for (const bool crossed : {false, true}) {
      le::row_model_spec s = s_base;
      s.reduction.recursion.force_union = crossed;
      const le::row_model m = le::build_row_model(s, 2, 16);
      CHECK(m.rec.crossed == crossed);
      const std::string label = "gas_pq(" + std::to_string(cfg.p) + "," + std::to_string(cfg.q) + ") " +
                                std::string(crossed ? "crossed" : "nested");
      check_gaspq_outer_differences(label, m, x);
    }
  }
}

TEST_CASE("engine: gas_pq outer nested and crossed routes agree, scratch equals stack") {
  std::vector<double> truth;
  const le::row_model_spec s_nested = gaspq_simulated_spec(6, 40, 2, 2, 1, false, 41, &truth);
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

  const std::vector<double> stack_nested = run_outer_order4<recursive_distribs>(m_nested, x, W_dense, dirs);
  if constexpr (on_host) {
    CHECK(m_nested.view.outer_route_taken == le::row_accumulator_route::stack);
  } else {
    MESSAGE(std::string("m_nested order 4 normal route="), static_cast<int>(m_nested.view.outer_route_taken));
  }

  const std::vector<double> stack_crossed = run_outer_order4<recursive_distribs>(m_crossed, x, W_dense, dirs);
  if constexpr (on_host) {
    CHECK(m_crossed.view.outer_route_taken == le::row_accumulator_route::stack);
  } else {
    MESSAGE(std::string("m_crossed order 4 normal route="), static_cast<int>(m_crossed.view.outer_route_taken));
  }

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
    scratch_nested = run_outer_order4<recursive_distribs>(m_nested, x, W_dense, dirs);
    CHECK(m_nested.view.outer_route_taken == le::row_accumulator_route::scratch);
    scratch_crossed = run_outer_order4<recursive_distribs>(m_crossed, x, W_dense, dirs);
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
  MESSAGE("gas_pq outer nested vs crossed max rel: ", worst_route,
          ", scratch vs stack nested: ", worst_scratch_nested, ", crossed: ", worst_scratch_crossed);
}

TEST_CASE("engine: gas_pq criterion against mpmath") {
  double ref_V[2] = {};
  double ref_dV[2] = {};
  double ref_d2V[2] = {};
  std::array<std::array<double, 10>, 2> ref_xhat{};
  int count_V[2] = {0, 0}, count_dV[2] = {0, 0}, count_d2V[2] = {0, 0}, count_x[2] = {0, 0};

  {
    std::ifstream f(std::string(LAPLACE_REFERENCE_DIR) + "/engine_recursive_gaspq_criterion.csv");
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
        REQUIRE((i >= 0 && i < 10));
        ref_xhat[d][static_cast<std::size_t>(i)] = val;
        ++count_x[d];
      }
    }
  }
  for (int d = 0; d < 2; ++d) {
    REQUIRE(count_V[d] == 1);
    REQUIRE(count_dV[d] == 1);
    REQUIRE(count_d2V[d] == 1);
    REQUIRE(count_x[d] == 10);
  }

  const std::vector<double> x_start = {0.3, -0.4, -0.2, 0.25, 0.1, 0.05, 0.5, 0.0, 0.0, 0.0};
  const double u0 = std::log(0.4);
  const std::array<le::latent_inverse_route, 3> routes = {
      le::latent_inverse_route::dense, le::latent_inverse_route::selected, le::latent_inverse_route::automatic};

  for (int d = 0; d < 2; ++d) {
    const auto s = gaspq_criterion_spec(static_cast<double>(d));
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
      REQUIRE(xhat.size() == 10);

      const double err_v = std::abs(v - ref_V[d]);
      const double err_g = std::abs(g(0) - ref_dV[d]);
      const double err_h = std::abs(H(0, 0) - ref_d2V[d]);
      double err_x = 0.0;
      for (int i = 0; i < 10; ++i) {
        const double ei = std::abs(xhat[static_cast<std::size_t>(i)] - ref_xhat[d][static_cast<std::size_t>(i)]);
        err_x = std::max(err_x, ei);
        CHECK(ei <= criterion_xhat_bound * std::max(1.0, std::abs(ref_xhat[d][static_cast<std::size_t>(i)])));
      }
      MESSAGE("d=", d, " route=", route_label(route), ": |V - ref|=", err_v, " (ref ", ref_V[d], "), |V' - ref|=", err_g,
              " (ref ", ref_dV[d], "), |V'' - ref|=", err_h, " (ref ", ref_d2V[d], "), max |xhat - ref|=", err_x);
      CHECK(err_v <= criterion_V_bound * std::max(1.0, std::abs(ref_V[d])));
      CHECK(err_g <= criterion_dV_bound * std::max(1.0, std::abs(ref_dV[d])));
      CHECK(err_h <= criterion_d2V_bound * std::max(1.0, std::abs(ref_d2V[d])));
    }
  }
}

TEST_CASE("engine: gas_pq criterion against differences") {
  std::vector<double> x0(10, 0.0);
  int count_x = 0;
  {
    std::ifstream f(std::string(LAPLACE_REFERENCE_DIR) + "/engine_recursive_gaspq_criterion.csv");
    REQUIRE(f.good());
    std::string line;
    std::getline(f, line);
    while (std::getline(f, line)) {
      if (line.empty()) continue;
      const auto c = engine_test::detail::split_csv(line);
      if (std::stoi(c[0]) != 0 || c[1] != "xhat") continue;
      const int i = std::stoi(c[2]);
      REQUIRE((i >= 0 && i < 10));
      x0[static_cast<std::size_t>(i)] = engine_test::detail::parse_hex(c[3]) + engine_test::detail::parse_hex(c[4]);
      ++count_x;
    }
  }
  REQUIRE(count_x == 10);
  for (int g = 0; g < 3; ++g) x0[static_cast<std::size_t>(7 + g)] = 0.0;

  const auto s = gaspq_criterion_spec(0.0);
  const auto m = le::build_row_model(s, 2);
  const std::vector<le::penalty_term> pen = {group_gaussian_prior(s, 0, 0, 1.0)};
  const std::vector<le::penalty_hyperparameter> hyper = {{log_link()}};

  check_recursion_differences("u=(log tau)", m, pen, hyper, {}, x0, {std::log(0.3)});
  check_recursion_differences("u=(log tau, g0, g1)", m, pen, hyper, {2, 3}, x0, {std::log(0.3), -0.2, 0.25});
}

TEST_CASE("engine: gas_pq outer refusals") {
  const le::row_model m = le::build_row_model(gaspq_reference_spec("p2q1_free", 1.0), 2, 16);
  const int N = m.n_coordinates();
  Kokkos::View<double*, le::row_model_view::mem> xd("x", N);
  Kokkos::View<double*, le::row_model_view::mem> hi("hi", m.view.information_size);
  std::vector<double> out;

  Kokkos::View<double**, Kokkos::LayoutLeft, le::row_model_view::mem> v5("v5", N, 3);
  CHECK_THROWS_AS((le::assemble_outer_row_model<recursive_distribs, 5>(m, 5, xd, hi, v5, 1, out)),
                  std::invalid_argument);

  Kokkos::View<double**, Kokkos::LayoutLeft, le::row_model_view::mem> vc("vc", N, 4);
  Kokkos::View<double*, le::row_model_view::mem> kappa("kappa", 1);
  CHECK_THROWS_AS((le::assemble_outer_row_model<recursive_distribs>(
                      m, 4, xd, hi, vc, 2, out, le::marginal_determinant_information::observed, 1, kappa)),
                  std::invalid_argument);

  Kokkos::View<double**, Kokkos::LayoutLeft, le::row_model_view::mem> v3("v3", N, 1);
  CHECK_THROWS_AS((le::assemble_outer_row_model<recursive_distribs>(
                      m, 3, xd, hi, v3, 0, out, le::marginal_determinant_information::expected)),
                  std::invalid_argument);
}
