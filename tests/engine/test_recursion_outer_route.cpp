// Tests of the two routes of the recursion's outer passes: the scratch route equals the stack route,
// and the passes above the stack capacities (34 local slots, 5 directions) against differences.
// Host code: the kernels are launched by the library's functions.

#include <doctest/doctest.h>

#include <laplace/engine/outer_rows.hpp>

#include "recursion_models.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>
#include <type_traits>
#include <vector>

namespace {

namespace le = laplace::engine;
using namespace engine_test;

constexpr bool on_host = std::is_same_v<le::row_model_view::exec, Kokkos::DefaultHostExecutionSpace>;

// Sets the hook that forces the scratch route for its lifetime, and clears it when leaving the scope.
struct outer_forced_scratch {
  outer_forced_scratch() { le::detail_scratch::force_scratch_route = true; }
  ~outer_forced_scratch() { le::detail_scratch::force_scratch_route = false; }
  outer_forced_scratch(const outer_forced_scratch&) = delete;
  outer_forced_scratch& operator=(const outer_forced_scratch&) = delete;
};

int score_n_params(const std::string& model) { return model == "poisson" ? 1 : 2; }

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

std::vector<std::vector<double>> make_directions(int N, int A) {
  std::vector<std::vector<double>> dirs(static_cast<std::size_t>(A), std::vector<double>(static_cast<std::size_t>(N)));
  for (int a = 0; a < A; ++a)
    for (int c = 0; c < N; ++c)
      dirs[static_cast<std::size_t>(a)][static_cast<std::size_t>(c)] =
          0.2 * std::sin(0.3 * static_cast<double>(a + 1) * static_cast<double>(c + 1)) + 0.05 * static_cast<double>(a);
  return dirs;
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

template <class List>
void check_scratch_equals_stack(const std::string& label, const le::row_model& m, const std::vector<double>& truth) {
  const int N = m.n_coordinates();
  const std::vector<double> x = perturbed_point(truth);
  std::vector<double> w1, w2;
  make_w_vectors(N, w1, w2);
  const std::vector<double> W_dense = dense_outer_w(w1, w2);
  const std::vector<std::vector<double>> dirs = make_directions(N, 2);

  auto compare_vectors = [&](const std::string& order_label, const std::vector<double>& a,
                             const std::vector<double>& b) {
    REQUIRE(a.size() == b.size());
    double worst = 0.0;
    for (std::size_t k = 0; k < a.size(); ++k) {
      const double scale = std::max(1.0, std::fabs(a[k]));
      const double rel = std::fabs(a[k] - b[k]) / scale;
      worst = std::max(worst, rel);
      // not ==: the crossed passes add through a ScatterView, whose order varies with the threads (2.5e-16 measured)
      CHECK(std::fabs(a[k] - b[k]) <= 1e-13 * scale);
    }
    MESSAGE(label, std::string(" "), order_label, std::string(": max rel "), worst);
  };

  {
    const std::vector<double> a = run_outer_tau<List>(m, x, W_dense);
    if constexpr (on_host) {
      CHECK(m.view.outer_route_taken == le::row_accumulator_route::stack);
    } else {
      MESSAGE(label, std::string(" order 3 normal route="), static_cast<int>(m.view.outer_route_taken));
    }
    std::vector<double> b;
    {
      outer_forced_scratch guard;
      b = run_outer_tau<List>(m, x, W_dense);
    }
    CHECK(m.view.outer_route_taken == le::row_accumulator_route::scratch);
    compare_vectors(std::string("order 3"), a, b);
  }

  {
    const std::vector<double> a = run_outer_order4<List>(m, x, W_dense, dirs);
    if constexpr (on_host) {
      CHECK(m.view.outer_route_taken == le::row_accumulator_route::stack);
    } else {
      MESSAGE(label, std::string(" order 4 normal route="), static_cast<int>(m.view.outer_route_taken));
    }
    std::vector<double> b;
    {
      outer_forced_scratch guard;
      b = run_outer_order4<List>(m, x, W_dense, dirs);
    }
    CHECK(m.view.outer_route_taken == le::row_accumulator_route::scratch);
    compare_vectors(std::string("order 4"), a, b);
  }
}

template <class List>
void check_order4_route_differences(const std::string& label, const le::row_model& m, const std::vector<double>& x,
                                    int A, bool check_tau_fd) {
  constexpr double h = 1e-5;
  constexpr double bound_tau = 3e-8;
  constexpr double bound_T = 1e-8;
  constexpr double bound_q = 5e-8;
  constexpr double bound_TT = 1e-14;

  const int N = m.n_coordinates();
  const int n_pos = static_cast<int>(m.information_row.size());
  std::vector<double> w1, w2;
  make_w_vectors(N, w1, w2);
  const std::vector<double> W_dense = dense_outer_w(w1, w2);
  const std::vector<std::vector<double>> dirs = make_directions(N, A);

  const le::outer_pass_layout lo{N, A, m.view.information_size};
  const std::vector<double> out = run_outer_order4<List>(m, x, W_dense, dirs);
  CHECK(m.view.outer_route_taken == le::row_accumulator_route::scratch);
  REQUIRE(static_cast<int>(out.size()) == lo.size(4));

  const std::vector<double> tau3 = run_outer_tau<List>(m, x, W_dense);
  REQUIRE(static_cast<int>(tau3.size()) == N);
  for (int c = 0; c < N; ++c) {
    const double ref = tau3[static_cast<std::size_t>(c)];
    CHECK(std::fabs(out[static_cast<std::size_t>(c)] - ref) <= 1e-13 * std::max(1.0, std::fabs(ref)));
  }

  if (check_tau_fd) {
    double worst_tau = 0.0, scale_tau = 0.0;
    for (int c = 0; c < N; ++c) {
      std::vector<double> xp = x, xm = x;
      xp[static_cast<std::size_t>(c)] += h;
      xm[static_cast<std::size_t>(c)] -= h;
      const auto Hp = run_list<List>(m, xp, le::row_quantity::observed_information);
      const auto Hm = run_list<List>(m, xm, le::row_quantity::observed_information);
      const double fd =
          (trace_w_layout(m, W_dense, Hp.information.data()) - trace_w_layout(m, W_dense, Hm.information.data())) /
          (2.0 * h);
      const double got = out[static_cast<std::size_t>(lo.tau() + c)];
      worst_tau = std::max(worst_tau, std::fabs(got - fd));
      scale_tau = std::max(scale_tau, std::fabs(got));
    }
    REQUIRE(scale_tau > 0.0);
    CHECK(worst_tau <= bound_tau * scale_tau);
    MESSAGE(label, std::string(" tau: fd max rel "), worst_tau / scale_tau);
  }

  // T[v_a] against central differences of H along v_a
  double worst_T = 0.0, scale_T = 0.0;
  for (int a = 0; a < A; ++a) {
    std::vector<double> xp = x, xm = x;
    for (int c = 0; c < N; ++c) {
      xp[static_cast<std::size_t>(c)] += h * dirs[static_cast<std::size_t>(a)][static_cast<std::size_t>(c)];
      xm[static_cast<std::size_t>(c)] -= h * dirs[static_cast<std::size_t>(a)][static_cast<std::size_t>(c)];
    }
    const auto Hp = run_list<List>(m, xp, le::row_quantity::observed_information);
    const auto Hm = run_list<List>(m, xm, le::row_quantity::observed_information);
    const int td = lo.third_direction(a);
    for (int q = 0; q < n_pos; ++q) {
      const double fd =
          (Hp.information[static_cast<std::size_t>(q)] - Hm.information[static_cast<std::size_t>(q)]) / (2.0 * h);
      const double got = out[static_cast<std::size_t>(td + q)];
      worst_T = std::max(worst_T, std::fabs(got - fd));
      scale_T = std::max(scale_T, std::fabs(got));
    }
  }
  REQUIRE(scale_T > 0.0);
  CHECK(worst_T <= bound_T * scale_T);
  MESSAGE(label, std::string(" T: fd max rel "), worst_T / scale_T);

  // q_ab against central differences of tr(W T[v_a](x)) along v_b
  std::vector<std::vector<double>> out_p(static_cast<std::size_t>(A)), out_m(static_cast<std::size_t>(A));
  for (int b = 0; b < A; ++b) {
    std::vector<double> xp = x, xm = x;
    for (int c = 0; c < N; ++c) {
      xp[static_cast<std::size_t>(c)] += h * dirs[static_cast<std::size_t>(b)][static_cast<std::size_t>(c)];
      xm[static_cast<std::size_t>(c)] -= h * dirs[static_cast<std::size_t>(b)][static_cast<std::size_t>(c)];
    }
    out_p[static_cast<std::size_t>(b)] = run_outer_order4<List>(m, xp, W_dense, dirs);
    out_m[static_cast<std::size_t>(b)] = run_outer_order4<List>(m, xm, W_dense, dirs);
  }
  double worst_q = 0.0, scale_q = 0.0;
  for (int a = 0; a < A; ++a) {
    for (int b = a; b < A; ++b) {
      const int ab = le::packed_pair(a, b, A);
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
  CHECK(worst_q <= bound_q * scale_q);
  MESSAGE(label, std::string(" q: fd max rel "), worst_q / scale_q);

  // T[v_a, v_b] against dense T[v_a] * v_b
  double worst_TT = 0.0, scale_TT = 0.0;
  for (int a = 0; a < A; ++a) {
    std::vector<double> T_dense(static_cast<std::size_t>(N) * N, 0.0);
    const int td = lo.third_direction(a);
    for (int q = 0; q < n_pos; ++q) {
      const int r = m.information_row[static_cast<std::size_t>(q)];
      const int c = m.information_column[static_cast<std::size_t>(q)];
      const double v = out[static_cast<std::size_t>(td + q)];
      T_dense[static_cast<std::size_t>(r) * N + c] = v;
      T_dense[static_cast<std::size_t>(c) * N + r] = v;
    }
    for (int b = a; b < A; ++b) {
      const int ab = le::packed_pair(a, b, A);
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
  CHECK(worst_TT <= bound_TT * scale_TT);
  MESSAGE(label, std::string(" TT: max rel "), worst_TT / scale_TT);
}

}  // namespace

TEST_CASE("engine: recursion outer scratch route equals the stack route") {
  {
    std::vector<double> truth;
    const le::row_model_spec s = score_simulated_spec("t", 6, 40, 1.0, 31, &truth);
    const le::row_model m = le::build_row_model(s, score_n_params("t"), 16);
    check_scratch_equals_stack<score_distribs>(std::string("t d=1"), m, truth);
  }
  {
    std::vector<double> truth;
    const le::row_model_spec s = score_simulated_spec("poisson", 6, 40, 0.37, 31, &truth);
    const le::row_model m = le::build_row_model(s, score_n_params("poisson"), 16);
    check_scratch_equals_stack<score_distribs>(std::string("poisson d=0.37"), m, truth);
  }
  {
    std::vector<double> truth;
    const le::row_model_spec s = gas_crossed_spec(10, 20, 3, 10, true, 47, &truth);
    const le::row_model m = le::build_row_model(s, 2, 16);
    CHECK(m.rec.crossed);
    check_scratch_equals_stack<recursive_distribs>(std::string("crossed"), m, truth);
  }
}

TEST_CASE("engine: recursion outer with 5 directions against differences") {
  {
    std::vector<double> truth;
    const le::row_model_spec s = score_simulated_spec("t", 6, 40, 1.0, 31, &truth);
    const le::row_model m = le::build_row_model(s, 2, 16);
    const std::vector<double> x = perturbed_point(truth);
    check_order4_route_differences<score_distribs>(std::string("t 5 dirs"), m, x, 5, false);
  }
  {
    std::vector<double> truth;
    const le::row_model_spec s = gas_crossed_spec(10, 20, 3, 10, true, 47, &truth);
    const le::row_model m = le::build_row_model(s, 2, 16);
    CHECK(m.rec.crossed);
    const std::vector<double> x = perturbed_point(truth);
    check_order4_route_differences<recursive_distribs>(std::string("crossed 5 dirs"), m, x, 5, false);
  }
}

TEST_CASE("engine: recursion outer with 34 local slots against differences") {
  std::vector<double> truth;
  le::row_model_spec s = score_simulated_spec("poisson", 6, 40, 0.37, 31, &truth);
  const int n = static_cast<int>(s.y.size());
  for (int j = 0; j < 30; ++j) {
    std::vector<double> c_j(static_cast<std::size_t>(n));
    for (int k = 0; k < n; ++k)
      c_j[static_cast<std::size_t>(k)] =
          0.05 * std::sin(0.37 * static_cast<double>(j + 1) * static_cast<double>(k + 1));
    s.design.push_back(le::design_column(0, c_j, 4 + j));
  }
  s.n_global = 34;
  truth.insert(truth.end(), 30, 0.0);

  const le::row_model m = le::build_row_model(s, 1, 16);
  REQUIRE(m.view.n_local() == 34);
  const std::vector<double> x = perturbed_point(truth);
  check_order4_route_differences<score_distribs>(std::string("poisson 34 slots"), m, x, 2, true);
}
