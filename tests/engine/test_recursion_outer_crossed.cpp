// Tests for the order-3 and order-4 outer passes (tau, T[v_a], T[v_a, v_b], q_ab) of recursive row models
// on the crossed route: union vs nested route equivalence, central finite differences, and refusals.
// Host code: the kernels are launched by the library's functions.

#include <doctest/doctest.h>

#include <laplace/engine/outer_rows.hpp>

#include "recursion_models.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace le = laplace::engine;
using namespace engine_test;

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

std::vector<double> scatter_layout_dense(const le::row_model& m, const double* mat) {
  const int N = m.n_coordinates();
  std::vector<double> D(static_cast<std::size_t>(N) * N, 0.0);
  for (std::size_t q = 0; q < m.information_row.size(); ++q) {
    const int r = m.information_row[q], c = m.information_column[q];
    D[static_cast<std::size_t>(r) * N + c] = mat[q];
    D[static_cast<std::size_t>(c) * N + r] = mat[q];
  }
  return D;
}

}  // namespace

TEST_CASE("engine: recursion outer crossed union route equals the nested route") {
  if (!engine_test::recursion_outer_on_host) {
    MESSAGE("skipped: the outer passes of a recursion run on the host only");
    return;
  }
  std::vector<double> truth;
  const le::row_model_spec s = gas_simulated_spec(6, 40, true, 31, &truth);
  le::row_model_spec s_union = s;
  s_union.reduction.recursion.force_union = true;

  const le::row_model m_nested = le::build_row_model(s, 2, 16);
  const le::row_model m_union = le::build_row_model(s_union, 2, 16);
  CHECK(!m_nested.rec.crossed);
  CHECK(m_union.rec.crossed);

  const std::vector<double> x = perturbed_point(truth);
  const int N = m_nested.n_coordinates();
  REQUIRE(m_union.n_coordinates() == N);

  std::vector<double> w1, w2, v1, v2;
  make_w_vectors(N, w1, w2);
  make_v_vectors(N, v1, v2);
  const std::vector<double> W_dense = dense_outer_w(w1, w2);
  const std::vector<std::vector<double>> dirs = {v1, v2};

  constexpr double tol = 1e-14;  // worst measured 4.0e-16
  double worst_rel = 0.0;

  const std::vector<double> tau3_nested = run_outer_tau<recursive_distribs>(m_nested, x, W_dense);
  const std::vector<double> tau3_union = run_outer_tau<recursive_distribs>(m_union, x, W_dense);
  REQUIRE(static_cast<int>(tau3_nested.size()) == N);
  REQUIRE(static_cast<int>(tau3_union.size()) == N);
  for (int c = 0; c < N; ++c) {
    const double ref = tau3_nested[static_cast<std::size_t>(c)];
    const double got = tau3_union[static_cast<std::size_t>(c)];
    const double rel = std::fabs(got - ref) / std::max(1.0, std::fabs(ref));
    worst_rel = std::max(worst_rel, rel);
    CHECK(std::fabs(got - ref) <= tol * std::max(1.0, std::fabs(ref)));
  }

  const le::outer_pass_layout lo_nested{N, 2, m_nested.view.information_size};
  const le::outer_pass_layout lo_union{N, 2, m_union.view.information_size};
  const std::vector<double> out_nested = run_outer_order4<recursive_distribs>(m_nested, x, W_dense, dirs);
  const std::vector<double> out_union = run_outer_order4<recursive_distribs>(m_union, x, W_dense, dirs);
  REQUIRE(static_cast<int>(out_nested.size()) == lo_nested.size(4));
  REQUIRE(static_cast<int>(out_union.size()) == lo_union.size(4));

  for (int c = 0; c < N; ++c) {
    const double ref = out_nested[static_cast<std::size_t>(lo_nested.tau() + c)];
    const double got = out_union[static_cast<std::size_t>(lo_union.tau() + c)];
    const double rel = std::fabs(got - ref) / std::max(1.0, std::fabs(ref));
    worst_rel = std::max(worst_rel, rel);
    CHECK(std::fabs(got - ref) <= tol * std::max(1.0, std::fabs(ref)));
  }

  for (int a = 0; a < 2; ++a) {
    const std::vector<double> T_nested = scatter_layout_dense(m_nested, out_nested.data() + lo_nested.third_direction(a));
    const std::vector<double> T_union = scatter_layout_dense(m_union, out_union.data() + lo_union.third_direction(a));
    for (std::size_t idx = 0; idx < T_nested.size(); ++idx) {
      const double ref = T_nested[idx];
      const double got = T_union[idx];
      const double rel = std::fabs(got - ref) / std::max(1.0, std::fabs(ref));
      worst_rel = std::max(worst_rel, rel);
      CHECK(std::fabs(got - ref) <= tol * std::max(1.0, std::fabs(ref)));
    }
  }

  for (int ab = 0; ab < 3; ++ab) {
    const int tp_n = lo_nested.third_pair(ab);
    const int tp_u = lo_union.third_pair(ab);
    for (int c = 0; c < N; ++c) {
      const double ref = out_nested[static_cast<std::size_t>(tp_n + c)];
      const double got = out_union[static_cast<std::size_t>(tp_u + c)];
      const double rel = std::fabs(got - ref) / std::max(1.0, std::fabs(ref));
      worst_rel = std::max(worst_rel, rel);
      CHECK(std::fabs(got - ref) <= tol * std::max(1.0, std::fabs(ref)));
    }

    const double ref_q = out_nested[static_cast<std::size_t>(lo_nested.fourth_pair(ab))];
    const double got_q = out_union[static_cast<std::size_t>(lo_union.fourth_pair(ab))];
    const double rel_q = std::fabs(got_q - ref_q) / std::max(1.0, std::fabs(ref_q));
    worst_rel = std::max(worst_rel, rel_q);
    CHECK(std::fabs(got_q - ref_q) <= tol * std::max(1.0, std::fabs(ref_q)));
  }

  MESSAGE(std::string("union vs nested max rel: "), worst_rel);
}

TEST_CASE("engine: recursion outer crossed against differences") {
  if (!engine_test::recursion_outer_on_host) {
    MESSAGE("skipped: the outer passes of a recursion run on the host only");
    return;
  }
  constexpr double h = 1e-5;
  constexpr double tol = 5e-8;  // worst measured 1.3e-8 (q, firm effect), 5.0e-9 (tau), 4.2e-9 (T)

  for (const bool firm_effect : {true, false}) {
    const std::string label = firm_effect ? std::string("firm_effect=true") : std::string("firm_effect=false");
    std::vector<double> truth;
    const le::row_model_spec s = gas_crossed_spec(10, 20, 3, 10, firm_effect, 47, &truth);
    const le::row_model m = le::build_row_model(s, 2, 16);
    CHECK(m.rec.crossed);

    const std::vector<double> x = perturbed_point(truth);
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
    for (int c = 0; c < N; ++c) CHECK(out[static_cast<std::size_t>(c)] == tau3[static_cast<std::size_t>(c)]);

    // tau against central differences of tr(W H(x))
    double worst_tau = 0.0, scale_tau = 0.0;
    for (int k = 0; k < N; ++k) {
      std::vector<double> xp = x, xm = x;
      xp[static_cast<std::size_t>(k)] += h;
      xm[static_cast<std::size_t>(k)] -= h;
      const auto Hp = run(m, xp, le::row_quantity::observed_information);
      const auto Hm = run(m, xm, le::row_quantity::observed_information);
      const double tr_p = trace_w_layout(m, W_dense, Hp.information.data());
      const double tr_m = trace_w_layout(m, W_dense, Hm.information.data());
      const double fd = (tr_p - tr_m) / (2.0 * h);
      const double got = out[static_cast<std::size_t>(lo.tau() + k)];
      worst_tau = std::max(worst_tau, std::fabs(got - fd));
      scale_tau = std::max(scale_tau, std::fabs(got));
    }
    REQUIRE(scale_tau > 0.0);
    CHECK(worst_tau <= tol * scale_tau);
    MESSAGE(label, std::string(" tau: fd max rel "), worst_tau / scale_tau);

    // T[v_a] against central differences of H along v_a
    double worst_T = 0.0, scale_T = 0.0;
    for (int a = 0; a < 2; ++a) {
      std::vector<double> xp = x, xm = x;
      for (int c = 0; c < N; ++c) {
        xp[static_cast<std::size_t>(c)] += h * dirs[static_cast<std::size_t>(a)][static_cast<std::size_t>(c)];
        xm[static_cast<std::size_t>(c)] -= h * dirs[static_cast<std::size_t>(a)][static_cast<std::size_t>(c)];
      }
      const auto Hp = run(m, xp, le::row_quantity::observed_information);
      const auto Hm = run(m, xm, le::row_quantity::observed_information);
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
    CHECK(worst_T <= tol * scale_T);
    MESSAGE(label, std::string(" T: fd max rel "), worst_T / scale_T);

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
    CHECK(worst_q <= tol * scale_q);
    MESSAGE(label, std::string(" q: fd max rel "), worst_q / scale_q);

    // T[v_a, v_b] against dense T[v_a] * v_b
    double worst_TT = 0.0, scale_TT = 0.0;
    for (int a = 0; a < 2; ++a) {
      const std::vector<double> T_dense = scatter_layout_dense(m, out.data() + lo.third_direction(a));
      for (int b = a; b < 2; ++b) {
        const int ab = le::packed_pair(a, b, 2);
        const int tp = lo.third_pair(ab);
        for (int c = 0; c < N; ++c) {
          double ref = 0.0;
          for (int s_idx = 0; s_idx < N; ++s_idx)
            ref += T_dense[static_cast<std::size_t>(c) * N + s_idx] *
                   dirs[static_cast<std::size_t>(b)][static_cast<std::size_t>(s_idx)];
          const double got = out[static_cast<std::size_t>(tp + c)];
          worst_TT = std::max(worst_TT, std::fabs(got - ref));
          scale_TT = std::max(scale_TT, std::fabs(got));
        }
      }
    }
    REQUIRE(scale_TT > 0.0);
    CHECK(worst_TT <= tol * scale_TT);
    MESSAGE(label, std::string(" TT: max rel "), worst_TT / scale_TT);
  }
}

TEST_CASE("engine: recursion outer crossed refusals") {
  const le::row_model m = le::build_row_model(gas_crossed_reference_spec(), 2, 16);
  CHECK(m.rec.crossed);
  const int N = m.n_coordinates();
  Kokkos::View<double*, le::row_model_view::mem> xd("x", N);
  Kokkos::View<double*, le::row_model_view::mem> hi("hi", m.view.information_size);
  std::vector<double> out;

  Kokkos::View<double**, Kokkos::LayoutLeft, le::row_model_view::mem> v5("v5", N, 3);
  CHECK_THROWS_AS((le::assemble_outer_row_model<recursive_distribs, 5>(m, 5, xd, hi, v5, 1, out)),
                  std::invalid_argument);

  Kokkos::View<double**, Kokkos::LayoutLeft, le::row_model_view::mem> v_many("v_many", N, 5);
  CHECK_THROWS_AS((le::assemble_outer_row_model<recursive_distribs>(m, 4, xd, hi, v_many, 5, out)),
                  std::invalid_argument);
}
