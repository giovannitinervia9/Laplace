// Tests for the order-4 outer pass (tau, T[v_a], T[v_a, v_b], q_ab) of recursive row models:
// mpmath reference (t, gamma, poisson), central finite differences (including a random intercept
// per series), equality of tau to the order-3 pass, and refusals.
// Host code: the kernels are launched by the library's functions.

#include <doctest/doctest.h>

#include <laplace/engine/outer_rows.hpp>

#include "recursion_models.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {

namespace le = laplace::engine;
namespace ld = laplace::distrib;
using namespace engine_test;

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

template <class List>
void check_order4_differences(const std::string& model_label, const std::string& d_label, const le::row_model& m,
                              const std::vector<double>& x) {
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
  for (int c = 0; c < N; ++c) CHECK(out[static_cast<std::size_t>(c)] == tau3[static_cast<std::size_t>(c)]);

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
  CHECK(worst_T <= 1e-8 * scale_T);  // worst measured 1.6e-9 (t with a random intercept, d = 0)
  MESSAGE(model_label, " d=", d_label, " T: fd max rel ", worst_T / scale_T);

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
  CHECK(worst_q <= 5e-8 * scale_q);  // worst measured 1.4e-8 (t with a random intercept, d = 0)
  MESSAGE(model_label, " d=", d_label, " q: fd max rel ", worst_q / scale_q);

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
  CHECK(worst_TT <= 1e-14 * scale_TT);  // worst measured 1.3e-17
  MESSAGE(model_label, " d=", d_label, " TT: max rel ", worst_TT / scale_TT);
}

}  // namespace

TEST_CASE("engine: recursion outer order 4 against mpmath") {
  if (!engine_test::recursion_outer_on_host) {
    MESSAGE("skipped: the outer passes of a recursion run on the host only");
    return;
  }
  std::map<std::tuple<std::string, std::string, int>, double> ref_vec;
  std::map<std::tuple<std::string, std::string, int, int>, double> ref_T;
  std::map<std::tuple<std::string, std::string, int, int>, double> ref_TT;
  std::map<std::tuple<std::string, std::string, int>, double> ref_q;
  {
    std::ifstream f(std::string(LAPLACE_REFERENCE_DIR) + "/engine_recursive_outer4.csv");
    REQUIRE(f.good());
    std::string line;
    std::getline(f, line);
    while (std::getline(f, line)) {
      if (line.empty()) continue;
      const auto c = detail::split_csv(line);
      const double v = detail::parse_hex(c[5]) + detail::parse_hex(c[6]);
      const int i = std::stoi(c[3]);
      const int j = std::stoi(c[4]);
      if (c[2] == "T") ref_T[{c[0], c[1], i, j}] = v;
      else if (c[2] == "TT") ref_TT[{c[0], c[1], i, j}] = v;
      else if (c[2] == "q") ref_q[{c[0], c[1], i}] = v;
      else ref_vec[{c[0], c[2], i}] = v;
    }
  }

  std::map<std::tuple<std::string, std::string, int>, double> ref_tau;
  {
    std::ifstream f(std::string(LAPLACE_REFERENCE_DIR) + "/engine_recursive_outer.csv");
    REQUIRE(f.good());
    std::string line;
    std::getline(f, line);
    while (std::getline(f, line)) {
      if (line.empty()) continue;
      const auto c = detail::split_csv(line);
      if (c[2] != "tau") continue;
      const double v = detail::parse_hex(c[4]) + detail::parse_hex(c[5]);
      ref_tau[{c[0], c[1], std::stoi(c[3])}] = v;
    }
  }

  const std::pair<const char*, double> d_cases[] = {{"0", 0.0}, {"1", 1.0}, {"0.37", 0.37}};
  for (const char* model : {"t", "gamma", "poisson"}) {
    const std::string mname(model);
    const std::vector<double> x0 = read_score_x0(mname);
    const int N = static_cast<int>(x0.size());
    std::vector<double> w1(static_cast<std::size_t>(N)), w2(static_cast<std::size_t>(N));
    std::vector<double> v1(static_cast<std::size_t>(N)), v2(static_cast<std::size_t>(N));
    for (int c = 0; c < N; ++c) {
      w1[static_cast<std::size_t>(c)] = ref_vec.at({mname, "w1", c});
      w2[static_cast<std::size_t>(c)] = ref_vec.at({mname, "w2", c});
      v1[static_cast<std::size_t>(c)] = ref_vec.at({mname, "v1", c});
      v2[static_cast<std::size_t>(c)] = ref_vec.at({mname, "v2", c});
    }
    const std::vector<double> W_dense = dense_outer_w(w1, w2);
    const std::vector<std::vector<double>> dirs = {v1, v2};

    for (const auto& dc : d_cases) {
      const std::string dstr(dc.first);
      const double dval = dc.second;
      const le::row_model m = le::build_row_model(score_reference_spec(mname, dval), score_n_params(mname), 16);
      const le::outer_pass_layout lo{N, 2, m.view.information_size};
      const std::vector<double> out = run_outer_order4<score_distribs>(m, x0, W_dense, dirs);
      REQUIRE(static_cast<int>(out.size()) == lo.size(4));

      double worst_tau = 0.0;
      for (int c = 0; c < N; ++c) {
        const double r = ref_tau.at({mname, dstr, c});
        const double got = out[static_cast<std::size_t>(lo.tau() + c)];
        const double rel = std::fabs(got - r) / std::max(1.0, std::fabs(r));
        worst_tau = std::max(worst_tau, rel);
        // against mpmath: worst measured 9.0e-15 (T, gamma d = 0 and t d = 1), gcc
        CHECK(std::fabs(got - r) <= 5e-14 * std::max(1.0, std::fabs(r)));
      }
      MESSAGE(mname, " d=", dstr, " tau: max rel ", worst_tau);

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
          CHECK(std::fabs(got - r) <= 5e-14 * std::max(1.0, std::fabs(r)));
        }
      }
      MESSAGE(mname, " d=", dstr, " T: max rel ", worst_T);

      double worst_TT = 0.0;
      for (int ab = 0; ab < 3; ++ab) {
        const int tp = lo.third_pair(ab);
        for (int c = 0; c < N; ++c) {
          const double r = ref_TT.at({mname, dstr, ab, c});
          const double got = out[static_cast<std::size_t>(tp + c)];
          const double rel = std::fabs(got - r) / std::max(1.0, std::fabs(r));
          worst_TT = std::max(worst_TT, rel);
          CHECK(std::fabs(got - r) <= 5e-14 * std::max(1.0, std::fabs(r)));
        }
      }
      MESSAGE(mname, " d=", dstr, " TT: max rel ", worst_TT);

      double worst_q = 0.0;
      for (int ab = 0; ab < 3; ++ab) {
        const double r = ref_q.at({mname, dstr, ab});
        const double got = out[static_cast<std::size_t>(lo.fourth_pair(ab))];
        const double rel = std::fabs(got - r) / std::max(1.0, std::fabs(r));
        worst_q = std::max(worst_q, rel);
        CHECK(std::fabs(got - r) <= 5e-14 * std::max(1.0, std::fabs(r)));
      }
      MESSAGE(mname, " d=", dstr, " q: max rel ", worst_q);
    }
  }
}

TEST_CASE("engine: recursion outer order 4 against differences") {
  if (!engine_test::recursion_outer_on_host) {
    MESSAGE("skipped: the outer passes of a recursion run on the host only");
    return;
  }
  const std::pair<const char*, double> d_cases[] = {{"0", 0.0}, {"1", 1.0}, {"0.37", 0.37}};
  for (const char* model : {"t", "gamma", "poisson"}) {
    const std::string mname(model);
    for (const auto& dc : d_cases) {
      const std::string dstr(dc.first);
      std::vector<double> truth;
      const le::row_model_spec s = score_simulated_spec(mname, 6, 40, dc.second, 31, &truth);
      const le::row_model m = le::build_row_model(s, score_n_params(mname), 16);
      const std::vector<double> x = perturbed_point(truth);
      check_order4_differences<score_distribs>(mname, dstr, m, x);
    }
  }
  {
    std::vector<double> truth;
    const le::row_model_spec s = gas_simulated_spec(6, 40, true, 24, &truth);
    const le::row_model m = le::build_row_model(s, 2, 16);
    const std::vector<double> x = perturbed_point(truth);
    check_order4_differences<recursive_distribs>(std::string("t_group"), std::string("0"), m, x);
  }
}

TEST_CASE("engine: recursion outer order 4 refusals") {
  const le::row_model m = le::build_row_model(score_reference_spec("t", 1.0), 2, 16);
  const int N = m.n_coordinates();
  Kokkos::View<double*, le::row_model_view::mem> xd("x", N);
  Kokkos::View<double*, le::row_model_view::mem> hi("hi", m.view.information_size);
  std::vector<double> out;

  Kokkos::View<double**, Kokkos::LayoutLeft, le::row_model_view::mem> v5("v5", N, 3);
  CHECK_THROWS_AS((le::assemble_outer_row_model<score_distribs, 5>(m, 5, xd, hi, v5, 1, out)), std::invalid_argument);

  Kokkos::View<double**, Kokkos::LayoutLeft, le::row_model_view::mem> vc("vc", N, 4);
  Kokkos::View<double*, le::row_model_view::mem> kappa("kappa", 1);
  CHECK_THROWS_AS((le::assemble_outer_row_model<score_distribs>(
                      m, 4, xd, hi, vc, 2, out, le::marginal_determinant_information::observed, 1, kappa)),
                  std::invalid_argument);

  Kokkos::View<double**, Kokkos::LayoutLeft, le::row_model_view::mem> v_many("v_many", N, 5);
  CHECK_THROWS_AS((le::assemble_outer_row_model<score_distribs>(m, 4, xd, hi, v_many, 5, out)), std::invalid_argument);
}
