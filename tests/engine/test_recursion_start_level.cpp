// Tests for free and given starts and a free level of a recursive row model (gas(1, 1) Student t):
// mpmath reference (F, g, H, tau, T, TT, q on nested and crossed routes), central finite differences
// and host twin, outer tau differences, inner fit from the four starts, equivalence of zero given
// start to stationary start, nested vs crossed route agreement, scratch vs stack route equality,
// marginal criterion differences on a random start, and start/level/predictor refusals.
// Host code: the kernels are launched by the library's functions.

#include <doctest/doctest.h>

#include <laplace/distrib/generic_info.hpp>
#include <laplace/engine/inner_fit.hpp>
#include <laplace/engine/marginal_criterion.hpp>
#include <laplace/engine/outer_rows.hpp>

#include "recursion_models.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <limits>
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

// Bounds, from the measured errors (set after the first run)
constexpr double reference_inner_bound = 2e-14;   // F, g, H against mpmath, relative to max(1, |ref|)
constexpr double reference_outer_bound = 3e-14;   // tau, T, TT, q against mpmath, relative to max(1, |ref|)
constexpr double route_bound = 1e-13;             // nested against crossed (force_union)

// Bounds from test_recursion_differences.cpp, test_recursion_outer.cpp and test_recursion_criterion.cpp
constexpr double fd_grad_bound = 1e-8;
constexpr double fd_hess_bound = 1e-6;
constexpr double twin_expected_bound = 1e-7;
constexpr double fd_tau_bound = 3e-8;
constexpr double inner_fit_grad_bound = 1e-10;  // at most 2.6e-13 (gcc, 1/8/16 threads), polished; 2.1e-6 before
constexpr double criterion_fd_grad_bound = 1e-7;
constexpr double criterion_fd_hess_bound = 1e-7;
constexpr double criterion_route_bound = 1e-10;

std::vector<double> perturbed_point(const std::vector<double>& truth) {
  rng r(5);
  std::vector<double> x = truth;
  for (double& v : x) v += 0.05 * r.norm();
  return x;
}

lo::optimizer_vector vec(const std::vector<double>& v) {
  lo::optimizer_vector x("u", v.size());
  for (std::size_t j = 0; j < v.size(); ++j) x(j) = v[j];
  return x;
}

lo::newton_optimizer<> tight_inner() {
  lo::newton_optimizer<> nt;
  nt.stop_rule.tolerance = 1e-14;
  nt.stop_rule.resolution_multiple = 0.0;
  return nt;
}

lo::newton_optimizer<> tight_criterion() {
  lo::newton_optimizer<> nt;
  nt.stop_rule.tolerance = 1e-15;
  return nt;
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

// Sets the hook that forces the scratch route for its lifetime, and clears it when leaving the scope.
struct forced_scratch_guard {
  forced_scratch_guard() { le::detail_scratch::force_scratch_route = true; }
  ~forced_scratch_guard() { le::detail_scratch::force_scratch_route = false; }
  forced_scratch_guard(const forced_scratch_guard&) = delete;
  forced_scratch_guard& operator=(const forced_scratch_guard&) = delete;
};

void make_w_vectors(int N, std::vector<double>& w1, std::vector<double>& w2) {
  w1.resize(static_cast<std::size_t>(N));
  w2.resize(static_cast<std::size_t>(N));
  for (int c = 0; c < N; ++c) {
    w1[static_cast<std::size_t>(c)] = static_cast<double>(c + 1) / static_cast<double>(N) * 0.3;
    w2[static_cast<std::size_t>(c)] = (c % 2 == 0 ? 1.0 : -1.0) * 0.2;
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
  le::assemble_outer_row_model<recursive_distribs>(m, 3, xd, Wd, V, 0, out);
  return out;
}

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
  le::assemble_outer_row_model<recursive_distribs>(m, 4, xd, Wd, Vd, A, out);
  return out;
}

double trace_w_h(const le::row_model& m, const std::vector<double>& W_dense, const le::row_assembly& H) {
  const int N = m.n_coordinates();
  double tr = 0.0;
  for (std::size_t q = 0; q < m.information_row.size(); ++q) {
    const int r = m.information_row[q], c = m.information_column[q];
    const double wq = W_dense[static_cast<std::size_t>(r) * N + c];
    tr += wq * H.information[q] * (r != c ? 2.0 : 1.0);
  }
  return tr;
}

double worst_relative_diff(const std::vector<double>& a, const std::vector<double>& b) {
  REQUIRE(a.size() == b.size());
  double worst = 0.0;
  for (std::size_t i = 0; i < b.size(); ++i) {
    worst = std::max(worst, std::fabs(a[i] - b[i]) / std::max(1.0, std::fabs(b[i])));
  }
  return worst;
}

}  // namespace

TEST_CASE("engine: recursion starts against mpmath") {
  if (!engine_test::recursion_outer_on_host) {
    MESSAGE("skipped: the outer passes of a recursion run on the host only");
    return;
  }
  std::map<std::tuple<std::string, std::string, int>, double> ref_vec;
  std::map<std::tuple<std::string, std::string>, double> ref_F;
  std::map<std::tuple<std::string, std::string, int>, double> ref_g;
  std::map<std::tuple<std::string, std::string, int, int>, double> ref_H;
  std::map<std::tuple<std::string, std::string, int>, double> ref_tau;
  std::map<std::tuple<std::string, std::string, int, int>, double> ref_T;
  std::map<std::tuple<std::string, std::string, int, int>, double> ref_TT;
  std::map<std::tuple<std::string, std::string, int>, double> ref_q;
  {
    std::ifstream f(std::string(LAPLACE_REFERENCE_DIR) + "/engine_recursive_starts.csv");
    REQUIRE(f.good());
    std::string line;
    std::getline(f, line);
    while (std::getline(f, line)) {
      if (line.empty()) continue;
      const auto c = detail::split_csv(line);
      const double v = detail::parse_hex(c[5]) + detail::parse_hex(c[6]);
      const int i = std::stoi(c[3]);
      const int j = std::stoi(c[4]);
      if (c[2] == "F") ref_F[{c[0], c[1]}] = v;
      else if (c[2] == "g") ref_g[{c[0], c[1], i}] = v;
      else if (c[2] == "H") ref_H[{c[0], c[1], i, j}] = v;
      else if (c[2] == "tau") ref_tau[{c[0], c[1], i}] = v;
      else if (c[2] == "T") ref_T[{c[0], c[1], i, j}] = v;
      else if (c[2] == "TT") ref_TT[{c[0], c[1], i, j}] = v;
      else if (c[2] == "q") ref_q[{c[0], c[1], i}] = v;
      else ref_vec[{c[0], c[2], i}] = v;
    }
  }

  const std::pair<const char*, double> d_cases[] = {{"0", 0.0}, {"1", 1.0}};
  for (const char* model : {"free", "given_level", "shared_level"}) {
    const std::string mname(model);
    for (const auto& dc : d_cases) {
      const std::string dstr(dc.first);
      const double dval = dc.second;
      for (const bool crossed : {false, true}) {
        const std::string rlabel = crossed ? "crossed" : "nested";
        le::row_model_spec s = start_reference_spec(mname, dval);
        s.reduction.recursion.force_union = crossed;
        const le::row_model m = le::build_row_model(s, 2, 16);
        CHECK(m.rec.crossed == crossed);
        const int N = m.n_coordinates();

        std::vector<double> x0(static_cast<std::size_t>(N));
        std::vector<double> v1(static_cast<std::size_t>(N)), v2(static_cast<std::size_t>(N));
        std::vector<double> w1(static_cast<std::size_t>(N)), w2(static_cast<std::size_t>(N));
        for (int c = 0; c < N; ++c) {
          x0[static_cast<std::size_t>(c)] = ref_vec.at({mname, "x0", c});
          v1[static_cast<std::size_t>(c)] = ref_vec.at({mname, "v1", c});
          v2[static_cast<std::size_t>(c)] = ref_vec.at({mname, "v2", c});
          w1[static_cast<std::size_t>(c)] = ref_vec.at({mname, "w1", c});
          w2[static_cast<std::size_t>(c)] = ref_vec.at({mname, "w2", c});
        }
        const std::vector<double> W_dense = dense_outer_w(w1, w2);
        const std::vector<std::vector<double>> dirs = {v1, v2};

        const auto v_asm = run(m, x0, le::row_quantity::value);
        const auto g_asm = run(m, x0, le::row_quantity::gradient);
        const auto H_asm = run(m, x0, le::row_quantity::observed_information);
        const std::vector<double> H_dense = dense_information(m, H_asm);

        const double rF = ref_F.at({mname, dstr});
        const double err_F = std::fabs(v_asm.value - rF) / std::max(1.0, std::fabs(rF));
        CHECK(err_F <= reference_inner_bound);

        double err_g = 0.0;
        for (int c = 0; c < N; ++c) {
          const double r = ref_g.at({mname, dstr, c});
          err_g = std::max(err_g, std::fabs(g_asm.gradient[static_cast<std::size_t>(c)] - r) / std::max(1.0, std::fabs(r)));
        }
        CHECK(err_g <= reference_inner_bound);

        double err_H = 0.0;
        for (int row = 0; row < N; ++row) {
          for (int col = 0; col <= row; ++col) {
            const double r = ref_H.at({mname, dstr, row, col});
            const double got = H_dense[static_cast<std::size_t>(row) * N + col];
            err_H = std::max(err_H, std::fabs(got - r) / std::max(1.0, std::fabs(r)));
          }
        }
        CHECK(err_H <= reference_inner_bound);

        const std::vector<double> tau = run_outer_tau(m, x0, W_dense);
        REQUIRE(static_cast<int>(tau.size()) == N);
        double err_tau = 0.0;
        for (int c = 0; c < N; ++c) {
          const double r = ref_tau.at({mname, dstr, c});
          err_tau = std::max(err_tau, std::fabs(tau[static_cast<std::size_t>(c)] - r) / std::max(1.0, std::fabs(r)));
        }
        CHECK(err_tau <= reference_outer_bound);

        const le::outer_pass_layout layout{N, 2, m.view.information_size};
        const std::vector<double> out = run_outer_order4(m, x0, W_dense, dirs);
        REQUIRE(static_cast<int>(out.size()) == layout.size(4));

        double err_T = 0.0;
        const int n_pos = static_cast<int>(m.information_row.size());
        for (int a = 0; a < 2; ++a) {
          std::vector<double> T_dense(static_cast<std::size_t>(N) * N, 0.0);
          const int td = layout.third_direction(a);
          for (int q = 0; q < n_pos; ++q) {
            const int row = m.information_row[static_cast<std::size_t>(q)];
            const int col = m.information_column[static_cast<std::size_t>(q)];
            T_dense[static_cast<std::size_t>(row) * N + col] = out[static_cast<std::size_t>(td + q)];
          }
          for (int row = 0; row < N; ++row) {
            for (int col = 0; col <= row; ++col) {
              const double r = ref_T.at({mname, dstr, a, row * N + col});
              const double got = T_dense[static_cast<std::size_t>(row) * N + col];
              err_T = std::max(err_T, std::fabs(got - r) / std::max(1.0, std::fabs(r)));
            }
          }
        }
        CHECK(err_T <= reference_outer_bound);

        double err_TT = 0.0;
        for (int ab = 0; ab < 3; ++ab) {
          const int tp = layout.third_pair(ab);
          for (int c = 0; c < N; ++c) {
            const double r = ref_TT.at({mname, dstr, ab, c});
            const double got = out[static_cast<std::size_t>(tp + c)];
            err_TT = std::max(err_TT, std::fabs(got - r) / std::max(1.0, std::fabs(r)));
          }
        }
        CHECK(err_TT <= reference_outer_bound);

        double err_q = 0.0;
        for (int ab = 0; ab < 3; ++ab) {
          const double r = ref_q.at({mname, dstr, ab});
          const double got = out[static_cast<std::size_t>(layout.fourth_pair(ab))];
          err_q = std::max(err_q, std::fabs(got - r) / std::max(1.0, std::fabs(r)));
        }
        CHECK(err_q <= reference_outer_bound);

        MESSAGE(mname, " d=", dstr, " ", rlabel, ": F=", err_F, ", g=", err_g, ", H=", err_H, ", tau=", err_tau,
                ", T=", err_T, ", TT=", err_TT, ", q=", err_q);
      }
    }
  }
}

TEST_CASE("engine: recursion starts gradient and information against differences") {
  const std::pair<int, bool> cases[] = {{1, true}, {2, true}, {3, true}, {1, false}};
  for (const auto& cfg : cases) {
    const int start = cfg.first;
    const bool level = cfg.second;
    std::vector<double> truth;
    const le::row_model_spec s = start_simulated_spec(6, 40, start, level, static_cast<std::uint64_t>(41 + start), &truth);
    const le::row_model m = le::build_row_model(s, 2, 16);
    const int N = m.n_coordinates();
    const int n = static_cast<int>(s.y.size());
    const int R = s.n_predictors;
    const int NQ = R + 1;
    const std::vector<double> x = perturbed_point(truth);

    // Gradient against central differences of the value
    {
      const auto g = run(m, x, le::row_quantity::gradient);
      constexpr double h = 1e-5;
      double worst = 0.0, scale = 0.0;
      for (int k = 0; k < N; ++k) {
        std::vector<double> xp = x, xm = x;
        xp[static_cast<std::size_t>(k)] += h;
        xm[static_cast<std::size_t>(k)] -= h;
        const double fp = run(m, xp, le::row_quantity::value).value;
        const double fm = run(m, xm, le::row_quantity::value).value;
        const double fd = (fp - fm) / (2.0 * h);
        worst = std::max(worst, std::fabs(g.gradient[static_cast<std::size_t>(k)] - fd));
        scale = std::max(scale, std::fabs(g.gradient[static_cast<std::size_t>(k)]));
      }
      REQUIRE(scale > 0.0);
      CHECK(worst / scale <= fd_grad_bound);
    }

    // Observed information symmetry and central differences of the gradient
    {
      const auto H_asm = run(m, x, le::row_quantity::observed_information);
      const std::vector<double> H = dense_information(m, H_asm);
      for (int r = 0; r < N; ++r)
        for (int c = r + 1; c < N; ++c)
          CHECK(H[static_cast<std::size_t>(r) * N + c] == H[static_cast<std::size_t>(c) * N + r]);

      constexpr double h = 1e-5;
      double worst = 0.0, scale = 0.0;
      for (int k = 0; k < N; ++k) {
        std::vector<double> xp = x, xm = x;
        xp[static_cast<std::size_t>(k)] += h;
        xm[static_cast<std::size_t>(k)] -= h;
        const auto gp = run(m, xp, le::row_quantity::gradient);
        const auto gm = run(m, xm, le::row_quantity::gradient);
        for (int r = 0; r < N; ++r) {
          const double fd = (gp.gradient[static_cast<std::size_t>(r)] - gm.gradient[static_cast<std::size_t>(r)]) / (2.0 * h);
          const double entry = H[static_cast<std::size_t>(r) * N + k];
          worst = std::max(worst, std::fabs(entry - fd));
          scale = std::max(scale, std::fabs(entry));
        }
      }
      REQUIRE(scale > 0.0);
      CHECK(worst / scale <= fd_hess_bound);
    }

    // Expected information against the host twin (Z_t by central differences of recursion_path)
    {
      const auto E_asm = run(m, x, le::row_quantity::expected_information);
      const std::vector<double> E = dense_information(m, E_asm);

      const std::vector<double> z0 = le::recursion_path<recursive_distribs>(m, x);
      constexpr double h = 1e-6;
      std::vector<double> Z(static_cast<std::size_t>(n) * N, 0.0);
      for (int k = 0; k < N; ++k) {
        std::vector<double> xp = x, xm = x;
        xp[static_cast<std::size_t>(k)] += h;
        xm[static_cast<std::size_t>(k)] -= h;
        const std::vector<double> zp = le::recursion_path<recursive_distribs>(m, xp);
        const std::vector<double> zm = le::recursion_path<recursive_distribs>(m, xm);
        for (int t = 0; t < n; ++t)
          Z[static_cast<std::size_t>(t) * N + k] = (zp[static_cast<std::size_t>(t)] - zm[static_cast<std::size_t>(t)]) / (2.0 * h);
      }

      std::vector<double> twin(static_cast<std::size_t>(N) * N, 0.0);
      std::vector<double> K(static_cast<std::size_t>(NQ) * N, 0.0);
      std::vector<double> tmp(static_cast<std::size_t>(N), 0.0);
      for (int t = 0; t < n; ++t) {
        std::fill(K.begin(), K.end(), 0.0);
        for (const auto& d : s.design)
          for (int j = 0; j < d.width; ++j) {
            const int c = d.coefficient[static_cast<std::size_t>(t) * d.width + j];
            if (c >= 0) K[static_cast<std::size_t>(d.predictor) * N + c] += d.value[static_cast<std::size_t>(t) * d.width + j];
          }
        for (int k = 0; k < N; ++k) K[static_cast<std::size_t>(R) * N + k] = Z[static_cast<std::size_t>(t) * N + k];

        double eta[4] = {};
        for (int r = 0; r < R; ++r)
          for (int k = 0; k < N; ++k) eta[r] += K[static_cast<std::size_t>(r) * N + k] * x[static_cast<std::size_t>(k)];

        const double mu = eta[0] + z0[static_cast<std::size_t>(t)];
        const double sigma = std::exp(eta[1]);
        const held_student dist =
            ld::fixed<ld::coord_of<ld::student_t1_distrib>("nu")>(ld::student_t1_distrib{mu, sigma, 5.0}, 5.0);
        const auto I = ld::distrib_expected_info<0>(dist);
        const double Imat[2][2] = {{I.v[0], I.v[1]}, {I.v[1], I.v[2]}};

        double J[2][5] = {};
        J[0][0] = 1.0;
        J[0][4] = 1.0;
        J[1][1] = sigma;

        double Mt[5][5] = {};
        for (int p = 0; p < NQ; ++p)
          for (int q = 0; q < NQ; ++q) {
            double v = 0.0;
            for (int a = 0; a < 2; ++a)
              for (int b = 0; b < 2; ++b) v += J[a][p] * Imat[a][b] * J[b][q];
            Mt[p][q] = v;
          }

        for (int p = 0; p < NQ; ++p) {
          for (int k = 0; k < N; ++k) {
            double v = 0.0;
            for (int q = 0; q < NQ; ++q) v += Mt[p][q] * K[static_cast<std::size_t>(q) * N + k];
            tmp[static_cast<std::size_t>(k)] = v;
          }
          for (int r = 0; r < N; ++r) {
            const double kr = K[static_cast<std::size_t>(p) * N + r];
            if (kr == 0.0) continue;
            for (int c = 0; c < N; ++c) twin[static_cast<std::size_t>(r) * N + c] += kr * tmp[static_cast<std::size_t>(c)];
          }
        }
      }

      double worst = 0.0, scale = 0.0;
      for (std::size_t idx = 0; idx < E.size(); ++idx) {
        worst = std::max(worst, std::fabs(E[idx] - twin[idx]));
        scale = std::max(scale, std::fabs(E[idx]));
      }
      REQUIRE(scale > 0.0);
      CHECK(worst / scale <= twin_expected_bound);
    }
  }
}

TEST_CASE("engine: recursion starts outer tau against differences") {
  if (!engine_test::recursion_outer_on_host) {
    MESSAGE("skipped: the outer passes of a recursion run on the host only");
    return;
  }
  constexpr double h = 1e-5;
  const std::pair<int, bool> cases[] = {{1, true}, {2, true}, {3, true}, {1, false}};
  for (const auto& cfg : cases) {
    const int start = cfg.first;
    const bool level = cfg.second;
    std::vector<double> truth;
    const le::row_model_spec s = start_simulated_spec(6, 40, start, level, static_cast<std::uint64_t>(41 + start), &truth);
    const le::row_model m = le::build_row_model(s, 2, 16);
    const int N = m.n_coordinates();
    const std::vector<double> x = perturbed_point(truth);

    std::vector<double> w1, w2;
    make_w_vectors(N, w1, w2);
    const std::vector<double> W_dense = dense_outer_w(w1, w2);
    const std::vector<double> tau = run_outer_tau(m, x, W_dense);
    REQUIRE(static_cast<int>(tau.size()) == N);

    double worst = 0.0, scale = 0.0;
    for (int c = 0; c < N; ++c) {
      std::vector<double> xp = x, xm = x;
      xp[static_cast<std::size_t>(c)] += h;
      xm[static_cast<std::size_t>(c)] -= h;
      const auto Hp = run(m, xp, le::row_quantity::observed_information);
      const auto Hm = run(m, xm, le::row_quantity::observed_information);
      const double fd = (trace_w_h(m, W_dense, Hp) - trace_w_h(m, W_dense, Hm)) / (2.0 * h);
      worst = std::max(worst, std::fabs(tau[static_cast<std::size_t>(c)] - fd));
      scale = std::max(scale, std::fabs(tau[static_cast<std::size_t>(c)]));
    }
    REQUIRE(scale > 0.0);
    CHECK(worst <= fd_tau_bound * scale);
  }
}

TEST_CASE("engine: recursion starts inner fit") {
  for (const int start : {1, 3}) {
    const le::row_model_spec s = start_simulated_spec(6, 40, start, true, static_cast<std::uint64_t>(41 + start));
    const le::row_model m = le::build_row_model(s, 2, 16);
    const int N = m.n_coordinates();

    le::row_model_objective<recursive_distribs, lo::dense_curvature_matrix> obj(m, {});
    const auto rep = le::fit_inner(obj, tight_inner());
    REQUIRE(lo::optimizer_succeeded(rep.optimizer.status));
    CHECK(rep.starts == 4);

    std::vector<double> xhat(static_cast<std::size_t>(N));
    for (int k = 0; k < N; ++k) xhat[static_cast<std::size_t>(k)] = rep.optimizer.point(k);
    const auto g = run(m, xhat, le::row_quantity::gradient);
    double gnorm = 0.0;
    for (int k = 0; k < N; ++k) gnorm += g.gradient[static_cast<std::size_t>(k)] * g.gradient[static_cast<std::size_t>(k)];
    const double grad_norm = std::sqrt(gnorm);
    CHECK(grad_norm < inner_fit_grad_bound);
    CHECK(rep.polishing_steps == 1);
    MESSAGE("recursion starts inner fit (start=", start, "): ||g||=", grad_norm,
            ", iterations=", rep.optimizer.iterations, ", polishing=", rep.polishing_steps,
            ", before=", rep.gradient_norm_before_polishing, ", after=", rep.gradient_norm_after_polishing);
  }
}

TEST_CASE("engine: recursion given start of zeros equals the stationary start") {
  std::vector<double> truth;
  const le::row_model_spec s0 = start_simulated_spec(6, 40, 0, false, 7, &truth);
  le::row_model_spec sg = s0;
  sg.reduction.recursion.start = le::row_recursion_start::given;
  sg.reduction.recursion.start_given.assign(6, 0.0);

  const le::row_model m0 = le::build_row_model(s0, 2, 16);
  const le::row_model mg = le::build_row_model(sg, 2, 16);
  const std::vector<double> x = perturbed_point(truth);

  const auto v0 = run(m0, x, le::row_quantity::value);
  const auto vg = run(mg, x, le::row_quantity::value);
  CHECK(vg.value == v0.value);

  const auto g0 = run(m0, x, le::row_quantity::gradient);
  const auto gg = run(mg, x, le::row_quantity::gradient);
  REQUIRE(gg.gradient.size() == g0.gradient.size());
  for (std::size_t k = 0; k < g0.gradient.size(); ++k) CHECK(gg.gradient[k] == g0.gradient[k]);

  const std::vector<double> ho0 = dense_information(m0, run(m0, x, le::row_quantity::observed_information));
  const std::vector<double> hog = dense_information(mg, run(mg, x, le::row_quantity::observed_information));
  REQUIRE(hog.size() == ho0.size());
  for (std::size_t k = 0; k < ho0.size(); ++k) CHECK(hog[k] == ho0[k]);

  const std::vector<double> he0 = dense_information(m0, run(m0, x, le::row_quantity::expected_information));
  const std::vector<double> heg = dense_information(mg, run(mg, x, le::row_quantity::expected_information));
  REQUIRE(heg.size() == he0.size());
  for (std::size_t k = 0; k < he0.size(); ++k) CHECK(heg[k] == he0[k]);
}

TEST_CASE("engine: recursion starts nested and crossed routes agree") {
  for (const int start : {1, 2, 3}) {
    std::vector<double> truth;
    const le::row_model_spec s = start_simulated_spec(6, 40, start, true, static_cast<std::uint64_t>(41 + start), &truth);
    le::row_model_spec s2 = s;
    s2.reduction.recursion.force_union = true;

    const le::row_model m = le::build_row_model(s, 2, 16);
    const le::row_model m2 = le::build_row_model(s2, 2, 16);
    CHECK(!m.rec.crossed);
    CHECK(m2.rec.crossed);

    const std::vector<double> x = perturbed_point(truth);

    const auto v = run(m, x, le::row_quantity::value);
    const auto v2 = run(m2, x, le::row_quantity::value);
    CHECK(std::fabs(v2.value - v.value) / std::max(1.0, std::fabs(v.value)) <= route_bound);

    const auto g = run(m, x, le::row_quantity::gradient);
    const auto g2 = run(m2, x, le::row_quantity::gradient);
    CHECK(worst_relative_diff(g2.gradient, g.gradient) <= route_bound);

    const std::vector<double> ho = dense_information(m, run(m, x, le::row_quantity::observed_information));
    const std::vector<double> ho2 = dense_information(m2, run(m2, x, le::row_quantity::observed_information));
    CHECK(worst_relative_diff(ho2, ho) <= route_bound);

    const std::vector<double> he = dense_information(m, run(m, x, le::row_quantity::expected_information));
    const std::vector<double> he2 = dense_information(m2, run(m2, x, le::row_quantity::expected_information));
    CHECK(worst_relative_diff(he2, he) <= route_bound);
  }
}

TEST_CASE("engine: recursion starts scratch route equals stack route") {
  for (const bool crossed : {false, true}) {
    std::vector<double> truth;
    le::row_model_spec s = start_simulated_spec(6, 40, 1, true, 42, &truth);
    s.reduction.recursion.force_union = crossed;
    const le::row_model m = le::build_row_model(s, 2, 16);
    CHECK(m.rec.crossed == crossed);
    const std::vector<double> x = perturbed_point(truth);

    const auto stack = run(m, x, le::row_quantity::observed_information);
    le::row_assembly scratch;
    {
      forced_scratch_guard guard;
      scratch = run(m, x, le::row_quantity::observed_information);
    }

    const double dv = std::fabs(scratch.value - stack.value);
    const double sv = std::max(1.0, std::fabs(stack.value));
    CHECK(dv <= route_bound * sv);
    CHECK(worst_relative_diff(scratch.gradient, stack.gradient) <= route_bound);

    const std::vector<double> hs = dense_information(m, stack);
    const std::vector<double> hr = dense_information(m, scratch);
    CHECK(worst_relative_diff(hr, hs) <= route_bound);
  }
}

TEST_CASE("engine: recursion random start criterion against differences") {
  if (!engine_test::recursion_outer_on_host) {
    MESSAGE("skipped: the outer passes of a recursion run on the host only");
    return;
  }
  std::vector<double> truth;
  const auto s = start_simulated_spec(6, 40, 1, false, 24, &truth);
  std::vector<double> x0 = truth;
  for (int g = 0; g < s.n_groups; ++g) x0[static_cast<std::size_t>(s.n_global + g)] = 0.0;
  const auto m = le::build_row_model(s, 2);
  const std::vector<le::penalty_term> pen = {group_gaussian_prior(s, 0, 0, 1.0)};
  const std::vector<le::penalty_hyperparameter> hyper = {{log_link()}};
  const std::vector<double> u0 = {std::log(0.3)};

  constexpr double h = 1e-4;
  constexpr int A = 1;
  const std::array<le::latent_inverse_route, 2> routes = {
      le::latent_inverse_route::dense, le::latent_inverse_route::selected};

  std::array<double, 2> v_route{};
  std::array<double, 2> g_route{};
  std::array<double, 2> h_route{};
  std::vector<double> xhat0;

  for (std::size_t r = 0; r < routes.size(); ++r) {
    le::laplace_marginal_criterion<recursive_distribs> crit(m, pen, hyper, {}, {}, x0, tight_criterion());
    crit.set_latent_inverse_route(routes[r]);
    lo::optimizer_vector g("g", A);
    lo::dense_curvature_matrix H("H", A, A);
    v_route[r] = crit.value_gradient_curvature(vec(u0), g, H);
    REQUIRE(std::isfinite(v_route[r]));
    g_route[r] = g(0);
    h_route[r] = H(0, 0);
    if (r == 0) xhat0 = crit.inner_point();
  }

  le::laplace_marginal_criterion<recursive_distribs> cp(m, pen, hyper, {}, {}, xhat0, tight_criterion());
  le::laplace_marginal_criterion<recursive_distribs> cm(m, pen, hyper, {}, {}, xhat0, tight_criterion());
  lo::optimizer_vector gp("gp", A), gm("gm", A);
  const double vp = cp.value_gradient(vec({u0[0] + h}), gp);
  const double vm = cm.value_gradient(vec({u0[0] - h}), gm);
  REQUIRE(std::isfinite(vp));
  REQUIRE(std::isfinite(vm));

  const double fd_g = (vp - vm) / (2.0 * h);
  const double fd_h = (gp(0) - gm(0)) / (2.0 * h);
  const double grad_scale = std::abs(g_route[0]);
  const double hess_scale = std::abs(h_route[0]);

  for (std::size_t r = 0; r < routes.size(); ++r) {
    const double grad_err = std::abs(g_route[r] - fd_g);
    const double hess_err = std::abs(h_route[r] - fd_h);
    MESSAGE(route_label(routes[r]), ": V=", v_route[r], ", grad err=", grad_err, " (scale ", grad_scale,
            "), hess err=", hess_err, " (scale ", hess_scale, ")");
    CHECK(grad_err <= criterion_fd_grad_bound * (1.0 + grad_scale));
    CHECK(hess_err <= criterion_fd_hess_bound * (1.0 + hess_scale));
  }
  CHECK(std::abs(v_route[1] - v_route[0]) <= criterion_route_bound * (1.0 + std::abs(v_route[0])));
  CHECK(std::abs(g_route[1] - g_route[0]) <= criterion_route_bound * (1.0 + grad_scale));
  CHECK(std::abs(h_route[1] - h_route[0]) <= criterion_route_bound * (1.0 + hess_scale));
}

TEST_CASE("engine: recursion start refusals") {
  // Stationary with level_slot = 5
  {
    le::row_model_spec s = start_reference_spec("given_level", 0.0);
    s.reduction.recursion.start = le::row_recursion_start::stationary;
    s.reduction.recursion.start_given.clear();
    s.reduction.recursion.level_slot = 5;
    CHECK_THROWS_WITH_AS((void)le::build_row_model(s, 2, 16), doctest::Contains("leave level_slot at -1"),
                         std::invalid_argument);
  }

  // Stationary with start_slot = 6
  {
    le::row_model_spec s = start_reference_spec("free", 0.0);
    s.reduction.recursion.start = le::row_recursion_start::stationary;
    s.reduction.recursion.start_slot = 6;
    CHECK_THROWS_WITH_AS((void)le::build_row_model(s, 2, 16),
                         doctest::Contains("start_slot is read only by the free start"), std::invalid_argument);
  }

  // Free with start_slot = -1 and with start_slot = L
  {
    le::row_model_spec s = start_reference_spec("free", 0.0);
    const int L = le::build_row_model(s, 2, 16).view.n_local();
    s.reduction.recursion.start_slot = -1;
    CHECK_THROWS_WITH_AS((void)le::build_row_model(s, 2, 16), doctest::Contains("start_slot must name a local slot"),
                         std::invalid_argument);
    s.reduction.recursion.start_slot = L;
    CHECK_THROWS_WITH_AS((void)le::build_row_model(s, 2, 16), doctest::Contains("start_slot must name a local slot"),
                         std::invalid_argument);
  }

  // Free with non-empty start_given
  {
    le::row_model_spec s = start_reference_spec("free", 0.0);
    s.reduction.recursion.start_given = {0.0, 0.0};
    CHECK_THROWS_WITH_AS((void)le::build_row_model(s, 2, 16),
                         doctest::Contains("start_given is read only by the given start"), std::invalid_argument);
  }

  // Given with start_given of size 1 (two series)
  {
    le::row_model_spec s = start_reference_spec("given_level", 0.0);
    s.reduction.recursion.start_given = {0.3};
    CHECK_THROWS_WITH_AS((void)le::build_row_model(s, 2, 16),
                         doctest::Contains("start_given needs one entry per series"), std::invalid_argument);
  }

  // Given with a NaN entry
  {
    le::row_model_spec s = start_reference_spec("given_level", 0.0);
    s.reduction.recursion.start_given = {0.3, std::numeric_limits<double>::quiet_NaN()};
    CHECK_THROWS_WITH_AS((void)le::build_row_model(s, 2, 16), doctest::Contains("start_given must be finite"),
                         std::invalid_argument);
  }

  // Given with start_slot = 6
  {
    le::row_model_spec s = start_reference_spec("given_level", 0.0);
    s.reduction.recursion.start_slot = 6;
    CHECK_THROWS_WITH_AS((void)le::build_row_model(s, 2, 16),
                         doctest::Contains("start_slot is read only by the free start"), std::invalid_argument);
  }

  // level_slot = -2
  {
    le::row_model_spec s = start_reference_spec("given_level", 0.0);
    s.reduction.recursion.level_slot = -2;
    CHECK_THROWS_WITH_AS((void)le::build_row_model(s, 2, 16),
                         doctest::Contains("level_slot must be -1 or name a local slot"), std::invalid_argument);
  }

  // Recursion with 5 linear predictors
  {
    le::row_model_spec s = start_reference_spec("given_level", 0.0);
    const std::vector<double> one(s.y.size(), 1.0);
    s.n_predictors = 5;
    s.design.push_back(le::design_column(4, one, s.n_global));
    s.n_global += 1;
    s.param_value = {0, 5};
    CHECK_THROWS_WITH_AS((void)le::build_row_model(s, 2, 16), doctest::Contains("at most 4 linear predictors"),
                         std::invalid_argument);
  }
}
