// Tests for the gas_pq vector-state recursive step (Student t, nu = 5):
// step type value/d1/d2_sparse checks, mpmath reference (F, g, H on nested and crossed routes),
// gas_pq(1, 1) identity with gas, zero extra lags identity, central finite differences and host twin,
// inner fit from the four starts, nested vs crossed route agreement, scratch vs stack route equality,
// and build/outer/criterion refusals.
// Host code: the kernels are launched by the library's functions.

#include <doctest/doctest.h>

#include <laplace/distrib/generic_info.hpp>
#include <laplace/engine/inner_fit.hpp>
#include <laplace/engine/marginal_criterion.hpp>
#include <laplace/engine/outer_rows.hpp>
#include <laplace/engine/recursion_step.hpp>

#include "recursion_models.hpp"

#include <algorithm>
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

// Bounds, from the measured errors (set after the first run)
constexpr double reference_bound = 2e-14;   // F, g, H against mpmath, relative to max(1, |ref|)
constexpr double identity_bound = 1e-13;    // gas_pq(1, 1) against gas, relative to max(1, |ref|)
constexpr double route_bound = 1e-13;       // nested against crossed (force_union)

// Bounds from test_recursion_start_level.cpp
constexpr double fd_grad_bound = 1e-8;
constexpr double fd_hess_bound = 1e-6;
constexpr double twin_expected_bound = 1e-7;
constexpr double inner_fit_grad_bound = 1e-10;  // measured at most 2.2e-13 (gcc, 1/8/16 threads), polished

std::vector<double> perturbed_point(const std::vector<double>& truth) {
  rng r(5);
  std::vector<double> x = truth;
  for (double& v : x) v += 0.05 * r.norm();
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

// Sets the hook that forces the scratch route for its lifetime, and clears it when leaving the scope.
struct forced_scratch_guard {
  forced_scratch_guard() { le::detail_scratch::force_scratch_route = true; }
  ~forced_scratch_guard() { le::detail_scratch::force_scratch_route = false; }
  forced_scratch_guard(const forced_scratch_guard&) = delete;
  forced_scratch_guard& operator=(const forced_scratch_guard&) = delete;
};

double worst_relative_diff(const std::vector<double>& a, const std::vector<double>& b) {
  REQUIRE(a.size() == b.size());
  double worst = 0.0;
  for (std::size_t i = 0; i < b.size(); ++i) {
    worst = std::max(worst, std::fabs(a[i] - b[i]) / std::max(1.0, std::fabs(b[i])));
  }
  return worst;
}

struct gaspq_csv {
  std::map<std::tuple<std::string, int>, double> x0;
  std::map<std::tuple<std::string, std::string>, double> F;
  std::map<std::tuple<std::string, std::string, int>, double> g;
  std::map<std::tuple<std::string, std::string, int, int>, double> H;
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
    const double v = detail::parse_hex(c[5]) + detail::parse_hex(c[6]);
    const int i = std::stoi(c[3]);
    const int j = std::stoi(c[4]);
    if (c[2] == "x0") out.x0[{c[0], i}] = v;
    else if (c[2] == "F") out.F[{c[0], c[1]}] = v;
    else if (c[2] == "g") out.g[{c[0], c[1], i}] = v;
    else if (c[2] == "H") out.H[{c[0], c[1], i, j}] = v;
  }
  return out;
}

}  // namespace

TEST_CASE("engine: gas_pq step type") {
  CHECK(le::declare_step(le::recursion_step_kind::gas_pq).n_inputs == 13);

  const std::pair<int, int> cases[] = {{1, 1}, {2, 3}, {4, 2}};
  constexpr double h = 1e-6;
  constexpr double fd_bound = 1e-9;
  double worst_d1 = 0.0;
  double worst_d2 = 0.0;

  for (const auto& pq : cases) {
    const int p = pq.first;
    const int q = pq.second;
    const int S = le::gas_pq_step_type::n_states(p, q);
    const int n_in = le::gas_pq_step_type::n_step_inputs(p, q);
    CHECK(S == std::max(p, q));
    CHECK(n_in == S + 1 + p + q);

    std::vector<double> w(static_cast<std::size_t>(n_in));
    for (int j = 0; j < n_in; ++j) w[static_cast<std::size_t>(j)] = 0.3 + 0.1 * j;

    // value against formula
    double phi[le::gas_pq_step_type::max_states] = {};
    le::gas_pq_step_type::value(p, q, w.data(), phi);
    for (int k = 0; k < S; ++k) {
      const double xi_term = k < q ? w[static_cast<std::size_t>(S + 1 + p + k)] * w[0] : 0.0;
      const double shift_term = k + 1 < S ? w[static_cast<std::size_t>(k + 1)] : 0.0;
      const double kappa_term = k < p ? w[static_cast<std::size_t>(S + 1 + k)] * w[static_cast<std::size_t>(S)] : 0.0;
      const double expected = xi_term + shift_term + kappa_term;
      CHECK(std::fabs(phi[k] - expected) <= 1e-15);
    }

    // d1 against central differences of value
    std::vector<double> f1(static_cast<std::size_t>(S * n_in), 0.0);
    le::gas_pq_step_type::d1(p, q, w.data(), f1.data());
    for (int j = 0; j < n_in; ++j) {
      std::vector<double> wp = w, wm = w;
      wp[static_cast<std::size_t>(j)] += h;
      wm[static_cast<std::size_t>(j)] -= h;
      double pp[le::gas_pq_step_type::max_states] = {};
      double pm[le::gas_pq_step_type::max_states] = {};
      le::gas_pq_step_type::value(p, q, wp.data(), pp);
      le::gas_pq_step_type::value(p, q, wm.data(), pm);
      for (int k = 0; k < S; ++k) {
        const double fd = (pp[k] - pm[k]) / (2.0 * h);
        const double err = std::fabs(f1[static_cast<std::size_t>(k * n_in + j)] - fd);
        worst_d1 = std::max(worst_d1, err);
        CHECK(err <= fd_bound);
      }
    }

    // d2_sparse rebuilt densely against central differences of d1
    int dk[le::gas_pq_step_type::max_d2_entries];
    int dj[le::gas_pq_step_type::max_d2_entries];
    int dl[le::gas_pq_step_type::max_d2_entries];
    double dv[le::gas_pq_step_type::max_d2_entries];
    const int nd2 = le::gas_pq_step_type::d2_sparse(p, q, dk, dj, dl, dv);
    CHECK(nd2 == p + q);

    std::vector<double> H2(static_cast<std::size_t>(S * n_in * n_in), 0.0);
    for (int m = 0; m < nd2; ++m) {
      REQUIRE(dj[m] < dl[m]);
      H2[static_cast<std::size_t>((dk[m] * n_in + dj[m]) * n_in + dl[m])] += dv[m];
      H2[static_cast<std::size_t>((dk[m] * n_in + dl[m]) * n_in + dj[m])] += dv[m];
    }

    for (int l = 0; l < n_in; ++l) {
      std::vector<double> wp = w, wm = w;
      wp[static_cast<std::size_t>(l)] += h;
      wm[static_cast<std::size_t>(l)] -= h;
      std::vector<double> fp(static_cast<std::size_t>(S * n_in), 0.0);
      std::vector<double> fm(static_cast<std::size_t>(S * n_in), 0.0);
      le::gas_pq_step_type::d1(p, q, wp.data(), fp.data());
      le::gas_pq_step_type::d1(p, q, wm.data(), fm.data());
      for (int k = 0; k < S; ++k) {
        for (int j = 0; j < n_in; ++j) {
          const double fd =
              (fp[static_cast<std::size_t>(k * n_in + j)] - fm[static_cast<std::size_t>(k * n_in + j)]) / (2.0 * h);
          const double got = H2[static_cast<std::size_t>((k * n_in + j) * n_in + l)];
          const double err = std::fabs(got - fd);
          worst_d2 = std::max(worst_d2, err);
          CHECK(err <= fd_bound);
        }
      }
    }
  }
  MESSAGE("gas_pq step type: d1=", worst_d1, ", d2=", worst_d2);
}

TEST_CASE("engine: gas_pq against mpmath") {
  const gaspq_csv ref = read_gaspq_csv();
  const std::pair<const char*, double> d_cases[] = {{"0", 0.0}, {"1", 1.0}};
  for (const char* model : {"p2q1_free", "p1q2_given_level", "p2q2_shared_level", "p3q2_stationary", "p4q4_free"}) {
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
        for (int c = 0; c < N; ++c) x0[static_cast<std::size_t>(c)] = ref.x0.at({mname, c});

        const auto v_asm = run(m, x0, le::row_quantity::value);
        const auto g_asm = run(m, x0, le::row_quantity::gradient);
        const auto H_asm = run(m, x0, le::row_quantity::observed_information);
        const std::vector<double> H_dense = dense_information(m, H_asm);

        const double rF = ref.F.at({mname, dstr});
        const double err_F = std::fabs(v_asm.value - rF) / std::max(1.0, std::fabs(rF));
        CHECK(err_F <= reference_bound);

        double err_g = 0.0;
        for (int c = 0; c < N; ++c) {
          const double r = ref.g.at({mname, dstr, c});
          err_g = std::max(err_g,
                           std::fabs(g_asm.gradient[static_cast<std::size_t>(c)] - r) / std::max(1.0, std::fabs(r)));
        }
        CHECK(err_g <= reference_bound);

        double err_H = 0.0;
        for (int row = 0; row < N; ++row) {
          for (int col = 0; col <= row; ++col) {
            const double r = ref.H.at({mname, dstr, row, col});
            const double got = H_dense[static_cast<std::size_t>(row) * N + col];
            err_H = std::max(err_H, std::fabs(got - r) / std::max(1.0, std::fabs(r)));
          }
        }
        CHECK(err_H <= reference_bound);

        MESSAGE(mname, " d=", dstr, " ", rlabel, ": F=", err_F, ", g=", err_g, ", H=", err_H);
      }
    }
  }
}

TEST_CASE("engine: gas_pq(1, 1) equals gas") {
  const gaspq_csv ref = read_gaspq_csv();
  const std::string mname("p1q1_free");
  const std::pair<const char*, double> d_cases[] = {{"0", 0.0}, {"1", 1.0}};

  for (const auto& dc : d_cases) {
    const std::string dstr(dc.first);
    const double dval = dc.second;

    const le::row_model m_pq = le::build_row_model(gaspq_reference_spec(mname, dval), 2, 16);
    const le::row_model m_gas = le::build_row_model(start_reference_spec("free", dval), 2, 16);
    const int N = m_pq.n_coordinates();
    REQUIRE(m_gas.n_coordinates() == N);

    std::vector<double> x0(static_cast<std::size_t>(N));
    for (int c = 0; c < N; ++c) x0[static_cast<std::size_t>(c)] = ref.x0.at({mname, c});

    const auto v_pq = run(m_pq, x0, le::row_quantity::value);
    const auto v_gas = run(m_gas, x0, le::row_quantity::value);
    const double diff_v = std::fabs(v_pq.value - v_gas.value) / std::max(1.0, std::fabs(v_gas.value));
    CHECK(diff_v <= identity_bound);

    const auto g_pq = run(m_pq, x0, le::row_quantity::gradient);
    const auto g_gas = run(m_gas, x0, le::row_quantity::gradient);
    const double diff_g = worst_relative_diff(g_pq.gradient, g_gas.gradient);
    CHECK(diff_g <= identity_bound);

    const std::vector<double> ho_pq = dense_information(m_pq, run(m_pq, x0, le::row_quantity::observed_information));
    const std::vector<double> ho_gas = dense_information(m_gas, run(m_gas, x0, le::row_quantity::observed_information));
    const double diff_ho = worst_relative_diff(ho_pq, ho_gas);
    CHECK(diff_ho <= identity_bound);

    const std::vector<double> he_pq = dense_information(m_pq, run(m_pq, x0, le::row_quantity::expected_information));
    const std::vector<double> he_gas = dense_information(m_gas, run(m_gas, x0, le::row_quantity::expected_information));
    const double diff_he = worst_relative_diff(he_pq, he_gas);
    CHECK(diff_he <= identity_bound);

    // Against mpmath reference
    const double rF = ref.F.at({mname, dstr});
    const double err_F = std::fabs(v_pq.value - rF) / std::max(1.0, std::fabs(rF));
    CHECK(err_F <= reference_bound);
    double err_g = 0.0;
    for (int c = 0; c < N; ++c) {
      const double r = ref.g.at({mname, dstr, c});
      err_g =
          std::max(err_g, std::fabs(g_pq.gradient[static_cast<std::size_t>(c)] - r) / std::max(1.0, std::fabs(r)));
    }
    CHECK(err_g <= reference_bound);
    double err_H = 0.0;
    for (int row = 0; row < N; ++row) {
      for (int col = 0; col <= row; ++col) {
        const double r = ref.H.at({mname, dstr, row, col});
        const double got = ho_pq[static_cast<std::size_t>(row) * N + col];
        err_H = std::max(err_H, std::fabs(got - r) / std::max(1.0, std::fabs(r)));
      }
    }
    CHECK(err_H <= reference_bound);

    const double err_ref = std::max(err_F, std::max(err_g, err_H));
    MESSAGE("gas_pq(1,1) vs gas d=", dstr, ": F=", diff_v, ", g=", diff_g, ", Ho=", diff_ho, ", He=", diff_he,
            ", mpmath(F=", err_F, ", g=", err_g, ", H=", err_H, ", max=", err_ref, ")");
  }
}

TEST_CASE("engine: gas_pq with zero extra lags equals gas_pq(1, 1)") {
  std::vector<double> truth;
  const le::row_model_spec s11 = gaspq_simulated_spec(6, 40, 1, 1, 0, false, 5, &truth);
  le::row_model_spec s22 = s11;
  const int k1 = s11.reduction.recursion.step_slot[0];
  const int x1 = s11.reduction.recursion.step_slot[1];
  const int k2 = s11.n_global;
  const int x2 = s11.n_global + 1;
  s22.n_global += 2;
  s22.reduction.recursion.score_lags = 2;
  s22.reduction.recursion.state_lags = 2;
  s22.reduction.recursion.step_slot = {k1, k2, x1, x2};

  std::vector<double> x22 = truth;
  x22.push_back(0.0);
  x22.push_back(0.0);

  const le::row_model m11 = le::build_row_model(s11, 2, 16);
  const le::row_model m22 = le::build_row_model(s22, 2, 16);

  const auto v11 = run(m11, truth, le::row_quantity::value);
  const auto v22 = run(m22, x22, le::row_quantity::value);
  CHECK(v22.value == v11.value);

  const auto g11 = run(m11, truth, le::row_quantity::gradient);
  const auto g22 = run(m22, x22, le::row_quantity::gradient);
  double worst = 0.0;
  for (std::size_t c = 0; c < g11.gradient.size(); ++c) {
    worst = std::max(worst, std::fabs(g22.gradient[c] - g11.gradient[c]) / std::max(1.0, std::fabs(g11.gradient[c])));
  }
  CHECK(worst <= identity_bound);
  MESSAGE("gas_pq zero extra lags: g=", worst);
}

TEST_CASE("engine: gas_pq gradient and information against differences") {
  struct cfg_t {
    int p, q, start;
    bool level;
  };
  const cfg_t cases[] = {{2, 2, 0, false}, {3, 1, 1, true}, {1, 3, 1, false}};
  std::uint64_t seed = 51;
  for (const auto& cfg : cases) {
    ++seed;
    for (const double d : {0.0, 1.0}) {
      std::vector<double> truth;
      le::row_model_spec s = gaspq_simulated_spec(6, 40, cfg.p, cfg.q, cfg.start, cfg.level, seed, &truth);
      s.reduction.recursion.score_power = d;
      const le::row_model m = le::build_row_model(s, 2, 16);
      const int N = m.n_coordinates();
      const int n = static_cast<int>(s.y.size());
      const int R = s.n_predictors;
      const int NQ_twin = R + 1;
      const std::vector<double> x = perturbed_point(truth);
      double grad_err = 0.0;
      double hess_err = 0.0;
      double worst_asym = 0.0;
      double exp_err = 0.0;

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
        grad_err = worst / scale;
        CHECK(grad_err <= fd_grad_bound);
      }

      // Observed information symmetry and central differences of the gradient
      {
        const auto H_asm = run(m, x, le::row_quantity::observed_information);
        const std::vector<double> H = dense_information(m, H_asm);
        for (int r = 0; r < N; ++r)
          for (int c = r + 1; c < N; ++c) {
            worst_asym =
                std::max(worst_asym, std::fabs(H[static_cast<std::size_t>(r) * N + c] - H[static_cast<std::size_t>(c) * N + r]));
            CHECK(H[static_cast<std::size_t>(r) * N + c] == H[static_cast<std::size_t>(c) * N + r]);
          }

        constexpr double h = 1e-5;
        double worst = 0.0, scale = 0.0;
        for (int k = 0; k < N; ++k) {
          std::vector<double> xp = x, xm = x;
          xp[static_cast<std::size_t>(k)] += h;
          xm[static_cast<std::size_t>(k)] -= h;
          const auto gp = run(m, xp, le::row_quantity::gradient);
          const auto gm = run(m, xm, le::row_quantity::gradient);
          for (int r = 0; r < N; ++r) {
            const double fd =
                (gp.gradient[static_cast<std::size_t>(r)] - gm.gradient[static_cast<std::size_t>(r)]) / (2.0 * h);
            const double entry = H[static_cast<std::size_t>(r) * N + k];
            worst = std::max(worst, std::fabs(entry - fd));
            scale = std::max(scale, std::fabs(entry));
          }
        }
        REQUIRE(scale > 0.0);
        hess_err = worst / scale;
        CHECK(hess_err <= fd_hess_bound);
      }

      // Expected information against the host twin (Z_{t,0} by central differences of recursion_path)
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
            Z[static_cast<std::size_t>(t) * N + k] =
                (zp[static_cast<std::size_t>(t)] - zm[static_cast<std::size_t>(t)]) / (2.0 * h);
        }

        std::vector<double> twin(static_cast<std::size_t>(N) * N, 0.0);
        std::vector<double> K(static_cast<std::size_t>(NQ_twin) * N, 0.0);
        std::vector<double> tmp(static_cast<std::size_t>(N), 0.0);
        for (int t = 0; t < n; ++t) {
          std::fill(K.begin(), K.end(), 0.0);
          for (const auto& dc : s.design)
            for (int j = 0; j < dc.width; ++j) {
              const int c = dc.coefficient[static_cast<std::size_t>(t) * dc.width + j];
              if (c >= 0) K[static_cast<std::size_t>(dc.predictor) * N + c] += dc.value[static_cast<std::size_t>(t) * dc.width + j];
            }
          for (int k = 0; k < N; ++k) K[static_cast<std::size_t>(R) * N + k] = Z[static_cast<std::size_t>(t) * N + k];

          double eta[2] = {};
          for (int r = 0; r < R; ++r)
            for (int k = 0; k < N; ++k) eta[r] += K[static_cast<std::size_t>(r) * N + k] * x[static_cast<std::size_t>(k)];

          const double mu = eta[0] + z0[static_cast<std::size_t>(t)];
          const double sigma = std::exp(eta[1]);
          const held_student dist =
              ld::fixed<ld::coord_of<ld::student_t1_distrib>("nu")>(ld::student_t1_distrib{mu, sigma, 5.0}, 5.0);
          const auto I = ld::distrib_expected_info<0>(dist);
          const double Imat[2][2] = {{I.v[0], I.v[1]}, {I.v[1], I.v[2]}};

          double J[2][3] = {};
          J[0][0] = 1.0;
          J[0][2] = 1.0;
          J[1][1] = sigma;

          double Mt[3][3] = {};
          for (int p_idx = 0; p_idx < NQ_twin; ++p_idx)
            for (int q_idx = 0; q_idx < NQ_twin; ++q_idx) {
              double v = 0.0;
              for (int a = 0; a < 2; ++a)
                for (int b = 0; b < 2; ++b) v += J[a][p_idx] * Imat[a][b] * J[b][q_idx];
              Mt[p_idx][q_idx] = v;
            }

          for (int p_idx = 0; p_idx < NQ_twin; ++p_idx) {
            for (int k = 0; k < N; ++k) {
              double v = 0.0;
              for (int q_idx = 0; q_idx < NQ_twin; ++q_idx) v += Mt[p_idx][q_idx] * K[static_cast<std::size_t>(q_idx) * N + k];
              tmp[static_cast<std::size_t>(k)] = v;
            }
            for (int r = 0; r < N; ++r) {
              const double kr = K[static_cast<std::size_t>(p_idx) * N + r];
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
        exp_err = worst / scale;
        CHECK(exp_err <= twin_expected_bound);
      }
      MESSAGE("gas_pq fd (p=", cfg.p, ", q=", cfg.q, ", start=", cfg.start,
              ", level=", std::string(cfg.level ? "true" : "false"), ", d=", d, "): g=", grad_err, ", Ho=", hess_err,
              ", asym=", worst_asym, ", He=", exp_err);
    }
  }
}

TEST_CASE("engine: gas_pq inner fit") {
  struct cfg_t {
    int p, q, start;
    bool level;
    std::uint64_t seed;
  };
  const cfg_t cases[] = {{2, 2, 1, true, 61}, {3, 1, 0, false, 62}};
  for (const auto& cfg : cases) {
    const le::row_model_spec s = gaspq_simulated_spec(6, 40, cfg.p, cfg.q, cfg.start, cfg.level, cfg.seed);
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
    for (int k = 0; k < N; ++k)
      gnorm += g.gradient[static_cast<std::size_t>(k)] * g.gradient[static_cast<std::size_t>(k)];
    const double grad_norm = std::sqrt(gnorm);
    CHECK(grad_norm < inner_fit_grad_bound);
    CHECK(rep.polishing_steps == 1);
    MESSAGE("gas_pq inner fit (p=", cfg.p, ", q=", cfg.q, ", start=", cfg.start,
            ", level=", std::string(cfg.level ? "true" : "false"), "): ||g||=", grad_norm,
            ", iterations=", rep.optimizer.iterations, ", polishing=", rep.polishing_steps,
            ", before=", rep.gradient_norm_before_polishing, ", after=", rep.gradient_norm_after_polishing);
  }
}

TEST_CASE("engine: gas_pq nested and crossed routes agree") {
  struct cfg_t {
    int p, q, start;
    bool level;
    std::uint64_t seed;
  };
  const cfg_t cases[] = {{2, 2, 1, true, 71}, {4, 4, 1, false, 72}};
  for (const auto& cfg : cases) {
    std::vector<double> truth;
    const le::row_model_spec s = gaspq_simulated_spec(6, 40, cfg.p, cfg.q, cfg.start, cfg.level, cfg.seed, &truth);
    le::row_model_spec s2 = s;
    s2.reduction.recursion.force_union = true;

    const le::row_model m = le::build_row_model(s, 2, 16);
    const le::row_model m2 = le::build_row_model(s2, 2, 16);
    CHECK(!m.rec.crossed);
    CHECK(m2.rec.crossed);

    const std::vector<double> x = perturbed_point(truth);

    const auto v = run(m, x, le::row_quantity::value);
    const auto v2 = run(m2, x, le::row_quantity::value);
    const double diff_v = std::fabs(v2.value - v.value) / std::max(1.0, std::fabs(v.value));
    CHECK(diff_v <= route_bound);

    const auto g = run(m, x, le::row_quantity::gradient);
    const auto g2 = run(m2, x, le::row_quantity::gradient);
    const double diff_g = worst_relative_diff(g2.gradient, g.gradient);
    CHECK(diff_g <= route_bound);

    const std::vector<double> ho = dense_information(m, run(m, x, le::row_quantity::observed_information));
    const std::vector<double> ho2 = dense_information(m2, run(m2, x, le::row_quantity::observed_information));
    const double diff_ho = worst_relative_diff(ho2, ho);
    CHECK(diff_ho <= route_bound);

    const std::vector<double> he = dense_information(m, run(m, x, le::row_quantity::expected_information));
    const std::vector<double> he2 = dense_information(m2, run(m2, x, le::row_quantity::expected_information));
    const double diff_he = worst_relative_diff(he2, he);
    CHECK(diff_he <= route_bound);

    MESSAGE("gas_pq nested vs crossed (p=", cfg.p, ", q=", cfg.q, ", start=", cfg.start,
            ", level=", std::string(cfg.level ? "true" : "false"), "): F=", diff_v, ", g=", diff_g, ", Ho=", diff_ho,
            ", He=", diff_he);
  }
}

TEST_CASE("engine: gas_pq scratch route equals stack route") {
  for (const bool crossed : {false, true}) {
    const std::string rlabel = crossed ? "crossed" : "nested";
    std::vector<double> truth;
    le::row_model_spec s = gaspq_simulated_spec(6, 40, 2, 2, 1, true, 81, &truth);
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

    double worst_abs = dv;
    for (std::size_t i = 0; i < stack.gradient.size(); ++i)
      worst_abs = std::max(worst_abs, std::fabs(scratch.gradient[i] - stack.gradient[i]));
    for (std::size_t i = 0; i < hs.size(); ++i)
      worst_abs = std::max(worst_abs, std::fabs(hr[i] - hs[i]));
    MESSAGE("gas_pq scratch vs stack ", rlabel, ": worst_abs=", worst_abs);
  }
}

TEST_CASE("engine: gas_pq refusals") {
  // step = 2
  {
    le::row_model_spec s = gaspq_reference_spec("p2q1_free", 0.0);
    s.reduction.recursion.step = 2;
    CHECK_THROWS_WITH_AS((void)le::build_row_model(s, 2, 16), doctest::Contains("gas or gas_pq"),
                         std::invalid_argument);
  }

  // gas_pq with score_lags = 0
  {
    le::row_model_spec s = gaspq_reference_spec("p2q1_free", 0.0);
    s.reduction.recursion.score_lags = 0;
    CHECK_THROWS_WITH_AS((void)le::build_row_model(s, 2, 16), doctest::Contains("1 to 4"), std::invalid_argument);
  }

  // gas_pq with state_lags = 5
  {
    le::row_model_spec s = gaspq_reference_spec("p2q1_free", 0.0);
    s.reduction.recursion.state_lags = 5;
    CHECK_THROWS_WITH_AS((void)le::build_row_model(s, 2, 16), doctest::Contains("1 to 4"), std::invalid_argument);
  }

  // gas_pq with non-empty step_value
  {
    le::row_model_spec s = gaspq_reference_spec("p2q1_free", 0.0);
    s.reduction.recursion.step_value = {0, 1};
    CHECK_THROWS_WITH_AS((void)le::build_row_model(s, 2, 16), doctest::Contains("leave step_value empty"),
                         std::invalid_argument);
  }

  // step_slot of size p + q - 1
  {
    le::row_model_spec s = gaspq_reference_spec("p2q1_free", 0.0);
    s.reduction.recursion.step_slot.pop_back();
    CHECK_THROWS_WITH_AS((void)le::build_row_model(s, 2, 16), doctest::Contains("score_lags + state_lags"),
                         std::invalid_argument);
  }

  // a step slot equal to L
  {
    le::row_model_spec s = gaspq_reference_spec("p2q1_free", 0.0);
    const int L = le::build_row_model(s, 2, 16).view.n_local();
    s.reduction.recursion.step_slot[0] = L;
    CHECK_THROWS_WITH_AS((void)le::build_row_model(s, 2, 16), doctest::Contains("local slot"), std::invalid_argument);
  }

  // gas with non-empty step_slot
  {
    le::row_model_spec s = start_reference_spec("free", 0.0);
    s.reduction.recursion.step_slot = {4, 5};
    CHECK_THROWS_WITH_AS((void)le::build_row_model(s, 2, 16), doctest::Contains("only by gas_pq"),
                         std::invalid_argument);
  }

  // gas with score_lags = 2
  {
    le::row_model_spec s = start_reference_spec("free", 0.0);
    s.reduction.recursion.score_lags = 2;
    CHECK_THROWS_WITH_AS((void)le::build_row_model(s, 2, 16), doctest::Contains("only by gas_pq"),
                         std::invalid_argument);
  }

  // assemble_outer_row_model (order 3) on a gas_pq model
  {
    const le::row_model_spec s = gaspq_reference_spec("p2q1_free", 0.0);
    const le::row_model m = le::build_row_model(s, 2, 16);
    const int N = m.n_coordinates();
    Kokkos::View<double*, le::row_model_view::mem> xd("x", N);
    Kokkos::View<double*, le::row_model_view::mem> Wd("W", m.information_row.size());
    Kokkos::View<double**, Kokkos::LayoutLeft, le::row_model_view::mem> V("V", N, 1);
    std::vector<double> out;
    CHECK_THROWS_WITH_AS(le::assemble_outer_row_model<recursive_distribs>(m, 3, xd, Wd, V, 0, out),
                         doctest::Contains("gas_pq"), std::invalid_argument);
  }

  // construction of laplace_marginal_criterion on a gas_pq model
  {
    std::vector<double> truth;
    const le::row_model_spec s = gaspq_simulated_spec(6, 40, 2, 1, 1, false, 91, &truth);
    const le::row_model m = le::build_row_model(s, 2);
    const std::vector<le::penalty_term> pen = {group_gaussian_prior(s, 0, 0, 1.0)};
    const std::vector<le::penalty_hyperparameter> hyper = {{log_link()}};
    CHECK_THROWS_WITH_AS(
        (void)le::laplace_marginal_criterion<recursive_distribs>(m, pen, hyper, {}, {}, truth, tight_criterion()),
        doctest::Contains("gas_pq"), std::invalid_argument);
  }
}
