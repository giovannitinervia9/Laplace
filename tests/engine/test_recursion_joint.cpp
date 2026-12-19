// Tests for the gas_joint multi-level score-driven recursive step (Student t, nu = 5, and negbin2):
// mpmath reference (F, g, H on nested and crossed routes), central finite differences and host twin,
// inner fit from row_model_start_values, K = 1 identity with gas_pq, zero cross loadings identity,
// constant covariate vs level identity, nested vs crossed route agreement, scratch vs stack route equality,
// level paths against recursion_path, and build/outer refusals.
// Host code: the kernels are launched by the library's functions.

#include <doctest/doctest.h>

#include <laplace/distrib/generic_info.hpp>
#include <laplace/engine/inner_fit.hpp>
#include <laplace/engine/outer_rows.hpp>
#include <laplace/engine/recursion_step.hpp>

#include "recursion_models.hpp"

#include <algorithm>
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

constexpr double reference_bound = 5e-14;
constexpr double route_bound = 1e-13;
constexpr double fd_grad_bound = 1e-8;
constexpr double fd_hess_bound = 1e-6;
constexpr double twin_expected_bound = 1e-7;
constexpr double inner_fit_grad_bound = 1e-10;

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

// Sets the hook that forces the scratch route for its lifetime, and clears it when leaving the scope.
struct forced_scratch_guard {
  forced_scratch_guard() { le::detail_scratch::force_scratch_route = true; }
  ~forced_scratch_guard() { le::detail_scratch::force_scratch_route = false; }
  forced_scratch_guard(const forced_scratch_guard&) = delete;
  forced_scratch_guard& operator=(const forced_scratch_guard&) = delete;
};

le::row_assembly run_joint(const le::row_model& m, const std::vector<double>& x, le::row_quantity q) {
  Kokkos::View<double*, le::row_model_view::mem> xd("x", x.size());
  auto h = Kokkos::create_mirror_view(xd);
  for (std::size_t k = 0; k < x.size(); ++k) h(k) = x[k];
  Kokkos::deep_copy(xd, h);
  le::row_assembly a;
  le::assemble_row_model<joint_distribs>(m, xd, q, a);
  return a;
}

template <class D>
std::vector<std::vector<double>> run_level_paths(const le::row_model& m, const D& instance,
                                                 const std::vector<double>& x) {
  Kokkos::View<double*, le::row_model_view::mem> xd("x", x.size());
  auto h = Kokkos::create_mirror_view(xd);
  for (std::size_t k = 0; k < x.size(); ++k) h(k) = x[k];
  Kokkos::deep_copy(xd, h);
  return le::detail_recursion::recursive_vector_level_paths<D>(
      m, instance, Kokkos::View<const double*, le::row_model_view::mem>(xd));
}

double worst_relative_diff(const std::vector<double>& a, const std::vector<double>& b) {
  REQUIRE(a.size() == b.size());
  double worst = 0.0;
  for (std::size_t i = 0; i < b.size(); ++i) {
    worst = std::max(worst, std::fabs(a[i] - b[i]) / std::max(1.0, std::fabs(b[i])));
  }
  return worst;
}

struct reference_csv {
  std::map<std::tuple<std::string, int>, double> x0;
  std::map<std::tuple<std::string, std::string>, double> F;
  std::map<std::tuple<std::string, std::string, int>, double> g;
  std::map<std::tuple<std::string, std::string, int, int>, double> H;
};

reference_csv read_reference_csv(const std::string& filename) {
  reference_csv out;
  std::ifstream f(std::string(LAPLACE_REFERENCE_DIR) + "/" + filename);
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

std::vector<double> read_x0(const reference_csv& ref, const std::string& model, int N) {
  std::vector<double> x0(static_cast<std::size_t>(N));
  for (int c = 0; c < N; ++c) x0[static_cast<std::size_t>(c)] = ref.x0.at({model, c});
  return x0;
}

}  // namespace

TEST_CASE("engine: gas_joint against mpmath") {
  const reference_csv ref = read_reference_csv("engine_recursive_joint.csv");
  const std::string dstr("0");
  struct case_t {
    const char* name;
    bool test_crossed;
  };
  const case_t cases[] = {
      {"j1_cross_stationary", true}, {"j2_lags_free_level", true},   {"j3_driver_given", false},
      {"j4_exog_free", true},        {"j5_cross_persistence", false}, {"j6_negbin2", false},
  };

  for (const auto& cs : cases) {
    const std::string mname(cs.name);
    const int n_routes = cs.test_crossed ? 2 : 1;
    for (int r_idx = 0; r_idx < n_routes; ++r_idx) {
      const bool crossed = r_idx == 1;
      const std::string rlabel = crossed ? "crossed" : "nested";
      const le::row_model_spec s = joint_reference_spec(mname, crossed);
      const le::row_model m = le::build_row_model(s, 2, 16);
      CHECK(m.rec.crossed == crossed);
      const int N = m.n_coordinates();
      const std::vector<double> x0 = read_x0(ref, mname, N);

      const auto v_asm = run_joint(m, x0, le::row_quantity::value);
      const auto g_asm = run_joint(m, x0, le::row_quantity::gradient);
      const auto H_asm = run_joint(m, x0, le::row_quantity::observed_information);
      const std::vector<double> H_dense = dense_information(m, H_asm);

      const double rF = ref.F.at({mname, dstr});
      const double err_F = std::fabs(v_asm.value - rF) / std::max(1.0, std::fabs(rF));
      CHECK(err_F <= reference_bound);

      double err_g = 0.0;
      for (int c = 0; c < N; ++c) {
        const double r = ref.g.at({mname, dstr, c});
        err_g =
            std::max(err_g, std::fabs(g_asm.gradient[static_cast<std::size_t>(c)] - r) / std::max(1.0, std::fabs(r)));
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

      MESSAGE(mname, " ", rlabel, ": F=", err_F, ", g=", err_g, ", H=", err_H);
    }
  }
}

TEST_CASE("engine: gas_joint gradient and information against differences") {
  const held_student student_inst =
      ld::fixed<ld::coord_of<ld::student_t1_distrib>("nu")>(ld::student_t1_distrib{0, 1, 5}, 5.0);
  std::uint64_t seed = 51;
  for (const int shape : {0, 1}) {
    ++seed;
    std::vector<double> truth;
    const le::row_model_spec s = joint_simulated_spec(6, 40, shape, seed, &truth);
    const le::row_model m = le::build_row_model(s, 2, 16);
    const int N = m.n_coordinates();
    const int n = static_cast<int>(s.y.size());
    const int R = s.n_predictors;
    const int K_lev = static_cast<int>(s.reduction.recursion.filtered_predictors.size());
    const std::vector<double> x = perturbed_point(truth);
    double grad_err = 0.0;
    double hess_err = 0.0;
    double worst_asym = 0.0;
    double exp_err = 0.0;

    // Gradient against central differences of the value
    {
      const auto g = run_joint(m, x, le::row_quantity::gradient);
      constexpr double h = 1e-5;
      double worst = 0.0, scale = 0.0;
      for (int k = 0; k < N; ++k) {
        std::vector<double> xp = x, xm = x;
        xp[static_cast<std::size_t>(k)] += h;
        xm[static_cast<std::size_t>(k)] -= h;
        const double fp = run_joint(m, xp, le::row_quantity::value).value;
        const double fm = run_joint(m, xm, le::row_quantity::value).value;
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
      const auto H_asm = run_joint(m, x, le::row_quantity::observed_information);
      const std::vector<double> H = dense_information(m, H_asm);
      for (int r = 0; r < N; ++r) {
        for (int c = r + 1; c < N; ++c) {
          worst_asym = std::max(
              worst_asym,
              std::fabs(H[static_cast<std::size_t>(r) * N + c] - H[static_cast<std::size_t>(c) * N + r]));
          CHECK(H[static_cast<std::size_t>(r) * N + c] == H[static_cast<std::size_t>(c) * N + r]);
        }
      }

      constexpr double h = 1e-5;
      double worst = 0.0, scale = 0.0;
      for (int k = 0; k < N; ++k) {
        std::vector<double> xp = x, xm = x;
        xp[static_cast<std::size_t>(k)] += h;
        xm[static_cast<std::size_t>(k)] -= h;
        const auto gp = run_joint(m, xp, le::row_quantity::gradient);
        const auto gm = run_joint(m, xm, le::row_quantity::gradient);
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

    // Expected information against the host twin (level paths by central differences)
    {
      const auto E_asm = run_joint(m, x, le::row_quantity::expected_information);
      const std::vector<double> E = dense_information(m, E_asm);

      const auto z0 = run_level_paths(m, student_inst, x);
      constexpr double h = 1e-6;
      std::vector<std::vector<double>> dZ(static_cast<std::size_t>(K_lev),
                                          std::vector<double>(static_cast<std::size_t>(n) * N, 0.0));
      for (int k = 0; k < N; ++k) {
        std::vector<double> xp = x, xm = x;
        xp[static_cast<std::size_t>(k)] += h;
        xm[static_cast<std::size_t>(k)] -= h;
        const auto zp = run_level_paths(m, student_inst, xp);
        const auto zm = run_level_paths(m, student_inst, xm);
        for (int lk = 0; lk < K_lev; ++lk) {
          for (int t = 0; t < n; ++t) {
            dZ[static_cast<std::size_t>(lk)][static_cast<std::size_t>(t) * N + k] =
                (zp[static_cast<std::size_t>(lk)][static_cast<std::size_t>(t)] -
                 zm[static_cast<std::size_t>(lk)][static_cast<std::size_t>(t)]) /
                (2.0 * h);
          }
        }
      }

      std::vector<double> twin(static_cast<std::size_t>(N) * N, 0.0);
      std::vector<double> D_t(static_cast<std::size_t>(R) * N, 0.0);
      std::vector<double> tmp(static_cast<std::size_t>(N), 0.0);
      for (int t = 0; t < n; ++t) {
        std::fill(D_t.begin(), D_t.end(), 0.0);
        for (const auto& dc : s.design) {
          for (int j = 0; j < dc.width; ++j) {
            const int c = dc.coefficient[static_cast<std::size_t>(t) * dc.width + j];
            if (c >= 0) {
              D_t[static_cast<std::size_t>(dc.predictor) * N + c] +=
                  dc.value[static_cast<std::size_t>(t) * dc.width + j];
            }
          }
        }

        double eta[2] = {};
        for (int r = 0; r < R; ++r) {
          for (int k = 0; k < N; ++k) eta[r] += D_t[static_cast<std::size_t>(r) * N + k] * x[static_cast<std::size_t>(k)];
        }
        for (int lk = 0; lk < K_lev; ++lk) {
          const int G_lk = s.reduction.recursion.filtered_predictors[static_cast<std::size_t>(lk)];
          eta[G_lk] += z0[static_cast<std::size_t>(lk)][static_cast<std::size_t>(t)];
          for (int k = 0; k < N; ++k) {
            D_t[static_cast<std::size_t>(G_lk) * N + k] +=
                dZ[static_cast<std::size_t>(lk)][static_cast<std::size_t>(t) * N + k];
          }
        }

        const double mu = eta[0];
        const double sigma = std::exp(eta[1]);
        const held_student dist =
            ld::fixed<ld::coord_of<ld::student_t1_distrib>("nu")>(ld::student_t1_distrib{mu, sigma, 5.0}, 5.0);
        const auto I = ld::distrib_expected_info<0>(dist);
        const double I_eta[2][2] = {
            {I.v[0], I.v[1] * sigma},
            {I.v[1] * sigma, I.v[2] * sigma * sigma},
        };

        for (int p_idx = 0; p_idx < R; ++p_idx) {
          for (int k = 0; k < N; ++k) {
            double v = 0.0;
            for (int q_idx = 0; q_idx < R; ++q_idx) {
              v += I_eta[p_idx][q_idx] * D_t[static_cast<std::size_t>(q_idx) * N + k];
            }
            tmp[static_cast<std::size_t>(k)] = v;
          }
          for (int r = 0; r < N; ++r) {
            const double dr = D_t[static_cast<std::size_t>(p_idx) * N + r];
            if (dr == 0.0) continue;
            for (int c = 0; c < N; ++c) {
              twin[static_cast<std::size_t>(r) * N + c] += dr * tmp[static_cast<std::size_t>(c)];
            }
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

    MESSAGE("gas_joint fd (shape=", shape, "): g=", grad_err, ", Ho=", hess_err, ", asym=", worst_asym,
            ", He=", exp_err);
  }
}

TEST_CASE("engine: gas_joint inner fit") {
  struct cfg_t {
    int shape;
    std::uint64_t seed;
  };
  const cfg_t cases[] = {{0, 61}, {2, 62}};
  for (const auto& cfg : cases) {
    const le::row_model_spec s = joint_simulated_spec(6, 40, cfg.shape, cfg.seed);
    const le::row_model m = le::build_row_model(s, 2, 16);
    const int N = m.n_coordinates();

    le::row_model_objective<joint_distribs, lo::dense_curvature_matrix> obj(m, {});
    const auto rep = le::fit_inner(obj, tight_inner());
    REQUIRE(lo::optimizer_succeeded(rep.optimizer.status));
    CHECK(rep.starts == 4);

    std::vector<double> xhat(static_cast<std::size_t>(N));
    for (int k = 0; k < N; ++k) xhat[static_cast<std::size_t>(k)] = rep.optimizer.point(k);
    const auto g = run_joint(m, xhat, le::row_quantity::gradient);
    double gnorm = 0.0;
    for (int k = 0; k < N; ++k) {
      gnorm += g.gradient[static_cast<std::size_t>(k)] * g.gradient[static_cast<std::size_t>(k)];
    }
    const double grad_norm = std::sqrt(gnorm);
    CHECK(grad_norm < inner_fit_grad_bound);
    MESSAGE("gas_joint inner fit (shape=", cfg.shape, "): ||g||=", grad_norm,
            ", iterations=", rep.optimizer.iterations, ", polishing=", rep.polishing_steps,
            ", before=", rep.gradient_norm_before_polishing, ", after=", rep.gradient_norm_after_polishing);
  }
}

TEST_CASE("engine: gas_joint with K = 1 equals gas_pq") {
  const reference_csv ref = read_reference_csv("engine_recursive_gaspq.csv");
  const std::pair<const char*, double> d_cases[] = {{"0", 0.0}, {"1", 1.0}};

  for (const char* model : {"p2q1_free", "p2q2_shared_level", "p4q4_free"}) {
    const std::string mname(model);
    for (const auto& dc : d_cases) {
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
            {0, le::row_recursion_source::score, 0, i + 1, s_pq.reduction.recursion.step_slot[static_cast<std::size_t>(i)]});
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
      const std::vector<double> x0 = read_x0(ref, mname, N);

      const auto v_pq = run_joint(m_pq, x0, le::row_quantity::value);
      const auto v_jt = run_joint(m_jt, x0, le::row_quantity::value);
      CHECK(v_jt.value == v_pq.value);

      const auto g_pq = run_joint(m_pq, x0, le::row_quantity::gradient);
      const auto g_jt = run_joint(m_jt, x0, le::row_quantity::gradient);
      REQUIRE(g_jt.gradient.size() == g_pq.gradient.size());
      for (std::size_t i = 0; i < g_pq.gradient.size(); ++i) CHECK(g_jt.gradient[i] == g_pq.gradient[i]);

      const auto ho_pq = dense_information(m_pq, run_joint(m_pq, x0, le::row_quantity::observed_information));
      const auto ho_jt = dense_information(m_jt, run_joint(m_jt, x0, le::row_quantity::observed_information));
      REQUIRE(ho_jt.size() == ho_pq.size());
      for (std::size_t i = 0; i < ho_pq.size(); ++i) CHECK(ho_jt[i] == ho_pq[i]);

      const auto he_pq = dense_information(m_pq, run_joint(m_pq, x0, le::row_quantity::expected_information));
      const auto he_jt = dense_information(m_jt, run_joint(m_jt, x0, le::row_quantity::expected_information));
      REQUIRE(he_jt.size() == he_pq.size());
      for (std::size_t i = 0; i < he_pq.size(); ++i) CHECK(he_jt[i] == he_pq[i]);
    }
  }
}

TEST_CASE("engine: gas_joint zero cross loadings") {
  const reference_csv ref = read_reference_csv("engine_recursive_joint.csv");
  const le::row_model_spec s_full = joint_reference_spec("j1_cross_stationary");
  le::row_model_spec s_red = s_full;
  s_red.n_global = 8;
  s_red.reduction.recursion.terms.pop_back();  // drop e5
  s_red.reduction.recursion.terms.pop_back();  // drop e4

  const le::row_model m_full = le::build_row_model(s_full, 2, 16);
  const le::row_model m_red = le::build_row_model(s_red, 2, 16);

  std::vector<double> x_full = read_x0(ref, "j1_cross_stationary", m_full.n_coordinates());
  x_full[8] = 0.0;
  x_full[9] = 0.0;
  const std::vector<double> x_red(x_full.begin(), x_full.begin() + 8);

  const auto v_full = run_joint(m_full, x_full, le::row_quantity::value);
  const auto v_red = run_joint(m_red, x_red, le::row_quantity::value);
  CHECK(v_full.value == v_red.value);

  const auto g_full = run_joint(m_full, x_full, le::row_quantity::gradient);
  const auto g_red = run_joint(m_red, x_red, le::row_quantity::gradient);
  for (int c = 0; c < 8; ++c) {
    CHECK(g_full.gradient[static_cast<std::size_t>(c)] == g_red.gradient[static_cast<std::size_t>(c)]);
  }
}

TEST_CASE("engine: gas_joint constant covariate equals a level") {
  const reference_csv ref = read_reference_csv("engine_recursive_joint.csv");
  const le::row_model_spec s_lev = joint_reference_spec("j2_lags_free_level");
  le::row_model_spec s_exog = s_lev;
  const int omega0_slot = s_exog.reduction.recursion.level_slots[0];
  s_exog.reduction.recursion.level_slots[0] = -1;
  s_exog.reduction.recursion.n_exog = 1;
  s_exog.reduction.recursion.exog.assign(s_exog.y.size(), 1.0);
  s_exog.reduction.recursion.exog_terms = {{0, 0, omega0_slot}};

  const le::row_model m_lev = le::build_row_model(s_lev, 2, 16);
  const le::row_model m_exog = le::build_row_model(s_exog, 2, 16);
  const int N = m_lev.n_coordinates();
  REQUIRE(m_exog.n_coordinates() == N);
  const std::vector<double> x0 = read_x0(ref, "j2_lags_free_level", N);

  const auto v_lev = run_joint(m_lev, x0, le::row_quantity::value);
  const auto v_exog = run_joint(m_exog, x0, le::row_quantity::value);
  CHECK(v_exog.value == v_lev.value);

  const auto g_lev = run_joint(m_lev, x0, le::row_quantity::gradient);
  const auto g_exog = run_joint(m_exog, x0, le::row_quantity::gradient);
  REQUIRE(g_exog.gradient.size() == g_lev.gradient.size());
  for (std::size_t i = 0; i < g_lev.gradient.size(); ++i) CHECK(g_exog.gradient[i] == g_lev.gradient[i]);

  const auto ho_lev = dense_information(m_lev, run_joint(m_lev, x0, le::row_quantity::observed_information));
  const auto ho_exog = dense_information(m_exog, run_joint(m_exog, x0, le::row_quantity::observed_information));
  REQUIRE(ho_exog.size() == ho_lev.size());
  for (std::size_t i = 0; i < ho_lev.size(); ++i) CHECK(ho_exog[i] == ho_lev[i]);

  const auto he_lev = dense_information(m_lev, run_joint(m_lev, x0, le::row_quantity::expected_information));
  const auto he_exog = dense_information(m_exog, run_joint(m_exog, x0, le::row_quantity::expected_information));
  REQUIRE(he_exog.size() == he_lev.size());
  for (std::size_t i = 0; i < he_lev.size(); ++i) CHECK(he_exog[i] == he_lev[i]);
}

TEST_CASE("engine: gas_joint nested and crossed routes agree") {
  struct cfg_t {
    int shape;
    std::uint64_t seed;
  };
  const cfg_t cases[] = {{0, 71}, {1, 72}};
  for (const auto& cfg : cases) {
    std::vector<double> truth;
    const le::row_model_spec s = joint_simulated_spec(6, 40, cfg.shape, cfg.seed, &truth);
    le::row_model_spec s2 = s;
    s2.reduction.recursion.force_union = true;

    const le::row_model m = le::build_row_model(s, 2, 16);
    const le::row_model m2 = le::build_row_model(s2, 2, 16);
    CHECK(!m.rec.crossed);
    CHECK(m2.rec.crossed);

    const std::vector<double> x = perturbed_point(truth);

    const auto v = run_joint(m, x, le::row_quantity::value);
    const auto v2 = run_joint(m2, x, le::row_quantity::value);
    const double diff_v = std::fabs(v2.value - v.value) / std::max(1.0, std::fabs(v.value));
    CHECK(diff_v <= route_bound);

    const auto g = run_joint(m, x, le::row_quantity::gradient);
    const auto g2 = run_joint(m2, x, le::row_quantity::gradient);
    const double diff_g = worst_relative_diff(g2.gradient, g.gradient);
    CHECK(diff_g <= route_bound);

    const std::vector<double> ho = dense_information(m, run_joint(m, x, le::row_quantity::observed_information));
    const std::vector<double> ho2 = dense_information(m2, run_joint(m2, x, le::row_quantity::observed_information));
    const double diff_ho = worst_relative_diff(ho2, ho);
    CHECK(diff_ho <= route_bound);

    const std::vector<double> he = dense_information(m, run_joint(m, x, le::row_quantity::expected_information));
    const std::vector<double> he2 = dense_information(m2, run_joint(m2, x, le::row_quantity::expected_information));
    const double diff_he = worst_relative_diff(he2, he);
    CHECK(diff_he <= route_bound);

    MESSAGE("gas_joint nested vs crossed (shape=", cfg.shape, "): F=", diff_v, ", g=", diff_g, ", Ho=", diff_ho,
            ", He=", diff_he);
  }
}

TEST_CASE("engine: gas_joint scratch route equals stack route") {
  for (const bool crossed : {false, true}) {
    const std::string rlabel = crossed ? "crossed" : "nested";
    std::vector<double> truth;
    le::row_model_spec s = joint_simulated_spec(6, 40, 1, 81, &truth);
    s.reduction.recursion.force_union = crossed;
    const le::row_model m = le::build_row_model(s, 2, 16);
    CHECK(m.rec.crossed == crossed);
    const std::vector<double> x = perturbed_point(truth);

    const auto stack = run_joint(m, x, le::row_quantity::observed_information);
    le::row_assembly scratch;
    {
      forced_scratch_guard guard;
      scratch = run_joint(m, x, le::row_quantity::observed_information);
    }

    const double dv = std::fabs(scratch.value - stack.value);
    const double sv = std::max(1.0, std::fabs(stack.value));
    CHECK(dv <= route_bound * sv);
    CHECK(worst_relative_diff(scratch.gradient, stack.gradient) <= route_bound);

    const std::vector<double> hs = dense_information(m, stack);
    const std::vector<double> hr = dense_information(m, scratch);
    CHECK(worst_relative_diff(hr, hs) <= route_bound);

    double worst_abs = dv;
    for (std::size_t i = 0; i < stack.gradient.size(); ++i) {
      worst_abs = std::max(worst_abs, std::fabs(scratch.gradient[i] - stack.gradient[i]));
    }
    for (std::size_t i = 0; i < hs.size(); ++i) {
      worst_abs = std::max(worst_abs, std::fabs(hr[i] - hs[i]));
    }
    MESSAGE("gas_joint scratch vs stack ", rlabel, ": worst_abs=", worst_abs);
  }
}

TEST_CASE("engine: gas_joint level paths") {
  const reference_csv ref = read_reference_csv("engine_recursive_joint.csv");
  const held_student student_inst =
      ld::fixed<ld::coord_of<ld::student_t1_distrib>("nu")>(ld::student_t1_distrib{0, 1, 5}, 5.0);
  const ld::negbin2_distrib nb_inst{1.0, 1.0};

  for (const char* model : {"j1_cross_stationary", "j2_lags_free_level", "j3_driver_given", "j4_exog_free",
                            "j5_cross_persistence", "j6_negbin2"}) {
    const std::string mname(model);
    const le::row_model_spec s = joint_reference_spec(mname);
    const le::row_model m = le::build_row_model(s, 2, 16);
    const std::vector<double> x0 = read_x0(ref, mname, m.n_coordinates());

    const std::vector<double> p0 = le::recursion_path<joint_distribs>(m, x0);
    const auto paths = m.distrib == 0 ? run_level_paths(m, student_inst, x0) : run_level_paths(m, nb_inst, x0);
    REQUIRE(static_cast<int>(paths.size()) == m.rec.n_levels);
    REQUIRE(paths[0].size() == p0.size());
    for (std::size_t t = 0; t < p0.size(); ++t) CHECK(paths[0][t] == p0[t]);
  }
}

TEST_CASE("engine: gas_joint refusals") {
  const le::row_model_spec base = joint_reference_spec("j1_cross_stationary");
  const int L = le::build_row_model(base, 2, 16).view.n_local();
  const int n = static_cast<int>(base.y.size());

  // 0 filtered_predictors
  {
    le::row_model_spec s = base;
    s.reduction.recursion.filtered_predictors.clear();
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }

  // > 4 filtered_predictors
  {
    le::row_model_spec s = base;
    s.reduction.recursion.filtered_predictors = {0, 1, 0, 1, 0};
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }

  // filtered_predictors + driver_predictors exceeds n_predictors
  {
    le::row_model_spec s = base;
    s.reduction.recursion.driver_predictors = {0};
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }

  // filtered_predictor out of [0, R)
  {
    le::row_model_spec s = base;
    s.reduction.recursion.filtered_predictors = {0, 2};
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }

  // repeated predictor in filtered_predictors
  {
    le::row_model_spec s = base;
    s.reduction.recursion.filtered_predictors = {0, 0};
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }

  // driver_predictor out of [0, R)
  {
    le::row_model_spec s = base;
    s.reduction.recursion.filtered_predictors = {0};
    s.reduction.recursion.driver_predictors = {2};
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }

  // driver_predictor repeats a filtered_predictor
  {
    le::row_model_spec s = base;
    s.reduction.recursion.filtered_predictors = {0};
    s.reduction.recursion.driver_predictors = {0};
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }

  // state_predictor != filtered_predictors[0]
  {
    le::row_model_spec s = base;
    s.reduction.recursion.state_predictor = 1;
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }

  // non-empty step_value
  {
    le::row_model_spec s = base;
    s.reduction.recursion.step_value = {0, 1};
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }

  // non-empty step_slot
  {
    le::row_model_spec s = base;
    s.reduction.recursion.step_slot = {4, 5};
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }

  // score_lags != 1
  {
    le::row_model_spec s = base;
    s.reduction.recursion.score_lags = 2;
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }

  // state_lags != 1
  {
    le::row_model_spec s = base;
    s.reduction.recursion.state_lags = 2;
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }

  // level_slot != -1
  {
    le::row_model_spec s = base;
    s.reduction.recursion.level_slot = 0;
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }

  // start_slot != -1
  {
    le::row_model_spec s = base;
    s.reduction.recursion.start_slot = 0;
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }

  // empty terms
  {
    le::row_model_spec s = base;
    s.reduction.recursion.terms.clear();
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }

  // > 16 terms
  {
    le::row_model_spec s = base;
    s.reduction.recursion.terms.clear();
    for (int i = 0; i < 17; ++i) {
      s.reduction.recursion.terms.push_back({i % 2, le::row_recursion_source::score, 0, (i / 2) + 1, 4});
    }
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }

  // term target out of [0, K)
  {
    le::row_model_spec s = base;
    s.reduction.recursion.terms[0].target = 2;
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }

  // invalid term source_kind
  {
    le::row_model_spec s = base;
    s.reduction.recursion.terms[0].source_kind = static_cast<le::row_recursion_source>(2);
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }

  // level-source term source_index out of [0, K)
  {
    le::row_model_spec s = base;
    s.reduction.recursion.terms[1].source_index = 2;
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }

  // score-source term source_index out of [0, K + J)
  {
    le::row_model_spec s = base;
    s.reduction.recursion.terms[0].source_index = 2;
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }

  // term lag outside 1..8
  {
    le::row_model_spec s = base;
    s.reduction.recursion.terms[0].lag = 0;
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }
  {
    le::row_model_spec s = base;
    s.reduction.recursion.terms[0].lag = 9;
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }

  // term slot out of [0, L)
  {
    le::row_model_spec s = base;
    s.reduction.recursion.terms[0].slot = L;
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }

  // duplicate (target, source_kind, source_index, lag)
  {
    le::row_model_spec s = base;
    s.reduction.recursion.terms.push_back(s.reduction.recursion.terms[0]);
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }

  // a level targeted by no term
  {
    le::row_model_spec s = base;
    s.reduction.recursion.terms = {{0, le::row_recursion_source::score, 0, 1, 4},
                                   {0, le::row_recursion_source::level, 0, 1, 5}};
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }

  // total state dimension exceeds 8
  {
    le::row_model_spec s = base;
    s.reduction.recursion.terms[0].lag = 5;
    s.reduction.recursion.terms[2].lag = 4;
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }

  // level_slots wrong size
  {
    le::row_model_spec s = base;
    s.reduction.recursion.level_slots = {-1};
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }

  // level_slots entry out of [-1, L)
  {
    le::row_model_spec s = base;
    s.reduction.recursion.level_slots = {L, -1};
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }

  // non-empty level slot with stationary start
  {
    le::row_model_spec s = base;
    s.reduction.recursion.level_slots = {0, -1};
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }

  // free start with start_slots wrong size
  {
    le::row_model_spec s = base;
    s.reduction.recursion.start = le::row_recursion_start::free;
    s.reduction.recursion.start_slots = {0};
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }

  // free start with start_slots entry out of [0, L)
  {
    le::row_model_spec s = base;
    s.reduction.recursion.start = le::row_recursion_start::free;
    s.reduction.recursion.start_slots = {0, L};
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }

  // free start with non-empty start_given
  {
    le::row_model_spec s = base;
    s.reduction.recursion.start = le::row_recursion_start::free;
    s.reduction.recursion.start_slots = {0, 1};
    s.reduction.recursion.start_given = {0.0, 0.0, 0.0, 0.0};
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }

  // non-free start with non-empty start_slots
  {
    le::row_model_spec s = base;
    s.reduction.recursion.start_slots = {0, 1};
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }

  // stationary start with non-empty start_given
  {
    le::row_model_spec s = base;
    s.reduction.recursion.start_given = {0.0, 0.0, 0.0, 0.0};
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }

  // given start with wrong start_given size (needs n_series * K)
  {
    le::row_model_spec s = base;
    s.reduction.recursion.start = le::row_recursion_start::given;
    s.reduction.recursion.start_given = {0.0, 0.0};
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }

  // negative n_exog
  {
    le::row_model_spec s = base;
    s.reduction.recursion.n_exog = -1;
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }

  // exog wrong size
  {
    le::row_model_spec s = base;
    s.reduction.recursion.n_exog = 1;
    s.reduction.recursion.exog = {1.0};
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }

  // non-finite exog value
  {
    le::row_model_spec s = base;
    s.reduction.recursion.n_exog = 1;
    s.reduction.recursion.exog.assign(static_cast<std::size_t>(n), 0.0);
    s.reduction.recursion.exog[0] = std::numeric_limits<double>::quiet_NaN();
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }

  // > 16 exog_terms
  {
    le::row_model_spec s = base;
    s.reduction.recursion.n_exog = 1;
    s.reduction.recursion.exog.assign(static_cast<std::size_t>(n), 0.0);
    s.reduction.recursion.exog_terms.assign(17, {0, 0, 0});
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }

  // exog term level out of [0, K)
  {
    le::row_model_spec s = base;
    s.reduction.recursion.n_exog = 1;
    s.reduction.recursion.exog.assign(static_cast<std::size_t>(n), 0.0);
    s.reduction.recursion.exog_terms = {{2, 0, 0}};
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }

  // exog term covariate out of [0, n_exog)
  {
    le::row_model_spec s = base;
    s.reduction.recursion.n_exog = 1;
    s.reduction.recursion.exog.assign(static_cast<std::size_t>(n), 0.0);
    s.reduction.recursion.exog_terms = {{0, 1, 0}};
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }

  // exog term slot out of [0, L)
  {
    le::row_model_spec s = base;
    s.reduction.recursion.n_exog = 1;
    s.reduction.recursion.exog.assign(static_cast<std::size_t>(n), 0.0);
    s.reduction.recursion.exog_terms = {{0, 0, L}};
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }

  // joint score (n_u > 1) with score_power != 0
  {
    le::row_model_spec s = base;
    s.reduction.recursion.score_power = 0.5;
    CHECK_THROWS_AS((void)le::build_row_model(s, 2, 16), std::invalid_argument);
  }

  // outer passes of gas_joint are not in this version
  {
    const le::row_model m = le::build_row_model(base, 2, 16);
    const int N = m.n_coordinates();
    Kokkos::View<double*, le::row_model_view::mem> xd("x", static_cast<std::size_t>(N));
    Kokkos::View<double*, le::row_model_view::mem> Hi("Hi", static_cast<std::size_t>(m.view.information_size));
    Kokkos::View<double**, Kokkos::LayoutLeft, le::row_model_view::mem> V("V", static_cast<std::size_t>(N), 1);
    std::vector<double> out;
    CHECK_THROWS_AS(le::assemble_outer_row_model<joint_distribs>(m, 3, xd, Hi, V, 0, out), std::invalid_argument);
  }
}
