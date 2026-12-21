// Tests for the gas_joint multi-level score-driven recursive step (Student t, nu = 5, and negbin2):
// mpmath reference (F, g, H on nested and crossed routes), central finite differences and host twin,
// inner fit from row_model_start_values, K = 1 identity with gas_pq, zero cross loadings identity,
// constant covariate vs level identity, nested vs crossed route agreement, scratch vs stack route equality,
// level paths against recursion_path, and build/outer refusals.
// Host code: the kernels are launched by the library's functions.
// This unit: the cases whose models name distrib index 0 only (Student t, nu held: recursive_distribs).

#include <algorithm>
#include <cmath>
#include <limits>
#include "recursion_joint_common.hpp"

using namespace joint_test;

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
      const auto g = run_joint<recursive_distribs>(m, x, le::row_quantity::gradient);
      constexpr double h = 1e-5;
      double worst = 0.0, scale = 0.0;
      for (int k = 0; k < N; ++k) {
        std::vector<double> xp = x, xm = x;
        xp[static_cast<std::size_t>(k)] += h;
        xm[static_cast<std::size_t>(k)] -= h;
        const double fp = run_joint<recursive_distribs>(m, xp, le::row_quantity::value).value;
        const double fm = run_joint<recursive_distribs>(m, xm, le::row_quantity::value).value;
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
      const auto H_asm = run_joint<recursive_distribs>(m, x, le::row_quantity::observed_information);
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
        const auto gp = run_joint<recursive_distribs>(m, xp, le::row_quantity::gradient);
        const auto gm = run_joint<recursive_distribs>(m, xm, le::row_quantity::gradient);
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
      const auto E_asm = run_joint<recursive_distribs>(m, x, le::row_quantity::expected_information);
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

    le::row_model_objective<recursive_distribs, lo::dense_curvature_matrix> obj(m, {});
    const auto rep = le::fit_inner(obj, tight_inner());
    REQUIRE(lo::optimizer_succeeded(rep.optimizer.status));
    CHECK(rep.starts == 4);

    std::vector<double> xhat(static_cast<std::size_t>(N));
    for (int k = 0; k < N; ++k) xhat[static_cast<std::size_t>(k)] = rep.optimizer.point(k);
    const auto g = run_joint<recursive_distribs>(m, xhat, le::row_quantity::gradient);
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

      const auto v_pq = run_joint<recursive_distribs>(m_pq, x0, le::row_quantity::value);
      const auto v_jt = run_joint<recursive_distribs>(m_jt, x0, le::row_quantity::value);
      CHECK(v_jt.value == v_pq.value);

      const auto g_pq = run_joint<recursive_distribs>(m_pq, x0, le::row_quantity::gradient);
      const auto g_jt = run_joint<recursive_distribs>(m_jt, x0, le::row_quantity::gradient);
      REQUIRE(g_jt.gradient.size() == g_pq.gradient.size());
      for (std::size_t i = 0; i < g_pq.gradient.size(); ++i) CHECK(g_jt.gradient[i] == g_pq.gradient[i]);

      const auto ho_pq = dense_information(m_pq, run_joint<recursive_distribs>(m_pq, x0, le::row_quantity::observed_information));
      const auto ho_jt = dense_information(m_jt, run_joint<recursive_distribs>(m_jt, x0, le::row_quantity::observed_information));
      REQUIRE(ho_jt.size() == ho_pq.size());
      // gas_pq's observed information runs through its own fast path (pq_unit_terms), so on the device
      // FMA contraction may round the two routes differently in the last bits; gcc gives equality
      double ho_scale = 1.0, ho_diff = 0.0;
      for (std::size_t i = 0; i < ho_pq.size(); ++i) ho_scale = std::max(ho_scale, std::abs(ho_pq[i]));
      for (std::size_t i = 0; i < ho_pq.size(); ++i) ho_diff = std::max(ho_diff, std::abs(ho_jt[i] - ho_pq[i]));
      MESSAGE(mname << ": observed information, gas_joint against gas_pq, " << ho_diff / ho_scale << " of the largest entry");
      CHECK(ho_diff <= 4.0 * std::numeric_limits<double>::epsilon() * ho_scale);  // CUDA worst 1.6e-16, gcc 0

      const auto he_pq = dense_information(m_pq, run_joint<recursive_distribs>(m_pq, x0, le::row_quantity::expected_information));
      const auto he_jt = dense_information(m_jt, run_joint<recursive_distribs>(m_jt, x0, le::row_quantity::expected_information));
      REQUIRE(he_jt.size() == he_pq.size());
      for (std::size_t i = 0; i < he_pq.size(); ++i) CHECK(he_jt[i] == he_pq[i]);
    }
  }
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

    const auto v = run_joint<recursive_distribs>(m, x, le::row_quantity::value);
    const auto v2 = run_joint<recursive_distribs>(m2, x, le::row_quantity::value);
    const double diff_v = std::fabs(v2.value - v.value) / std::max(1.0, std::fabs(v.value));
    CHECK(diff_v <= route_bound);

    const auto g = run_joint<recursive_distribs>(m, x, le::row_quantity::gradient);
    const auto g2 = run_joint<recursive_distribs>(m2, x, le::row_quantity::gradient);
    const double diff_g = worst_relative_diff(g2.gradient, g.gradient);
    CHECK(diff_g <= route_bound);

    const std::vector<double> ho = dense_information(m, run_joint<recursive_distribs>(m, x, le::row_quantity::observed_information));
    const std::vector<double> ho2 = dense_information(m2, run_joint<recursive_distribs>(m2, x, le::row_quantity::observed_information));
    const double diff_ho = worst_relative_diff(ho2, ho);
    CHECK(diff_ho <= route_bound);

    const std::vector<double> he = dense_information(m, run_joint<recursive_distribs>(m, x, le::row_quantity::expected_information));
    const std::vector<double> he2 = dense_information(m2, run_joint<recursive_distribs>(m2, x, le::row_quantity::expected_information));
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

    const auto stack = run_joint<recursive_distribs>(m, x, le::row_quantity::observed_information);
    le::row_assembly scratch;
    {
      forced_scratch_guard guard;
      scratch = run_joint<recursive_distribs>(m, x, le::row_quantity::observed_information);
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
