// Measurement of the starts of the inner fit on gas(1, 1) models (Student t nu = 5 and poisson, score power 0,
// xi on the atanh chart): for each cell of a grid of truths (kappa, xi), lengths and numbers of series, Newton
// from 8 starts (kappa0 in {0.05, 0.2} times xi0 in {0, 0.5, 0.9, 0.98}) on `reps` simulated data sets.
//
//   engine_recursion_starts [reps] [model]
#include <laplace/bijector/scalar.hpp>
#include <laplace/distrib/fixed.hpp>
#include <laplace/distrib/student_t1.hpp>
#include <laplace/engine/inner_fit.hpp>
#include <laplace/engine/row_kernels.hpp>
#include <laplace/engine/row_model.hpp>

#ifndef LAPLACE_REFERENCE_DIR
#define LAPLACE_REFERENCE_DIR ""
#endif
#define LAPLACE_TEST_NO_EXTERN_INSTANCES
#include "../tests/engine/recursion_models.hpp"

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace le = laplace::engine;
namespace lo = laplace::optimizers;
namespace ld = laplace::distrib;

namespace {

int score_n_params(const std::string& model) { return model == "poisson" ? 1 : 2; }

lo::optimizer_vector point(const std::vector<double>& v) {
  lo::optimizer_vector x("x0", v.size());
  for (std::size_t j = 0; j < v.size(); ++j) x(j) = v[j];
  return x;
}

le::row_model_spec starts_spec(const std::string& model, int n_series, int T, double kappa, double xi,
                               std::uint64_t seed) {
  engine_test::rng r(seed);
  std::mt19937_64 mt(seed);
  const int n = n_series * T;
  std::vector<int> ser;
  std::vector<double> ord, y, z, w;
  ser.reserve(static_cast<std::size_t>(n));
  ord.reserve(static_cast<std::size_t>(n));
  y.reserve(static_cast<std::size_t>(n));
  z.reserve(static_cast<std::size_t>(n));
  w.reserve(static_cast<std::size_t>(n));

  if (model == "t") {
    constexpr double b0 = 0.3, b1 = -0.4, g0 = -0.2, g1 = 0.25;
    for (int s_idx = 0; s_idx < n_series; ++s_idx) {
      double f = 0.0;
      for (int t = 0; t < T; ++t) {
        const double zv = r.norm();
        const double wv = r.norm();
        const double mu = b0 + b1 * zv + f;
        const double sigma = std::exp(g0 + g1 * wv);
        const double e = r.norm() / std::sqrt(2.0 * r.gamma(2.5) / 5.0);
        const double yv = mu + sigma * e;
        const double res = yv - mu;
        const double score = 6.0 * res / (5.0 * sigma * sigma + res * res);
        f = kappa * score + xi * f;
        ser.push_back(s_idx);
        ord.push_back(static_cast<double>(t));
        y.push_back(yv);
        z.push_back(zv);
        w.push_back(wv);
      }
    }
  } else if (model == "poisson") {
    constexpr double b0 = 0.4, b1 = 0.3;
    for (int s_idx = 0; s_idx < n_series; ++s_idx) {
      double f = 0.0;
      for (int t = 0; t < T; ++t) {
        const double zv = r.norm();
        const double wv = r.norm();
        const double mu = std::exp(b0 + b1 * zv + f);
        std::poisson_distribution<int> pdist(mu);
        const double yv = static_cast<double>(pdist(mt));
        const double score = yv - mu;
        f = kappa * score + xi * f;
        ser.push_back(s_idx);
        ord.push_back(static_cast<double>(t));
        y.push_back(yv);
        z.push_back(zv);
        w.push_back(wv);
      }
    }
  } else {
    throw std::invalid_argument("starts_spec: unknown model " + model);
  }

  const std::vector<double> one(static_cast<std::size_t>(n), 1.0);
  le::row_model_spec s;
  s.y = y;
  s.reduction.kind = le::row_reduction_kind::recursion;
  s.reduction.recursion.series = ser;
  s.reduction.recursion.order = ord;
  s.reduction.recursion.state_predictor = 0;
  s.reduction.recursion.score_power = 0.0;

  if (model == "t") {
    s.distrib = 0;
    s.n_predictors = 4;
    s.n_global = 6;
    s.design = {le::design_column(0, one, 0), le::design_column(0, z, 1), le::design_column(1, one, 2),
                le::design_column(1, w, 3),   le::design_column(2, one, 4), le::design_column(3, one, 5)};
    le::pointwise_node sig;
    sig.kind = le::pointwise_node_kind::link;
    sig.input[0] = 1;
    sig.link = engine_test::log_link();
    le::pointwise_node xi_node;
    xi_node.kind = le::pointwise_node_kind::link;
    xi_node.input[0] = 3;
    xi_node.link = laplace::bijector::scalar_bijector{laplace::bijector::scalar_bijector_map::atanh};
    s.nodes = {sig, xi_node};  // values 4, 5
    s.param_value = {0, 4};
    s.distrib_instance = le::make_row_distrib_instance(
        ld::fixed<ld::coord_of<ld::student_t1_distrib>("nu")>(ld::student_t1_distrib{0, 1, 5}, 5.0));
    s.reduction.recursion.step_value = {2, 5};
  } else {
    s.distrib = 2;
    s.n_predictors = 3;
    s.n_global = 4;
    s.design = {le::design_column(0, one, 0), le::design_column(0, z, 1), le::design_column(1, one, 2),
                le::design_column(2, one, 3)};
    le::pointwise_node mu_node;
    mu_node.kind = le::pointwise_node_kind::link;
    mu_node.input[0] = 0;
    mu_node.link = engine_test::log_link();
    le::pointwise_node xi_node;
    xi_node.kind = le::pointwise_node_kind::link;
    xi_node.input[0] = 2;
    xi_node.link = laplace::bijector::scalar_bijector{laplace::bijector::scalar_bijector_map::atanh};
    s.nodes = {mu_node, xi_node};  // values 3, 4
    s.param_value = {3};
    s.reduction.recursion.step_value = {1, 4};
  }
  return s;
}

int run(int argc, char** argv) {
  const auto t_start = std::chrono::steady_clock::now();
  const int reps = argc > 1 ? std::max(1, std::atoi(argv[1])) : 50;
  const std::string model_filter = argc > 2 ? std::string(argv[2]) : std::string();

  const std::array<const char*, 2> models = {"t", "poisson"};
  struct truth_pair {
    double kappa;
    double xi;
  };
  const std::array<truth_pair, 5> truths = {{
      {0.1, 0.5},
      {0.1, 0.9},
      {0.05, 0.98},
      {0.3, 0.3},
      {0.0, 0.0},
  }};
  const std::array<int, 2> lengths = {100, 500};
  const std::array<int, 2> series_counts = {1, 10};
  const std::array<double, 2> kappa0_grid = {0.05, 0.2};
  const std::array<double, 4> xi0_grid = {0.0, 0.5, 0.9, 0.98};
  constexpr int n_starts = 8;
  constexpr int n_sets = 5;
  const std::array<std::vector<int>, n_sets> candidate_sets = {{
      {1, 4},
      {0, 2},
      {4, 6},
      {0, 1, 4, 6},
      {0, 1, 2, 3, 4, 5, 6, 7},
  }};

  lo::newton_optimizer<> newton;
  newton.stop_rule.tolerance = 1e-10;

  std::printf(
      "model,kappa,xi,T,series,reps,"
      "conv0,conv1,conv2,conv3,conv4,conv5,conv6,conv7,"
      "multi,maxopt,"
      "hit0,hit1,hit2,hit3,hit4,hit5,hit6,hit7,"
      "bestpair,bestpairhit,worstpairhit,it_mean,it_max,kappa_hat,xi_hat,"
      "set1,set2,set3,set4,set5,itset1,itset2,itset3,itset4,itset5\n");
  std::fflush(stdout);

  int cell_idx = 0;
  for (const char* model_c : models) {
    const std::string model(model_c);
    const int n_params = score_n_params(model);
    const std::size_t kappa_idx = (model == "poisson") ? 2 : 4;
    const std::size_t xi_idx = (model == "poisson") ? 3 : 5;

    for (const auto& tr : truths) {
      for (const int T : lengths) {
        for (const int n_series : series_counts) {
          const int c = cell_idx++;
          if (!model_filter.empty() && model != model_filter) continue;

          std::array<int, n_starts> conv_count{};
          std::array<int, n_starts> hit_count{};
          std::array<std::array<int, n_starts>, n_starts> pair_hit_count{};
          std::array<int, n_sets> set_hit_count{};
          std::array<long long, n_sets> set_it_sum{};
          int ok_reps = 0;
          int multi_count = 0;
          int maxopt = 0;
          long long it_sum = 0;
          long long it_count = 0;
          int it_max = 0;
          double kappa_hat_sum = 0.0;
          double xi_hat_sum = 0.0;

          for (int r = 0; r < reps; ++r) {
            const std::uint64_t seed =
                1000ull * static_cast<std::uint64_t>(c) + static_cast<std::uint64_t>(r) + 1ull;
            const le::row_model_spec spec = starts_spec(model, n_series, T, tr.kappa, tr.xi, seed);
            const le::row_model m = le::build_row_model(spec, n_params, 16);
            const std::vector<double> base_start = le::row_model_start_value<engine_test::score_distribs>(m);
            le::row_model_objective<engine_test::score_distribs, lo::dense_curvature_matrix> obj(m, {});

            std::array<bool, n_starts> ok{};
            std::array<double, n_starts> F{};
            std::array<double, n_starts> kappa_end{};
            std::array<double, n_starts> xi_end{};
            std::array<int, n_starts> iters{};

            for (int ki = 0; ki < 2; ++ki) {
              for (int xi_i = 0; xi_i < 4; ++xi_i) {
                const int k = 4 * ki + xi_i;
                std::vector<double> x0 = base_start;
                x0[kappa_idx] = kappa0_grid[static_cast<std::size_t>(ki)];
                x0[xi_idx] = std::atanh(xi0_grid[static_cast<std::size_t>(xi_i)]);
                try {
                  const auto rep = le::fit_inner(obj, point(x0), newton);
                  iters[static_cast<std::size_t>(k)] = rep.optimizer.iterations;
                  if (lo::optimizer_succeeded(rep.optimizer.status) && std::isfinite(rep.optimizer.value)) {
                    ok[static_cast<std::size_t>(k)] = true;
                    F[static_cast<std::size_t>(k)] = rep.optimizer.value;
                    kappa_end[static_cast<std::size_t>(k)] = rep.optimizer.point(kappa_idx);
                    xi_end[static_cast<std::size_t>(k)] = std::tanh(rep.optimizer.point(xi_idx));
                    ++conv_count[static_cast<std::size_t>(k)];
                    it_sum += rep.optimizer.iterations;
                    ++it_count;
                    if (rep.optimizer.iterations > it_max) it_max = rep.optimizer.iterations;
                  }
                } catch (const std::exception&) {
                  ok[static_cast<std::size_t>(k)] = false;
                  iters[static_cast<std::size_t>(k)] = 0;
                }
              }
            }

            for (int s = 0; s < n_sets; ++s) {
              for (const int k : candidate_sets[static_cast<std::size_t>(s)]) {
                set_it_sum[static_cast<std::size_t>(s)] += iters[static_cast<std::size_t>(k)];
              }
            }

            int best_k = -1;
            double F_best = std::numeric_limits<double>::infinity();
            std::vector<double> ok_F;
            ok_F.reserve(n_starts);
            for (int k = 0; k < n_starts; ++k) {
              if (!ok[static_cast<std::size_t>(k)]) continue;
              const double fk = F[static_cast<std::size_t>(k)];
              ok_F.push_back(fk);
              if (best_k < 0 || fk < F_best) {
                F_best = fk;
                best_k = k;
              }
            }
            if (ok_F.empty()) continue;

            ++ok_reps;
            std::sort(ok_F.begin(), ok_F.end());
            int n_opt = 1;
            for (std::size_t i = 1; i < ok_F.size(); ++i) {
              if (ok_F[i] - ok_F[i - 1] > 1e-6) ++n_opt;
            }
            if (n_opt > 1) ++multi_count;
            if (n_opt > maxopt) maxopt = n_opt;

            std::array<bool, n_starts> hit{};
            for (int k = 0; k < n_starts; ++k) {
              hit[static_cast<std::size_t>(k)] =
                  ok[static_cast<std::size_t>(k)] && (F[static_cast<std::size_t>(k)] <= F_best + 1e-6);
              if (hit[static_cast<std::size_t>(k)]) ++hit_count[static_cast<std::size_t>(k)];
            }
            for (int k = 0; k < n_starts; ++k) {
              for (int l = k + 1; l < n_starts; ++l) {
                if (hit[static_cast<std::size_t>(k)] || hit[static_cast<std::size_t>(l)]) {
                  ++pair_hit_count[static_cast<std::size_t>(k)][static_cast<std::size_t>(l)];
                }
              }
            }
            for (int s = 0; s < n_sets; ++s) {
              bool set_hit = false;
              for (const int k : candidate_sets[static_cast<std::size_t>(s)]) {
                if (hit[static_cast<std::size_t>(k)]) {
                  set_hit = true;
                  break;
                }
              }
              if (set_hit) ++set_hit_count[static_cast<std::size_t>(s)];
            }
            kappa_hat_sum += kappa_end[static_cast<std::size_t>(best_k)];
            xi_hat_sum += xi_end[static_cast<std::size_t>(best_k)];
          }

          int best_p0 = 0;
          int best_p1 = 1;
          int best_pair_hits = -1;
          int worst_pair_hits = ok_reps + 1;
          for (int k = 0; k < n_starts; ++k) {
            for (int l = k + 1; l < n_starts; ++l) {
              const int h = pair_hit_count[static_cast<std::size_t>(k)][static_cast<std::size_t>(l)];
              if (h > best_pair_hits) {
                best_pair_hits = h;
                best_p0 = k;
                best_p1 = l;
              }
              if (h < worst_pair_hits) worst_pair_hits = h;
            }
          }

          const double inv_reps = 1.0 / static_cast<double>(reps);
          const double inv_ok = ok_reps > 0 ? 1.0 / static_cast<double>(ok_reps) : 0.0;
          const double multi = static_cast<double>(multi_count) * inv_ok;
          const double best_pair_hit = ok_reps > 0 ? static_cast<double>(best_pair_hits) * inv_ok : 0.0;
          const double worst_pair_hit = ok_reps > 0 ? static_cast<double>(worst_pair_hits) * inv_ok : 0.0;
          const double it_mean = it_count > 0 ? static_cast<double>(it_sum) / static_cast<double>(it_count) : 0.0;
          const double kappa_hat = ok_reps > 0 ? kappa_hat_sum * inv_ok : std::numeric_limits<double>::quiet_NaN();
          const double xi_hat = ok_reps > 0 ? xi_hat_sum * inv_ok : std::numeric_limits<double>::quiet_NaN();

          std::printf("%s,%g,%g,%d,%d,%d", model.c_str(), tr.kappa, tr.xi, T, n_series, reps);
          for (int k = 0; k < n_starts; ++k) {
            std::printf(",%.3f", static_cast<double>(conv_count[static_cast<std::size_t>(k)]) * inv_reps);
          }
          std::printf(",%.3f,%d", multi, maxopt);
          for (int k = 0; k < n_starts; ++k) {
            std::printf(",%.3f", static_cast<double>(hit_count[static_cast<std::size_t>(k)]) * inv_ok);
          }
          std::printf(",%d+%d,%.3f,%.3f,%.2f,%d,%.3f,%.3f", best_p0, best_p1, best_pair_hit, worst_pair_hit,
                      it_mean, it_max, kappa_hat, xi_hat);
          for (int s = 0; s < n_sets; ++s) {
            std::printf(",%.3f", static_cast<double>(set_hit_count[static_cast<std::size_t>(s)]) * inv_ok);
          }
          for (int s = 0; s < n_sets; ++s) {
            std::printf(",%.2f", static_cast<double>(set_it_sum[static_cast<std::size_t>(s)]) * inv_reps);
          }
          std::printf("\n");
          std::fflush(stdout);
        }
      }
    }
  }

  const double total_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
  std::printf("total_seconds,%.3f\n", total_seconds);
  std::fflush(stdout);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  Kokkos::initialize(argc, argv);
  int rc = 0;
  try {
    rc = run(argc, argv);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "engine_recursion_starts: %s\n", e.what());
    rc = 1;
  }
  Kokkos::finalize();
  return rc;
}
