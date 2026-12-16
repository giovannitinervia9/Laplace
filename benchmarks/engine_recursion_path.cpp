// Measurement of cold multistart against warm start of the inner fit along the outer optimizer path
// on simulated gas(1, 1) Student t (nu = 5) models with a random group intercept and kappa, xi on the
// identity chart.
//
//   engine_recursion_path [reps]
#include <laplace/distrib/fixed.hpp>
#include <laplace/distrib/student_t1.hpp>
#include <laplace/engine/inner_fit.hpp>
#include <laplace/engine/marginal_criterion.hpp>
#include <laplace/engine/row_kernels.hpp>
#include <laplace/engine/row_model.hpp>

#ifndef LAPLACE_REFERENCE_DIR
#define LAPLACE_REFERENCE_DIR ""
#endif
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
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace le = laplace::engine;
namespace lo = laplace::optimizers;
namespace ld = laplace::distrib;

namespace {

lo::optimizer_vector point(const std::vector<double>& v) {
  lo::optimizer_vector x("x0", v.size());
  for (std::size_t j = 0; j < v.size(); ++j) x(j) = v[j];
  return x;
}

lo::newton_optimizer<> tight() {
  lo::newton_optimizer<> nt;
  nt.stop_rule.tolerance = 1e-15;
  return nt;
}

const char* status_name(lo::optimizer_status status) {
  switch (status) {
    case lo::optimizer_status::converged:
      return "converged";
    case lo::optimizer_status::converged_at_resolution:
      return "converged_at_resolution";
    case lo::optimizer_status::stopped_on_change:
      return "stopped_on_change";
    case lo::optimizer_status::stalled:
      return "stalled";
    case lo::optimizer_status::iteration_budget:
      return "iteration_budget";
    case lo::optimizer_status::evaluation_budget:
      return "evaluation_budget";
    case lo::optimizer_status::line_search_failed:
      return "line_search_failed";
    case lo::optimizer_status::start_not_admissible:
      return "start_not_admissible";
  }
  return "unknown";
}

// Simulated gas(1, 1) Student t (nu = 5) specification with group effects and identity chart for kappa and xi.
le::row_model_spec path_spec(int n_series, int T, double kappa, double xi, std::uint64_t seed,
                             std::vector<double>* truth) {
  constexpr double b0 = 0.3;
  constexpr double b1 = -0.4;
  constexpr double g0 = -0.2;
  constexpr double g1 = 0.25;

  engine_test::rng r(seed);
  std::vector<double> u_group(static_cast<std::size_t>(n_series));
  for (int g = 0; g < n_series; ++g) u_group[static_cast<std::size_t>(g)] = 0.3 * r.norm();
  if (truth != nullptr) {
    *truth = {b0, b1, g0, g1, kappa, xi};
    truth->insert(truth->end(), u_group.begin(), u_group.end());
  }

  const int n = n_series * T;
  std::vector<int> ser;
  std::vector<double> ord, y, z, w;
  ser.reserve(static_cast<std::size_t>(n));
  ord.reserve(static_cast<std::size_t>(n));
  y.reserve(static_cast<std::size_t>(n));
  z.reserve(static_cast<std::size_t>(n));
  w.reserve(static_cast<std::size_t>(n));

  for (int s_idx = 0; s_idx < n_series; ++s_idx) {
    double f = 0.0;
    const double ug = u_group[static_cast<std::size_t>(s_idx)];
    for (int t = 0; t < T; ++t) {
      const double zv = r.norm();
      const double wv = r.norm();
      const double mu = b0 + b1 * zv + ug + f;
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

  const std::vector<double> one(static_cast<std::size_t>(n), 1.0);
  le::row_model_spec s;
  s.n_predictors = 4;
  s.y = y;
  s.n_global = 6;
  s.group = ser;
  s.n_groups = n_series;
  s.group_width = 1;
  s.design = {le::design_column(0, one, 0), le::design_column(0, z, 1), le::design_column(1, one, 2),
              le::design_column(1, w, 3),   le::design_column(2, one, 4), le::design_column(3, one, 5)};
  s.design.push_back(le::design_group_effect(s, 0, one, 0));
  le::pointwise_node sig;
  sig.kind = le::pointwise_node_kind::link;
  sig.input[0] = 1;
  sig.link = engine_test::log_link();
  s.nodes = {sig};  // value 4
  s.param_value = {0, 4};
  s.distrib_instance = le::make_row_distrib_instance(
      ld::fixed<ld::coord_of<ld::student_t1_distrib>("nu")>(ld::student_t1_distrib{0, 1, 5}, 5.0));
  s.reduction.kind = le::row_reduction_kind::recursion;
  s.reduction.recursion.series = ser;
  s.reduction.recursion.order = ord;
  s.reduction.recursion.state_predictor = 0;
  s.reduction.recursion.step_value = {2, 3};
  return s;
}

// Wraps laplace_marginal_criterion to record every outer evaluation along the optimizer path.
struct recording_criterion {
  using curvature_type = lo::dense_curvature_matrix;

  le::laplace_marginal_criterion<engine_test::recursive_distribs>& crit;
  std::vector<double> u_vals;
  std::vector<double> f_vals;
  std::vector<std::vector<double>> x_hats;

  double value(const lo::optimizer_point& u) {
    const double v = crit.value(u);
    u_vals.push_back(u(0));
    f_vals.push_back(v);
    x_hats.push_back(crit.inner_point());
    return v;
  }

  double value_gradient(const lo::optimizer_point& u, const lo::optimizer_vector& g) {
    const double v = crit.value_gradient(u, g);
    u_vals.push_back(u(0));
    f_vals.push_back(v);
    x_hats.push_back(crit.inner_point());
    return v;
  }

  double value_gradient_curvature(const lo::optimizer_point& u, const lo::optimizer_vector& g,
                                  lo::dense_curvature_matrix& H) {
    const double v = crit.value_gradient_curvature(u, g, H);
    u_vals.push_back(u(0));
    f_vals.push_back(v);
    x_hats.push_back(crit.inner_point());
    return v;
  }
};

struct cell_spec {
  const char* name;
  int n_series;
  int T;
  double kappa;
  double xi;
};

struct start_pair {
  double kappa0;
  double xi0;
};

struct cold_lower_record {
  std::size_t k;
  double u;
  double gap;
  double kappa_warm;
  double xi_warm;
  double kappa_cold;
  double xi_cold;
};

int run(int argc, char** argv) {
  const int R = argc > 1 ? std::max(1, std::atoi(argv[1])) : 30;

  const std::array<cell_spec, 4> cells = {{
      {"base", 6, 40, 0.6, 0.7},
      {"weak", 6, 40, 0.02, 0.7},
      {"long", 10, 100, 0.6, 0.7},
      {"none", 6, 40, 0.0, 0.7},
  }};

  const std::array<start_pair, 4> cold_starts = {{
      {0.05, 0.0},
      {0.05, 0.5},
      {0.2, 0.0},
      {0.2, 0.9},
  }};

  lo::newton_optimizer<> outer;
  outer.stop_rule.tolerance = 1e-10;

  lo::newton_optimizer<> newton;
  newton.stop_rule.tolerance = 1e-12;

  std::printf(
      "cell,seed,status,u_final,n_eval,n_cold_lower,n_warm_lower,max_gap,min_gap,"
      "kappa_warm_final,xi_warm_final\n");
  std::fflush(stdout);

  for (const auto& cell : cells) {
    const auto t_cell_start = std::chrono::steady_clock::now();
    int seeds_with_cold_lower = 0;
    int cell_evals = 0;
    int cell_cold_lower = 0;
    int cell_warm_lower = 0;
    double cell_max_gap = -std::numeric_limits<double>::infinity();
    bool cell_has_gap = false;
    std::map<lo::optimizer_status, int> non_success_counts;
    int non_success_total = 0;

    for (int seed = 1; seed <= R; ++seed) {
      std::vector<double> truth;
      const le::row_model_spec s =
          path_spec(cell.n_series, cell.T, cell.kappa, cell.xi, static_cast<std::uint64_t>(seed), &truth);
      const le::row_model m = le::build_row_model(s, 2, 16);
      const std::vector<le::penalty_term> pen = {engine_test::group_gaussian_prior(s, 0, 0, 1.0)};
      const std::vector<le::penalty_hyperparameter> hyper = {{engine_test::log_link()}};

      std::vector<double> x_start;
      try {
        x_start = le::row_model_start_value<engine_test::recursive_distribs>(m);
        x_start[4] = 0.05;
        x_start[5] = 0.5;
        for (std::size_t j = 6; j < x_start.size(); ++j) x_start[j] = 0.0;
      } catch (const std::exception&) {
        x_start = truth;
        for (std::size_t j = 6; j < x_start.size(); ++j) x_start[j] = 0.0;
      }

      le::laplace_marginal_criterion<engine_test::recursive_distribs> crit(m, pen, hyper, {}, {}, x_start, tight());
      recording_criterion rec{crit, {}, {}, {}};
      const auto outer_rep = lo::minimize(outer, rec, point({std::log(0.1)}));
      const lo::optimizer_status status = outer_rep.status;
      const double u_final =
          outer_rep.point.extent(0) > 0 ? outer_rep.point(0) : std::numeric_limits<double>::quiet_NaN();

      if (!lo::optimizer_succeeded(status)) {
        ++non_success_counts[status];
        ++non_success_total;
      }

      std::vector<double> seen_u;
      seen_u.reserve(rec.u_vals.size());
      int n_eval = 0;
      int n_cold_lower = 0;
      int n_warm_lower = 0;
      double max_gap = -std::numeric_limits<double>::infinity();
      double min_gap = std::numeric_limits<double>::infinity();
      bool has_gap = false;
      std::vector<cold_lower_record> cold_lower_events;

      for (std::size_t k = 0; k < rec.u_vals.size(); ++k) {
        if (!std::isfinite(rec.f_vals[k])) continue;
        const double u_k = rec.u_vals[k];
        bool duplicate = false;
        for (const double prev_u : seen_u) {
          if (std::abs(u_k - prev_u) <= 1e-14) {
            duplicate = true;
            break;
          }
        }
        if (duplicate) continue;
        seen_u.push_back(u_k);
        ++n_eval;

        const double tau = std::exp(u_k);
        le::row_model_objective<engine_test::recursive_distribs, lo::dense_curvature_matrix> obj(m, pen, {tau});

        double F_warm = std::numeric_limits<double>::quiet_NaN();
        double kappa_warm = rec.x_hats[k].size() > 4 ? rec.x_hats[k][4] : std::numeric_limits<double>::quiet_NaN();
        double xi_warm = rec.x_hats[k].size() > 5 ? rec.x_hats[k][5] : std::numeric_limits<double>::quiet_NaN();
        try {
          const auto warm_rep = le::fit_inner(obj, point(rec.x_hats[k]), newton);
          if (std::isfinite(warm_rep.optimizer.value)) {
            F_warm = warm_rep.optimizer.value;
            if (warm_rep.optimizer.point.extent(0) > 5) {
              kappa_warm = warm_rep.optimizer.point(4);
              xi_warm = warm_rep.optimizer.point(5);
            }
          }
        } catch (const std::exception&) {
        }

        bool any_cold = false;
        double F_cold_best = std::numeric_limits<double>::infinity();
        double kappa_cold_best = std::numeric_limits<double>::quiet_NaN();
        double xi_cold_best = std::numeric_limits<double>::quiet_NaN();
        for (const auto& sp : cold_starts) {
          std::vector<double> x0 = x_start;
          x0[4] = sp.kappa0;
          x0[5] = sp.xi0;
          try {
            const auto cold_rep = le::fit_inner(obj, point(x0), newton);
            if (lo::optimizer_succeeded(cold_rep.optimizer.status) && std::isfinite(cold_rep.optimizer.value)) {
              if (!any_cold || cold_rep.optimizer.value < F_cold_best) {
                any_cold = true;
                F_cold_best = cold_rep.optimizer.value;
                kappa_cold_best = cold_rep.optimizer.point(4);
                xi_cold_best = cold_rep.optimizer.point(5);
              }
            }
          } catch (const std::exception&) {
          }
        }

        const double gap_k =
            (any_cold && std::isfinite(F_warm)) ? (F_warm - F_cold_best) : std::numeric_limits<double>::quiet_NaN();
        if (std::isfinite(gap_k)) {
          if (!has_gap || gap_k > max_gap) max_gap = gap_k;
          if (!has_gap || gap_k < min_gap) min_gap = gap_k;
          has_gap = true;
          if (!cell_has_gap || gap_k > cell_max_gap) cell_max_gap = gap_k;
          cell_has_gap = true;
          if (gap_k > 1e-6) {
            ++n_cold_lower;
            cold_lower_events.push_back(
                {k, u_k, gap_k, kappa_warm, xi_warm, kappa_cold_best, xi_cold_best});
          } else if (gap_k < -1e-6) {
            ++n_warm_lower;
          }
        }
      }

      const double kappa_warm_final =
          (!rec.x_hats.empty() && rec.x_hats.back().size() > 4) ? rec.x_hats.back()[4]
                                                                : std::numeric_limits<double>::quiet_NaN();
      const double xi_warm_final =
          (!rec.x_hats.empty() && rec.x_hats.back().size() > 5) ? rec.x_hats.back()[5]
                                                                : std::numeric_limits<double>::quiet_NaN();
      const double out_max_gap = has_gap ? max_gap : std::numeric_limits<double>::quiet_NaN();
      const double out_min_gap = has_gap ? min_gap : std::numeric_limits<double>::quiet_NaN();

      std::printf("%s,%d,%s,%.9g,%d,%d,%d,%.9g,%.9g,%.9g,%.9g\n", cell.name, seed, status_name(status), u_final,
                  n_eval, n_cold_lower, n_warm_lower, out_max_gap, out_min_gap, kappa_warm_final, xi_warm_final);
      for (const auto& ev : cold_lower_events) {
        std::printf(
            "#! cell=%s seed=%d k=%zu u=%.9g gap=%.9g kappa_warm=%.9g xi_warm=%.9g kappa_cold=%.9g xi_cold=%.9g\n",
            cell.name, seed, ev.k, ev.u, ev.gap, ev.kappa_warm, ev.xi_warm, ev.kappa_cold, ev.xi_cold);
      }
      std::fflush(stdout);

      if (n_cold_lower > 0) ++seeds_with_cold_lower;
      cell_evals += n_eval;
      cell_cold_lower += n_cold_lower;
      cell_warm_lower += n_warm_lower;
    }

    const double cell_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_cell_start).count();
    const double out_cell_max_gap = cell_has_gap ? cell_max_gap : std::numeric_limits<double>::quiet_NaN();
    std::printf("# cell=%s seeds=%d seeds_cold_lower=%d evals=%d cold_lower=%d warm_lower=%d max_gap=%.9g non_success=%d",
                cell.name, R, seeds_with_cold_lower, cell_evals, cell_cold_lower, cell_warm_lower, out_cell_max_gap,
                non_success_total);
    if (!non_success_counts.empty()) {
      std::printf("(");
      bool first = true;
      for (const auto& kv : non_success_counts) {
        if (!first) std::printf(",");
        first = false;
        std::printf("%s:%d", status_name(kv.first), kv.second);
      }
      std::printf(")");
    }
    std::printf(" seconds=%.3f\n", cell_seconds);
    std::fflush(stdout);
  }

  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  Kokkos::initialize(argc, argv);
  int rc = 0;
  try {
    rc = run(argc, argv);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "engine_recursion_path: %s\n", e.what());
    rc = 1;
  }
  Kokkos::finalize();
  return rc;
}
