// Benchmark of the search for common break-points (include/laplace/engine/common_break_points.hpp):
//
//   engine_common_break_points shares [samples]
//   engine_common_break_points times
//
// `shares` compares the places found by find_common_break_points() against random admissible starts at
// the same hyperparameters across simulated Gaussian and Poisson models with slope and jump changes,
// random group effects, a smooth term, a lasso penalty, and a slope change in the log standard deviation.
// `times` measures the median wall time of find_common_break_points(), the median wall time of a single
// fit_marginal() at the given places, the search counts, and the share of time spent in problem.build.

#define LAPLACE_TEST_NO_EXTERN_INSTANCES
#include "../tests/engine/common_break_point_models.hpp"

#include <laplace/basis/bspline.hpp>
#include <laplace/distrib/laplace1.hpp>

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace ld = laplace::distrib;
namespace le = laplace::engine;
namespace lo = laplace::optimizers;

using common_bp_test::bp_distribs;
using common_bp_test::built_problem;
using common_bp_test::kGauss;
using common_bp_test::kPoisson;

constexpr int kGroups = 15;
constexpr double kLowestTol = 0.025;
constexpr int kRandomStarts = 6;

int draw_poisson_small(engine_test::rng& gen, double mean) {
  const double limit = std::exp(-mean);
  int k = 0;
  double prod = 1.0;
  do {
    ++k;
    prod *= gen.unif();
  } while (prod > limit);
  return k - 1;
}

double draw_poisson(engine_test::rng& gen, double mean) {
  if (mean < 30.0) return static_cast<double>(draw_poisson_small(gen, mean));
  const int parts = static_cast<int>(std::ceil(mean / 30.0));
  const double sub = mean / static_cast<double>(parts);
  int sum = 0;
  for (int p = 0; p < parts; ++p) sum += draw_poisson_small(gen, sub);
  return static_cast<double>(sum);
}

std::vector<double> true_places_for(int K) {
  if (K == 1) return {6.0};
  if (K == 2) return {3.3, 6.7};
  if (K == 3) return {2.5, 5.0, 7.5};
  throw std::invalid_argument("unsupported K");
}

double eval_change(double z, le::break_point_kind kind, const std::vector<double>& places, double size) {
  static constexpr double kCoeffs[3] = {-1.0, 1.2, -1.0};
  double s = 0.0;
  for (std::size_t k = 0; k < places.size(); ++k) {
    const double h = (kind == le::break_point_kind::slope) ? std::max(0.0, z - places[k]) : (z > places[k] ? 1.0 : 0.0);
    s += (kCoeffs[k] * size) * h;
  }
  return s;
}

std::vector<double> sorted_unique(std::vector<double> z) {
  std::sort(z.begin(), z.end());
  z.erase(std::unique(z.begin(), z.end()), z.end());
  return z;
}

bool admissible_places(const std::vector<double>& z_vals, const std::vector<double>& places, int least_values) {
  const int K = static_cast<int>(places.size());
  const int V = static_cast<int>(z_vals.size());
  int prev_n = 0;
  for (int k = 0; k < K; ++k) {
    if (!std::isfinite(places[static_cast<std::size_t>(k)])) return false;
    if (k > 0 && !(places[static_cast<std::size_t>(k)] > places[static_cast<std::size_t>(k - 1)])) return false;
    const int nk = static_cast<int>(
        std::upper_bound(z_vals.begin(), z_vals.end(), places[static_cast<std::size_t>(k)]) - z_vals.begin());
    if (k == 0) {
      if (nk < least_values) return false;
    } else {
      if (nk - prev_n < least_values) return false;
    }
    prev_n = nk;
  }
  return (V - prev_n) >= least_values;
}

std::vector<double> draw_admissible_places(engine_test::rng& gen, const std::vector<double>& z_vals, int K,
                                           int least_values) {
  const double lo = z_vals.front();
  const double hi = z_vals.back();
  std::vector<double> p(static_cast<std::size_t>(K));
  for (;;) {
    for (int k = 0; k < K; ++k) p[static_cast<std::size_t>(k)] = lo + (hi - lo) * gen.unif();
    std::sort(p.begin(), p.end());
    if (admissible_places(z_vals, p, least_values)) return p;
  }
}

bool all_finite(const std::vector<double>& v) {
  for (double x : v)
    if (!std::isfinite(x)) return false;
  return true;
}

double median_of(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  const std::size_t n = v.size();
  if (n % 2 == 1) return v[n / 2];
  return 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

enum class model_variant { standard, smooth, lasso, log_sd };

struct share_case_spec {
  const char* name;
  model_variant variant;
  bool gaussian;
  le::break_point_kind kind;
  int K;
  int n;
  double size;
  int default_samples;
};

// Builds one sample of the standard grouped marginal model:
// coordinates b0, b1 (z), b2 (v), then for every place its effect and (for a slope) g,
// then log standard deviation (Gaussian), then the 15 group effects.
built_problem build_standard_sample(engine_test::rng& gen, bool gaussian, le::break_point_kind kind, int K, int n,
                                    double size) {
  const std::vector<double> places = true_places_for(K);
  std::vector<double> z(static_cast<std::size_t>(n));
  std::vector<double> v(static_cast<std::size_t>(n));
  std::vector<double> y(static_cast<std::size_t>(n));
  std::vector<int> group(static_cast<std::size_t>(n));
  std::vector<double> u(static_cast<std::size_t>(kGroups));
  for (int g = 0; g < kGroups; ++g) u[static_cast<std::size_t>(g)] = 0.5 * gen.norm();

  for (int i = 0; i < n; ++i) {
    const std::size_t idx = static_cast<std::size_t>(i);
    z[idx] = 10.0 * gen.unif();
    v[idx] = gen.norm();
    group[idx] = i % kGroups;
    const double ch = eval_change(z[idx], kind, places, size);
    if (gaussian) {
      const double eta = 1.0 + 0.2 * z[idx] + 0.3 * v[idx] + ch + u[static_cast<std::size_t>(group[idx])];
      y[idx] = eta + gen.norm();
    } else {
      const double eta = 0.8 + 0.1 * z[idx] + 0.3 * v[idx] + 0.5 * ch + u[static_cast<std::size_t>(group[idx])];
      y[idx] = draw_poisson(gen, std::exp(std::min(eta, 6.0)));
    }
  }

  const std::vector<double> one(static_cast<std::size_t>(n), 1.0);
  built_problem bp;
  le::row_model_spec& spec = bp.problem.spec;
  spec.n_predictors = gaussian ? 2 : 1;
  spec.distrib = gaussian ? kGauss : kPoisson;
  spec.y = y;

  int next_coord = 0;
  const int b0 = next_coord++;
  const int b1 = next_coord++;
  const int b2 = next_coord++;
  spec.design.push_back(le::design_column(0, one, b0));
  spec.design.push_back(le::design_column(0, z, b1));
  spec.design.push_back(le::design_column(0, v, b2));

  le::common_break_point_term term;
  term.kind = kind;
  term.z = z;
  term.change.resize(static_cast<std::size_t>(K));

  for (int k = 0; k < K; ++k) {
    auto& ch = term.change[static_cast<std::size_t>(k)];
    if (kind == le::break_point_kind::slope) {
      const int dc = next_coord++;
      const int gc = next_coord++;
      bp.effect_coords.push_back(dc);
      bp.working_coords.push_back(gc);
      ch.slope_entries = {static_cast<int>(spec.design.size())};
      spec.design.push_back(le::design_column(0, one, dc));
      ch.working_entry = static_cast<int>(spec.design.size());
      spec.design.push_back(le::design_column(0, one, gc));
    } else {
      const int jc = next_coord++;
      bp.effect_coords.push_back(jc);
      ch.jump_entries = {static_cast<int>(spec.design.size())};
      spec.design.push_back(le::design_column(0, one, jc));
      ch.working_entry = -1;
    }
  }

  if (gaussian) {
    bp.log_sd_coord = next_coord++;
    spec.design.push_back(le::design_column(1, one, bp.log_sd_coord));
    spec.nodes = {engine_test::link_node(1)};
    spec.param_value = {0, 2};
  } else {
    spec.nodes = {engine_test::link_node(0)};
    spec.param_value = {1};
  }

  spec.n_global = next_coord;
  spec.group = group;
  spec.n_groups = kGroups;
  spec.group_width = 1;
  spec.design.push_back(le::design_group_effect(spec, 0, one, 0));

  const int N = spec.n_global + kGroups;
  bp.problem.start.assign(static_cast<std::size_t>(N), 0.0);
  double mean_y = 0.0;
  for (double yi : y) mean_y += yi;
  mean_y /= static_cast<double>(n);
  bp.problem.start[0] = gaussian ? mean_y : std::log(std::max(mean_y, 0.1));
  if (gaussian) bp.problem.start[static_cast<std::size_t>(bp.log_sd_coord)] = std::log(0.5);

  bp.problem.terms.push_back(std::move(term));
  bp.problem.build = [n_param = gaussian ? 2 : 1](const le::row_model_spec& s) {
    return le::build_row_model(s, n_param);
  };
  bp.problem.penalties.push_back(engine_test::group_gaussian_prior(spec, 0, 0, 1.0));
  bp.problem.hyperparameters.push_back(le::penalty_hyperparameter{engine_test::log_link()});
  bp.problem.hyperparameter_start = {std::log(0.5)};
  bp.problem.marginal = true;

  if (kind == le::break_point_kind::slope) {
    if (gaussian) bp.problem.on_criterion = {bp.log_sd_coord};
  } else {
    bp.problem.on_criterion = {b0, b1, b2};
    for (int c : bp.effect_coords) bp.problem.on_criterion.push_back(c);
    if (gaussian) bp.problem.on_criterion.push_back(bp.log_sd_coord);
  }

  return bp;
}

// Slope K = 1, n = 100 without groups, marginal = false, with a cubic B-spline smooth of v.
built_problem build_smooth_sample(engine_test::rng& gen, int n) {
  const std::vector<double> places = true_places_for(1);
  std::vector<double> z(static_cast<std::size_t>(n));
  std::vector<double> v(static_cast<std::size_t>(n));
  std::vector<double> y(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i) {
    const std::size_t idx = static_cast<std::size_t>(i);
    z[idx] = 10.0 * gen.unif();
    v[idx] = gen.norm();
    const double ch = eval_change(z[idx], le::break_point_kind::slope, places, 1.0);
    y[idx] = 1.0 + 0.2 * z[idx] + std::sin(v[idx]) + ch + gen.norm();
  }

  double lo = *std::min_element(v.begin(), v.end());
  double hi = *std::max_element(v.begin(), v.end());
  const double pad = (hi - lo) * 0.001 + 1e-12;
  lo -= pad;
  hi += pad;
  const auto owner = laplace::basis::bspline_basis_owner::uniform_clamped(lo, hi, 6, 3);
  const auto basis = owner.host();
  std::vector<double> S0(25, 0.0);
  const double gx[3] = {-std::sqrt(0.6), 0.0, std::sqrt(0.6)};
  const double gw[3] = {5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0};
  for (int seg = 0; seg < 3; ++seg) {
    const double a = lo + (hi - lo) * seg / 3.0;
    const double b = lo + (hi - lo) * (seg + 1) / 3.0;
    for (int q = 0; q < 3; ++q) {
      const double xx = 0.5 * (a + b) + 0.5 * (b - a) * gx[q];
      const double wt = 0.5 * (b - a) * gw[q];
      double row[4];
      const int first = basis.row_d2(xx, row);
      for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
          if (first + i < 5 && first + j < 5) S0[(first + i) + 5 * (first + j)] += wt * row[i] * row[j];
    }
  }

  // Coordinates: 0 b0, 1 b1 (z), 2..6 smooth(v), 7 delta, 8 g, 9 log_sd.
  const std::vector<double> one(static_cast<std::size_t>(n), 1.0);
  built_problem bp;
  le::row_model_spec& spec = bp.problem.spec;
  spec.n_predictors = 2;
  spec.distrib = kGauss;
  spec.y = y;
  spec.n_global = 10;
  spec.design = {
      le::design_column(0, one, 0),
      le::design_column(0, z, 1),
      le::design_basis(0, basis, v, 2, {5}),
      le::design_column(0, one, 7),
      le::design_column(0, one, 8),
      le::design_column(1, one, 9),
  };
  spec.nodes = {engine_test::link_node(1)};
  spec.param_value = {0, 2};

  bp.effect_coords = {7};
  bp.working_coords = {8};
  bp.log_sd_coord = 9;

  le::common_break_point_term term;
  term.kind = le::break_point_kind::slope;
  term.z = z;
  term.change = {{{3}, {}, 4}};
  bp.problem.terms = {std::move(term)};
  bp.problem.penalties = {engine_test::smooth_prior(2, 5, S0, -1, 0.0)};
  bp.problem.start.assign(10, 0.0);
  double mean_y = 0.0;
  for (double yi : y) mean_y += yi;
  bp.problem.start[0] = mean_y / static_cast<double>(n);
  bp.problem.start[9] = std::log(0.5);
  bp.problem.build = [](const le::row_model_spec& s) { return le::build_row_model(s, 2); };
  bp.problem.marginal = false;
  return bp;
}

// Slope K = 1, n = 100 without groups, marginal = false, with a lasso penalty on 4 standard normal columns.
built_problem build_lasso_sample(engine_test::rng& gen, int n) {
  const std::vector<double> places = true_places_for(1);
  std::vector<double> z(static_cast<std::size_t>(n));
  std::vector<double> v(static_cast<std::size_t>(n));
  std::vector<std::vector<double>> x(4, std::vector<double>(static_cast<std::size_t>(n)));
  std::vector<double> y(static_cast<std::size_t>(n));
  static constexpr double kLassoBeta[4] = {0.6, 0.0, 0.0, -0.4};
  for (int i = 0; i < n; ++i) {
    const std::size_t idx = static_cast<std::size_t>(i);
    z[idx] = 10.0 * gen.unif();
    v[idx] = gen.norm();
    double lx = 0.0;
    for (int j = 0; j < 4; ++j) {
      x[static_cast<std::size_t>(j)][idx] = gen.norm();
      lx += kLassoBeta[j] * x[static_cast<std::size_t>(j)][idx];
    }
    const double ch = eval_change(z[idx], le::break_point_kind::slope, places, 1.0);
    y[idx] = 1.0 + 0.2 * z[idx] + 0.3 * v[idx] + lx + ch + gen.norm();
  }

  // Coordinates: 0 b0, 1 b1 (z), 2 b2 (v), 3..6 lasso columns, 7 delta, 8 g, 9 log_sd.
  const std::vector<double> one(static_cast<std::size_t>(n), 1.0);
  built_problem bp;
  le::row_model_spec& spec = bp.problem.spec;
  spec.n_predictors = 2;
  spec.distrib = kGauss;
  spec.y = y;
  spec.n_global = 10;
  spec.design = {
      le::design_column(0, one, 0),
      le::design_column(0, z, 1),
      le::design_column(0, v, 2),
      le::design_column(0, x[0], 3),
      le::design_column(0, x[1], 4),
      le::design_column(0, x[2], 5),
      le::design_column(0, x[3], 6),
      le::design_column(0, one, 7),
      le::design_column(0, one, 8),
      le::design_column(1, one, 9),
  };
  spec.nodes = {engine_test::link_node(1)};
  spec.param_value = {0, 2};

  bp.effect_coords = {7};
  bp.working_coords = {8};
  bp.log_sd_coord = 9;

  le::common_break_point_term term;
  term.kind = le::break_point_kind::slope;
  term.z = z;
  term.change = {{{7}, {}, 8}};
  bp.problem.terms = {std::move(term)};
  bp.problem.penalties = {engine_test::univariate_prior(ld::laplace1_distrib{}, 3, 4, 1, {-1}, {0.2})};
  bp.problem.start.assign(10, 0.0);
  double mean_y = 0.0;
  for (double yi : y) mean_y += yi;
  bp.problem.start[0] = mean_y / static_cast<double>(n);
  bp.problem.start[9] = std::log(0.5);
  bp.problem.build = [](const le::row_model_spec& s) { return le::build_row_model(s, 2); };
  bp.problem.marginal = false;
  return bp;
}

// Slope K = 1, n = 100 without groups, marginal = false, with the slope change in the log standard deviation.
built_problem build_log_sd_sample(engine_test::rng& gen, int n) {
  std::vector<double> z(static_cast<std::size_t>(n));
  std::vector<double> v(static_cast<std::size_t>(n));
  std::vector<double> y(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i) {
    const std::size_t idx = static_cast<std::size_t>(i);
    z[idx] = 10.0 * gen.unif();
    v[idx] = gen.norm();
    const double mu = 1.0 + 0.5 * v[idx];
    const double log_sd = -0.5 + 0.05 * z[idx] + 0.35 * std::max(0.0, z[idx] - 6.0);
    y[idx] = mu + std::exp(log_sd) * gen.norm();
  }

  // Coordinates: 0 b0, 1 b1 (v) in predictor 0; 2 c0, 3 c1 (z), 4 delta, 5 g in predictor 1.
  const std::vector<double> one(static_cast<std::size_t>(n), 1.0);
  built_problem bp;
  le::row_model_spec& spec = bp.problem.spec;
  spec.n_predictors = 2;
  spec.distrib = kGauss;
  spec.y = y;
  spec.n_global = 6;
  spec.design = {
      le::design_column(0, one, 0),
      le::design_column(0, v, 1),
      le::design_column(1, one, 2),
      le::design_column(1, z, 3),
      le::design_column(1, one, 4),
      le::design_column(1, one, 5),
  };
  spec.nodes = {engine_test::link_node(1)};
  spec.param_value = {0, 2};

  bp.effect_coords = {4};
  bp.working_coords = {5};
  bp.log_sd_coord = -1;

  le::common_break_point_term term;
  term.kind = le::break_point_kind::slope;
  term.z = z;
  term.change = {{{4}, {}, 5}};
  bp.problem.terms = {std::move(term)};
  bp.problem.start.assign(6, 0.0);
  double mean_y = 0.0;
  for (double yi : y) mean_y += yi;
  bp.problem.start[0] = mean_y / static_cast<double>(n);
  bp.problem.start[2] = -0.5;
  bp.problem.build = [](const le::row_model_spec& s) { return le::build_row_model(s, 2); };
  bp.problem.marginal = false;
  return bp;
}

built_problem build_case_sample(engine_test::rng& gen, const share_case_spec& cs) {
  switch (cs.variant) {
    case model_variant::standard: return build_standard_sample(gen, cs.gaussian, cs.kind, cs.K, cs.n, cs.size);
    case model_variant::smooth: return build_smooth_sample(gen, cs.n);
    case model_variant::lasso: return build_lasso_sample(gen, cs.n);
    case model_variant::log_sd: return build_log_sd_sample(gen, cs.n);
  }
  throw std::invalid_argument("unknown model variant");
}

int run_shares(int override_samples) {
  const std::vector<share_case_spec> cases = {
      {"slope_gauss_k1_n100_s1", model_variant::standard, true, le::break_point_kind::slope, 1, 100, 1.0, 100},
      {"slope_gauss_k1_n100_s04", model_variant::standard, true, le::break_point_kind::slope, 1, 100, 0.4, 100},
      {"slope_poiss_k1_n100", model_variant::standard, false, le::break_point_kind::slope, 1, 100, 1.0, 100},
      {"slope_gauss_k2_n100", model_variant::standard, true, le::break_point_kind::slope, 2, 100, 1.0, 50},
      {"slope_poiss_k2_n100", model_variant::standard, false, le::break_point_kind::slope, 2, 100, 1.0, 50},
      {"slope_gauss_k3_n200", model_variant::standard, true, le::break_point_kind::slope, 3, 200, 1.0, 20},
      {"jump_gauss_k1_n100", model_variant::standard, true, le::break_point_kind::jump, 1, 100, 1.0, 100},
      {"jump_poiss_k1_n100", model_variant::standard, false, le::break_point_kind::jump, 1, 100, 1.0, 100},
      {"jump_gauss_k2_n100", model_variant::standard, true, le::break_point_kind::jump, 2, 100, 1.0, 50},
      {"jump_poiss_k2_n100", model_variant::standard, false, le::break_point_kind::jump, 2, 100, 1.0, 50},
      {"slope_gauss_k1_smooth", model_variant::smooth, true, le::break_point_kind::slope, 1, 100, 1.0, 100},
      {"slope_gauss_k1_lasso", model_variant::lasso, true, le::break_point_kind::slope, 1, 100, 1.0, 100},
      {"slope_gauss_k1_logsd", model_variant::log_sd, true, le::break_point_kind::slope, 1, 100, 1.0, 100},
  };

  std::printf("%-24s %7s %9s %10s %5s %5s %5s %5s %5s %7s %7s %8s %8s %7s %9s\n", "case", "samples", "at_lowest",
              "max_excess", "conv", "limit", "noloc", "unset", "fail", "on_z", "rounds", "fits", "critfit", "scans",
              "ms");
  std::fflush(stdout);

  const le::common_break_point_options<bp_distribs> opt;
  le::common_break_point_options<bp_distribs> opt_no_trial = opt;
  opt_no_trial.trial = false;

  for (const auto& cs : cases) {
    engine_test::rng gen(77);
    const int samples = override_samples > 0 ? override_samples : cs.default_samples;

    int n_at_lowest = 0;
    double max_excess = 0.0;
    int st_conv = 0, st_limit = 0, st_noloc = 0, st_unset = 0, st_fail = 0;
    long n_on_z = 0;
    long total_places = 0;
    double sum_rounds = 0.0;
    double sum_fits = 0.0;
    double sum_crit_fits = 0.0;
    double sum_scans = 0.0;
    double sum_ms = 0.0;

    for (int s = 0; s < samples; ++s) {
      built_problem bp = build_case_sample(gen, cs);

      const auto t0 = std::chrono::steady_clock::now();
      const le::common_break_points r = le::find_common_break_points<bp_distribs>(bp.problem, opt);
      sum_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

      switch (r.status) {
        case le::common_break_point_status::converged: ++st_conv; break;
        case le::common_break_point_status::at_limit: ++st_limit; break;
        case le::common_break_point_status::not_located: ++st_noloc; break;
        case le::common_break_point_status::not_settled: ++st_unset; break;
        case le::common_break_point_status::fit_failed: ++st_fail; break;
      }

      for (std::size_t t = 0; t < r.on_value.size(); ++t) {
        for (char flag : r.on_value[t]) {
          if (flag) ++n_on_z;
          ++total_places;
        }
      }

      sum_rounds += static_cast<double>(r.rounds);
      sum_fits += static_cast<double>(r.fits);
      sum_crit_fits += static_cast<double>(r.criterion_fits);
      sum_scans += static_cast<double>(r.scans);

      const std::vector<double> z_vals = sorted_unique(bp.problem.terms[0].z);
      if (!all_finite(r.x) || !all_finite(r.hyperparameter) || r.place.empty() ||
          !admissible_places(z_vals, r.place[0], opt.places.least_values)) {
        continue;
      }

      le::common_break_point_problem cmp = bp.problem;
      cmp.marginal = false;
      cmp.on_criterion.clear();
      cmp.hyperparameter_start = r.hyperparameter;
      if (bp.problem.marginal && cs.gaussian && bp.log_sd_coord >= 0) cmp.fixed.push_back(bp.log_sd_coord);
      cmp.start = r.x;

      le::common_break_point_problem cmp_r = cmp;
      cmp_r.terms[0].start = r.place[0];
      const le::common_break_points res_r = le::find_common_break_points<bp_distribs>(cmp_r, opt_no_trial);
      const double F_r = res_r.objective;

      double F_0 = std::numeric_limits<double>::infinity();
      for (int trial = 0; trial < kRandomStarts; ++trial) {
        le::common_break_point_problem cmp_0 = cmp;
        cmp_0.terms[0].start = draw_admissible_places(gen, z_vals, cs.K, opt.places.least_values);
        for (int c : bp.effect_coords) cmp_0.start[static_cast<std::size_t>(c)] = 0.0;
        for (int c : bp.working_coords) cmp_0.start[static_cast<std::size_t>(c)] = 0.0;
        const le::common_break_points res_0 = le::find_common_break_points<bp_distribs>(cmp_0, opt);
        if (std::isfinite(res_0.objective) && res_0.objective < F_0) F_0 = res_0.objective;
      }

      if (std::isfinite(F_r)) {
        const double F_min = std::min(F_r, F_0);
        if (F_r < F_min + kLowestTol) ++n_at_lowest;
        const double excess = 2.0 * (F_r - F_min);
        if (excess > max_excess) max_excess = excess;
      }
    }

    const double inv_s = 1.0 / static_cast<double>(samples);
    const double on_z_share = total_places > 0 ? static_cast<double>(n_on_z) / static_cast<double>(total_places) : 0.0;
    std::printf("%-24s %7d %9d %10.4f %5d %5d %5d %5d %5d %7.3f %7.2f %8.2f %8.2f %7.2f %9.2f\n", cs.name, samples,
                n_at_lowest, max_excess, st_conv, st_limit, st_noloc, st_unset, st_fail, on_z_share,
                sum_rounds * inv_s, sum_fits * inv_s, sum_crit_fits * inv_s, sum_scans * inv_s, sum_ms * inv_s);
    std::fflush(stdout);
  }
  return 0;
}

int run_times() {
  struct time_case_spec {
    const char* name;
    bool gaussian;
    int K;
    int n;
    int reps;
  };

  const std::vector<time_case_spec> cases = {
      {"slope_gauss_k1_n100", true, 1, 100, 5},
      {"slope_gauss_k1_n1000", true, 1, 1000, 5},
      {"slope_gauss_k1_n10000", true, 1, 10000, 3},
      {"slope_poiss_k1_n100", false, 1, 100, 5},
      {"slope_poiss_k1_n1000", false, 1, 1000, 5},
      {"slope_poiss_k1_n10000", false, 1, 10000, 3},
      {"slope_gauss_k2_n100", true, 2, 100, 5},
      {"slope_gauss_k2_n1000", true, 2, 1000, 5},
      {"slope_gauss_k2_n10000", true, 2, 10000, 3},
      {"slope_poiss_k2_n100", false, 2, 100, 5},
      {"slope_poiss_k2_n1000", false, 2, 1000, 5},
      {"slope_poiss_k2_n10000", false, 2, 10000, 3},
  };

  std::printf("%-24s %4s %10s %11s %6s %6s %8s %6s %11s\n", "case", "reps", "search_ms", "marginal_ms", "rounds",
              "fits", "critfit", "scans", "build_share");
  std::fflush(stdout);

  const le::common_break_point_options<bp_distribs> opt;

  for (const auto& cs : cases) {
    engine_test::rng gen(77);
    built_problem bp = build_standard_sample(gen, cs.gaussian, le::break_point_kind::slope, cs.K, cs.n, 1.0);
    auto base_build = bp.problem.build;

    double build_ms = 0.0;
    bp.problem.build = [base_build, &build_ms](const le::row_model_spec& s) {
      const auto t0 = std::chrono::steady_clock::now();
      le::row_model m = base_build(s);
      build_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      return m;
    };

    std::vector<double> search_ms(static_cast<std::size_t>(cs.reps));
    std::vector<double> build_share(static_cast<std::size_t>(cs.reps));
    le::common_break_points last_r;

    for (int rep = 0; rep < cs.reps; ++rep) {
      build_ms = 0.0;
      const auto t0 = std::chrono::steady_clock::now();
      last_r = le::find_common_break_points<bp_distribs>(bp.problem, opt);
      const double elapsed = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      search_ms[static_cast<std::size_t>(rep)] = elapsed;
      build_share[static_cast<std::size_t>(rep)] = elapsed > 0.0 ? build_ms / elapsed : 0.0;
    }

    // One fit_marginal() of the same model with the places given; criterion built outside the timing.
    const std::vector<double> places = true_places_for(cs.K);
    const std::vector<double> zero_shares(static_cast<std::size_t>(cs.K), 0.0);
    const le::row_model_spec fixed_spec =
        le::with_break_point_columns(bp.problem, {places}, {zero_shares}, bp.problem.start);
    const le::row_model fixed_model = base_build(fixed_spec);

    const int n_hyp = static_cast<int>(bp.problem.hyperparameters.size());
    const int n_out = n_hyp + static_cast<int>(bp.problem.on_criterion.size());
    lo::optimizer_vector u0("engine_common_bp::u0", static_cast<std::size_t>(n_out));
    for (int a = 0; a < n_hyp; ++a) u0(a) = bp.problem.hyperparameter_start[static_cast<std::size_t>(a)];
    for (std::size_t i = 0; i < bp.problem.on_criterion.size(); ++i)
      u0(n_hyp + static_cast<int>(i)) = bp.problem.start[static_cast<std::size_t>(bp.problem.on_criterion[i])];

    std::vector<double> marginal_ms(static_cast<std::size_t>(cs.reps));
    for (int rep = 0; rep < cs.reps; ++rep) {
      le::laplace_marginal_criterion<bp_distribs> crit(fixed_model, bp.problem.penalties, bp.problem.hyperparameters,
                                                       bp.problem.on_criterion, bp.working_coords, bp.problem.start,
                                                       opt.inner);
      const auto t0 = std::chrono::steady_clock::now();
      (void)le::fit_marginal(crit, lo::optimizer_point(u0), opt.outer);
      marginal_ms[static_cast<std::size_t>(rep)] =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

    std::printf("%-24s %4d %10.2f %11.2f %6d %6ld %8ld %6ld %11.4f\n", cs.name, cs.reps, median_of(search_ms),
                median_of(marginal_ms), last_r.rounds, last_r.fits, last_r.criterion_fits, last_r.scans,
                median_of(build_share));
    std::fflush(stdout);
  }
  return 0;
}

int run(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: engine_common_break_points shares [samples] | times\n");
    return 1;
  }
  const std::string mode = argv[1];
  if (mode == "shares") {
    int override_samples = 0;
    if (argc > 2) {
      override_samples = std::atoi(argv[2]);
      if (override_samples <= 0) {
        std::fprintf(stderr, "samples must be a positive integer\n");
        return 1;
      }
    }
    return run_shares(override_samples);
  }
  if (mode == "times") return run_times();
  std::fprintf(stderr, "usage: engine_common_break_points shares [samples] | times\n");
  return 1;
}

}  // namespace

int main(int argc, char** argv) {
  Kokkos::initialize(argc, argv);
  int rc = 0;
  try {
    rc = run(argc, argv);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    rc = 1;
  }
  Kokkos::finalize();
  return rc;
}
