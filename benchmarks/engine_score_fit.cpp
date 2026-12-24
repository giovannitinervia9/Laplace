// Time of whole fits with random effects whose laws are not Gaussian (normal_score_penalty): the marginal
// criterion (REML) of a Poisson model with logarithmic link, an intercept and two effects per group, a gamma one
// with mean 1 and a Gaussian slope with mean 0, correlated through their normal scores. The hyperparameters (the
// dispersion of the gamma, the standard deviation of the slope, the correlation) are common to the groups ("common")
// or the first two depend on a factor of the group with two levels ("factor"). "gaussian": two correlated
// Gaussian effects, a penalty that keeps nothing. Best of the repetitions, in seconds: the fit, its inner fits,
// the derivatives of the penalties in the criterion.
//
//   engine_score_fit [groups = 1000] [repetitions = 3] [only the models whose name contains this] [--kokkos-num-threads=k]
#include <laplace/bijector/scalar.hpp>
#include <laplace/distrib/gamma1.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/mvgaussian1.hpp>
#include <laplace/distrib/poisson.hpp>
#include <laplace/engine/marginal_criterion.hpp>
#include <laplace/engine/penalty_design.hpp>
#include <laplace/pdmat/ar1.hpp>
#include <laplace/pdmat/unit_diagonal_scaled.hpp>
#include <laplace/penalty/distrib_penalty.hpp>
#include <laplace/penalty/normal_score_penalty.hpp>

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

namespace le = laplace::engine;
namespace ld = laplace::distrib;
namespace lp = laplace::pdmat;
namespace lb = laplace::bijector;
namespace lo = laplace::optimizers;

int n_groups = 1000, n_rep = 3;
std::string only;

void time_fit(const std::string& law, int rows) {
  const std::string name = law + "_" + std::to_string(rows);
  if (name.find(only) == std::string::npos) return;
  const int G = n_groups, n = G * rows;
  std::mt19937_64 rng(2026122403ULL);
  std::normal_distribution<double> nd(0.0, 1.0);
  std::uniform_real_distribution<double> ud(-1.0, 1.0);
  std::gamma_distribution<double> gd(4.0, 0.25);  // mean 1, variance 0.25
  le::row_model_spec s;
  s.n_predictors = 1;
  s.distrib = 0;
  s.n_global = 1;
  s.n_groups = G;
  s.group_width = 2;
  std::vector<double> x(n);
  const std::vector<double> one(n, 1.0);
  for (int g = 0; g < G; ++g) {
    const double b1 = law == "gaussian" ? 0.5 * nd(rng) : gd(rng);
    const double b2 = 0.3 * nd(rng);
    for (int r = 0; r < rows; ++r) {
      const int i = g * rows + r;
      s.group.push_back(g);
      x[i] = ud(rng);
      s.y.push_back(std::poisson_distribution<int>(std::exp(0.5 + b1 + b2 * x[i]))(rng));
    }
  }
  s.design = {le::design_column(0, one, 0), le::design_group_effect(s, 0, one, 0), le::design_group_effect(s, 0, x, 1)};
  le::pointwise_node link;
  link.kind = le::pointwise_node_kind::link;
  link.input[0] = 0;
  const lb::scalar_bijector log_map{lb::scalar_bijector_map::log};
  link.link = log_map;
  s.nodes = {link};
  s.param_value = {1};
  const le::row_model m = le::build_row_model(s, 1);
  std::vector<std::vector<int>> reps;
  for (int g = 0; g < G; ++g) reps.push_back({1 + 2 * g, 2 + 2 * g});

  std::vector<le::penalty_term> pen;
  std::vector<le::penalty_hyperparameter> hyper;
  std::vector<double> u0;
  const double dispersion = std::log(0.4), sd = std::log(0.4);
  if (law == "gaussian") {
    using scaled = lp::unit_diagonal_scaled_pdmat<lp::ar1_pdmat>;
    using prior = ld::mvgaussian1_distrib<scaled>;
    // sd of the two effects (on the structure's own logarithmic scale), correlation
    pen = {le::make_penalty_term(laplace::penalty::distrib_penalty<prior>{prior(scaled(lp::ar1_pdmat(2)))}, reps, {0, 1, 2})};
    hyper = {{}, {}, {}};
    u0 = {sd, sd, 0.0};
  } else {
    using coupling = ld::mvgaussian1_distrib<lp::ar1_pdmat>;
    const laplace::penalty::normal_score_penalty<coupling, ld::gamma1_distrib, ld::gaussian1_distrib> p(
        coupling(lp::ar1_pdmat(2)), ld::gamma1_distrib{}, ld::gaussian1_distrib{});
    if (law == "common") {
      pen = {le::make_penalty_term(p, reps, {-1, 0, -1, 1, 2}, {1.0, 0.0, 0.0, 0.0, 0.0})};
      hyper = {{log_map}, {log_map}, {}};
      u0 = {dispersion, sd, 0.0};
    } else {
      std::vector<double> ones(G, 1.0), rows2;
      for (int g = 0; g < G; ++g) rows2.push_back(1.0), rows2.push_back(g % 2);
      std::vector<le::hyperparameter_design> d(5);
      d[0].value = 1.0;
      d[1] = {log_map, {0, 1}, rows2};
      d[2].value = 0.0;
      d[3] = {log_map, {2, 3}, rows2};
      d[4] = {lb::scalar_bijector{}, {4}, ones};
      pen = le::make_design_penalty_terms(p, reps, d);
      hyper.resize(5);
      u0 = {dispersion, 0.0, sd, 0.0, 0.0};
    }
  }
  std::vector<double> x0(static_cast<std::size_t>(m.n_coordinates()), 0.0);
  x0[0] = 0.5;
  if (law != "gaussian")
    for (int g = 0; g < G; ++g) x0[1 + 2 * g] = 0.9;

  double best = 1e300, inner = 0.0, penalties = 0.0;
  le::marginal_fit_report r;
  for (int rep = 0; rep < n_rep; ++rep) {
    le::laplace_marginal_criterion<le::distrib_list<ld::poisson_distrib>> crit(m, pen, hyper, {}, {}, x0);
    lo::optimizer_vector u("u", u0.size());
    for (std::size_t a = 0; a < u0.size(); ++a) u(a) = u0[a];
    const auto t0 = std::chrono::steady_clock::now();
    r = le::fit_marginal(crit, u);
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (sec < best) best = sec, inner = r.counts.seconds_inner, penalties = r.counts.seconds_penalties;
  }
  std::printf("%-12s %8.4f %8.4f %8.4f  %3ld %3ld  %d  %.15g\n", name.c_str(), best, inner, penalties,
              static_cast<long>(r.optimizer.iterations), static_cast<long>(r.counts.inner_fits),
              static_cast<int>(lo::optimizer_succeeded(r.optimizer.status)), r.optimizer.value);
  std::fflush(stdout);
}

int main(int argc, char** argv) {
  Kokkos::ScopeGuard kokkos(argc, argv);
  if (argc > 1) n_groups = std::atoi(argv[1]);
  if (argc > 2) n_rep = std::atoi(argv[2]);
  if (argc > 3) only = argv[3];
  std::printf("%d groups, %d threads\n%-12s %8s %8s %8s  outer iterations, inner fits, converged, value\n", n_groups,
              Kokkos::DefaultExecutionSpace().concurrency(), "model_rows", "fit_s", "inner_s", "penalt_s");
  for (const char* law : {"common", "factor", "gaussian"})
    for (int rows : {6, 30}) time_fit(law, rows);
  return 0;
}
