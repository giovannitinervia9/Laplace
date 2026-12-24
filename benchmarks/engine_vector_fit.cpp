// Time of whole fits of models with a vector response whose matrix has a structure: the marginal
// criterion (REML) of n units in groups of 20, two correlated group intercepts on the first two
// location parameters (three hyperparameters), an intercept in every parameter and an explanatory
// variable in the first d. The last parameter of the matrix is the same for all units ("shared"), depends on
// a variable of the group ("group") or on one of the unit ("unit"). Best of the repetitions, in
// seconds: the fit, its inner fits and its outer passes of orders 3 and 4.
//
//   engine_vector_fit [n = 2000] [repetitions = 3] [only the models whose name contains this] [--kokkos-num-threads=k]
#include <laplace/bijector/log_cholesky.hpp>
#include <laplace/bijector/scalar.hpp>
#include <laplace/distrib/elliptical_copula.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/mvgaussian1.hpp>
#include <laplace/distrib/mvstudent_t1.hpp>
#include <laplace/engine/marginal_criterion.hpp>
#include <laplace/pdmat/ar1.hpp>
#include <laplace/pdmat/factor_analytic.hpp>
#include <laplace/pdmat/unit_diagonal_scaled.hpp>
#include <laplace/pdmat/unstructured.hpp>
#include <laplace/penalty/distrib_penalty.hpp>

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
using corr = lp::unstructured_corr_pdmat;
template <class R>
using scaled = lp::unit_diagonal_scaled_pdmat<R>;

int n_units = 2000, n_rep = 3;
std::string only;

// par: the parameters of a unit without its explanatory variables, on the scale of the predictors (a logarithm
// where is_log); `loc` the location parameters; `last` the last parameter of the matrix; `draw(par, i, y)` a response.
template <class Law, class Draw>
void time_fits(const std::string& name, const Law& law, const std::vector<double>& par, const std::vector<bool>& is_log,
               const std::vector<int>& loc, int last, Draw draw) {
  if (name.find(only) == std::string::npos) return;
  const int P = static_cast<int>(par.size()), d = law.dim(), G = n_units / 20, n = 20 * G;
  for (const std::string eta : {"shared", "group", "unit"}) {
    std::mt19937_64 rng(2026122401ULL);
    std::normal_distribution<double> nd(0.0, 1.0);
    std::uniform_real_distribution<double> ud(-0.5, 0.5);
    std::vector<double> x(n), z(n), y(static_cast<std::size_t>(n) * d), effect(2 * G), level(G);
    for (int g = 0; g < G; ++g) {
      const double a = nd(rng);
      effect[2 * g] = 0.4 * a;
      effect[2 * g + 1] = 0.15 * a + 0.3 * nd(rng);
      level[g] = ud(rng);
    }
    le::row_model_spec s;
    s.n_predictors = P;
    s.distrib = 0;
    s.response_dimension = d;
    s.n_groups = G;
    s.group_width = 2;
    s.n_global = P + d + (eta == "shared" ? 0 : 1);
    std::vector<double> truth(static_cast<std::size_t>(s.n_global), 0.3);
    std::copy(par.begin(), par.end(), truth.begin());
    for (int i = 0; i < n; ++i) {
      const int g = i / 20;
      s.group.push_back(g);
      x[i] = ud(rng);
      z[i] = eta == "group" ? level[g] : ud(rng);
      std::vector<double> t = par;
      for (int k = 0; k < d; ++k) t[loc[k]] += 0.3 * x[i];
      for (int k = 0; k < 2; ++k) t[loc[k]] += effect[2 * g + k];
      if (eta != "shared") t[last] += 0.3 * z[i];
      for (int k = 0; k < P; ++k)
        if (is_log[k]) t[k] = std::exp(t[k]);
      draw(t.data(), i, &y[static_cast<std::size_t>(i) * d]);
    }
    s.y = y;
    const std::vector<double> one(n, 1.0);
    for (int k = 0; k < P; ++k) {
      s.design.push_back(le::design_column(k, one, k));
      s.param_value.push_back(k);
      if (is_log[k]) {
        le::pointwise_node nd_log;
        nd_log.kind = le::pointwise_node_kind::link;
        nd_log.input[0] = k;
        nd_log.link = lb::scalar_bijector{lb::scalar_bijector_map::log};
        s.nodes.push_back(nd_log);
        s.param_value.back() = P + static_cast<int>(s.nodes.size()) - 1;
      }
    }
    for (int k = 0; k < d; ++k) s.design.push_back(le::design_column(loc[k], x, P + k));
    if (eta != "shared") s.design.push_back(le::design_column(last, z, P + d));
    for (int k = 0; k < 2; ++k) s.design.push_back(le::design_group_effect(s, loc[k], one, k));
    s.distrib_instance = le::make_row_distrib_instance(law);
    const le::row_model m = le::build_row_model(s, P);

    using log_chol = lp::unstructured_pdmat<lb::log_cholesky_bijector>;
    using prior = ld::mvgaussian1_distrib<log_chol>;
    std::vector<std::vector<int>> reps;
    for (int g = 0; g < G; ++g) reps.push_back({s.n_global + 2 * g, s.n_global + 2 * g + 1});
    const std::vector<le::penalty_term> pen = {
        le::make_penalty_term(laplace::penalty::distrib_penalty<prior>{prior(log_chol(2))}, reps, {0, 1, 2})};
    std::vector<double> x0(static_cast<std::size_t>(m.n_coordinates()), 0.0);
    std::copy(truth.begin(), truth.end(), x0.begin());

    double best = 1e300, inner = 0.0, passes = 0.0;
    le::marginal_fit_report r;
    for (int rep = 0; rep < n_rep; ++rep) {
      le::laplace_marginal_criterion<le::distrib_list<Law>> crit(m, pen, {{}, {}, {}}, {}, {}, x0);
      lo::optimizer_vector u("u", 3);
      u(0) = u(2) = -0.7;
      u(1) = 0.0;
      const auto t0 = std::chrono::steady_clock::now();
      r = le::fit_marginal(crit, u);
      const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      if (sec < best) best = sec, inner = r.counts.seconds_inner, passes = r.counts.seconds_passes;
    }
    std::printf("%-22s %-7s %3d %8.4f %8.4f %8.4f  %3ld %3ld %3ld %3ld  %d  %.15g\n", name.c_str(), eta.c_str(), P, best,
                inner, passes, r.optimizer.iterations, r.counts.inner_fits, r.counts.outer_passes[0],
                r.counts.outer_passes[1], static_cast<int>(lo::optimizer_succeeded(r.optimizer.status)),
                r.optimizer.value);
    std::fflush(stdout);
  }
}

// An elliptical law: location, matrix and, for the Student t, the degrees of freedom.
template <class Law>
void time_elliptical(const std::string& name, const Law& law, std::vector<double> matrix, bool has_shape) {
  const int d = law.dim(), q = static_cast<int>(matrix.size());
  std::vector<double> par(static_cast<std::size_t>(d), 0.2);
  par.insert(par.end(), matrix.begin(), matrix.end());
  std::vector<bool> is_log(par.size(), false);
  std::vector<int> loc(d);
  for (int k = 0; k < d; ++k) loc[k] = k;
  if (has_shape) par.push_back(1.6), is_log.push_back(true);
  std::vector<double> w(static_cast<std::size_t>(law.state_size() + law.scratch_size()));
  time_fits(name, law, par, is_log, loc, d + q - 1, [&](const double* t, int i, double* y) {
    const auto st = law.theta_state(t + d, w.data());
    law.rng(st, t, 2026122402ULL, static_cast<std::uint64_t>(i), y);
  });
}

int main(int argc, char** argv) {
  Kokkos::ScopeGuard kokkos(argc, argv);
  if (argc > 1) n_units = std::atoi(argv[1]);
  if (argc > 2) n_rep = std::atoi(argv[2]);
  if (argc > 3) only = argv[3];
  std::printf("%d units, %d threads\n%-22s %-7s %3s %8s %8s %8s  outer iterations, inner fits, passes of order 3 and 4, converged, value\n",
              n_units, Kokkos::DefaultExecutionSpace().concurrency(), "model", "matrix", "P", "fit_s", "inner_s", "outer_s");

  using gaussian_corr = ld::mvgaussian1_distrib<scaled<corr>>;
  using gaussian_ar1 = ld::mvgaussian1_distrib<scaled<lp::ar1_pdmat>>;
  using student_factor = ld::mvstudent_t1_distrib<lp::factor_analytic_pdmat>;
  using copula = ld::elliptical_copula_distrib<ld::mvgaussian1_distrib<corr>, ld::gaussian1_distrib>;
  for (int d : {4, 6}) {
    std::vector<double> t(static_cast<std::size_t>(d), -0.1);
    t.insert(t.end(), static_cast<std::size_t>(d * (d - 1) / 2), 0.2);
    time_elliptical("gaussian_corr_" + std::to_string(d), gaussian_corr(scaled<corr>(corr(d))), t, false);
  }
  for (int d : {4, 8}) {
    std::vector<double> t(static_cast<std::size_t>(d), -0.1);
    t.push_back(0.4);
    time_elliptical("gaussian_ar1_" + std::to_string(d), gaussian_ar1(scaled<lp::ar1_pdmat>(lp::ar1_pdmat(d))), t, false);
  }
  for (int d : {4, 8}) {
    std::vector<double> t(static_cast<std::size_t>(d), 0.6);
    t[0] = -0.5;  // the logarithm of the first loading
    t.insert(t.end(), static_cast<std::size_t>(d), -0.3);
    time_elliptical("student_factor_" + std::to_string(d), student_factor(lp::factor_analytic_pdmat(d, 1)), t, true);
  }
  {
    constexpr int d = 4;
    const copula law(corr(d), {0, 0, 0, 0});
    std::vector<double> par;
    std::vector<bool> is_log;
    std::vector<int> loc;
    for (int k = 0; k < d; ++k) {
      loc.push_back(2 * k);
      par.push_back(0.2), is_log.push_back(false);
      par.push_back(-0.1), is_log.push_back(true);
    }
    par.insert(par.end(), d * (d - 1) / 2, 0.2);
    is_log.insert(is_log.end(), d * (d - 1) / 2, false);
    std::vector<double> w(static_cast<std::size_t>(std::max(1, law.rng_scratch_size())));
    time_fits("copula_corr_4", law, par, is_log, loc, static_cast<int>(par.size()) - 1,
              [&](const double* t, int i, double* y) {
                law.rng(t, 2026122402ULL, static_cast<std::uint64_t>(i), y, w.data());
              });
  }
  return 0;
}
