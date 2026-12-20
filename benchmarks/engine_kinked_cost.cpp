// Cost of the kinked criterion, V_B (marginal_kink_correction::none) and V_B + C3 (cubic), against the
// default path, on the lasso model of tests/engine/engine_models.hpp at n rows: value, value_gradient and
// value_gradient_curvature at one outer point, best of reps, with the phase seconds of marginal_criterion_counts. k = number of kink
// coordinates near their kink (k = 4 with the orthant limit raised to 4). The first table also includes the
// Expectation Propagation paths (ep-none, ep-cubic: marginal_kink_integral::expectation_propagation forced);
// the second table is the gamma model with G = 20, 50, 100 group effects, a lasso on half of them and a ridge on
// the others, on the route of Expectation Propagation (V the value at the outer point).
//   engine_kinked_cost n [reps]

#include <laplace/distrib/laplace1.hpp>
#include <laplace/engine/marginal_criterion.hpp>

#define LAPLACE_TEST_NO_EXTERN_INSTANCES
#include "../tests/engine/engine_models.hpp"

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

namespace {

namespace le = laplace::engine;
namespace lo = laplace::optimizers;
namespace ld = laplace::distrib;
using namespace engine_test;
using criterion = le::laplace_marginal_criterion<engine_distribs>;

lo::optimizer_vector outer(std::vector<double> u) {
  lo::optimizer_vector v("u", u.size());
  for (std::size_t i = 0; i < u.size(); ++i) v(i) = u[i];
  return v;
}

struct cost_row {
  double value = 1e300, gradient = 1e300, hessian = 1e300;
  bool hessian_refused = false;
  le::marginal_criterion_counts c;
  long near = 0;
  long sweeps = 0;
  double v = 0.0;  // the value at the outer point
};

// kinked: true for laplace1 priors on the slopes listed, false for gaussian1 priors (the default path)
cost_row measure(const le::row_model& m, const std::vector<int>& slopes, bool kinked, le::marginal_kink_correction corr,
                 int reps, bool ep = false) {
  std::vector<le::penalty_term> pen;
  for (int j : slopes)
    pen.push_back(kinked ? univariate_prior(ld::laplace1_distrib{}, j, 1, 1, {-1}, {1.0 / 25.0})
                         : univariate_prior(ld::gaussian1_distrib{}, j, 1, 1, {-1}, {1.0 / 25.0}));
  pen.push_back(univariate_prior(ld::gaussian1_distrib{}, 8, 1, 1, {0}, {1.0}));
  std::vector<double> x0(9, 0.0);
  x0[0] = 1.0;
  lo::newton_optimizer<> nt;
  nt.stop_rule.tolerance = 1e-15;
  const std::vector<double> u = {std::log(0.5), 1.0};
  cost_row r;
  for (int k = 0; k < reps; ++k) {
    criterion c(m, pen, {le::penalty_hyperparameter{log_link()}}, {0}, {}, x0, nt);
    c.set_kink_correction(corr), c.set_kink_orthant_limit(4);
    if (ep) c.set_kink_integral(le::marginal_kink_integral::expectation_propagation);
    auto t0 = std::chrono::steady_clock::now();
    (void)c.value(outer(u));
    r.value = std::min(r.value, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    r.near = c.counts().kink_coordinates_near;
    criterion c2(m, pen, {le::penalty_hyperparameter{log_link()}}, {0}, {}, x0, nt);
    c2.set_kink_correction(corr), c2.set_kink_orthant_limit(4);
    if (ep) c2.set_kink_integral(le::marginal_kink_integral::expectation_propagation);
    lo::optimizer_vector g("g", 2);
    t0 = std::chrono::steady_clock::now();
    (void)c2.value_gradient(outer(u), g);
    r.gradient = std::min(r.gradient, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    r.c = c2.counts();
    criterion c3(m, pen, {le::penalty_hyperparameter{log_link()}}, {0}, {}, x0, nt);
    c3.set_kink_correction(corr), c3.set_kink_orthant_limit(4);
    if (ep) c3.set_kink_integral(le::marginal_kink_integral::expectation_propagation);
    lo::dense_curvature_matrix H("H", 2, 2);
    t0 = std::chrono::steady_clock::now();
    try {
      (void)c3.value_gradient_curvature(outer(u), g, H);
      r.hessian = std::min(r.hessian, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    } catch (const std::invalid_argument&) {
      r.hessian_refused = true;
    }
  }
  return r;
}

cost_row measure_gamma(int n, int G, le::marginal_kink_correction corr, int reps) {
  const auto m = le::build_row_model(gamma_spec(n, G, 5), 2);
  std::vector<double> x0(m.n_coordinates(), 0.0);
  x0[0] = 3.0, x0[1] = 5.0, x0[2] = std::log(1.5), x0[3] = -2.0;
  // a lasso on u_0 .. u_{G/2-1}, a ridge on the others (without it the model with an intercept is not identified)
  const std::vector<le::penalty_term> pen = {univariate_prior(ld::laplace1_distrib{}, 4, G / 2, 1, {-1}, {1.0 / 20.0}),
                                             univariate_prior(ld::gaussian1_distrib{}, 4 + G / 2, G - G / 2, 1, {-1}, {0.3})};
  lo::newton_optimizer<> nt;
  nt.stop_rule.tolerance = 1e-15;
  const std::vector<double> u = {5.0, -2.0};
  cost_row r;
  for (int k = 0; k < reps; ++k) {
    criterion c(m, pen, {}, {1, 3}, {}, x0, nt);
    c.set_kink_integral(le::marginal_kink_integral::expectation_propagation);
    c.set_kink_correction(corr);
    auto t0 = std::chrono::steady_clock::now();
    r.v = c.value(outer(u));
    r.value = std::min(r.value, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    r.near = c.counts().kink_coordinates_near;
    criterion c2(m, pen, {}, {1, 3}, {}, x0, nt);
    c2.set_kink_integral(le::marginal_kink_integral::expectation_propagation);
    c2.set_kink_correction(corr);
    lo::optimizer_vector g("g", 2);
    t0 = std::chrono::steady_clock::now();
    (void)c2.value_gradient(outer(u), g);
    r.gradient = std::min(r.gradient, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    r.c = c2.counts();
    r.sweeps = r.c.kink_ep_sweeps;
    criterion c3(m, pen, {}, {1, 3}, {}, x0, nt);
    c3.set_kink_integral(le::marginal_kink_integral::expectation_propagation);
    c3.set_kink_correction(corr);
    lo::dense_curvature_matrix H("H", 2, 2);
    t0 = std::chrono::steady_clock::now();
    try {
      (void)c3.value_gradient_curvature(outer(u), g, H);
      r.hessian = std::min(r.hessian, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    } catch (const std::invalid_argument&) {
      r.hessian_refused = true;
    }
  }
  return r;
}

int run(int argc, char** argv) {
  const int n = argc > 1 ? std::atoi(argv[1]) : 10000;
  const int reps = argc > 2 ? std::atoi(argv[2]) : 5;
  const auto m = le::build_row_model(lasso_spec(n, 11), 2);
  // the slopes under the prior: b1 (0.8 in the data, far from 0) for k = 0; b2, b3, b5, b6 (0) for k = 1 .. 4
  const std::vector<std::vector<int>> sets = {{1}, {2}, {2, 3}, {2, 3, 5}, {2, 3, 5, 6}};
  const char* names[5] = {"default", "none", "cubic", "ep-none", "ep-cubic"};
  std::printf("exec %s, n %d, reps %d (best of)\n", Kokkos::DefaultExecutionSpace::name(), n, reps);
  std::printf("%-9s %3s %12s %12s %12s %10s %10s %10s %10s %10s\n", "path", "k", "value s", "value+grad s",
              "value+grad+hess s", "inner", "algebra", "kink", "passes", "penalties");
  for (std::size_t i = 0; i < sets.size(); ++i)
    for (int path = 0; path < 5; ++path) {
      const bool kinked = path > 0;
      const auto corr =
          (path == 2 || path == 4) ? le::marginal_kink_correction::cubic : le::marginal_kink_correction::none;
      const bool ep = path >= 3;
      const auto r = measure(m, sets[i], kinked, corr, reps, ep);
      char hbuf[32];
      if (r.hessian_refused)
        std::snprintf(hbuf, sizeof(hbuf), "%12s", "refused");
      else
        std::snprintf(hbuf, sizeof(hbuf), "%12.6f", r.hessian);
      std::printf("%-9s %3ld %12.6f %12.6f %s %10.6f %10.6f %10.6f %10.6f %10.6f  (slopes %zu)\n", names[path],
                  kinked ? r.near : 0L, r.value, r.gradient, hbuf, r.c.seconds_inner, r.c.seconds_algebra,
                  r.c.seconds_kink_integration, r.c.seconds_passes, r.c.seconds_penalties, sets[i].size());
    }
  std::printf("gamma model, G group effects, lasso on G / 2 of them, EP\n");
  std::printf("%-9s %4s %4s %14s %12s %12s %12s %9s %10s %10s %10s %10s %10s\n", "path", "G", "k", "V", "value s",
              "value+grad s", "value+grad+hess s", "EP sweeps", "inner", "algebra", "kink", "passes", "penalties");
  for (int G : {20, 50, 100})
    for (int path = 0; path < 2; ++path) {
      const auto corr = path == 1 ? le::marginal_kink_correction::cubic : le::marginal_kink_correction::none;
      const auto r = measure_gamma(n, G, corr, reps);
      char hbuf[32];
      if (r.hessian_refused)
        std::snprintf(hbuf, sizeof(hbuf), "%12s", "refused");
      else
        std::snprintf(hbuf, sizeof(hbuf), "%12.6f", r.hessian);
      std::printf("%-9s %4d %4ld %14.6f %12.6f %12.6f %s %9ld %10.6f %10.6f %10.6f %10.6f %10.6f\n",
                  path == 0 ? "ep-none" : "ep-cubic", G, r.near, r.v, r.value, r.gradient, hbuf, r.sweeps,
                  r.c.seconds_inner, r.c.seconds_algebra, r.c.seconds_kink_integration, r.c.seconds_passes,
                  r.c.seconds_penalties);
    }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  Kokkos::initialize(argc, argv);
  int rc = 0;
  {
    rc = run(argc, argv);
  }
  Kokkos::finalize();
  return rc;
}
