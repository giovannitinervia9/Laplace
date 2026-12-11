// Cost of the kinked criterion, V_B (marginal_kink_correction::none) and V_B + C3 (cubic), against the
// default path, on the lasso model of tests/engine/engine_models.hpp at n rows: value, value_gradient and
// value_gradient_curvature at one outer point (the last refused under cubic with a coordinate near its
// kink), best of reps, with the phase seconds of marginal_criterion_counts. k = number of kink
// coordinates near their kink (k = 4 with the orthant limit raised to 4).
//   engine_kinked_cost n [reps]

#include <laplace/distrib/laplace1.hpp>
#include <laplace/engine/marginal_criterion.hpp>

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
};

// kinked: true for laplace1 priors on the slopes listed, false for gaussian1 priors (the default path)
cost_row measure(const le::row_model& m, const std::vector<int>& slopes, bool kinked, le::marginal_kink_correction corr,
                 int reps) {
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
    auto t0 = std::chrono::steady_clock::now();
    (void)c.value(outer(u));
    r.value = std::min(r.value, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    r.near = c.counts().kink_coordinates_near;
    criterion c2(m, pen, {le::penalty_hyperparameter{log_link()}}, {0}, {}, x0, nt);
    c2.set_kink_correction(corr), c2.set_kink_orthant_limit(4);
    lo::optimizer_vector g("g", 2);
    t0 = std::chrono::steady_clock::now();
    (void)c2.value_gradient(outer(u), g);
    r.gradient = std::min(r.gradient, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    r.c = c2.counts();
    criterion c3(m, pen, {le::penalty_hyperparameter{log_link()}}, {0}, {}, x0, nt);
    c3.set_kink_correction(corr), c3.set_kink_orthant_limit(4);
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
  std::printf("exec %s, n %d, reps %d (best of)\n", Kokkos::DefaultExecutionSpace::name(), n, reps);
  std::printf("%-8s %3s %12s %12s %12s %10s %10s %10s %10s %10s\n", "path", "k", "value s", "value+grad s",
              "value+grad+hess s", "inner", "algebra", "kink", "passes", "penalties");
  for (std::size_t i = 0; i < sets.size(); ++i)
    for (int path = 0; path < 3; ++path) {
      const bool kinked = path > 0;
      const auto corr = path == 2 ? le::marginal_kink_correction::cubic : le::marginal_kink_correction::none;
      const auto r = measure(m, sets[i], kinked, corr, reps);
      char hbuf[32];
      if (r.hessian_refused)
        std::snprintf(hbuf, sizeof(hbuf), "%12s", "refused");
      else
        std::snprintf(hbuf, sizeof(hbuf), "%12.6f", r.hessian);
      std::printf("%-8s %3ld %12.6f %12.6f %s %10.6f %10.6f %10.6f %10.6f %10.6f  (slopes %zu)\n",
                  path == 0 ? "default" : path == 1 ? "none" : "cubic", kinked ? r.near : 0L, r.value, r.gradient, hbuf,
                  r.c.seconds_inner, r.c.seconds_algebra, r.c.seconds_kink_integration, r.c.seconds_passes,
                  r.c.seconds_penalties, sets[i].size());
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
