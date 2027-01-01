// Early-stopping and stationary-start checks for proximal_newton_optimizer on
// ill-conditioned quadratic lasso problems (host only).

#include "quadratic_lasso.hpp"

#include <doctest/doctest.h>

#include <laplace/optimizers/proximal_newton.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <random>
#include <vector>

namespace proximal_early_stop_test {

namespace lo = laplace::optimizers;
using namespace quadratic_lasso_test;

constexpr double proximal_gradient_ratio_bound = 1.21;
constexpr long least_converged_cd_dense = 530;  // measured: 533 of 560
constexpr long least_converged_cd_sparse = 530;  // measured: 533
constexpr long least_converged_pg = 400;  // measured: 406

struct solver_stats {
  long runs = 0;
  long converged = 0;
  double worst_ratio = 0.0;
};

template <class Problem>
void record_run(const lo::proximal_newton_optimizer<>& pn, Problem& prob, const lo::optimizer_vector& x0,
                const std::vector<long double>& xs, double tol, solver_stats& stats) {
  const auto rep = lo::minimize(pn, prob, x0);
  ++stats.runs;
  if (rep.status != lo::optimizer_status::converged) return;
  ++stats.converged;
  const double ratio = static_cast<double>(exact_decrement(prob, rep.point, xs) / static_cast<long double>(tol));
  stats.worst_ratio = std::max(stats.worst_ratio, ratio);
}

}  // namespace proximal_early_stop_test

TEST_CASE("proximal Newton: a run that ends converged has an exact decrement within the bound of its rule") {
  using namespace proximal_early_stop_test;

  const int n = 6;
  const double tol = 1e-6;
  const double targets[] = {1e-12, 5e-7, 1.3e-6, 1e-5, 1e-3, 1.0, 100.0};
  const double conditions[3] = {1e6, 1e8, 1e10};
  const double correlations[5] = {1.0 - 1e-3, 1.0 - 1e-6, 1.0 - 1e-9, 1.0 - 1e-3, 1.0 - 1e-6};

  lo::proximal_newton_optimizer<> pn_cd;
  pn_cd.stop_rule.tolerance = tol;
  pn_cd.max_iterations = 30;
  pn_cd.inner_solver = lo::proximal_newton_inner_solver::coordinate_descent;

  lo::proximal_newton_optimizer<> pn_pg;
  pn_pg.stop_rule.tolerance = tol;
  pn_pg.max_iterations = 30;
  pn_pg.inner_solver = lo::proximal_newton_inner_solver::proximal_gradient;

  solver_stats cd_dense, cd_sparse, pg_dense;

  for (int design = 0; design < 8; ++design) {
    for (int seed = 0; seed < 5; ++seed) {
      std::mt19937 e(1000u * static_cast<unsigned>(design) + static_cast<unsigned>(seed));
      const int nf = seed % 3;
      std::vector<double> sc(static_cast<std::size_t>(n), 1.0);
      problem prob;
      if (design < 3) {
        prob = rotated(n, nf, conditions[design], e);
      } else {
        if (design >= 6) {
          for (double& v : sc) v = std::pow(10.0, -3.0 + 6.0 * uniform_draw(e));
        }
        prob = equicorrelated(n, nf, correlations[design - 3], e, sc);
      }
      sparse_problem sprob(prob);
      const auto xs = exact_minimum(prob);
      REQUIRE(xs.size() == static_cast<std::size_t>(n));

      for (int dir = 0; dir < 2; ++dir) {
        std::vector<long double> d(static_cast<std::size_t>(n)), r(static_cast<std::size_t>(n));
        for (int j = 0; j < n; ++j) r[static_cast<std::size_t>(j)] = static_cast<long double>(normal_draw(e));
        if (dir == 0) {
          for (int j = 0; j < n; ++j)
            d[static_cast<std::size_t>(j)] = r[static_cast<std::size_t>(j)] / static_cast<long double>(sc[static_cast<std::size_t>(j)]);
        } else {
          std::vector<long double> A(static_cast<std::size_t>(n * n));
          for (int i = 0; i < n * n; ++i) A[static_cast<std::size_t>(i)] = static_cast<long double>(prob.H[static_cast<std::size_t>(i)]);
          if (!solve_linear(A, r, n, d)) continue;
        }
        const long double h = half_form(prob, d);
        if (!(h > 0.0L)) continue;

        for (double target : targets) {
          lo::optimizer_vector x0("x0", n);
          const long double scale = std::sqrt(static_cast<long double>(target) / h);
          for (int j = 0; j < n; ++j)
            x0(j) = static_cast<double>(xs[static_cast<std::size_t>(j)] + scale * d[static_cast<std::size_t>(j)]);

          record_run(pn_cd, prob, x0, xs, tol, cd_dense);
          record_run(pn_cd, sprob, x0, xs, tol, cd_sparse);
          record_run(pn_pg, prob, x0, xs, tol, pg_dense);
        }
      }
    }
  }

  MESSAGE("coordinate_descent (dense): runs ", cd_dense.runs, ", converged ", cd_dense.converged,
          ", largest exact/tol ", cd_dense.worst_ratio);
  MESSAGE("coordinate_descent (sparse): runs ", cd_sparse.runs, ", converged ", cd_sparse.converged,
          ", largest exact/tol ", cd_sparse.worst_ratio);
  MESSAGE("proximal_gradient (dense): runs ", pg_dense.runs, ", converged ", pg_dense.converged,
          ", largest exact/tol ", pg_dense.worst_ratio);

  const double cd_bound = 1.21 * (1.0 + 1e-6);
  CHECK(cd_dense.converged >= least_converged_cd_dense);
  CHECK(cd_sparse.converged >= least_converged_cd_sparse);
  CHECK(pg_dense.converged >= least_converged_pg);
  CHECK(cd_dense.worst_ratio <= cd_bound);
  CHECK(cd_sparse.worst_ratio <= cd_bound);
  CHECK(pg_dense.worst_ratio <= proximal_gradient_ratio_bound);
}

TEST_CASE("proximal Newton: a run that starts at its minimum does one sweep") {
  using namespace proximal_early_stop_test;

  const int n = 6;
  for (int seed = 0; seed < 10; ++seed) {
    std::mt19937 e(static_cast<unsigned>(seed));
    problem prob = equicorrelated(n, 1, 0.5, e);

    lo::optimizer_vector x0("x0", n);
    lo::proximal_newton_optimizer<> pn_tight;
    pn_tight.stop_rule.tolerance = 1e-12;
    const auto r1 = lo::minimize(pn_tight, prob, x0);
    REQUIRE(lo::optimizer_succeeded(r1.status));

    prob.coordinate_proxes = 0;
    lo::proximal_newton_optimizer<> pn_loose;
    pn_loose.stop_rule.tolerance = 1e-6;
    const auto r2 = lo::minimize(pn_loose, prob, r1.point);
    CHECK(lo::optimizer_succeeded(r2.status));
    CHECK(r2.iterations == 0);
    for (int j = 0; j < n; ++j) CHECK(r2.point(j) == r1.point(j));
    CHECK(prob.coordinate_proxes <= 2 * 5 * 3);
  }
}
