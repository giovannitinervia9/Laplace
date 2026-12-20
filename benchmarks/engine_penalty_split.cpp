// Values, gradients, Hessians and timings of the Laplace marginal criterion with
// multivariate Student priors on blocks of three and five coordinates:
//   default_3x2    two blocks of three, default path
//   orthant_cubic  one block of three beside a lasso (scale 1/25), orthant route, cubic
//   ep_cubic       one block of three beside a lasso (scale 1/4), Expectation Propagation, cubic
//   default_5      one block of five, default path
// Usage:
//   engine_penalty_split [reps]

#include <laplace/distrib/laplace1.hpp>
#include <laplace/distrib/mvstudent_t1.hpp>
#include <laplace/engine/marginal_criterion.hpp>
#include <laplace/pdmat/scaled_identity.hpp>
#include <laplace/penalty/distrib_penalty.hpp>

#define LAPLACE_TEST_NO_EXTERN_INSTANCES
#include "../tests/engine/engine_models.hpp"
#include "../tests/penalty/mvstudent_penalty_traits.hpp"

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

namespace {

namespace le = laplace::engine;
namespace lo = laplace::optimizers;
namespace ld = laplace::distrib;
namespace lpen = laplace::penalty;
using namespace engine_test;
using criterion = le::laplace_marginal_criterion<engine_distribs>;
using mvt = ld::mvstudent_t1_distrib<laplace::pdmat::scaled_identity_pdmat>;

lo::optimizer_vector outer(std::vector<double> u) {
  lo::optimizer_vector v("u", u.size());
  for (std::size_t i = 0; i < u.size(); ++i) v(i) = u[i];
  return v;
}

le::penalty_term mvt_prior(int d, std::vector<std::vector<int>> reps) {
  return le::make_penalty_term(lpen::distrib_penalty<mvt>{mvt(laplace::pdmat::scaled_identity_pdmat(d))},
                               std::move(reps), {0, -1}, {0.0, 4.0});
}

void measure_model(const char* name, criterion& c, const std::vector<double>& u, int reps, bool catch_refusal) {
  const std::vector<double> u_bump = {u[0] + 0.01};
  lo::optimizer_vector g("g", 1);
  lo::dense_curvature_matrix H("H", 1, 1);
  bool refused = false;
  if (catch_refusal) {
    try {
      const double v = c.value_gradient_curvature(outer(u), g, H);
      std::printf("model %s value %.17g gradient %.17g hessian %.17g\n", name, v, g(0), H(0, 0));
    } catch (const std::logic_error& ex) {
      refused = true;
      std::printf("model %s hessian refused: %s\n", name, ex.what());
      (void)c.value(outer(u_bump));
      const double v = c.value_gradient(outer(u), g);
      std::printf("model %s value %.17g gradient %.17g\n", name, v, g(0));
    }
  } else {
    const double v = c.value_gradient_curvature(outer(u), g, H);
    std::printf("model %s value %.17g gradient %.17g hessian %.17g\n", name, v, g(0), H(0, 0));
  }

  std::vector<double> times(static_cast<std::size_t>(reps));
  for (int r = 0; r < reps; ++r) {
    (void)c.value(outer(u_bump));
    const auto t0 = std::chrono::steady_clock::now();
    if (refused) (void)c.value_gradient(outer(u), g);
    else (void)c.value_gradient_curvature(outer(u), g, H);
    times[static_cast<std::size_t>(r)] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  }
  std::sort(times.begin(), times.end());
  const double best = times.front();
  const double median =
      (reps % 2 == 1) ? times[static_cast<std::size_t>(reps / 2)]
                      : 0.5 * (times[static_cast<std::size_t>(reps / 2 - 1)] + times[static_cast<std::size_t>(reps / 2)]);
  std::printf("model %s best %.6f median %.6f (reps %d, %s)\n", name, best, median, reps,
              refused ? "value_gradient" : "value_gradient_curvature");
}

int run(int argc, char** argv) {
  const int reps = argc > 1 ? std::max(1, std::atoi(argv[1])) : 5;
  const auto m = le::build_row_model(lasso_spec(300, 11), 2);
  std::vector<double> x0(9, 0.0);
  x0[0] = 1.0;
  lo::newton_optimizer<> nt;
  nt.stop_rule.tolerance = 1e-15;
  const std::vector<double> u = {std::log(0.5)};
  const std::vector<le::penalty_hyperparameter> hyper = {le::penalty_hyperparameter{}};

  std::printf("exec %s, reps %d\n", Kokkos::DefaultExecutionSpace::name(), reps);

  {
    criterion c(m, {mvt_prior(3, {{1, 2, 3}, {4, 5, 6}})}, hyper, {}, {0}, x0, nt);
    measure_model("default_3x2", c, u, reps, false);
  }
  {
    const auto lasso = univariate_prior(ld::laplace1_distrib{}, 1, 3, 1, {-1}, {1.0 / 25.0});
    criterion c(m, {lasso, mvt_prior(3, {{4, 5, 6}})}, hyper, {}, {0}, x0, nt);
    c.set_kink_integral(le::marginal_kink_integral::orthant_sum);
    c.set_kink_correction(le::marginal_kink_correction::cubic);
    measure_model("orthant_cubic", c, u, reps, true);
  }
  {
    const auto lasso = univariate_prior(ld::laplace1_distrib{}, 1, 3, 1, {-1}, {1.0 / 4.0});
    criterion c(m, {lasso, mvt_prior(3, {{4, 5, 6}})}, hyper, {}, {0}, x0, nt);
    c.set_kink_integral(le::marginal_kink_integral::expectation_propagation);
    c.set_kink_correction(le::marginal_kink_correction::cubic);
    measure_model("ep_cubic", c, u, reps, false);
  }
  {
    criterion c(m, {mvt_prior(5, {{1, 2, 3, 4, 5}})}, hyper, {}, {0}, x0, nt);
    measure_model("default_5", c, u, reps, false);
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
