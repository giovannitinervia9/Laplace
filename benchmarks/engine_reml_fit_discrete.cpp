// The time of a complete REML fit of the engine (include/laplace/engine/marginal_criterion.hpp) on two
// negative binomial glmms simulated here, with the observed or the expected information in the criterion's
// determinant:
//
//   engine_reml_fit_discrete nb   [n] [G] [reps]
//   engine_reml_fit_discrete ztnb [n] [G] [reps]
//
// nb is negbin2 (its own expected information, negbin_info.hpp), mean intercept 0.8; ztnb the zero-truncated
// negbin2 (truncated_distrib, whose expected information is the generic sum over the support), mean
// intercept 5. Both: log mu = b0 + b1 x + u_g, log theta = c0 + c1 w, u_g ~ N(0, tau^2); outer vector log tau
// and c0 (on the criterion); start from row_model_start_value (no x0), u0 = (log 0.5, its c0). With
// ENGINE_REML_INFO=expected the determinant is the expected information's
// (marginal_determinant_information::expected). Prints the best of the repetitions, the counts and where
// the time went in the last run.
#include <laplace/distrib/negbin2.hpp>
#include <laplace/distrib/truncated.hpp>
#include <laplace/engine/marginal_criterion.hpp>

#define LAPLACE_TEST_NO_EXTERN_INSTANCES
#include "../tests/engine/engine_models.hpp"

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace {

namespace le = laplace::engine;
namespace ld = laplace::distrib;
namespace lo = laplace::optimizers;

le::pointwise_node log_node(int input) {
  le::pointwise_node nd;
  nd.kind = le::pointwise_node_kind::link;
  nd.input[0] = input;
  nd.link = engine_test::log_link();
  return nd;
}

// coordinates b0, b1, c0, c1, then u_0 .. u_{G-1}
le::row_model_spec nb_spec(int n, int G, bool zero_truncated) {
  engine_test::rng r(zero_truncated ? 401 : 411);
  le::row_model_spec m;
  m.n_predictors = 2;
  m.distrib = 0;
  m.n_global = 4;
  std::vector<double> x(n), w(n), one(n, 1.0), u(G);
  for (auto& v : u) v = 0.4 * r.norm();
  m.n_groups = G, m.group_width = 1, m.group.resize(n);
  m.y.resize(n);
  const double b0 = zero_truncated ? 5.0 : 0.8;
  for (int i = 0; i < n; ++i) {
    x[i] = r.norm(), w[i] = r.unif() - 0.5;
    m.group[i] = static_cast<int>(r.next() % G);
    const double mu = std::exp(b0 + 0.5 * x[i] + u[m.group[i]]), theta = std::exp(0.7 + 0.5 * w[i]);
    if (zero_truncated) {
      do {  // the gamma-Poisson mixture by the normal approximation of a large Poisson count, redrawn at zero
        const double lambda = r.gamma(theta + 1.0) * mu / theta;
        m.y[i] = std::max(0.0, std::floor(lambda + std::sqrt(lambda) * r.norm() + 0.5));
      } while (m.y[i] == 0.0);
    } else {  // Knuth's product of uniforms, for the small means used here
      const double L = std::exp(-r.gamma(theta + 1.0) * mu / theta);
      int k = 0;
      for (double p = r.unif(); p > L; p *= r.unif()) ++k;
      m.y[i] = k;
    }
  }
  m.design = {le::design_column(0, one, 0), le::design_column(0, x, 1), le::design_column(1, one, 2),
              le::design_column(1, w, 3), le::design_group_effect(m, 0, one, 0)};
  m.nodes = {log_node(0), log_node(1)};
  m.param_value = {2, 3};
  if (zero_truncated)
    m.distrib_instance = le::make_row_distrib_instance(ld::truncated(ld::negbin2_distrib{1.0, 1.0}, 0.5, ld::distrib_infinity));
  return m;
}

template <class List>
int fit(const std::string& model, const le::row_model_spec& s, int reps) {
  const auto m = le::build_row_model(s, 2, 16);
  const std::vector<le::penalty_term> pen = {engine_test::group_gaussian_prior(s, 0, 0, 1.0)};
  const std::vector<le::penalty_hyperparameter> hyper = {{engine_test::log_link()}};
  const auto x0 = le::row_model_start_value<List>(m);
  lo::optimizer_vector uv("u0", 2);
  uv(0) = std::log(0.5), uv(1) = x0[2];
  lo::newton_optimizer<> inner;
  inner.stop_rule.tolerance = 1e-15;
  lo::newton_optimizer<> outer;
  outer.stop_rule.tolerance = 1e-12;
  const char* info = std::getenv("ENGINE_REML_INFO");
  const bool expected = info && std::string(info) == "expected";
  double best = 1e300;
  le::marginal_fit_report r;
  for (int k = 0; k < reps; ++k) {
    le::laplace_marginal_criterion<List> crit(m, pen, hyper, {2}, {}, x0, inner);
    if (expected) crit.set_determinant_information(le::marginal_determinant_information::expected);
    const auto t0 = std::chrono::steady_clock::now();
    r = le::fit_marginal(crit, uv, outer);
    best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  }
  const auto& c = r.counts;
  std::printf("exec %s, model %s, n %d, coordinates %d, determinant %s\n", Kokkos::DefaultExecutionSpace::name(), model.c_str(),
              m.view.n, m.n_coordinates(), expected ? "expected" : "observed");
  std::printf("FIT best %.6f s of %d, status %d, outer iterations %d, criterion %.17g\n", best, reps,
              static_cast<int>(r.optimizer.status), r.optimizer.iterations, r.optimizer.value);
  std::printf("COUNTS evaluations %ld %ld %ld, inner fits %ld (failures %ld, stalls %ld, not pd %ld, expected not pd %ld), outer passes %ld %ld; "
              "inner kernels value %ld gradient %ld observed %ld expected %ld (fallbacks %ld)\n",
              c.evaluations[0], c.evaluations[1], c.evaluations[2], c.inner_fits, c.inner_failures, c.inner_stalls,
              c.not_positive_definite, c.expected_not_positive_definite, c.outer_passes[0], c.outer_passes[1],
              c.inner_kernels.calls[0], c.inner_kernels.calls[1], c.inner_kernels.calls[2], c.inner_kernels.calls[3],
              c.inner_kernels.expected_fallbacks);
  std::printf("TIME (last run) inner %.6f s, curvature at the inner minimum %.6f s, host algebra %.6f s, outer passes %.6f s, "
              "penalties %.6f s\n",
              c.seconds_inner, c.seconds_observed, c.seconds_algebra, c.seconds_passes, c.seconds_penalties);
  for (int a = 0; a < 2; ++a) std::printf("OUTER %d %.17g\n", a, r.optimizer.point(a));
  return 0;
}

int run(int argc, char** argv) {
  const std::string model = argc > 1 ? argv[1] : "";
  if (model != "nb" && model != "ztnb") {
    std::fprintf(stderr, "usage: engine_reml_fit_discrete nb|ztnb [n] [G] [reps]\n");
    return 1;
  }
  const int n = argc > 2 ? std::atoi(argv[2]) : 20000, G = argc > 3 ? std::atoi(argv[3]) : 50;
  const int reps = argc > 4 ? std::atoi(argv[4]) : 3;
  if (model == "nb") return fit<le::distrib_list<ld::negbin2_distrib>>(model, nb_spec(n, G, false), reps);
  return fit<le::distrib_list<ld::truncated_distrib<ld::negbin2_distrib>>>(model, nb_spec(n, G, true), reps);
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
