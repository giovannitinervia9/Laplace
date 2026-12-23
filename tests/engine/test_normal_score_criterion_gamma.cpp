// Engine Laplace marginal criterion test for gaussian1 + gamma1 normal-score random effects
// against the mpmath reference in engine_normal_score.csv.
#include "normal_score_common.hpp"

namespace {

using namespace normal_score_criterion_test;

// Value, gradient, Hessian. Measured on gcc: value 2.5e-16, the larger of gradient and Hessian 6.4e-14 (centre) and 1.4e-14 (tail).
constexpr double bound_centre[3] = {2e-15, 1e-12, 1e-12};
constexpr double bound_tail[3] = {2e-15, 1e-11, 1e-12};

using PenGG = lpen::normal_score_penalty<ld::mvgaussian1_distrib<lpd::ar1_pdmat>, ld::gaussian1_distrib,
                                         ld::gamma1_distrib>;

void run_gaussian_gamma(const char* dataset, const double (&bound)[3]) {
  const PenGG pen(ld::mvgaussian1_distrib<lpd::ar1_pdmat>(lpd::ar1_pdmat(2)), ld::gaussian1_distrib{},
                  ld::gamma1_distrib{});
  const std::vector<int> source = {-1, 0, 1, 2, 3};
  const std::vector<double> value = {0.0, 0.0, 0.0, 0.0, 0.0};
  const std::vector<le::penalty_hyperparameter> hyper = {{log_link()}, {log_link()}, {log_link()}, {identity_link()}};
  criterion_case("gaussian_gamma", dataset, pen, source, value, hyper, bound);
}

}  // namespace

TEST_CASE("engine normal score criterion: gaussian_gamma centre") { run_gaussian_gamma("centre", bound_centre); }

TEST_CASE("engine normal score criterion: gaussian_gamma tail") { run_gaussian_gamma("tail", bound_tail); }
