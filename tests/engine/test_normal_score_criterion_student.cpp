// Engine Laplace marginal criterion test for gamma1 + student_t1 normal-score random effects
// against the mpmath reference in engine_normal_score.csv.
#include "normal_score_common.hpp"

namespace {

using namespace normal_score_criterion_test;

// Value, gradient, Hessian. Measured on gcc: value 2.5e-16, the larger of gradient and Hessian 9.9e-14 (centre) and 1.6e-12 (tail).
constexpr double bound_centre[3] = {2e-15, 1e-12, 1e-12};
constexpr double bound_tail[3] = {2e-15, 1e-11, 1e-12};

using PenGS = lpen::normal_score_penalty<ld::mvgaussian1_distrib<lpd::ar1_pdmat>, ld::gamma1_distrib,
                                         ld::student_t1_distrib>;

void run_gamma_student(const char* dataset, const double (&bound)[3]) {
  const PenGS pen(ld::mvgaussian1_distrib<lpd::ar1_pdmat>(lpd::ar1_pdmat(2)), ld::gamma1_distrib{},
                  ld::student_t1_distrib{});
  const std::vector<int> source = {0, 1, -1, 2, 3, 4};
  const std::vector<double> value = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  const std::vector<le::penalty_hyperparameter> hyper = {
      {log_link()}, {log_link()}, {log_link()}, {log_link()}, {identity_link()}};
  criterion_case("gamma_student", dataset, pen, source, value, hyper, bound);
}

}  // namespace

TEST_CASE("engine normal score criterion: gamma_student centre") { run_gamma_student("centre", bound_centre); }

TEST_CASE("engine normal score criterion: gamma_student tail") { run_gamma_student("tail", bound_tail); }
