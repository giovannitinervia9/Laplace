// Engine Laplace marginal criterion limit and equivalence tests for Student t coupled normal-score effects:
//   - large nu approaches the Gaussian coupling in value, gradient and Hessian;
//   - Student t margins sharing nu with the Student t coupling match distrib_penalty over mvstudent_t1_distrib.
#include "normal_score_common.hpp"
#include "../../src/model/block_laws/effect_density_penalty.hpp"

#include <laplace/distrib/mvgaussian1.hpp>
#include <laplace/distrib/mvstudent_t1.hpp>
#include <laplace/pdmat/unit_diagonal_scaled.hpp>
#include <laplace/penalty/distrib_penalty.hpp>
#include <laplace/penalty/student_score_coupling.hpp>

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

namespace {

using namespace normal_score_criterion_test;

using student_e = ld::mvstudent_t1_distrib<lpd::ar1_pdmat>;
using coupling = lpen::student_score_coupling<student_e>;
using gauss_coupling = ld::mvgaussian1_distrib<lpd::ar1_pdmat>;
using coded_student =
    lpen::coded_normal_score_penalty<coupling, ld::student_t1_distrib, ld::gamma1_distrib, ld::gaussian1_distrib>;
using coded_gauss =
    lpen::coded_normal_score_penalty<gauss_coupling, ld::student_t1_distrib, ld::gamma1_distrib, ld::gaussian1_distrib>;
template <class P>
using score_density = laplace::model::detail_block::effect_density_penalty<P>;

using scaled_ar1 = lpd::unit_diagonal_scaled_pdmat<lpd::ar1_pdmat>;
using mv_student_pen = lpen::distrib_penalty<ld::mvstudent_t1_distrib<scaled_ar1>>;

// value, gradient, Hessian: 1.2e-7, 3.5e-7, 6.5e-7 on gcc, of order 1 / nu
constexpr double bound_limit[3] = {1e-6, 2e-6, 4e-6};
// value, gradient, Hessian: 0, 8.3e-17, 4.7e-16 on gcc
constexpr double bound_student[3] = {1e-14, 1e-13, 1e-13};

void compare_criteria(const std::string& label, le::laplace_marginal_criterion<poisson_list>& crit_a,
                      le::laplace_marginal_criterion<poisson_list>& crit_b, const std::vector<double>& u,
                      const double (&bound)[3]) {
  const int A = crit_a.n_outer();
  REQUIRE(A == crit_b.n_outer());
  REQUIRE(A == static_cast<int>(u.size()));

  lo::optimizer_vector ga("ga", A), gb("gb", A);
  lo::dense_curvature_matrix Ha("Ha", A, A), Hb("Hb", A, A);
  const double Va = crit_a.value_gradient_curvature(vec(u), ga, Ha);
  const double Vb = crit_b.value_gradient_curvature(vec(u), gb, Hb);
  REQUIRE(std::isfinite(Va));
  REQUIRE(std::isfinite(Vb));

  const double err_V = std::abs(Va - Vb) / std::abs(Vb);
  double g_err = 0.0, g_scale = 0.0;
  for (int a = 0; a < A; ++a) {
    g_err = std::max(g_err, std::abs(ga(a) - gb(a)));
    g_scale = std::max(g_scale, std::abs(gb(a)));
  }
  const double err_g = g_err / (g_scale > 0.0 ? g_scale : 1.0);

  double H_err = 0.0, H_scale = 0.0;
  for (int a = 0; a < A; ++a) {
    for (int b = 0; b < A; ++b) {
      H_err = std::max(H_err, std::abs(Ha(a, b) - Hb(a, b)));
      H_scale = std::max(H_scale, std::abs(Hb(a, b)));
    }
  }
  const double err_H = H_err / (H_scale > 0.0 ? H_scale : 1.0);

  MESSAGE(label, ": rel_V=", err_V, ", rel_g=", err_g, ", rel_H=", err_H);
  CHECK(err_V <= bound[0]);
  CHECK(err_g <= bound[1]);
  CHECK(err_H <= bound[2]);
}

}  // namespace

TEST_CASE("engine student score criterion: a large nu gives the Gaussian coupling") {
  const auto y = read_reference_csv().at("gamma_student,centre,y");
  const auto spec = poisson_model_spec(y);
  const auto model = le::build_row_model(spec, 1, 7);
  const auto reps = group_replicates(spec);

  const auto pen_s = score_density<coded_student>(coded_student(coupling(student_e(lpd::ar1_pdmat(2))), {2, 1}));
  const auto pen_g = score_density<coded_gauss>(coded_gauss(gauss_coupling(lpd::ar1_pdmat(2)), {2, 1}));

  const std::vector<le::penalty_term> terms_s = {
      le::make_penalty_term(pen_s, reps, {-1, 0, 1, 2, 3, -1}, {0.0, 0.0, 0.0, 0.0, 0.0, 1e8})};
  const std::vector<le::penalty_term> terms_g = {
      le::make_penalty_term(pen_g, reps, {-1, 0, 1, 2, 3}, {0.0, 0.0, 0.0, 0.0, 0.0})};
  const std::vector<le::penalty_hyperparameter> hyper = {
      {log_link()}, {log_link()}, {log_link()}, {identity_link()}};

  le::laplace_marginal_criterion<poisson_list> crit_s(model, terms_s, hyper, {0}, {}, tight());
  le::laplace_marginal_criterion<poisson_list> crit_g(model, terms_g, hyper, {0}, {}, tight());

  const std::vector<double> u = {std::log(0.3), std::log(1.0), std::log(0.4), 0.3, 0.5};
  compare_criteria(std::string("engine large nu limit"), crit_s, crit_g, u, bound_limit);
}

TEST_CASE("engine student score criterion: Student t effects with one nu are the multivariate Student t") {
  const auto y = read_reference_csv().at("gamma_student,centre,y");
  const auto spec = poisson_model_spec(y);
  const auto model = le::build_row_model(spec, 1, 7);
  const auto reps = group_replicates(spec);

  const auto pen_ns = score_density<coded_student>(coded_student(coupling(student_e(lpd::ar1_pdmat(2))), {0, 0}));
  const std::vector<le::penalty_term> terms_ns = {
      le::make_penalty_term(pen_ns, reps, {-1, 0, 3, -1, 1, 3, 2, 3}, std::vector<double>(8, 0.0))};
  const std::vector<le::penalty_hyperparameter> hyper_ns = {
      {log_link()}, {log_link()}, {identity_link()}, {log_link()}};

  // unit_diagonal_scaled_pdmat<ar1_pdmat> takes (log sigma_1, log sigma_2, eta), followed by nu in mvstudent_t1.
  const mv_student_pen pen_mv(ld::mvstudent_t1_distrib<scaled_ar1>(scaled_ar1(lpd::ar1_pdmat(2))));
  const std::vector<le::penalty_term> terms_mv = {
      le::make_penalty_term(pen_mv, reps, {0, 1, 2, 3}, {0.0, 0.0, 0.0, 0.0})};
  const std::vector<le::penalty_hyperparameter> hyper_mv = {
      {identity_link()}, {identity_link()}, {identity_link()}, {log_link()}};

  le::laplace_marginal_criterion<poisson_list> crit_ns(model, terms_ns, hyper_ns, {0}, {}, tight());
  le::laplace_marginal_criterion<poisson_list> crit_mv(model, terms_mv, hyper_mv, {0}, {}, tight());

  const std::vector<double> u = {std::log(0.5), std::log(0.4), 0.4, std::log(5.0), 0.5};
  compare_criteria(std::string("engine mvstudent equivalence"), crit_ns, crit_mv, u, bound_student);
}
