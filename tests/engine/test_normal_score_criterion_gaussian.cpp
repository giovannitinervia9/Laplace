// Engine Laplace marginal criterion tests for Gaussian normal-score random effects:
//   - equivalence to distrib_penalty over unit_diagonal_scaled_pdmat<ar1_pdmat>;
//   - refusals for expected determinant information and for a kinked prior beside the penalty.
#include "normal_score_common.hpp"

#include <laplace/distrib/laplace1.hpp>
#include <laplace/distrib/univariate_as_multivariate.hpp>
#include <laplace/pdmat/unit_diagonal_scaled.hpp>
#include <laplace/penalty/distrib_penalty.hpp>
#include <laplace/penalty/independent_product_penalty.hpp>

#include <stdexcept>

namespace {

using namespace normal_score_criterion_test;

// Value, gradient, Hessian. Measured on gcc: 3.5e-16, 2.7e-15, 1.1e-15.
constexpr double bound_equal[3] = {2e-15, 2e-14, 2e-14};

using PenGaussNS = lpen::normal_score_penalty<ld::mvgaussian1_distrib<lpd::ar1_pdmat>, ld::gaussian1_distrib,
                                              ld::gaussian1_distrib>;
using ScaledAR1 = lpd::unit_diagonal_scaled_pdmat<lpd::ar1_pdmat>;
using PenGaussMV = lpen::distrib_penalty<ld::mvgaussian1_distrib<ScaledAR1>>;

}  // namespace

TEST_CASE("engine normal score criterion: gaussian margins match multivariate Gaussian penalty") {
  const auto table = read_reference_csv();
  const auto& y = table.at("gaussian_gamma,centre,y");
  const auto spec = poisson_model_spec(y);
  const auto model = le::build_row_model(spec, 1, 7);
  const auto reps = group_replicates(spec);

  const PenGaussNS pen_ns(ld::mvgaussian1_distrib<lpd::ar1_pdmat>(lpd::ar1_pdmat(2)), ld::gaussian1_distrib{},
                          ld::gaussian1_distrib{});
  const std::vector<le::penalty_term> pens_ns = {
      le::make_penalty_term(pen_ns, reps, {-1, 0, -1, 1, 2}, {0.0, 0.0, 0.0, 0.0, 0.0})};
  const std::vector<le::penalty_hyperparameter> hyper_ns = {{log_link()}, {log_link()}, {identity_link()}};

  const PenGaussMV pen_mv(ld::mvgaussian1_distrib<ScaledAR1>(ScaledAR1(lpd::ar1_pdmat(2))));
  const std::vector<le::penalty_term> pens_mv = {le::make_penalty_term(pen_mv, reps, {0, 1, 2}, {0.0, 0.0, 0.0})};
  const std::vector<le::penalty_hyperparameter> hyper_mv = {{identity_link()}, {identity_link()}, {identity_link()}};

  le::laplace_marginal_criterion<poisson_list> crit_ns(model, pens_ns, hyper_ns, {0}, {}, tight());
  le::laplace_marginal_criterion<poisson_list> crit_mv(model, pens_mv, hyper_mv, {0}, {}, tight());

  const std::vector<double> u = {std::log(0.3), std::log(0.4), 0.3, 3.0};
  const int A = crit_ns.n_outer();
  REQUIRE(A == 4);
  lo::optimizer_vector g_ns("g_ns", A), g_mv("g_mv", A);
  lo::dense_curvature_matrix H_ns("H_ns", A, A), H_mv("H_mv", A, A);
  const double V_ns = crit_ns.value_gradient_curvature(vec(u), g_ns, H_ns);
  const double V_mv = crit_mv.value_gradient_curvature(vec(u), g_mv, H_mv);
  REQUIRE(std::isfinite(V_ns));
  REQUIRE(std::isfinite(V_mv));

  const double err_V = std::abs(V_ns - V_mv) / std::abs(V_mv);
  double g_err = 0.0, g_scale = 0.0;
  for (int a = 0; a < A; ++a) {
    g_err = std::max(g_err, std::abs(g_ns(a) - g_mv(a)));
    g_scale = std::max(g_scale, std::abs(g_mv(a)));
  }
  const double err_g = g_err / g_scale;
  double H_err = 0.0, H_scale = 0.0;
  for (int a = 0; a < A; ++a) {
    for (int b = 0; b < A; ++b) {
      H_err = std::max(H_err, std::abs(H_ns(a, b) - H_mv(a, b)));
      H_scale = std::max(H_scale, std::abs(H_mv(a, b)));
    }
  }
  const double err_H = H_err / H_scale;

  MESSAGE("gaussian equivalence: rel_V=", err_V, ", rel_g=", err_g, ", rel_H=", err_H);
  CHECK(err_V <= bound_equal[0]);
  CHECK(err_g <= bound_equal[1]);
  CHECK(err_H <= bound_equal[2]);
}

TEST_CASE("engine normal score criterion: refusals for expected information and kinked prior") {
  const auto table = read_reference_csv();
  const auto& y = table.at("gaussian_gamma,centre,y");
  const auto spec = poisson_model_spec(y);
  const auto model = le::build_row_model(spec, 1, 7);
  const auto reps = group_replicates(spec);

  const PenGaussNS pen_ns(ld::mvgaussian1_distrib<lpd::ar1_pdmat>(lpd::ar1_pdmat(2)), ld::gaussian1_distrib{},
                          ld::gaussian1_distrib{});
  const std::vector<le::penalty_term> pens_ns = {
      le::make_penalty_term(pen_ns, reps, {-1, 0, -1, 1, 2}, {0.0, 0.0, 0.0, 0.0, 0.0})};
  const std::vector<le::penalty_hyperparameter> hyper_ns = {{log_link()}, {log_link()}, {identity_link()}};

  le::laplace_marginal_criterion<poisson_list> crit(model, pens_ns, hyper_ns, {0}, {}, tight());
  CHECK_THROWS_AS(crit.set_determinant_information(le::marginal_determinant_information::expected),
                  std::invalid_argument);

  // Laplace prior on b0 (coordinate 0) beside the normal-score penalty must be refused.
  using uam_laplace = ld::univariate_as_multivariate<ld::laplace1_distrib>;
  const lpen::distrib_penalty<uam_laplace> pen_lap{uam_laplace(ld::laplace1_distrib{})};
  const std::vector<le::penalty_term> pens_both = {
      le::make_penalty_term(pen_ns, reps, {-1, -1, -1, -1, 0}, {0.0, 0.3, 0.0, 0.4, 0.0}),
      le::make_penalty_term(pen_lap, {{0}}, {-1}, {1.0})};
  const std::vector<le::penalty_hyperparameter> hyper_one = {{identity_link()}};
  CHECK_THROWS_AS(le::laplace_marginal_criterion<poisson_list>(model, pens_both, hyper_one, {}, {}, tight()),
                  std::invalid_argument);
}
