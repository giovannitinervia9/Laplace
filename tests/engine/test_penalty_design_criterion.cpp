// Equivalence tests for penalty_design.hpp inside laplace_marginal_criterion:
//   - intercept-only design matches common hyperparameters (multivariate Gaussian and normal-score);
//   - two-level factor design matches one penalty_term per level;
//   - intercept-and-difference coding matches the linear reparameterization T of the two levels.
#include "normal_score_common.hpp"

#include <laplace/engine/penalty_design.hpp>
#include <laplace/pdmat/unit_diagonal_scaled.hpp>
#include <laplace/penalty/distrib_penalty.hpp>

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

namespace {

using namespace normal_score_criterion_test;

constexpr double bound_equal = 1e-14;

using ScaledAR1 = lpd::unit_diagonal_scaled_pdmat<lpd::ar1_pdmat>;
using PenGaussMV = lpen::distrib_penalty<ld::mvgaussian1_distrib<ScaledAR1>>;
using PenGaussNS =
    lpen::normal_score_penalty<ld::mvgaussian1_distrib<lpd::ar1_pdmat>, ld::gaussian1_distrib, ld::gaussian1_distrib>;

struct crit_result {
  double V = 0.0;
  std::vector<double> g;
  std::vector<double> H;  // row-major A x A
};

crit_result eval_criterion(const le::row_model& model, const std::vector<le::penalty_term>& pens,
                           const std::vector<le::penalty_hyperparameter>& hyper, const std::vector<double>& u) {
  le::laplace_marginal_criterion<poisson_list> crit(model, pens, hyper, {0}, {}, tight());
  const int A = crit.n_outer();
  REQUIRE(A == static_cast<int>(u.size()));
  lo::optimizer_vector g("g", A);
  lo::dense_curvature_matrix H("H", A, A);
  const double V = crit.value_gradient_curvature(vec(u), g, H);
  REQUIRE(std::isfinite(V));
  crit_result r;
  r.V = V;
  r.g.resize(static_cast<std::size_t>(A));
  r.H.resize(static_cast<std::size_t>(A) * static_cast<std::size_t>(A));
  for (int a = 0; a < A; ++a) {
    r.g[static_cast<std::size_t>(a)] = g(a);
    for (int b = 0; b < A; ++b) r.H[static_cast<std::size_t>(a) * A + b] = H(a, b);
  }
  return r;
}

void compare_results(const std::string& label, const crit_result& got, const crit_result& ref) {
  REQUIRE(got.g.size() == ref.g.size());
  REQUIRE(got.H.size() == ref.H.size());
  const double err_V = std::abs(got.V - ref.V) / std::max(1.0, std::abs(ref.V));
  double g_err = 0.0, g_scale = 0.0;
  for (std::size_t a = 0; a < ref.g.size(); ++a) {
    g_err = std::max(g_err, std::abs(got.g[a] - ref.g[a]));
    g_scale = std::max(g_scale, std::abs(ref.g[a]));
  }
  const double err_g = g_err / std::max(1.0, g_scale);
  double H_err = 0.0, H_scale = 0.0;
  for (std::size_t i = 0; i < ref.H.size(); ++i) {
    H_err = std::max(H_err, std::abs(got.H[i] - ref.H[i]));
    H_scale = std::max(H_scale, std::abs(ref.H[i]));
  }
  const double err_H = H_err / std::max(1.0, H_scale);

  MESSAGE(label, ": rel_V=", err_V, ", rel_g=", err_g, ", rel_H=", err_H);
  CHECK(err_V <= bound_equal);
  CHECK(err_g <= bound_equal);
  CHECK(err_H <= bound_equal);
}

}  // namespace

TEST_CASE("penalty design: intercept only equals the common hyperparameters") {
  const auto table = read_reference_csv();
  const auto& y = table.at("gaussian_gamma,centre,y");
  const auto spec = poisson_model_spec(y);
  const auto model = le::build_row_model(spec, 1, 7);
  const auto reps = group_replicates(spec);
  const std::vector<double> ones(reps.size(), 1.0);
  const std::vector<double> u = {std::log(0.3), std::log(0.4), 0.3, 3.0};

  // Gaussian prior B
  const PenGaussMV pen_mv(ld::mvgaussian1_distrib<ScaledAR1>(ScaledAR1(lpd::ar1_pdmat(2))));
  const std::vector<le::penalty_term> ref_mv = {le::make_penalty_term(pen_mv, reps, {0, 1, 2}, {0.0, 0.0, 0.0})};
  const std::vector<le::penalty_hyperparameter> hyper_id(3);
  const std::vector<le::hyperparameter_design> design_mv = {
      {identity_link(), {0}, ones, 0.0},
      {identity_link(), {1}, ones, 0.0},
      {identity_link(), {2}, ones, 0.0},
  };
  const auto des_mv = le::make_design_penalty_terms(pen_mv, reps, design_mv);
  REQUIRE(des_mv.size() == 1);
  compare_results("intercept-only mvgaussian", eval_criterion(model, des_mv, hyper_id, u),
                  eval_criterion(model, ref_mv, hyper_id, u));

  // Normal-score penalty with two Gaussian margins (locations fixed at 0)
  const PenGaussNS pen_ns(ld::mvgaussian1_distrib<lpd::ar1_pdmat>(lpd::ar1_pdmat(2)), ld::gaussian1_distrib{},
                          ld::gaussian1_distrib{});
  const std::vector<le::penalty_term> ref_ns = {
      le::make_penalty_term(pen_ns, reps, {-1, 0, -1, 1, 2}, {0.0, 0.0, 0.0, 0.0, 0.0})};
  const std::vector<le::penalty_hyperparameter> hyper_ns_ref = {{log_link()}, {log_link()}, {identity_link()}};
  const std::vector<le::hyperparameter_design> design_ns = {
      {identity_link(), {}, {}, 0.0},
      {log_link(), {0}, ones, 0.0},
      {identity_link(), {}, {}, 0.0},
      {log_link(), {1}, ones, 0.0},
      {identity_link(), {2}, ones, 0.0},
  };
  const auto des_ns = le::make_design_penalty_terms(pen_ns, reps, design_ns);
  REQUIRE(des_ns.size() == 1);
  compare_results("intercept-only normal_score gaussian", eval_criterion(model, des_ns, hyper_id, u),
                  eval_criterion(model, ref_ns, hyper_ns_ref, u));
}

TEST_CASE("penalty design: a two-level factor equals one term per level") {
  const auto table = read_reference_csv();
  const auto& y = table.at("gaussian_gamma,centre,y");
  const auto spec = poisson_model_spec(y);
  const auto model = le::build_row_model(spec, 1, 7);
  const auto reps = group_replicates(spec);
  const std::vector<double> ones(reps.size(), 1.0);

  const PenGaussMV pen_mv(ld::mvgaussian1_distrib<ScaledAR1>(ScaledAR1(lpd::ar1_pdmat(2))));
  // Groups 0, 2 at level 0; groups 1, 3 at level 1.
  const std::vector<double> dummy_sd1 = {1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0};
  const std::vector<le::hyperparameter_design> design = {
      {identity_link(), {0, 1}, dummy_sd1, 0.0},
      {identity_link(), {2}, ones, 0.0},
      {identity_link(), {3}, ones, 0.0},
  };
  const auto des_terms = le::make_design_penalty_terms(pen_mv, reps, design);
  REQUIRE(des_terms.size() == 2);

  const std::vector<le::penalty_term> ref_terms = {
      le::make_penalty_term(pen_mv, {reps[0], reps[2]}, {0, 2, 3}, {0.0, 0.0, 0.0}),
      le::make_penalty_term(pen_mv, {reps[1], reps[3]}, {1, 2, 3}, {0.0, 0.0, 0.0}),
  };
  const std::vector<le::penalty_hyperparameter> hyper(4);
  const std::vector<double> u = {std::log(0.3), std::log(0.5), std::log(0.4), 0.3, 3.0};
  compare_results("two-level factor", eval_criterion(model, des_terms, hyper, u),
                  eval_criterion(model, ref_terms, hyper, u));
}

TEST_CASE("penalty design: intercept and difference") {
  const auto table = read_reference_csv();
  const auto& y = table.at("gaussian_gamma,centre,y");
  const auto spec = poisson_model_spec(y);
  const auto model = le::build_row_model(spec, 1, 7);
  const auto reps = group_replicates(spec);
  const std::vector<double> ones(reps.size(), 1.0);

  const PenGaussMV pen_mv(ld::mvgaussian1_distrib<ScaledAR1>(ScaledAR1(lpd::ar1_pdmat(2))));
  // Reference: two levels (lvl0, lvl1, s2, eta, b0).
  const std::vector<le::penalty_term> ref_terms = {
      le::make_penalty_term(pen_mv, {reps[0], reps[2]}, {0, 2, 3}, {0.0, 0.0, 0.0}),
      le::make_penalty_term(pen_mv, {reps[1], reps[3]}, {1, 2, 3}, {0.0, 0.0, 0.0}),
  };
  // Intercept and difference: rows (1, 0) for groups 0, 2 and (1, 1) for groups 1, 3.
  const std::vector<double> diff_sd1 = {1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0};
  const std::vector<le::hyperparameter_design> design = {
      {identity_link(), {0, 1}, diff_sd1, 0.0},
      {identity_link(), {2}, ones, 0.0},
      {identity_link(), {3}, ones, 0.0},
  };
  const auto des_terms = le::make_design_penalty_terms(pen_mv, reps, design);
  REQUIRE(des_terms.size() == 2);

  const std::vector<le::penalty_hyperparameter> hyper(4);
  const std::vector<double> u_diff = {std::log(0.3), std::log(0.5) - std::log(0.3), std::log(0.4), 0.3, 3.0};
  const std::vector<double> u_lvl = {u_diff[0], u_diff[0] + u_diff[1], u_diff[2], u_diff[3], u_diff[4]};

  const auto r_diff = eval_criterion(model, des_terms, hyper, u_diff);
  const auto r_lvl = eval_criterion(model, ref_terms, hyper, u_lvl);

  // T maps u_diff -> u_lvl: T = I + e_1 e_0^T.
  constexpr int A = 5;
  double T[A][A] = {};
  for (int i = 0; i < A; ++i) T[i][i] = 1.0;
  T[1][0] = 1.0;

  crit_result expected;
  expected.V = r_lvl.V;
  expected.g.assign(A, 0.0);
  expected.H.assign(A * A, 0.0);
  for (int a = 0; a < A; ++a) {
    for (int i = 0; i < A; ++i) expected.g[static_cast<std::size_t>(a)] += T[i][a] * r_lvl.g[static_cast<std::size_t>(i)];
    for (int b = 0; b < A; ++b) {
      double s = 0.0;
      for (int i = 0; i < A; ++i)
        for (int j = 0; j < A; ++j) s += T[i][a] * r_lvl.H[static_cast<std::size_t>(i) * A + j] * T[j][b];
      expected.H[static_cast<std::size_t>(a) * A + b] = s;
    }
  }
  compare_results("intercept and difference", r_diff, expected);
}
