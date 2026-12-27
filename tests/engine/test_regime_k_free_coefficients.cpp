// Laplace marginal criterion of hidden Markov chains (recursion_step_kind::regime) with model coefficients among the
// outer coordinates (more than four outer directions, scratch route), verified against central differences.
#include "regime_k_common.hpp"

#include <laplace/engine/marginal_criterion.hpp>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <string>
#include <vector>

namespace {
using namespace regime_k_test;
namespace lo = laplace::optimizers;

constexpr double gradient_bound = 1e-7;  // measured on gcc: 5.5e-8, the error of the differences
constexpr double hessian_bound = 4e-7;  // measured on gcc: 1.9e-7

lo::optimizer_vector vec(const std::vector<double>& v) {
  lo::optimizer_vector x("v", v.size());
  for (std::size_t j = 0; j < v.size(); ++j) x(j) = v[j];
  return x;
}

lo::newton_optimizer<> tight() {
  lo::newton_optimizer<> nt;
  nt.stop_rule.tolerance = 1e-15;
  return nt;
}

// largest |got - ref| over max(1, largest |ref|)
double object_error(const std::vector<double>& got, const std::vector<double>& ref) {
  REQUIRE(got.size() == ref.size());
  double worst = 0.0, scale = 1.0;
  for (std::size_t k = 0; k < got.size(); ++k) {
    CHECK(std::isfinite(got[k]));
    worst = std::max(worst, std::abs(got[k] - ref[k]));
    scale = std::max(scale, std::abs(ref[k]));
  }
  return worst / scale;
}

template <class List>
void check_free_coefficients(const std::string& label, const le::row_model_spec& spec, int n_params, int n_free,
                             const std::vector<double>& x0) {
  const auto m = le::build_row_model(spec, n_params);
  REQUIRE(static_cast<int>(x0.size()) == m.n_coordinates());
  const std::vector<le::penalty_term> pen = {engine_test::group_gaussian_prior(spec, 0, 0, 1.0)};
  const std::vector<le::penalty_hyperparameter> hyper = {{engine_test::log_link()}};
  std::vector<int> outer_coords(static_cast<std::size_t>(n_free));
  std::iota(outer_coords.begin(), outer_coords.end(), 0);
  const int A = n_free + 1;

  std::vector<double> u0(static_cast<std::size_t>(A));
  u0[0] = std::log(0.4);
  for (int j = 0; j < n_free; ++j) u0[static_cast<std::size_t>(1 + j)] = x0[static_cast<std::size_t>(j)];

  le::laplace_marginal_criterion<List> crit(m, pen, hyper, outer_coords, {}, x0, tight());
  lo::optimizer_vector g("g", A);
  lo::dense_curvature_matrix H("H", A, A);
  const double v0 = crit.value_gradient_curvature(vec(u0), g, H);
  REQUIRE(std::isfinite(v0));

  constexpr double h = 1e-5;
  std::vector<double> g_got(static_cast<std::size_t>(A)), g_fd(static_cast<std::size_t>(A));
  std::vector<double> H_got(static_cast<std::size_t>(A) * A), H_fd(static_cast<std::size_t>(A) * A);
  for (int a = 0; a < A; ++a) {
    g_got[static_cast<std::size_t>(a)] = g(a);
    for (int b = 0; b < A; ++b) H_got[static_cast<std::size_t>(a) * A + b] = H(a, b);
  }

  for (int a = 0; a < A; ++a) {
    std::vector<double> up = u0, um = u0;
    up[static_cast<std::size_t>(a)] += h;
    um[static_cast<std::size_t>(a)] -= h;
    lo::optimizer_vector gp("gp", A), gm("gm", A);
    const double vp = crit.value_gradient(vec(up), gp);
    const double vm = crit.value_gradient(vec(um), gm);
    REQUIRE(std::isfinite(vp));
    REQUIRE(std::isfinite(vm));
    g_fd[static_cast<std::size_t>(a)] = (vp - vm) / (2.0 * h);
    for (int b = 0; b < A; ++b) H_fd[static_cast<std::size_t>(b) * A + a] = (gp(b) - gm(b)) / (2.0 * h);
  }

  const double eg = object_error(g_got, g_fd);
  const double eH = object_error(H_got, H_fd);
  MESSAGE(label << " (" << A << " dirs): g fd error " << eg << ", H fd error " << eH);
  CHECK(eg <= gradient_bound);
  CHECK(eH <= hessian_bound);
}

}  // namespace

TEST_CASE("engine regime free coefficients: 3 states criterion gradient and Hessian with 13 outer directions") {
  const auto s = regime_k_spec(3, read_data("engine_regime_k3_inner_data.csv"));
  const int N = s.n_global + s.n_groups * s.group_width;
  const inner_reference r = read_inner_reference("engine_regime_k3_inner.csv", N);
  check_free_coefficients<regime3_distribs>("regime K = 3 free coefficients", s, poisson_mixture3::n_params, 12, r.x);
}

TEST_CASE("engine regime free coefficients: 2 states criterion gradient and Hessian with 7 outer directions") {
  le::row_model_spec s = regime2_vector_spec();
  s.n_global = 6;
  s.reduction.recursion.step_slot = {4, 5};
  const std::vector<double> one(s.y.size(), 1.0);
  s.design.resize(4);
  s.design.push_back(le::design_group_effect(s, 0, one, 0));
  s.design.push_back(le::design_group_effect(s, 1, one, 0));
  const std::vector<double> x0 = {0.1, 0.25, 1.4, 0.35, 1.5, 1.8, 0.1, -0.2, 0.05};
  check_free_coefficients<regime_test::regime_distribs>("regime K = 2 free coefficients", s,
                                                        regime_test::poisson_mixture::n_params, 6, x0);
}

TEST_CASE("engine regime free coefficients: the stationary law at the first unit, 3 and 2 states") {
  le::row_model_spec s = regime_k_spec(3, read_data("engine_regime_k3_inner_data.csv"));
  s.reduction.recursion.start = le::row_recursion_start::stationary_law;
  const inner_reference r = read_inner_reference("engine_regime_k3_inner.csv", s.n_global + s.n_groups * s.group_width);
  check_free_coefficients<regime3_distribs>("stationary law, K = 3", s, poisson_mixture3::n_params, 12, r.x);

  // 2 states, the second transition coordinate a random effect of the series
  le::row_model_spec t = regime2_vector_spec();
  t.reduction.recursion.start = le::row_recursion_start::stationary_law;
  t.reduction.recursion.step_slot = {4, t.n_global};
  check_free_coefficients<regime_test::regime_distribs>("stationary law, K = 2, a random effect in the transitions", t,
                                                        regime_test::poisson_mixture::n_params, 5,
                                                        {0.1, 0.25, 1.4, 0.35, 1.5, 0.1, -0.2, 0.05});
}
