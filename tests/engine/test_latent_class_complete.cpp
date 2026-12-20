// The complete-data information of a latent class per group, sum_g sum_k p_gk (-hess A_gk)
// (row_quantity::complete_data_information), against the mpmath reference from the definition
// (tools/reference/engine_latent_class_reference.py, engine_latent_class_complete_<m>.csv), and its use as the inner
// fit's curvature where the observed information has no factor under row_curvature::observed_else_expected: written
// when it has a positive definite factor (Poisson K = 2, whose components' curvature is never negative), the observed
// matrix kept when it has none (Gaussian K = 2 with log sigma, whose components' curvature is indefinite away from
// their mode).
#include "latent_class_common.hpp"

#include <laplace/engine/inner_fit.hpp>
#include <laplace/optimizers/newton.hpp>

#include <cmath>
#include <vector>

namespace {
using namespace latent_class_test;
namespace lo = laplace::optimizers;

std::vector<double> read_complete(const std::string& name, int N) {
  std::vector<double> C(static_cast<std::size_t>(N) * N, 0.0);
  for (const auto& c : read_csv("engine_latent_class_complete_" + name + ".csv")) {
    const int i = std::stoi(c[1]), j = std::stoi(c[2]);
    C[i * N + j] = C[j * N + i] = hex(c[3]) + hex(c[4]);
  }
  return C;
}

template <class D>
void check_complete(const std::string& name, double bound) {
  const le::row_model m = le::build_row_model(latent_reference_spec(name), D::n_params);
  const std::vector<double> x = read_inner(name).x;
  const auto a = run<D>(m, x, le::row_quantity::complete_data_information);
  const auto o = run<D>(m, x, le::row_quantity::observed_information);
  const auto C = dense_information(m, a);
  const double e = worst_relative(C, read_complete(name, m.n_coordinates()));
  MESSAGE(name << ": complete-data information against mpmath " << e);
  CHECK(e <= bound);
  // the value and the gradient are the observed pass's
  CHECK(a.value == o.value);
  CHECK(worst_relative(a.gradient, o.gradient) == 0.0);
  for (double v : C) CHECK(std::isfinite(v));
}

lo::optimizer_vector vec(const std::vector<double>& v) {
  lo::optimizer_vector x("v", v.size());
  for (std::size_t j = 0; j < v.size(); ++j) x(j) = v[j];
  return x;
}

double min_eigen_sign(const std::vector<double>& H, int N) {  // the last pivot of an unpivoted LDL', or the first <= 0
  std::vector<double> A = H;
  for (int k = 0; k < N; ++k) {
    const double d = A[k * N + k];
    if (d <= 0.0) return d;
    for (int i = k + 1; i < N; ++i)
      for (int j = k + 1; j < N; ++j) A[i * N + j] -= A[i * N + k] * A[k * N + j] / d;
  }
  return 1.0;
}

template <class D>
std::vector<double> written_curvature(le::row_model_objective<latent_list<D>, lo::dense_curvature_matrix>& o,
                                      const std::vector<double>& x) {
  const int N = static_cast<int>(x.size());
  lo::optimizer_vector g("g", N);
  lo::dense_curvature_matrix H("H", N, N);
  o.value_gradient_curvature(vec(x), g, H);
  std::vector<double> h(static_cast<std::size_t>(N) * N);
  for (int i = 0; i < N; ++i)
    for (int j = 0; j < N; ++j) h[i * N + j] = H(i, j);
  return h;
}

// tau = 0.4 on the random intercepts, as in the criterion's reference
std::vector<le::penalty_term> intercept_prior(const le::row_model_spec& s) {
  return {engine_test::group_gaussian_prior(s, 0, -1, 0.4)};
}

std::vector<double> add_prior(std::vector<double> H, const le::row_model_spec& s, int N) {
  for (int g = 0; g < s.n_groups; ++g) H[(s.n_global + g) * (N + 1)] += 1.0 / (0.4 * 0.4);
  return H;
}
}  // namespace

TEST_CASE("latent class: the complete-data information against mpmath") {
  // gcc, 8 threads: p2 1.7e-15, p3 1.8e-15, g2 3.6e-15
  check_complete<p2_mixture>("p2", 1e-14);
  check_complete<p3_mixture>("p3", 1e-14);
  check_complete<g2_mixture>("g2", 2e-14);
}

TEST_CASE("latent class: the complete-data information replaces an observed one without a factor") {
  const auto s = latent_reference_spec("p2");
  const auto m = le::build_row_model(s, p2_mixture::n_params);
  const int N = m.n_coordinates();
  // a point where the penalized observed information is indefinite (mpmath: least eigenvalue -22.8) and the
  // complete-data one is positive definite (least eigenvalue 1.39)
  const std::vector<double> x = {0.48, -0.14, 1.40, -0.04, 0.56, 0.12, -0.38, -0.42, 0.0, -0.10, 0.13};
  const auto obs = add_prior(dense_information(m, run<p2_mixture>(m, x, le::row_quantity::observed_information)), s, N);
  const auto cd = add_prior(dense_information(m, run<p2_mixture>(m, x, le::row_quantity::complete_data_information)), s, N);
  REQUIRE(min_eigen_sign(obs, N) <= 0.0);
  REQUIRE(min_eigen_sign(cd, N) > 0.0);
  le::row_model_objective<latent_list<p2_mixture>, lo::dense_curvature_matrix> o(
      m, intercept_prior(s), {}, le::row_curvature::observed_else_expected);
  const auto H = written_curvature<p2_mixture>(o, x);
  CHECK(worst_relative(H, cd) <= 1e-15);
  CHECK(o.counts().expected_unavailable == 1);
  CHECK(o.counts().complete_data_fallbacks == 1);
  CHECK(o.counts().calls[4] == 1);
  CHECK(o.factorized_curvature() != nullptr);  // the factor of the matrix written, handed to Newton

  // an inner fit from there reaches the criterion reference's mode at tau = 0.4
  std::vector<double> xhat;
  for (const auto& c : read_csv("engine_latent_class_criterion_p2.csv"))
    if (c[0] == "xhat") xhat.push_back(hex(c[2]) + hex(c[3]));
  REQUIRE(static_cast<int>(xhat.size()) == N);
  lo::newton_optimizer<> nt;
  nt.stop_rule.tolerance = 1e-15;
  const auto r = le::fit_inner(o, vec(x), nt);
  REQUIRE(lo::optimizer_succeeded(r.optimizer.status));
  double ex = 0.0;
  for (int j = 0; j < N; ++j)
    ex = std::max(ex, std::abs(r.optimizer.point(j) - xhat[j]) / std::max(1.0, std::abs(xhat[j])));
  MESSAGE("p2 inner fit from an indefinite start: xhat error " << ex << ", complete-data fallbacks "
                                                              << r.kernels.complete_data_fallbacks << " of "
                                                              << r.kernels.expected_unavailable);
  CHECK(ex <= 1e-12);
  CHECK(r.kernels.complete_data_fallbacks >= 1);
}

TEST_CASE("latent class: an indefinite complete-data information leaves the observed one in place") {
  const auto s = latent_reference_spec("g2");
  const auto m = le::build_row_model(s, g2_mixture::n_params);
  const int N = m.n_coordinates();
  // a point where both are indefinite (mpmath: least eigenvalues -10.4 and -3.49): a Gaussian's curvature in
  // (mu, log sigma) is not positive semidefinite away from its mode
  const std::vector<double> x = {1.08, 0.59, 1.47, -1.19, 0.15, 0.10, 0.85, -1.01, 0.23, -0.69};
  const auto obs = dense_information(m, run<g2_mixture>(m, x, le::row_quantity::observed_information));
  const auto cd = dense_information(m, run<g2_mixture>(m, x, le::row_quantity::complete_data_information));
  REQUIRE(min_eigen_sign(obs, N) <= 0.0);
  REQUIRE(min_eigen_sign(cd, N) <= 0.0);
  le::row_model_objective<latent_list<g2_mixture>, lo::dense_curvature_matrix> o(
      m, {}, {}, le::row_curvature::observed_else_expected);
  const auto H = written_curvature<g2_mixture>(o, x);
  CHECK(worst_relative(H, obs) == 0.0);
  CHECK(o.counts().expected_unavailable == 1);
  CHECK(o.counts().complete_data_fallbacks == 0);
  CHECK(o.counts().calls[4] == 1);
  CHECK(o.factorized_curvature() == nullptr);
}

TEST_CASE("latent class: the complete-data information is refused on a model without latent classes") {
  auto s = latent_reference_spec("p3");
  s.reduction.kind = le::row_reduction_kind::sum;
  s.latent_classes = 0;
  const auto m = le::build_row_model(s, p3_mixture::n_params);
  CHECK_THROWS_AS(run<p3_mixture>(m, read_inner("p3").x, le::row_quantity::complete_data_information),
                  std::invalid_argument);
}
