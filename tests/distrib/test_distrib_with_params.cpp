// A law with a held parameter (or any wrapper) inside the adapters that rebuild a law from its parameters:
// univariate_as_multivariate, elliptical_copula_distrib and normal_score_penalty give the values of the parent
// law with the held parameter written among the others.
#include <doctest/doctest.h>

#include <laplace/distrib/elliptical_copula.hpp>
#include <laplace/distrib/fixed.hpp>
#include <laplace/distrib/gamma1.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/generic_normal_score.hpp>
#include <laplace/distrib/student_t1.hpp>
#include <laplace/distrib/univariate_as_multivariate.hpp>
#include <laplace/engine/penalty_term.hpp>
#include <laplace/pdmat/ar1.hpp>
#include <laplace/pdmat/unstructured.hpp>
#include <laplace/penalty/normal_score_penalty.hpp>

#include <cmath>
#include <vector>

namespace distrib_with_params_test {

namespace ld = laplace::distrib;
namespace lp = laplace::pdmat;
namespace le = laplace::engine;
namespace lpen = laplace::penalty;

constexpr auto hold_mean = ld::coord_of<ld::gamma1_distrib>("mu");
constexpr auto hold_scale = ld::coord_of<ld::student_t1_distrib>("sigma");
using gamma_held = decltype(ld::fixed<hold_mean>(ld::gamma1_distrib{}, 1.0));
using student_held = decltype(ld::fixed<hold_scale>(ld::student_t1_distrib{}, 1.0));

// the held parameter is not the last one, so the free ones are not the leading doubles of the parent
TEST_CASE("distrib_with_params: the free parameters reach their places, the held one stays") {
  const auto t = ld::fixed<hold_scale>(ld::student_t1_distrib{0.0, 1.0, 5.0}, 1.7);
  const double free_values[2] = {0.4, 9.0};  // mu, nu
  const auto law = ld::distrib_with_params(t, free_values);
  CHECK(law.parent.logpdf(0.9) == ld::student_t1_distrib{0.4, 1.7, 9.0}.logpdf(0.9));
}

TEST_CASE("distrib_with_params: univariate_as_multivariate over a law with a held scale") {
  const auto t = ld::fixed<hold_scale>(ld::student_t1_distrib{0.0, 1.0, 5.0}, 1.7);
  const ld::univariate_as_multivariate<student_held> a(t);
  const ld::univariate_as_multivariate<ld::student_t1_distrib> b(ld::student_t1_distrib{0.0, 1.0, 5.0});
  const double y[1] = {0.9}, mu[1] = {0.4}, held[1] = {9.0}, full[2] = {1.7, 9.0};
  double wa[8] = {}, wb[8] = {};
  const double va = a.logpdf(a.theta_state(held, wa), y, mu);
  const double vb = b.logpdf(b.theta_state(full, wb), y, mu);
  CHECK(va == vb);
}

TEST_CASE("distrib_with_params: a copula with a margin that holds its mean") {
  using coupling = ld::mvgaussian1_distrib<lp::unstructured_corr_pdmat>;
  using Held = ld::elliptical_copula_distrib<coupling, gamma_held, ld::gaussian1_distrib>;
  using Free = ld::elliptical_copula_distrib<coupling, ld::gamma1_distrib, ld::gaussian1_distrib>;
  const int codes[2] = {0, 1};
  const Held h(lp::unstructured_corr_pdmat(2), codes, 2, ld::fixed<hold_mean>(ld::gamma1_distrib{1.0, 1.0}, 2.1),
               ld::gaussian1_distrib{});
  const Free f(lp::unstructured_corr_pdmat(2), {0, 1});
  const std::vector<double> y = {2.3, 0.4}, ph = {0.45, 0.2, 1.3, 0.35}, pf = {2.1, 0.45, 0.2, 1.3, 0.35};
  const ld::mv_unit_kernel<Held> kh(h);
  const ld::mv_unit_kernel<Free> kf(f);
  std::vector<double> wh(kh.scratch_size(2, 0)), wf(kf.scratch_size(2, 0));
  const auto uh = kh.prepare(y.data(), ph.data(), 2, 0, wh.data());
  const auto uf = kf.prepare(y.data(), pf.data(), 2, 0, wf.data());
  CHECK(std::fabs(kh.value(uh) - kf.value(uf)) <= 1e-14 * std::fabs(kf.value(uf)));
  double gh[4], gf[5];
  kh.d1(uh, gh);
  kf.d1(uf, gf);
  for (int i = 0; i < 4; ++i) CHECK(std::fabs(gh[i] - gf[i + 1]) <= 1e-13 * std::fmax(1.0, std::fabs(gf[i + 1])));
}

TEST_CASE("distrib_with_params: normal_score_penalty with a margin that holds its mean") {
  using coupling = ld::mvgaussian1_distrib<lp::ar1_pdmat>;
  using Held = lpen::normal_score_penalty<coupling, gamma_held, ld::gaussian1_distrib>;
  using Free = lpen::normal_score_penalty<coupling, ld::gamma1_distrib, ld::gaussian1_distrib>;
  const Held h(coupling(lp::ar1_pdmat(2)), ld::fixed<hold_mean>(ld::gamma1_distrib{1.0, 1.0}, 2.1),
               ld::gaussian1_distrib{});
  const Free f(coupling(lp::ar1_pdmat(2)), ld::gamma1_distrib{}, ld::gaussian1_distrib{});
  le::penalty_evaluator_of<Held> eh(h);
  le::penalty_evaluator_of<Free> ef(f);
  const double th[4] = {0.45, 0.2, 1.3, 0.4}, tf[5] = {2.1, 0.45, 0.2, 1.3, 0.4}, b[2] = {2.3, -0.8};
  eh.set_theta(th);
  ef.set_theta(tf);
  const double vh = eh.value(b) + eh.criterion_term(b), vf = ef.value(b) + ef.criterion_term(b);
  CHECK(std::fabs(vh - vf) <= 1e-14 * std::fabs(vf));
}

}  // namespace distrib_with_params_test
