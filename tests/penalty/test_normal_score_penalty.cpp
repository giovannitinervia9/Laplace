// Tests of normal_score_penalty (include/laplace/penalty/normal_score_penalty.hpp)
// through laplace::engine::penalty_evaluator_of:
//   - P and C and their derivatives against mpmath reference values;
//   - cache invalidation on new beta, new theta, and clone;
//   - infinite value outside the support of a margin;
//   - start_value yields scores near zero;
//   - refusals on mismatched dimension and unsupported criterion-term derivative orders;
//   - Gaussian margins matching distrib_penalty over unit_diagonal_scaled_pdmat<ar1_pdmat>.
#include <doctest/doctest.h>

#include <laplace/distrib/gamma1.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/generic_normal_score.hpp>
#include <laplace/distrib/mvgaussian1.hpp>
#include <laplace/distrib/student_t1.hpp>
#include <laplace/engine/penalty_term.hpp>
#include <laplace/pdmat/ar1.hpp>
#include <laplace/pdmat/unit_diagonal_scaled.hpp>
#include <laplace/penalty/distrib_penalty.hpp>
#include <laplace/penalty/normal_score_penalty.hpp>

#include "normal_score_cases.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

namespace normal_score_penalty_test {

namespace ld = laplace::distrib;
namespace le = laplace::engine;
namespace lpen = laplace::penalty;
namespace lpd = laplace::pdmat;

using P3 = lpen::normal_score_penalty<ld::mvgaussian1_distrib<lpd::ar1_pdmat>, ld::gamma1_distrib,
                                      ld::student_t1_distrib, ld::gaussian1_distrib>;

TEST_CASE("normal score penalty: against mpmath") {
  const P3 pen(ld::mvgaussian1_distrib<lpd::ar1_pdmat>(lpd::ar1_pdmat(3)), ld::gamma1_distrib{},
               ld::student_t1_distrib{}, ld::gaussian1_distrib{});
  le::penalty_evaluator_of<P3> e(pen);
  check_against_reference(e);
}

TEST_CASE("normal score penalty: a new point or new hyperparameters empty the cache") {
  const P3 pen(ld::mvgaussian1_distrib<lpd::ar1_pdmat>(lpd::ar1_pdmat(3)), ld::gamma1_distrib{},
               ld::student_t1_distrib{}, ld::gaussian1_distrib{});
  le::penalty_evaluator_of<P3> e(pen);
  const double th1[8] = {2.0, 0.5, 0.3, 1.7, 5.0, -0.2, 0.8, 0.4};
  const double th2[8] = {1.2, 0.3, -0.1, 0.9, 9.0, 0.5, 1.1, -0.3};
  const double b1[3] = {1.8, 0.6, -0.4};
  const double b2[3] = {2.7, -0.9, 0.9};
  const int idx1[1] = {3};
  const int idx2[2] = {0, 7};

  auto eval_all = [&](le::penalty_evaluator& ev, const double* b) {
    std::vector<double> r;
    r.push_back(ev.value(b));
    r.push_back(ev.criterion_term(b));
    std::vector<double> buf(ev.tensor_size(3), 0.0);
    REQUIRE(ev.derivative(2, 0, nullptr, b, buf.data()));
    r.insert(r.end(), buf.begin(), buf.begin() + ev.tensor_size(2));
    REQUIRE(ev.derivative(3, 1, idx1, b, buf.data()));
    r.insert(r.end(), buf.begin(), buf.begin() + ev.tensor_size(3));
    REQUIRE(ev.derivative(1, 2, idx2, b, buf.data()));
    r.insert(r.end(), buf.begin(), buf.begin() + ev.tensor_size(1));
    REQUIRE(ev.criterion_term_derivative(1, 1, idx1, b, buf.data()));
    r.insert(r.end(), buf.begin(), buf.begin() + ev.dim());
    return r;
  };

  e.set_theta(th1);
  const auto r1 = eval_all(e, b1);
  const auto r2 = eval_all(e, b2);
  CHECK(r1 != r2);
  const auto r1_again = eval_all(e, b1);
  CHECK(r1 == r1_again);

  e.set_theta(th2);
  const auto r_th2 = eval_all(e, b1);
  CHECK(r1 != r_th2);
  e.set_theta(th1);
  const auto r1_after_th = eval_all(e, b1);
  CHECK(r1 == r1_after_th);

  auto cl = e.clone();
  const auto r_clone = eval_all(*cl, b1);
  CHECK(r1 == r_clone);
}

TEST_CASE("normal score penalty: third and fourth derivatives of the criterion term against differences") {
  const P3 pen(ld::mvgaussian1_distrib<lpd::ar1_pdmat>(lpd::ar1_pdmat(3)), ld::gamma1_distrib{},
               ld::student_t1_distrib{}, ld::gaussian1_distrib{});
  le::penalty_evaluator_of<P3> e(pen);
  std::vector<double> th = {2.0, 0.5, 0.3, 1.7, 5.0, -0.2, 0.8, 0.4}, b = {1.8, 0.6, -0.4};
  constexpr double h = 1e-3;
  // Differences in x of the derivative of order J in b and, where t is given, of order 1 in parameter t.
  const auto difference = [&](double& x, int k, int J = 2, const int* t = nullptr) {
    const double at = x;
    double d = 0.0;
    for (const auto& [step, weight] : {std::pair{h, 8.0}, {-h, -8.0}, {2.0 * h, -1.0}, {-2.0 * h, 1.0}}) {
      x = at + step;
      double o[3] = {};
      e.set_theta(th.data());
      (void)e.criterion_term_derivative(J, t == nullptr ? 0 : 1, t, b.data(), o);
      d += weight * o[k] / (12.0 * h);
    }
    x = at;
    e.set_theta(th.data());
    return d;
  };
  double error = 0.0, largest = 0.0;
  const auto compare = [&](double exact, double d) {
    largest = std::max(largest, std::abs(exact));
    if (!(std::abs(exact - d) <= error)) error = std::abs(exact - d);
  };
  for (int k = 0; k < 3; ++k) {
    const double d = difference(b[static_cast<std::size_t>(k)], k);
    double o[3] = {};
    REQUIRE(e.criterion_term_derivative(3, 0, nullptr, b.data(), o));
    compare(o[k], d);
  }
  for (int t = 0; t < 8; ++t)
    for (int k = 0; k < 3; ++k) {
      const double d = difference(th[static_cast<std::size_t>(t)], k);
      double o[3] = {};
      (void)e.criterion_term_derivative(2, 1, &t, b.data(), o);  // zero in the parameter of the coupling
      compare(o[k], d);
    }
  MESSAGE("MEASURE criterion term, order 3: " << error << " of " << largest);
  CHECK(error < 1e-8 * largest);
  error = largest = 0.0;
  for (int k = 0; k < 3; ++k) {
    const double d = difference(b[static_cast<std::size_t>(k)], k, 3);
    double o[3] = {};
    REQUIRE(e.criterion_term_derivative(4, 0, nullptr, b.data(), o));
    compare(o[k], d);
    for (int t = 0; t < 8; ++t) {
      const double dt = difference(th[static_cast<std::size_t>(t)], k, 3);
      double ot[3] = {};
      (void)e.criterion_term_derivative(3, 1, &t, b.data(), ot);
      compare(ot[k], dt);
      for (int v = t; v < 8; ++v)
        for (const int J : {1, 2}) {
          const double dv = difference(th[static_cast<std::size_t>(v)], k, J, &t);
          const int idx[2] = {t, v};
          double ov[3] = {};
          (void)e.criterion_term_derivative(J, 2, idx, b.data(), ov);
          compare(ov[k], dv);
        }
    }
  }
  MESSAGE("MEASURE criterion term, order 4: " << error << " of " << largest);
  CHECK(error < 1e-8 * largest);
}

TEST_CASE("normal score penalty: outside the support") {
  const P3 pen(ld::mvgaussian1_distrib<lpd::ar1_pdmat>(lpd::ar1_pdmat(3)), ld::gamma1_distrib{},
               ld::student_t1_distrib{}, ld::gaussian1_distrib{});
  le::penalty_evaluator_of<P3> e(pen);
  const double th[8] = {2.0, 0.5, 0.3, 1.7, 5.0, -0.2, 0.8, 0.4};
  e.set_theta(th);
  const double b_neg[3] = {-0.5, 0.3, -0.2};
  const double b_zero[3] = {0.0, 0.3, -0.2};
  CHECK(e.value(b_neg) == ld::distrib_infinity);
  CHECK(e.value(b_zero) == ld::distrib_infinity);
}

TEST_CASE("normal score penalty: start value") {
  const P3 pen(ld::mvgaussian1_distrib<lpd::ar1_pdmat>(lpd::ar1_pdmat(3)), ld::gamma1_distrib{},
               ld::student_t1_distrib{}, ld::gaussian1_distrib{});
  le::penalty_evaluator_of<P3> e(pen);
  const double th[8] = {2.0, 0.5, 0.3, 1.7, 5.0, -0.2, 0.8, 0.4};
  e.set_theta(th);
  double b[3] = {};
  REQUIRE(e.start_value(b));
  const double z0 = ld::distrib_normal_score(ld::gamma1_distrib{th[0], th[1]}, b[0]);
  const double z1 = ld::distrib_normal_score(ld::student_t1_distrib{th[2], th[3], th[4]}, b[1]);
  const double z2 = ld::distrib_normal_score(ld::gaussian1_distrib{th[5], th[6]}, b[2]);
  CHECK(std::abs(z0) <= 1e-12);
  CHECK(std::abs(z1) <= 1e-12);
  CHECK(std::abs(z2) <= 1e-12);
}

TEST_CASE("normal score penalty: refusals") {
  CHECK_THROWS_AS(P3(ld::mvgaussian1_distrib<lpd::ar1_pdmat>(lpd::ar1_pdmat(2)), ld::gamma1_distrib{},
                     ld::student_t1_distrib{}, ld::gaussian1_distrib{}),
                  std::invalid_argument);
  const P3 pen(ld::mvgaussian1_distrib<lpd::ar1_pdmat>(lpd::ar1_pdmat(3)), ld::gamma1_distrib{},
               ld::student_t1_distrib{}, ld::gaussian1_distrib{});
  le::penalty_evaluator_of<P3> e(pen);
  const double th[8] = {2.0, 0.5, 0.3, 1.7, 5.0, -0.2, 0.8, 0.4};
  const double b[3] = {1.8, 0.6, -0.4};
  e.set_theta(th);
  const int idx[3] = {0, 1, 1};
  double out[6] = {};
  CHECK_THROWS_AS(e.criterion_term_derivative(5, 0, idx, b, out), std::invalid_argument);
  CHECK_THROWS_AS(e.criterion_term_derivative(0, 3, idx, b, out), std::invalid_argument);
}

TEST_CASE("normal score penalty: a Gaussian margin") {
  using Pg = lpen::normal_score_penalty<ld::mvgaussian1_distrib<lpd::ar1_pdmat>, ld::gaussian1_distrib,
                                        ld::gaussian1_distrib>;
  using Scaled = lpd::unit_diagonal_scaled_pdmat<lpd::ar1_pdmat>;
  using Pmv = lpen::distrib_penalty<ld::mvgaussian1_distrib<Scaled>>;

  const Pg p_ns(ld::mvgaussian1_distrib<lpd::ar1_pdmat>(lpd::ar1_pdmat(2)), ld::gaussian1_distrib{},
                ld::gaussian1_distrib{});
  const Pmv p_mv(ld::mvgaussian1_distrib<Scaled>(Scaled(lpd::ar1_pdmat(2))));
  le::penalty_evaluator_of<Pg> e_ns(p_ns);
  le::penalty_evaluator_of<Pmv> e_mv(p_mv);

  const double s1 = 0.7, s2 = 1.3, eta = 0.4;
  const double th_ns[5] = {0.0, s1, 0.0, s2, eta};
  const double th_mv[3] = {std::log(s1), std::log(s2), eta};
  const double b[2] = {0.5, -0.8};
  e_ns.set_theta(th_ns);
  e_mv.set_theta(th_mv);

  const double v_ns = e_ns.value(b) + e_ns.criterion_term(b);
  const double v_mv = e_mv.value(b);
  CHECK(std::abs(v_ns - v_mv) <= 1e-13 * std::abs(v_mv));
}

}  // namespace normal_score_penalty_test
