// Tests of the penalty of joined effects on the scale of their normal scores (effect_density_penalty with on_scores).
#include <doctest/doctest.h>

#include "../../src/model/block_laws/effect_density_penalty.hpp"
#include "../../src/model/block_laws/penalty_units.hpp"

#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/generic_quantile.hpp>
#include <laplace/distrib/logistic.hpp>
#include <laplace/distrib/mvstudent_t1.hpp>
#include <laplace/distrib/skewnormal.hpp>
#include <laplace/distrib/student_t1.hpp>
#include <laplace/engine/penalty_term.hpp>
#include <laplace/model/block_laws.hpp>
#include <laplace/pdmat/ar1.hpp>
#include <laplace/penalty/normal_score_penalty.hpp>
#include <laplace/penalty/student_score_coupling.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

namespace {

namespace ld = laplace::distrib;
namespace le = laplace::engine;
namespace lm = laplace::model;
namespace lpd = laplace::pdmat;
namespace lpen = laplace::penalty;

constexpr double pi = 3.141592653589793238462643383279502884;
constexpr double half_log_2pi = 0.918938533204672741780329736405617640;  // log(2 pi) / 2
constexpr double bound_hand = 1e-10;
constexpr double bound_two = 1e-11;

double rel_err(double got, double expected) { return std::fabs(got - expected) / (1.0 + std::fabs(expected)); }

struct score_derivs {
  double z, z1, z2, z3, z4;
};

template <class D>
score_derivs hand_score(const D& d, double b) {
  const ld::gaussian1_distrib std_norm{0.0, 1.0};
  const double lc = d.log_cdf(b);
  const double z = lc < std::log(0.5) ? std_norm.quantile(std::exp(lc)) : -std_norm.quantile(std::exp(d.log_ccdf(b)));
  const double l = d.logpdf(b);
  const double l1 = d.template logpdf_dy_dk<1, 0>(b)[0];
  const double l2 = d.template logpdf_dy_dk<2, 0>(b)[0];
  const double l3 = d.template logpdf_dy_dk<3, 0>(b)[0];
  const double z1 = std::exp(l + 0.5 * z * z + half_log_2pi);
  const double A = l1 + z * z1;
  const double z2 = z1 * A;
  const double B = l2 + z1 * z1 + z * z2;
  const double z3 = z2 * A + z1 * B;
  const double C = l3 + 3.0 * z1 * z2 + z * z3;
  const double z4 = z3 * A + 2.0 * z2 * B + z1 * C;
  return {z, z1, z2, z3, z4};
}

template <class D>
std::array<double, 5> hand_penalty(const D& d, double b) {
  const score_derivs s = hand_score(d, b);
  return {0.5 * s.z * s.z + half_log_2pi, s.z * s.z1, s.z1 * s.z1 + s.z * s.z2, 3.0 * s.z1 * s.z2 + s.z * s.z3,
          3.0 * s.z2 * s.z2 + 4.0 * s.z1 * s.z3 + s.z * s.z4};
}

std::vector<double> read_deriv(le::penalty_evaluator& e, int J, int K, const int* idx, const double* b,
                               bool* written = nullptr) {
  std::vector<double> out(static_cast<std::size_t>(e.tensor_size(J)), 0.0);
  if (J == 0 && K == 0) {
    out[0] = e.value(b);
    if (written != nullptr) *written = true;
    return out;
  }
  const bool w = e.derivative(J, K, idx, b, out.data());
  if (!w) out.assign(out.size(), 0.0);
  if (written != nullptr) *written = w;
  return out;
}

template <class F>
void for_each_order(int n_theta, int min_k, F&& fn) {
  for (int J = 0; J <= 4; ++J) {
    for (int K = min_k; K <= 2 && J + K <= 4; ++K) {
      if (J == 0 && K == 0) continue;
      if (K == 0) {
        fn(J, 0, nullptr, 0);
      } else if (K == 1) {
        for (int i = 0; i < n_theta; ++i) fn(J, 1, &i, i);
      } else {
        for (int i = 0; i < n_theta; ++i)
          for (int j = i; j < n_theta; ++j) {
            const int idx[2] = {i, j};
            fn(J, 2, idx, j);
          }
      }
    }
  }
}

void check_same_evaluator(le::penalty_evaluator& a, le::penalty_evaluator& b, int n_theta,
                          const std::vector<double>& x) {
  CHECK(a.value(x.data()) == b.value(x.data()));
  for_each_order(n_theta, 0, [&](int J, int K, const int* idx, int) {
    bool wa = false, wb = false;
    const std::vector<double> va = read_deriv(a, J, K, idx, x.data(), &wa);
    const std::vector<double> vb = read_deriv(b, J, K, idx, x.data(), &wb);
    CHECK(wa == wb);
    CHECK(va == vb);
  });
}

double check_hyper_differences(const std::vector<std::string>& laws, const std::vector<double>& theta,
                               const std::vector<double>& b) {
  const auto e = lm::detail_block::coupled_penalty(laws, lm::unstructured_correlation(), true)->clone();
  const int n = static_cast<int>(theta.size());
  REQUIRE(e->theta_size() == n);
  const double h = 2e-3;
  double worst = 0.0;
  for_each_order(n, 1, [&](int J, int K, const int* idx, int last_idx) {
    e->set_theta(theta.data());
    const std::vector<double> got = read_deriv(*e, J, K, idx, b.data());
    const auto shifted = [&](double dh) {
      std::vector<double> t = theta;
      t[static_cast<std::size_t>(last_idx)] += dh;
      e->set_theta(t.data());
      return read_deriv(*e, J, K - 1, idx, b.data());
    };
    const std::vector<double> fp = shifted(h), fm = shifted(-h), f2p = shifted(2.0 * h), f2m = shifted(-2.0 * h);
    REQUIRE(got.size() == fp.size());
    for (std::size_t i = 0; i < got.size(); ++i) {
      const double expected = (8.0 * (fp[i] - fm[i]) - (f2p[i] - f2m[i])) / (12.0 * h);
      CHECK(std::isfinite(got[i]));
      CHECK(std::isfinite(expected));
      worst = std::fmax(worst, rel_err(got[i], expected));
    }
  });
  return worst;
}

double newton_mode(le::penalty_evaluator& e, const std::vector<double>& y) {
  const auto obj = [&](double x) {
    double s = e.value(&x);
    for (const double yi : y) s += 0.5 * (yi - x) * (yi - x);
    return s;
  };
  double b = 0.0;
  for (int it = 0; it < 100; ++it) {
    double g = read_deriv(e, 1, 0, nullptr, &b)[0];
    const double H = read_deriv(e, 2, 0, nullptr, &b)[0] + static_cast<double>(y.size());
    for (const double yi : y) g += b - yi;
    double step = -g / H;
    const double h0 = obj(b);
    for (int half = 0; half < 60 && obj(b + step) > h0; ++half) step *= 0.5;
    b += step;
    if (std::fabs(step) < 1e-14 * (1.0 + std::fabs(b))) break;
  }
  return b;
}

}  // namespace

TEST_CASE("block on scores: one effect against the law by hand") {
  double worst = 0.0;
  const double bs[3] = {-1.1, 0.3, 2.4};
  const auto check_law = [&](const std::string& name, const std::vector<double>& theta, const auto& d) {
    CAPTURE(name);
    const auto pen = lm::detail_block::coupled_penalty({name}, lm::unstructured_correlation(), true);
    CHECK(pen->dim() == 1);
    CHECK(pen->theta_size() == static_cast<int>(theta.size()));
    CHECK_FALSE(pen->has_criterion_term());
    const auto e = pen->clone();
    e->set_theta(theta.data());
    for (const double b : bs) {
      const std::array<double, 5> expected = hand_penalty(d, b);
      worst = std::fmax(worst, rel_err(e->value(&b), expected[0]));
      for (int J = 1; J <= 4; ++J) {
        const std::vector<double> out = read_deriv(*e, J, 0, nullptr, &b);
        REQUIRE(out.size() == 1);
        worst = std::fmax(worst, rel_err(out[0], expected[static_cast<std::size_t>(J)]));
      }
    }
  };
  check_law("gaussian1", {0.2, 0.7}, ld::gaussian1_distrib{0.2, 0.7});
  check_law("student_t1", {0.0, 0.7, 4.0}, ld::student_t1_distrib{0.0, 0.7, 4.0});
  check_law("logistic", {0.0, 0.6}, ld::logistic_distrib{0.0, 0.6});
  check_law("skewnormal", {0.0, 0.8, 0.4}, ld::skewnormal_distrib{0.0, 0.8, 0.4});
  MESSAGE(std::string("one effect largest error: "), worst);
  CHECK(worst <= bound_hand);
}

TEST_CASE("block on scores: without the flag nothing changes") {
  const std::vector<std::string> laws{"student_t1", "logistic"};
  const std::vector<double> theta{0.0, 0.6, 4.5, 0.0, 0.6, 0.4}, b{0.8, -0.7};
  const auto off = lm::detail_block::coupled_penalty(laws, lm::unstructured_correlation(), false)->clone();
  const auto usual = lm::detail_block::coupled_penalty(laws, lm::unstructured_correlation())->clone();
  const auto on = lm::detail_block::coupled_penalty(laws, lm::unstructured_correlation(), true)->clone();
  off->set_theta(theta.data());
  usual->set_theta(theta.data());
  on->set_theta(theta.data());

  check_same_evaluator(*off, *usual, static_cast<int>(theta.size()), b);
  const score_derivs s0 = hand_score(ld::student_t1_distrib{0.0, 0.6, 4.5}, b[0]);
  const score_derivs s1 = hand_score(ld::logistic_distrib{0.0, 0.6}, b[1]);
  const double expected_on = off->value(b.data()) + std::log(s0.z1) + std::log(s1.z1);
  CHECK(rel_err(on->value(b.data()), expected_on) <= 1e-12);
}

TEST_CASE("block on scores: two effects by hand") {
  const std::vector<std::string> laws{"student_t1", "logistic"};
  const std::vector<double> b{0.8, -0.7};
  const ld::student_t1_distrib d0{0.0, 0.6, 4.5};
  const ld::logistic_distrib d1{0.0, 0.6};
  const score_derivs s0 = hand_score(d0, b[0]), s1 = hand_score(d1, b[1]);
  const std::array<double, 5> p0 = hand_penalty(d0, b[0]), p1 = hand_penalty(d1, b[1]);
  const auto on = lm::detail_block::coupled_penalty(laws, lm::unstructured_correlation(), true)->clone();
  double worst = 0.0;

  for (const double a : {0.0, 0.5}) {
    const std::vector<double> theta{0.0, 0.6, 4.5, 0.0, 0.6, a};
    on->set_theta(theta.data());
    const double r = std::tanh(a), omr2 = 1.0 - r * r;
    const double Q00 = 1.0 / omr2, Q11 = 1.0 / omr2, Q01 = -r / omr2;
    const double g0 = Q00 * s0.z + Q01 * s1.z, g1 = Q01 * s0.z + Q11 * s1.z;
    const double val_exp = std::log(2.0 * pi) + 0.5 * std::log(omr2) + 0.5 * (s0.z * g0 + s1.z * g1);
    worst = std::fmax(worst, rel_err(on->value(b.data()), val_exp));

    const std::vector<double> grad = read_deriv(*on, 1, 0, nullptr, b.data());
    REQUIRE(grad.size() == 2);
    worst = std::fmax(worst, rel_err(grad[0], g0 * s0.z1));
    worst = std::fmax(worst, rel_err(grad[1], g1 * s1.z1));

    const std::vector<double> hess = read_deriv(*on, 2, 0, nullptr, b.data());
    REQUIRE(hess.size() == 3);
    worst = std::fmax(worst, rel_err(hess[0], Q00 * s0.z1 * s0.z1 + g0 * s0.z2));
    worst = std::fmax(worst, rel_err(hess[1], Q01 * s0.z1 * s1.z1));
    worst = std::fmax(worst, rel_err(hess[2], Q11 * s1.z1 * s1.z1 + g1 * s1.z2));

    if (a == 0.0) {
      for (int J = 3; J <= 4; ++J) {
        const std::vector<double> out = read_deriv(*on, J, 0, nullptr, b.data());
        REQUIRE(out.size() == static_cast<std::size_t>(J + 1));
        worst = std::fmax(worst, rel_err(out.front(), p0[static_cast<std::size_t>(J)]));
        worst = std::fmax(worst, rel_err(out.back(), p1[static_cast<std::size_t>(J)]));
        for (int m = 1; m < J; ++m) worst = std::fmax(worst, rel_err(out[static_cast<std::size_t>(m)], 0.0));
      }
    }
  }
  MESSAGE(std::string("two effects largest error: "), worst);
  CHECK(worst <= bound_two);
}

TEST_CASE("block on scores: the hyperparameters by differences") {
  const double err_two =
      check_hyper_differences({"student_t1", "logistic"}, {0.0, 0.6, 4.5, 0.0, 0.6, 0.4}, {0.8, -0.7});
  const double err_one = check_hyper_differences({"student_t1"}, {0.0, 0.7, 4.0}, {1.3});
  const double worst = std::fmax(err_two, err_one);
  MESSAGE(std::string("hyperparameter differences largest error: "), worst);
  CHECK(worst <= 5e-8);
}

TEST_CASE("block on scores: the mode on z") {
  const std::vector<double> theta{0.0, 0.7, 4.0}, y{1.9, 0.4, 2.8};
  const ld::student_t1_distrib d{0.0, 0.7, 4.0};
  const auto on = lm::detail_block::coupled_penalty({"student_t1"}, lm::unstructured_correlation(), true)->clone();
  const auto off = lm::detail_block::coupled_penalty({"student_t1"}, lm::unstructured_correlation(), false)->clone();
  on->set_theta(theta.data());
  off->set_theta(theta.data());

  const double b_on = newton_mode(*on, y);
  const double b_off = newton_mode(*off, y);
  const auto grad_hand = [&](double b) {
    double g = hand_penalty(d, b)[1];
    for (const double yi : y) g += b - yi;
    return g;
  };
  double lo = -5.0, hi = 5.0;
  REQUIRE(grad_hand(lo) < 0.0);
  REQUIRE(grad_hand(hi) > 0.0);
  for (int it = 0; it < 200; ++it) {
    const double mid = 0.5 * (lo + hi);
    if (grad_hand(mid) < 0.0) lo = mid;
    else hi = mid;
  }
  CHECK(std::fabs(b_on - 0.5 * (lo + hi)) <= 1e-11);
  CHECK(std::fabs(b_off - b_on) > 1e-3);
}

TEST_CASE("block on scores: with the Student t coupling") {
  using student_e = ld::mvstudent_t1_distrib<lpd::ar1_pdmat>;
  using coupling = lpen::student_score_coupling<student_e>;
  using P = lpen::coded_normal_score_penalty<coupling, ld::gaussian1_distrib, ld::student_t1_distrib>;
  using wrapped = lm::detail_block::effect_density_penalty<P>;

  const P p(coupling(student_e(lpd::ar1_pdmat(2))), {1, 0});
  le::penalty_evaluator_of<wrapped> e_wrap{wrapped(p, true)};
  le::penalty_evaluator_of<P> e_raw(p);
  const std::vector<double> theta{0.0, 0.7, 4.0, 0.1, 1.3, 0.4, 5.0}, b{0.8, -0.7};
  e_wrap.set_theta(theta.data());
  e_raw.set_theta(theta.data());
  check_same_evaluator(e_wrap, e_raw, static_cast<int>(theta.size()), b);

  const double r = std::tanh(0.4), omr2 = 1.0 - r * r, nu = 5.0;
  const double z_a = hand_score(ld::student_t1_distrib{0.0, 0.7, 4.0}, b[0]).z;
  const double z_b = hand_score(ld::gaussian1_distrib{0.1, 1.3}, b[1]).z;
  const ld::gaussian1_distrib std_norm{0.0, 1.0};
  const ld::student_t1_distrib t1{0.0, 1.0, nu};
  const double s_a = ld::distrib_quantile(t1, std_norm.cdf(z_a));
  const double s_b = ld::distrib_quantile(t1, std_norm.cdf(z_b));
  const double log_t2 = -std::log(2.0 * pi) - 0.5 * std::log(omr2) -
                        0.5 * (nu + 2.0) * std::log1p((s_a * s_a - 2.0 * r * s_a * s_b + s_b * s_b) / (nu * omr2));
  const double expected = -(log_t2 - (t1.logpdf(s_a) + t1.logpdf(s_b)) - 0.5 * (z_a * z_a + z_b * z_b) - 2.0 * half_log_2pi);
  CHECK(rel_err(e_wrap.value(b.data()), expected) <= 1e-10);
}
