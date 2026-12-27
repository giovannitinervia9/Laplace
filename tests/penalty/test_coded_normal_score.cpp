// Tests of coded_normal_score_penalty: the law of each coordinate is chosen by a code from a compiled set.
//   - against the mpmath reference and the bounds of the typed penalty;
//   - equal to the typed penalty at every order, with the set in another order and a law that nobody uses;
//   - one law for several coordinates; the cache; the support; the start; the refusals.
#include <doctest/doctest.h>

#include <laplace/distrib/gamma1.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/mvgaussian1.hpp>
#include <laplace/distrib/student_t1.hpp>
#include <laplace/distrib/weibull.hpp>
#include <laplace/engine/penalty_term.hpp>
#include <laplace/pdmat/ar1.hpp>
#include <laplace/pdmat/unit_diagonal_scaled.hpp>
#include <laplace/penalty/distrib_penalty.hpp>
#include <laplace/penalty/normal_score_penalty.hpp>

#include "normal_score_cases.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace coded_normal_score_test {

namespace ld = laplace::distrib;
namespace le = laplace::engine;
namespace lpen = laplace::penalty;
namespace lpd = laplace::pdmat;
namespace ref = normal_score_penalty_test;

using coupling = ld::mvgaussian1_distrib<lpd::ar1_pdmat>;
using coded = lpen::coded_normal_score_penalty<coupling, ld::student_t1_distrib, ld::weibull_distrib,
                                               ld::gaussian1_distrib, ld::gamma1_distrib>;
using typed =
    lpen::normal_score_penalty<coupling, ld::gamma1_distrib, ld::student_t1_distrib, ld::gaussian1_distrib>;
constexpr int student = 0, gaussian = 2, gamma = 3;

coded three_laws() { return coded(coupling(lpd::ar1_pdmat(3)), {gamma, student, gaussian}); }
typed three_types() {
  return typed(coupling(lpd::ar1_pdmat(3)), ld::gamma1_distrib{}, ld::student_t1_distrib{}, ld::gaussian1_distrib{});
}

constexpr double theta_1[8] = {2.0, 0.5, 0.3, 1.7, 5.0, -0.2, 0.8, 0.4};
constexpr double theta_2[8] = {1.2, 0.3, -0.1, 0.9, 9.0, 0.5, 1.1, -0.3};

TEST_CASE("coded normal score penalty: against mpmath") {
  le::penalty_evaluator_of<coded> e(three_laws());
  ref::check_against_reference(e);
}

TEST_CASE("coded normal score penalty: the places of the parameters") {
  const coded p = three_laws();
  CHECK(p.dim() == 3);
  CHECK(p.theta_size() == 8);
  const int code[3] = {gamma, student, gaussian}, count[3] = {2, 3, 2}, first[4] = {0, 2, 5, 7};
  for (int k = 0; k < 3; ++k) {
    CHECK(p.margin_code(k) == code[k]);
    CHECK(p.margin_param_count(k) == count[k]);
    CHECK(p.margin_param_offset(k) == first[k]);
  }
  CHECK(p.margin_param_offset(3) == first[3]);
  CHECK(p.state_size() == three_types().state_size());
  CHECK(p.scratch_size() == three_types().scratch_size());
}

TEST_CASE("coded normal score penalty: equal to the typed penalty at every order") {
  le::penalty_evaluator_of<coded> a(three_laws());
  le::penalty_evaluator_of<typed> b(three_types());
  const double points[3][3] = {{1.8, 0.6, -0.4}, {0.05, -9.0, 3.1}, {7.5, 0.0, -0.2}};
  for (const auto& at : points)
    for (const double* theta : {theta_1, theta_2}) {
      const auto c = ref::compare_every_order(a, b, theta, at);
      CHECK(c.made == 2216);  // every entry of every order, and whether it is written
      CHECK(c.different == 0);
    }
}

TEST_CASE("coded normal score penalty: one law for several coordinates") {
  using two = lpen::normal_score_penalty<coupling, ld::gaussian1_distrib, ld::gaussian1_distrib>;
  using one = lpen::coded_normal_score_penalty<coupling, ld::gaussian1_distrib>;
  le::penalty_evaluator_of<one> a(one(coupling(lpd::ar1_pdmat(2)), {0, 0}));
  le::penalty_evaluator_of<two> b(two(coupling(lpd::ar1_pdmat(2)), ld::gaussian1_distrib{}, ld::gaussian1_distrib{}));
  const double theta[5] = {0.0, 0.7, 0.0, 1.3, 0.4}, at[2] = {0.5, -0.8};
  CHECK(ref::compare_every_order(a, b, theta, at).different == 0);

  // Gaussian margins with a correlation are a multivariate Gaussian law
  using scaled = lpd::unit_diagonal_scaled_pdmat<lpd::ar1_pdmat>;
  using joint = lpen::distrib_penalty<ld::mvgaussian1_distrib<scaled>>;
  le::penalty_evaluator_of<joint> c(joint(ld::mvgaussian1_distrib<scaled>(scaled(lpd::ar1_pdmat(2)))));
  const double theta_joint[3] = {std::log(0.7), std::log(1.3), 0.4};
  c.set_theta(theta_joint);
  const double v = c.value(at);
  CHECK(std::abs(a.value(at) + a.criterion_term(at) - v) <= 1e-13 * std::abs(v));
}

TEST_CASE("coded normal score penalty: the largest dimension") {
  std::vector<int> codes(16);
  std::vector<double> theta, at;
  for (int k = 0; k < 16; ++k) {
    codes[static_cast<std::size_t>(k)] = k % 2 == 0 ? gaussian : student;
    for (const double v : {0.1 * k, 1.0 + 0.05 * k}) theta.push_back(v);
    if (k % 2 == 1) theta.push_back(6.0);
    at.push_back(0.2 * k - 1.0);
  }
  theta.push_back(0.0);  // no correlation
  const coded p(coupling(lpd::ar1_pdmat(16)), codes.data(), 16, ld::student_t1_distrib{}, ld::weibull_distrib{},
                ld::gaussian1_distrib{}, ld::gamma1_distrib{});
  REQUIRE(p.theta_size() == static_cast<int>(theta.size()));
  le::penalty_evaluator_of<coded> e(p);
  e.set_theta(theta.data());
  // without correlation the coordinates are independent: the gradient and the Hessian of each are those of one alone
  std::vector<double> g(16), h(static_cast<std::size_t>(e.tensor_size(2)));
  REQUIRE(e.derivative(1, 0, nullptr, at.data(), g.data()));
  REQUIRE(e.derivative(2, 0, nullptr, at.data(), h.data()));
  int row = 0;
  for (int k = 0; k < 16; ++k) {
    const double one = theta[static_cast<std::size_t>(p.margin_param_offset(k))];
    const double two = theta[static_cast<std::size_t>(p.margin_param_offset(k) + 1)];
    CAPTURE(k);
    if (k % 2 == 0) {
      const double z = (at[static_cast<std::size_t>(k)] - one) / two;
      CHECK(std::abs(g[static_cast<std::size_t>(k)] - z / two) <= 1e-13);
      CHECK(std::abs(h[static_cast<std::size_t>(row + k)] - 1.0 / (two * two)) <= 1e-13);
    }
    for (int j = 0; j < k; ++j) CHECK(h[static_cast<std::size_t>(row + j)] == 0.0);
    row += k + 1;
  }
}

TEST_CASE("coded normal score penalty: a new point, new hyperparameters and a clone") {
  le::penalty_evaluator_of<coded> e(three_laws());
  const double b1[3] = {1.8, 0.6, -0.4}, b2[3] = {2.7, -0.9, 0.9};
  const int idx[1] = {3};
  const auto all = [&](le::penalty_evaluator& ev, const double* b) {
    std::vector<double> r(static_cast<std::size_t>(ev.tensor_size(3)), 0.0);
    REQUIRE(ev.derivative(3, 1, idx, b, r.data()));
    r.push_back(ev.value(b));
    r.push_back(ev.criterion_term(b));
    return r;
  };
  e.set_theta(theta_1);
  const auto first = all(e, b1);
  CHECK(all(e, b2) != first);
  CHECK(all(e, b1) == first);
  e.set_theta(theta_2);
  CHECK(all(e, b1) != first);
  e.set_theta(theta_1);
  CHECK(all(*e.clone(), b1) == first);
}

TEST_CASE("coded normal score penalty: the support and the start") {
  le::penalty_evaluator_of<coded> a(three_laws());
  le::penalty_evaluator_of<typed> b(three_types());
  a.set_theta(theta_1);
  b.set_theta(theta_1);
  const double outside[3] = {-0.5, 0.3, -0.2};
  CHECK(a.value(outside) == std::numeric_limits<double>::infinity());
  double x[3] = {}, y[3] = {};
  REQUIRE(a.start_value(x));
  REQUIRE(b.start_value(y));
  for (int k = 0; k < 3; ++k) CHECK(x[k] == y[k]);
}

template <class F>
std::string refusal(const F& f) {
  try {
    f();
  } catch (const std::invalid_argument& e) {
    return e.what();
  }
  return "";
}

TEST_CASE("coded normal score penalty: refusals") {
  const auto make = [](int dim, std::vector<int> codes) {
    return refusal([&] {
      coded(coupling(lpd::ar1_pdmat(dim)), codes.data(), static_cast<int>(codes.size()), ld::student_t1_distrib{},
            ld::weibull_distrib{}, ld::gaussian1_distrib{}, ld::gamma1_distrib{});
    });
  };
  CHECK(make(3, {0, 1, 2}).empty());
  CHECK(make(17, std::vector<int>(17, 0)) ==
        "coded_normal_score_penalty: the number of coordinates is 17; it must be from 1 to 16");
  CHECK(make(2, {}) == "coded_normal_score_penalty: the number of coordinates is 0; it must be from 1 to 16");
  CHECK(make(3, {0, 1}) ==
        "coded_normal_score_penalty: the coupling has dimension 3 and the number of margin codes is 2");
  CHECK(make(2, {0, 4}) ==
        "coded_normal_score_penalty: the margin code of coordinate 1 is 4; the set has 4 laws, with codes from 0 to 3");
  CHECK(make(2, {-1, 0}) ==
        "coded_normal_score_penalty: the margin code of coordinate 0 is -1; the set has 4 laws, with codes from 0 to 3");
  CHECK(refusal([] { coded(coupling(lpd::ar1_pdmat(3)), {0, 1}); }) ==
        "coded_normal_score_penalty: the coupling has dimension 3 and the number of margin codes is 2");
}

}  // namespace coded_normal_score_test
