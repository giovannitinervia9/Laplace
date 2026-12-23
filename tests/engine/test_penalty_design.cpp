// Host tests for penalty_design.hpp: chain-rule derivatives against central differences,
// replicate grouping, input validation refusals, and clone preservation.
#include <doctest/doctest.h>

#include <laplace/bijector/scalar.hpp>
#include <laplace/distrib/gamma1.hpp>
#include <laplace/distrib/laplace1.hpp>
#include <laplace/distrib/mvgaussian1.hpp>
#include <laplace/distrib/student_t1.hpp>
#include <laplace/distrib/univariate_as_multivariate.hpp>
#include <laplace/engine/penalty_design.hpp>
#include <laplace/pdmat/ar1.hpp>
#include <laplace/pdmat/unit_diagonal_scaled.hpp>
#include <laplace/penalty/distrib_penalty.hpp>
#include <laplace/penalty/independent_product_penalty.hpp>
#include <laplace/penalty/normal_score_penalty.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace le = laplace::engine;
namespace ld = laplace::distrib;
namespace lb = laplace::bijector;
namespace lpd = laplace::pdmat;
namespace lpen = laplace::penalty;

using PenA = lpen::normal_score_penalty<ld::mvgaussian1_distrib<lpd::ar1_pdmat>, ld::gamma1_distrib,
                                        ld::student_t1_distrib>;
using ScaledAR1 = lpd::unit_diagonal_scaled_pdmat<lpd::ar1_pdmat>;
using PenB = lpen::distrib_penalty<ld::mvgaussian1_distrib<ScaledAR1>>;

constexpr double bound_fd = 1e-9;

lb::scalar_bijector log_map() { return lb::scalar_bijector{lb::scalar_bijector_map::log}; }
lb::scalar_bijector identity_map() { return lb::scalar_bijector{lb::scalar_bijector_map::identity}; }

double tensor_rel_err(const std::vector<double>& got, const std::vector<double>& ref) {
  REQUIRE(got.size() == ref.size());
  double err = 0.0;
  double scale = 1.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    err = std::max(err, std::abs(got[i] - ref[i]));
    scale = std::max(scale, std::abs(ref[i]));
  }
  return err / scale;
}

void check_derivatives_fd(const std::string& label, const le::penalty_term& term, const std::vector<double>& alpha,
                          const double* beta) {
  constexpr double h = 1e-5;
  auto ev = term.penalty->clone();
  const int n_coeff = ev->theta_size();
  REQUIRE(n_coeff == static_cast<int>(alpha.size()));

  double worst_k1 = 0.0;
  double worst_k2 = 0.0;

  for (int J = 0; J <= 3; ++J) {
    const int sz = ev->tensor_size(J);
    std::vector<double> got(static_cast<std::size_t>(sz)), tp(static_cast<std::size_t>(sz)),
        tm(static_cast<std::size_t>(sz)), fd(static_cast<std::size_t>(sz));

    // K = 1 against central difference of K = 0 (value() for J = 0)
    for (int a = 0; a < n_coeff; ++a) {
      ev->set_theta(alpha.data());
      const int idx1[1] = {a};
      if (!ev->derivative(J, 1, idx1, beta, got.data())) std::fill(got.begin(), got.end(), 0.0);

      std::vector<double> ap = alpha, am = alpha;
      ap[static_cast<std::size_t>(a)] += h;
      am[static_cast<std::size_t>(a)] -= h;
      if (J == 0) {
        ev->set_theta(ap.data());
        tp[0] = ev->value(beta);
        ev->set_theta(am.data());
        tm[0] = ev->value(beta);
      } else {
        ev->set_theta(ap.data());
        if (!ev->derivative(J, 0, nullptr, beta, tp.data())) std::fill(tp.begin(), tp.end(), 0.0);
        ev->set_theta(am.data());
        if (!ev->derivative(J, 0, nullptr, beta, tm.data())) std::fill(tm.begin(), tm.end(), 0.0);
      }
      for (int q = 0; q < sz; ++q) fd[static_cast<std::size_t>(q)] = (tp[static_cast<std::size_t>(q)] - tm[static_cast<std::size_t>(q)]) / (2.0 * h);
      worst_k1 = std::max(worst_k1, tensor_rel_err(got, fd));
    }

    // K = 2 against central difference of K = 1
    for (int a = 0; a < n_coeff; ++a) {
      for (int b = a; b < n_coeff; ++b) {
        ev->set_theta(alpha.data());
        const int idx2[2] = {a, b};
        if (!ev->derivative(J, 2, idx2, beta, got.data())) std::fill(got.begin(), got.end(), 0.0);

        std::vector<double> ap = alpha, am = alpha;
        ap[static_cast<std::size_t>(b)] += h;
        am[static_cast<std::size_t>(b)] -= h;
        const int idx1[1] = {a};
        ev->set_theta(ap.data());
        if (!ev->derivative(J, 1, idx1, beta, tp.data())) std::fill(tp.begin(), tp.end(), 0.0);
        ev->set_theta(am.data());
        if (!ev->derivative(J, 1, idx1, beta, tm.data())) std::fill(tm.begin(), tm.end(), 0.0);
        for (int q = 0; q < sz; ++q) fd[static_cast<std::size_t>(q)] = (tp[static_cast<std::size_t>(q)] - tm[static_cast<std::size_t>(q)]) / (2.0 * h);
        worst_k2 = std::max(worst_k2, tensor_rel_err(got, fd));
      }
    }
  }

  MESSAGE(label, " derivative worst rel err: K=1 ", worst_k1, ", K=2 ", worst_k2);
  CHECK(worst_k1 <= bound_fd);
  CHECK(worst_k2 <= bound_fd);

  if (ev->has_criterion_term()) {
    double worst_c1 = 0.0;
    double worst_c2 = 0.0;
    const int d = ev->dim();

    // (0, 1) from criterion_term
    for (int a = 0; a < n_coeff; ++a) {
      ev->set_theta(alpha.data());
      double g_val = 0.0;
      const int idx1[1] = {a};
      if (!ev->criterion_term_derivative(0, 1, idx1, beta, &g_val)) g_val = 0.0;

      std::vector<double> ap = alpha, am = alpha;
      ap[static_cast<std::size_t>(a)] += h;
      am[static_cast<std::size_t>(a)] -= h;
      ev->set_theta(ap.data());
      const double vp = ev->criterion_term(beta);
      ev->set_theta(am.data());
      const double vm = ev->criterion_term(beta);
      const double fd_val = (vp - vm) / (2.0 * h);
      worst_c1 = std::max(worst_c1, std::abs(g_val - fd_val) / std::max(1.0, std::abs(fd_val)));
    }

    // (0, 2) from (0, 1)
    for (int a = 0; a < n_coeff; ++a) {
      for (int b = a; b < n_coeff; ++b) {
        ev->set_theta(alpha.data());
        double h_val = 0.0;
        const int idx2[2] = {a, b};
        if (!ev->criterion_term_derivative(0, 2, idx2, beta, &h_val)) h_val = 0.0;

        std::vector<double> ap = alpha, am = alpha;
        ap[static_cast<std::size_t>(b)] += h;
        am[static_cast<std::size_t>(b)] -= h;
        const int idx1[1] = {a};
        double gp = 0.0, gm = 0.0;
        ev->set_theta(ap.data());
        if (!ev->criterion_term_derivative(0, 1, idx1, beta, &gp)) gp = 0.0;
        ev->set_theta(am.data());
        if (!ev->criterion_term_derivative(0, 1, idx1, beta, &gm)) gm = 0.0;
        const double fd_val = (gp - gm) / (2.0 * h);
        worst_c2 = std::max(worst_c2, std::abs(h_val - fd_val) / std::max(1.0, std::abs(fd_val)));
      }
    }

    // (1, 1) from (1, 0)
    std::vector<double> got(static_cast<std::size_t>(d)), tp(static_cast<std::size_t>(d)),
        tm(static_cast<std::size_t>(d)), fd(static_cast<std::size_t>(d));
    for (int a = 0; a < n_coeff; ++a) {
      ev->set_theta(alpha.data());
      const int idx1[1] = {a};
      if (!ev->criterion_term_derivative(1, 1, idx1, beta, got.data())) std::fill(got.begin(), got.end(), 0.0);

      std::vector<double> ap = alpha, am = alpha;
      ap[static_cast<std::size_t>(a)] += h;
      am[static_cast<std::size_t>(a)] -= h;
      ev->set_theta(ap.data());
      if (!ev->criterion_term_derivative(1, 0, nullptr, beta, tp.data())) std::fill(tp.begin(), tp.end(), 0.0);
      ev->set_theta(am.data());
      if (!ev->criterion_term_derivative(1, 0, nullptr, beta, tm.data())) std::fill(tm.begin(), tm.end(), 0.0);
      for (int q = 0; q < d; ++q) fd[static_cast<std::size_t>(q)] = (tp[static_cast<std::size_t>(q)] - tm[static_cast<std::size_t>(q)]) / (2.0 * h);
      worst_c1 = std::max(worst_c1, tensor_rel_err(got, fd));
    }

    MESSAGE(label, " criterion_term_derivative worst rel err: K=1 ", worst_c1, ", K=2 ", worst_c2);
    CHECK(worst_c1 <= bound_fd);
    CHECK(worst_c2 <= bound_fd);
  }
}

template <class F>
void check_refusal_prefix(F&& fn) {
  bool threw = false;
  try {
    fn();
  } catch (const std::invalid_argument& ex) {
    threw = true;
    const std::string msg = ex.what();
    CHECK_MESSAGE(msg.rfind("make_design_penalty_terms: ", 0) == 0, ("unexpected message: " + msg));
  }
  CHECK(threw);
}

}  // namespace

TEST_CASE("penalty design: derivatives in the coefficients against central differences") {
  constexpr double w = 0.7;

  // Penalty A: normal_score_penalty<mvgaussian1<ar1>, gamma1, student_t1>
  // Hyperparameters: 0 gamma mu, 1 gamma phi, 2 student_t loc (fixed 0), 3 student_t scale, 4 student_t df, 5 eta.
  const PenA pen_a(ld::mvgaussian1_distrib<lpd::ar1_pdmat>(lpd::ar1_pdmat(2)), ld::gamma1_distrib{},
                   ld::student_t1_distrib{});
  const std::vector<le::hyperparameter_design> design_a = {
      {log_map(), {0, 1}, {1.0, w}, 0.0},      // gamma mu (shares coeff 1 with gamma phi)
      {log_map(), {2, 1}, {1.0, w}, 0.0},      // gamma phi
      {identity_map(), {}, {}, 0.0},           // student_t loc fixed at 0
      {log_map(), {3}, {1.0}, 0.0},            // student_t scale
      {log_map(), {4}, {1.0}, 0.0},            // student_t df
      {identity_map(), {5, 6}, {1.0, w}, 0.0}  // eta
  };
  const auto terms_a = le::make_design_penalty_terms(pen_a, {{0, 1}}, design_a);
  REQUIRE(terms_a.size() == 1);
  REQUIRE(terms_a[0].theta_source == std::vector<int>{0, 1, 2, 3, 4, 5, 6});
  const std::vector<double> alpha_a = {0.1, 0.3, -0.5, -0.2, 1.8, 0.15, 0.25};
  const double beta_a[2] = {1.3, -0.4};
  check_derivatives_fd("A (normal_score gamma+student_t)", terms_a[0], alpha_a, beta_a);

  // Penalty B: distrib_penalty<mvgaussian1<unit_diagonal_scaled<ar1>>>
  // Hyperparameters: 0 log sd 1, 1 log sd 2, 2 eta.
  const PenB pen_b(ld::mvgaussian1_distrib<ScaledAR1>(ScaledAR1(lpd::ar1_pdmat(2))));
  const std::vector<le::hyperparameter_design> design_b = {
      {identity_map(), {0, 1}, {1.0, w}, 0.0},  // log sd 1 (shares coeff 1 with log sd 2)
      {identity_map(), {2, 1}, {1.0, w}, 0.0},  // log sd 2
      {identity_map(), {3, 4}, {1.0, w}, 0.0}   // eta
  };
  const auto terms_b = le::make_design_penalty_terms(pen_b, {{0, 1}}, design_b);
  REQUIRE(terms_b.size() == 1);
  REQUIRE(terms_b[0].theta_source == std::vector<int>{0, 1, 2, 3, 4});
  const std::vector<double> alpha_b = {-0.4, 0.3, -0.2, 0.1, 0.25};
  const double beta_b[2] = {0.3, -0.5};
  check_derivatives_fd("B (mvgaussian scaled ar1)", terms_b[0], alpha_b, beta_b);
}

TEST_CASE("penalty design: rows are grouped") {
  const PenB pen_b(ld::mvgaussian1_distrib<ScaledAR1>(ScaledAR1(lpd::ar1_pdmat(2))));
  const std::vector<std::vector<int>> reps = {{0, 1}, {2, 3}, {4, 5}, {6, 7}, {8, 9}};
  const std::vector<double> rows_sd1 = {1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 2.0};
  const std::vector<double> ones(5, 1.0);
  const std::vector<le::hyperparameter_design> design = {
      {identity_map(), {0, 1}, rows_sd1, 0.0},
      {identity_map(), {2}, ones, 0.0},
      {identity_map(), {3}, ones, 0.0},
  };
  const auto terms = le::make_design_penalty_terms(pen_b, reps, design);
  REQUIRE(terms.size() == 3);
  CHECK(terms[0].replicates == std::vector<std::vector<int>>{{0, 1}, {4, 5}});
  CHECK(terms[1].replicates == std::vector<std::vector<int>>{{2, 3}, {6, 7}});
  CHECK(terms[2].replicates == std::vector<std::vector<int>>{{8, 9}});
  CHECK(terms[0].theta_source == std::vector<int>{0, 2, 3});
  CHECK(terms[1].theta_source == std::vector<int>{0, 1, 2, 3});
  CHECK(terms[2].theta_source == std::vector<int>{0, 1, 2, 3});
  CHECK(terms[0].penalty->theta_size() == 3);
  CHECK(terms[1].penalty->theta_size() == 4);
  CHECK(terms[2].penalty->theta_size() == 4);
}

TEST_CASE("penalty design: refusals") {
  const PenB pen_b(ld::mvgaussian1_distrib<ScaledAR1>(ScaledAR1(lpd::ar1_pdmat(2))));
  const std::vector<std::vector<int>> reps = {{0, 1}, {2, 3}};
  const std::vector<le::hyperparameter_design> valid = {
      {identity_map(), {0}, {1.0, 1.0}, 0.0},
      {identity_map(), {1}, {1.0, 1.0}, 0.0},
      {identity_map(), {}, {}, 0.0},
  };

  // No replicate
  check_refusal_prefix([&] { (void)le::make_design_penalty_terms(pen_b, {}, valid); });

  // design.size() != p.theta_size()
  check_refusal_prefix([&] {
    auto d = valid;
    d.pop_back();
    (void)le::make_design_penalty_terms(pen_b, reps, d);
  });

  // Wrong replicate length
  check_refusal_prefix([&] { (void)le::make_design_penalty_terms(pen_b, {{0, 1}, {2}}, valid); });

  // Wrong rows.size() on non-fixed hyperparameter
  check_refusal_prefix([&] {
    auto d = valid;
    d[0].rows = {1.0};
    (void)le::make_design_penalty_terms(pen_b, reps, d);
  });

  // Non-empty rows on fixed hyperparameter
  check_refusal_prefix([&] {
    auto d = valid;
    d[2].rows = {1.0};
    (void)le::make_design_penalty_terms(pen_b, reps, d);
  });

  // Outer index < 0
  check_refusal_prefix([&] {
    auto d = valid;
    d[0].outer = {-1};
    (void)le::make_design_penalty_terms(pen_b, reps, d);
  });

  // Duplicate outer index in one hyperparameter
  check_refusal_prefix([&] {
    auto d = valid;
    d[0].outer = {0, 0};
    d[0].rows = {1.0, 0.5, 1.0, 0.5};
    (void)le::make_design_penalty_terms(pen_b, reps, d);
  });

  // Non-finite row entries (NaN and Inf)
  check_refusal_prefix([&] {
    auto d = valid;
    d[0].rows[1] = std::numeric_limits<double>::quiet_NaN();
    (void)le::make_design_penalty_terms(pen_b, reps, d);
  });
  check_refusal_prefix([&] {
    auto d = valid;
    d[0].rows[1] = std::numeric_limits<double>::infinity();
    (void)le::make_design_penalty_terms(pen_b, reps, d);
  });

  // Kinked penalty
  using uam_laplace = ld::univariate_as_multivariate<ld::laplace1_distrib>;
  const lpen::distrib_penalty<uam_laplace> pen_lap{uam_laplace(ld::laplace1_distrib{})};
  check_refusal_prefix([&] {
    const std::vector<le::hyperparameter_design> dl = {{log_map(), {0}, {1.0}, 0.0}};
    (void)le::make_design_penalty_terms(pen_lap, {{0}}, dl);
  });

  // Derivative order K > 2 throws on the wrapper
  const auto terms = le::make_design_penalty_terms(pen_b, reps, valid);
  auto ev = terms[0].penalty->clone();
  const double alpha[2] = {-0.3, -0.2};
  const double beta[2] = {0.2, -0.4};
  ev->set_theta(alpha);
  const int idx3[3] = {0, 0, 0};
  double out[4] = {};
  CHECK_THROWS_AS(ev->derivative(0, 3, idx3, beta, out), std::invalid_argument);
}

TEST_CASE("penalty design: clone keeps the coefficients") {
  const PenB pen_b(ld::mvgaussian1_distrib<ScaledAR1>(ScaledAR1(lpd::ar1_pdmat(2))));
  const std::vector<le::hyperparameter_design> design = {
      {identity_map(), {0, 1}, {1.0, 0.7}, 0.0},
      {identity_map(), {2}, {1.0}, 0.0},
      {identity_map(), {3}, {1.0}, 0.0},
  };
  const auto terms = le::make_design_penalty_terms(pen_b, {{0, 1}}, design);
  auto ev = terms[0].penalty->clone();
  const double alpha[4] = {-0.4, 0.3, -0.2, 0.15};
  const double beta[2] = {0.3, -0.5};
  ev->set_theta(alpha);

  const double v1 = ev->value(beta);
  double d1_before[2] = {};
  const int idx[1] = {1};
  const bool ok1 = ev->derivative(1, 1, idx, beta, d1_before);

  auto cloned = ev->clone();
  const double v2 = cloned->value(beta);
  double d1_after[2] = {};
  const bool ok2 = cloned->derivative(1, 1, idx, beta, d1_after);

  CHECK(v1 == v2);
  CHECK(ok1 == ok2);
  CHECK(d1_before[0] == d1_after[0]);
  CHECK(d1_before[1] == d1_after[1]);
}
