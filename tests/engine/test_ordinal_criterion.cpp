// Marginal criterion gradient and Hessian against Richardson central differences
// for 3-category ordinal models with a shared group effect and with an added
// shared periodic smooth term.
#include "censored_fit.hpp"
#include "ordinal_fit_common.hpp"

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace {

using namespace ordinal_fit_test;

constexpr double bound_grad = 5e-10;
constexpr double bound_hess = 4e-12;
constexpr double two_pi = 6.28318530717958647692;

le::row_model_spec ordinal_group_spec(ld::ordinal_comparison comp, lb::scalar_bijector_map lk, bool reverse,
                                      std::uint64_t seed, bool with_smooth = false) {
  constexpr int K = 3;
  constexpr int n = 240;
  constexpr int G = 8;
  constexpr int trials = 6;
  engine_test::rng r(seed);

  const ord_t law(K, comp, lk, reverse, static_cast<double>(trials));
  const double sgn = reverse ? -1.0 : 1.0;
  const double a0 = sgn * (-0.7);
  const double a1 = sgn * 0.8;
  const double b0 = sgn * 0.5;
  const double b1 = sgn * 0.9;

  std::vector<double> one(n, 1.0), x(n), z(n), y(static_cast<std::size_t>(n) * K, 0.0), ug(G);
  std::vector<int> group(n);
  for (int g = 0; g < G; ++g) ug[static_cast<std::size_t>(g)] = 0.5 * r.norm();
  for (int i = 0; i < n; ++i) {
    const int g = i % G;
    group[static_cast<std::size_t>(i)] = g;
    x[static_cast<std::size_t>(i)] = r.unif() - 0.5;
    double smooth_eff = 0.0;
    if (with_smooth) {
      z[static_cast<std::size_t>(i)] = r.unif();
      smooth_eff = 0.4 * std::sin(two_pi * z[static_cast<std::size_t>(i)]);
    }
    const double eta0 = a0 + b0 * x[static_cast<std::size_t>(i)] + smooth_eff + ug[static_cast<std::size_t>(g)];
    const double eta1 = a1 + b1 * x[static_cast<std::size_t>(i)] + smooth_eff + ug[static_cast<std::size_t>(g)];
    const std::vector<double> counts = draw_counts({eta0, eta1}, K, law, trials, r);
    for (int j = 0; j < K; ++j) y[static_cast<std::size_t>(i) * K + j] = counts[static_cast<std::size_t>(j)];
  }

  le::row_model_spec s;
  s.n_predictors = 2;
  s.distrib = 0;
  s.response_dimension = K;
  s.y = y;
  s.n_global = with_smooth ? 10 : 4;
  s.n_groups = G;
  s.group_width = 1;
  s.group = group;
  s.design = {
      le::design_column(0, one, 0),
      le::design_column(0, x, 1),
      le::design_column(1, one, 2),
      le::design_column(1, x, 3),
  };
  if (with_smooth) {
    for (int k = 1; k <= 3; ++k) {
      std::vector<double> ck(n), sk(n);
      for (int i = 0; i < n; ++i) {
        const double ang = two_pi * static_cast<double>(k) * z[static_cast<std::size_t>(i)];
        ck[static_cast<std::size_t>(i)] = std::cos(ang);
        sk[static_cast<std::size_t>(i)] = std::sin(ang);
      }
      const int col_c = 4 + 2 * (k - 1);
      const int col_s = col_c + 1;
      s.design.push_back(le::design_column(0, ck, col_c));
      s.design.push_back(le::design_column(0, sk, col_s));
      s.design.push_back(le::design_column(1, ck, col_c));
      s.design.push_back(le::design_column(1, sk, col_s));
    }
  }
  s.design.push_back(le::design_group_effect(s, 0, one, 0));
  s.design.push_back(le::design_group_effect(s, 1, one, 0));
  s.param_value = {0, 1};
  s.distrib_instance = le::make_row_distrib_instance(law);
  return s;
}

void run_group_case(const char* label, ld::ordinal_comparison comp, lb::scalar_bijector_map lk, bool reverse,
                    std::uint64_t seed) {
  const le::row_model_spec s = ordinal_group_spec(comp, lk, reverse, seed, false);
  const le::row_model m = le::build_row_model(s, 2, 8);
  const std::vector<le::penalty_term> pen = {engine_test::group_gaussian_prior(s, 0, 0, 1.0)};
  const std::vector<le::penalty_hyperparameter> hyper = {le::penalty_hyperparameter{engine_test::log_link()}};
  std::vector<double> x0(static_cast<std::size_t>(m.n_coordinates()), 0.0);
  const double sgn = reverse ? -1.0 : 1.0;
  x0[0] = sgn * (-0.7);
  x0[2] = sgn * 0.8;
  const std::vector<double> u0 = {std::log(0.4)};

  const auto c = censored_fit_test::check_criterion<ord_distribs>(m, pen, hyper, x0, u0, 1e-3);
  MESSAGE(std::string(label), ": grad err ", c.grad_err, " of ", c.grad_scale, ", hess err ", c.hess_err, " of ",
          c.hess_scale);
  CHECK(c.grad_err <= bound_grad * (1.0 + c.grad_scale));
  CHECK(c.hess_err <= bound_hess * (1.0 + c.hess_scale));
}

}  // namespace

TEST_CASE("engine ordinal criterion: cumulative cloglog with shared group effect") {
  run_group_case("cumulative cloglog", ld::ordinal_comparison::cumulative, lb::scalar_bijector_map::cloglog, false,
                 2026122611ULL);
}

TEST_CASE("engine ordinal criterion: reversed cumulative logit with shared group effect") {
  run_group_case("cumulative logit reverse", ld::ordinal_comparison::cumulative, lb::scalar_bijector_map::logit, true,
                 2026122612ULL);
}

TEST_CASE("engine ordinal criterion: adjacent probit with shared group effect") {
  run_group_case("adjacent probit", ld::ordinal_comparison::adjacent, lb::scalar_bijector_map::probit, false,
                 2026122613ULL);
}

TEST_CASE("engine ordinal criterion: sequential logit with shared group effect") {
  run_group_case("sequential logit", ld::ordinal_comparison::sequential, lb::scalar_bijector_map::logit, false,
                 2026122614ULL);
}

TEST_CASE("engine ordinal criterion: cumulative logit with shared group effect and smooth periodic term") {
  const le::row_model_spec s = ordinal_group_spec(ld::ordinal_comparison::cumulative, lb::scalar_bijector_map::logit,
                                                  false, 2026122615ULL, true);
  const le::row_model m = le::build_row_model(s, 2, 8);

  std::vector<double> S(36, 0.0);
  for (int k = 1; k <= 3; ++k) {
    const double w = static_cast<double>(k * k * k * k);
    const int j0 = 2 * (k - 1);
    const int j1 = j0 + 1;
    S[static_cast<std::size_t>(j0 + 6 * j0)] = w;
    S[static_cast<std::size_t>(j1 + 6 * j1)] = w;
  }
  const std::vector<le::penalty_term> pen = {
      engine_test::group_gaussian_prior(s, 0, 0, 1.0),
      engine_test::smooth_prior(4, 6, S, 1, 0.0),
  };
  const std::vector<le::penalty_hyperparameter> hyper = {
      le::penalty_hyperparameter{engine_test::log_link()},
      le::penalty_hyperparameter{},
  };
  std::vector<double> x0(static_cast<std::size_t>(m.n_coordinates()), 0.0);
  x0[0] = -0.7;
  x0[2] = 0.8;
  const std::vector<double> u0 = {std::log(0.4), 0.5};

  const auto c = censored_fit_test::check_criterion<ord_distribs>(m, pen, hyper, x0, u0, 1e-3);
  MESSAGE("cumulative logit smooth: grad err ", c.grad_err, " of ", c.grad_scale, ", hess err ", c.hess_err, " of ",
          c.hess_scale);
  CHECK(c.grad_err <= bound_grad * (1.0 + c.grad_scale));
  CHECK(c.hess_err <= bound_hess * (1.0 + c.hess_scale));
}
