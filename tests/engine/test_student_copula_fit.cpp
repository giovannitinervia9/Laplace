// Student t copula in the engine: a fit from its own start, the likelihood ratio against the simulation's
// coefficients, the marginal criterion against differences, and what is refused by name.
#include <doctest/doctest.h>

#include <laplace/engine/marginal_criterion.hpp>

#include "student_copula_instances.hpp"
#include "engine_models.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace ld = laplace::distrib;
namespace le = laplace::engine;
namespace lo = laplace::optimizers;

using copula_test_inst::corr;
using copula_test_inst::student_copula_law;
using list = le::distrib_list<student_copula_law>;

lo::optimizer_vector to_vec(const std::vector<double>& v) {
  lo::optimizer_vector x("v", v.size());
  for (std::size_t j = 0; j < v.size(); ++j) x(j) = v[j];
  return x;
}

lo::newton_optimizer<> newton(double tolerance) {
  lo::newton_optimizer<> nt;
  nt.stop_rule.tolerance = tolerance;
  return nt;
}

// Coordinates: 0 mu, 1 its slope, 2 log sigma, 3 log mean, 4 its slope, 5 log phi, 6 eta, 7 log nu; with G > 0
// one effect per group, shared by mu and log mean, with standard deviation 0.3 in the simulation.
const std::vector<double> truth = {0.5, 0.8, -0.2, 0.6, -0.5, -0.9, 0.7, 1.4};

le::row_model_spec simulate(int n, int G, std::uint64_t seed) {
  const student_copula_law law(corr(2), {0, 1});
  engine_test::rng r(seed);
  std::vector<double> one(n, 1.0), x(n), y(2 * n), b(std::max(G, 1), 0.0), w(law.rng_scratch_size());
  for (int g = 0; g < G; ++g) b[g] = 0.3 * r.norm();
  le::row_model_spec s;
  for (int i = 0; i < n; ++i) {
    x[i] = r.norm();
    const double e = G > 0 ? b[i % G] : 0.0;
    const double par[6] = {truth[0] + truth[1] * x[i] + e, std::exp(truth[2]),
                           std::exp(truth[3] + truth[4] * x[i] + e), std::exp(truth[5]), truth[6], std::exp(truth[7])};
    law.rng(par, seed, static_cast<std::uint64_t>(i), &y[2 * i], w.data());
    if (G > 0) s.group.push_back(i % G);
  }
  s.n_predictors = 6;
  s.distrib = 0;
  s.response_dimension = 2;
  s.y = y;
  s.n_global = 8;
  s.n_groups = G;
  s.group_width = G > 0 ? 1 : 0;
  s.design = {le::design_column(0, one, 0), le::design_column(0, x, 1),   le::design_column(1, one, 2),
              le::design_column(2, one, 3), le::design_column(2, x, 4),   le::design_column(3, one, 5),
              le::design_column(4, one, 6), le::design_column(5, one, 7)};
  if (G > 0) {
    s.design.push_back(le::design_group_effect(s, 0, one, 0));
    s.design.push_back(le::design_group_effect(s, 2, one, 0));
  }
  for (const int p : {1, 2, 3, 5}) s.nodes.push_back(engine_test::link_node(p));
  s.param_value = {0, 6, 7, 8, 4, 9};
  s.distrib_instance = le::make_row_distrib_instance(law);
  return s;
}

template <class F>
std::string message_of(F&& f) {
  try {
    f();
  } catch (const std::invalid_argument& e) {
    return e.what();
  }
  return "";
}

}  // namespace

TEST_CASE("engine Student copula: fit from its own start") {
  const le::row_model m = le::build_row_model(simulate(1500, 0, 2026122511ULL), 6, 10);
  const std::vector<double> start = le::row_model_start_value<list>(m);
  CHECK(start[6] == 0.0);
  CHECK(std::fabs(start[7] - std::log(5.0)) <= 1e-15 * 5.0);

  le::row_model_objective<list, lo::dense_curvature_matrix> obj(m, {}, {}, le::row_curvature::observed);
  const auto fit = le::fit_inner(obj, newton(1e-8));
  const auto ref = le::fit_inner(obj, to_vec(truth), newton(1e-8));
  REQUIRE(lo::optimizer_succeeded(fit.optimizer.status));
  REQUIRE(lo::optimizer_succeeded(ref.optimizer.status));

  // the gradient against differences of the value at the start, and the estimates within 4 standard errors
  const int N = 8;
  lo::optimizer_vector g("g", N), gs("gs", N);
  lo::dense_curvature_matrix H("H", N, N);
  obj.value_gradient_curvature(to_vec(start), gs, H);
  for (int j = 0; j < N; ++j) {
    double v[4];
    for (int i = 0; i < 4; ++i) {
      std::vector<double> z = start;
      z[j] += (i % 2 == 0 ? 1.0 : -1.0) * (i < 2 ? 2e-3 : 1e-3);
      v[i] = obj.value_gradient_curvature(to_vec(z), g, H);
    }
    const double fd = (4.0 * (v[2] - v[3]) / 2e-3 - (v[0] - v[1]) / 4e-3) / 3.0;
    CHECK(std::fabs(gs(j) - fd) <= 1e-7 * (1.0 + std::fabs(fd)));
  }
  double worst = 0.0;
  for (int j = 0; j < N; ++j) worst = std::max(worst, std::fabs(fit.optimizer.point(j) - ref.optimizer.point(j)));
  // about a chi-square with 8 degrees of freedom, whose quantile 0.999 is 26.1
  const double ratio = 2.0 * (obj.value_gradient_curvature(to_vec(truth), g, H) -
                              obj.value_gradient_curvature(fit.optimizer.point, g, H));
  MESSAGE("iterations ", fit.optimizer.iterations, " from the start, ", ref.optimizer.iterations,
          " from the simulation's coefficients; largest difference ", worst, "; nu ",
          std::exp(fit.optimizer.point(7)), "; likelihood ratio against the simulation's coefficients ", ratio);
  CHECK(worst <= 1e-8);
  CHECK(ratio >= 0.0);
  CHECK(ratio <= 26.1);
}

TEST_CASE("engine Student copula: marginal criterion against differences") {
  const le::row_model_spec s = simulate(90, 15, 2026122512ULL);
  const le::row_model m = le::build_row_model(s, 6, 10);
  const std::vector<le::penalty_term> pen = {engine_test::group_gaussian_prior(s, 0, 0, 1.0)};
  const std::vector<le::penalty_hyperparameter> hyper = {{engine_test::log_link()}};
  std::vector<double> x0 = truth;
  x0.resize(m.n_coordinates(), 0.0);
  lo::optimizer_vector g("g", 1);
  lo::dense_curvature_matrix H("H", 1, 1);
  le::laplace_marginal_criterion<list> crit(m, pen, hyper, {}, {}, x0, newton(1e-13));
  for (const double u : {std::log(0.25), std::log(0.6)}) {
    crit.value_gradient_curvature(to_vec({u}), g, H);
    const double g0 = g(0), h0 = H(0, 0);
    double dv[2], dg[2];
    for (int k = 0; k < 2; ++k) {
      const double h = k == 0 ? 2e-3 : 1e-3;
      const double vp = crit.value_gradient(to_vec({u + h}), g), gp = g(0);
      const double vm = crit.value_gradient(to_vec({u - h}), g);
      dv[k] = (vp - vm) / (2.0 * h);
      dg[k] = (gp - g(0)) / (2.0 * h);
    }
    const double eg = std::fabs((4.0 * dv[1] - dv[0]) / 3.0 - g0), eh = std::fabs((4.0 * dg[1] - dg[0]) / 3.0 - h0);
    MESSAGE("gradient ", g0, " error ", eg, ", Hessian ", h0, " error ", eh);
    CHECK(eg <= 1e-8 * (1.0 + std::fabs(g0)));
    CHECK(eh <= 1e-8 * (1.0 + std::fabs(h0)));
  }
}

TEST_CASE("engine Student copula: refused by name") {
  const le::row_model_spec s = simulate(60, 10, 2026122513ULL);
  const le::row_model m = le::build_row_model(s, 6, 10);
  std::vector<double> x0 = truth;
  x0.resize(m.n_coordinates(), 0.0);

  // the expected information in the determinant
  le::laplace_marginal_criterion<list> crit(m, {engine_test::group_gaussian_prior(s, 0, 0, 1.0)},
                                            {{engine_test::log_link()}}, {}, {}, x0, newton(1e-10));
  const std::string expected = message_of([&] {
    crit.set_determinant_information(le::marginal_determinant_information::expected);
    crit.value(to_vec({std::log(0.3)}));
  });
  INFO(expected);
  CHECK(expected.find("expected") != std::string::npos);

  // the cubic correction of a kinked penalty, which reads order 5
  le::laplace_marginal_criterion<list> kinked(
      m, {engine_test::univariate_prior(ld::laplace1_distrib{}, 1, 1, 1, {-1}, {1.0})}, {}, {0}, {}, x0, newton(1e-10));
  const std::string cubic = message_of([&] {
    kinked.set_kink_integral(le::marginal_kink_integral::orthant_sum);
    kinked.value(to_vec({truth[0]}));
  });
  INFO(cubic);
  CHECK(cubic.find("marginal_kink_correction::none") != std::string::npos);

  // a missing component
  le::row_model_spec gap = simulate(60, 0, 2026122514ULL);
  gap.y[7] = std::numeric_limits<double>::quiet_NaN();
  const std::string missing = message_of([&] {
    const le::row_model mg = le::build_row_model(gap, 6, 10);
    le::row_model_objective<list, lo::dense_curvature_matrix> obj(mg, {}, {}, le::row_curvature::observed);
    le::fit_inner(obj, to_vec(truth), newton(1e-8));
  });
  INFO(missing);
  CHECK(missing.find("missing component") != std::string::npos);
}
