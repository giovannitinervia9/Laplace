// Gaussian and Student t copulas in the engine with missing components: the start from the observed values, a fit,
// the value as a sum over complete and incomplete units, and the marginal criterion against differences.
#include <doctest/doctest.h>

#include <laplace/distrib/generic_start.hpp>
#include <laplace/engine/marginal_criterion.hpp>

#include "engine_models.hpp"
#include "student_copula_instances.hpp"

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

using copula_test_inst::copula_law;
using copula_test_inst::corr;
using copula_test_inst::student_copula_law;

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

// Coordinates: 0 mu, 1 its slope, 2 log sigma, 3 log mean, 4 its slope, 5 log phi, 6 eta and, for the Student t copula,
// 7 log nu; with G > 0 one effect per group, shared by mu and log mean.
template <class Law>
std::vector<double> truth() {
  std::vector<double> t = {0.5, 0.8, -0.2, 0.6, -0.5, -0.9, 0.7};
  if (Law::student) t.push_back(1.4);
  return t;
}

// Unit i lacks its first component when i % 5 = 1, its second when i % 5 = 2, and both when i % 20 = 3.
template <class Law>
le::row_model_spec simulate(int n, int G, std::uint64_t seed) {
  const Law law(corr(2), {0, 1});
  const std::vector<double> t = truth<Law>();
  engine_test::rng r(seed);
  std::vector<double> one(n, 1.0), x(n), y(2 * n), b(std::max(G, 1), 0.0), w(law.rng_scratch_size());
  for (int g = 0; g < G; ++g) b[g] = 0.3 * r.norm();
  le::row_model_spec s;
  for (int i = 0; i < n; ++i) {
    x[i] = r.norm();
    const double e = G > 0 ? b[i % G] : 0.0;
    const double par[6] = {t[0] + t[1] * x[i] + e, std::exp(t[2]), std::exp(t[3] + t[4] * x[i] + e),
                           std::exp(t[5]), t[6], Law::student ? std::exp(t.back()) : 0.0};
    law.rng(par, seed, static_cast<std::uint64_t>(i), &y[2 * i], w.data());
    const double nan = std::numeric_limits<double>::quiet_NaN();
    if (i % 5 == 1 || i % 20 == 3) y[2 * i] = nan;
    if (i % 5 == 2 || i % 20 == 3) y[2 * i + 1] = nan;
    if (G > 0) s.group.push_back(i % G);
  }
  const int N = static_cast<int>(t.size());
  const int R = Law::student ? 6 : 5;
  s.n_predictors = R;
  s.distrib = 0;
  s.response_dimension = 2;
  s.y = y;
  s.n_global = N;
  s.n_groups = G;
  s.group_width = G > 0 ? 1 : 0;
  s.design = {le::design_column(0, one, 0), le::design_column(0, x, 1),   le::design_column(1, one, 2),
              le::design_column(2, one, 3), le::design_column(2, x, 4),   le::design_column(3, one, 5),
              le::design_column(4, one, 6)};
  if (Law::student) s.design.push_back(le::design_column(5, one, 7));
  if (G > 0) {
    s.design.push_back(le::design_group_effect(s, 0, one, 0));
    s.design.push_back(le::design_group_effect(s, 2, one, 0));
  }
  for (const int p : {1, 2, 3}) s.nodes.push_back(engine_test::link_node(p));
  s.param_value = {0, R, R + 1, R + 2, 4};
  if (Law::student) {
    s.nodes.push_back(engine_test::link_node(5));
    s.param_value.push_back(R + 3);
  }
  s.distrib_instance = le::make_row_distrib_instance(law);
  return s;
}

template <class Law>
void check_fit(std::uint64_t seed) {
  using list = le::distrib_list<Law>;
  const int n = 1500;
  const le::row_model_spec s = simulate<Law>(n, 0, seed);
  const le::row_model m = le::build_row_model(s, Law::student ? 6 : 5, 10);
  const std::vector<double> t = truth<Law>();
  const int N = static_cast<int>(t.size());

  // the start of each component is that of its law on its observed values
  std::vector<double> seen[2];
  for (int i = 0; i < 2 * n; ++i)
    if (!std::isnan(s.y[i])) seen[i % 2].push_back(s.y[i]);
  const auto a = ld::distrib_param_values(ld::distrib_start_value(ld::gaussian1_distrib{}, seen[0]));
  const auto b = ld::distrib_param_values(ld::distrib_start_value(ld::gamma1_distrib{}, seen[1]));
  const std::vector<double> start = le::row_model_start_value<list>(m);
  const double want[4] = {a[0], std::log(a[1]), std::log(b[0]), std::log(b[1])};
  const int at[4] = {0, 2, 3, 5};
  for (int k = 0; k < 4; ++k) CHECK(std::fabs(start[at[k]] - want[k]) <= 1e-14 * (1.0 + std::fabs(want[k])));

  // the objective is minus the sum of the log-densities: complete units, and the observed component of the others
  le::row_model_objective<list, lo::dense_curvature_matrix> obj(m, {}, {}, le::row_curvature::observed);
  lo::optimizer_vector g("g", N), gs("gs", N);
  lo::dense_curvature_matrix H("H", N, N);
  const double v0 = obj.value_gradient_curvature(to_vec(t), gs, H);
  const Law law(corr(2), {0, 1});
  std::vector<double> w(law.state_size());
  double sum = 0.0;
  for (int i = 0; i < n; ++i) {
    const double x = s.design[1].value[i];
    const double par[6] = {t[0] + t[1] * x, std::exp(t[2]), std::exp(t[3] + t[4] * x), std::exp(t[5]), t[6],
                           Law::student ? std::exp(t.back()) : 0.0};
    const double* const yi = &s.y[2 * i];
    if (!std::isnan(yi[0]) && !std::isnan(yi[1])) sum -= law.logpdf(law.theta_state(nullptr, w.data()), yi, par);
    else if (!std::isnan(yi[0])) sum -= ld::gaussian1_distrib{par[0], par[1]}.logpdf(yi[0]);
    else if (!std::isnan(yi[1])) sum -= ld::gamma1_distrib{par[2], par[3]}.logpdf(yi[1]);
  }
  MESSAGE("objective ", v0, ", minus the sum by units ", v0 - sum);
  CHECK(std::fabs(v0 - sum) <= 1e-12 * std::fabs(sum));

  // the gradient against differences of the value
  double worst = 0.0;
  for (int j = 0; j < N; ++j) {
    double v[4];
    for (int i = 0; i < 4; ++i) {
      std::vector<double> z = t;
      z[j] += (i % 2 == 0 ? 1.0 : -1.0) * (i < 2 ? 2e-3 : 1e-3);
      v[i] = obj.value_gradient_curvature(to_vec(z), g, H);
    }
    const double fd = (4.0 * (v[2] - v[3]) / 2e-3 - (v[0] - v[1]) / 4e-3) / 3.0;
    worst = std::max(worst, std::fabs(gs(j) - fd) / (1.0 + std::fabs(fd)));
  }

  const auto fit = le::fit_inner(obj, newton(1e-8));
  REQUIRE(lo::optimizer_succeeded(fit.optimizer.status));
  // about a chi-square with at most 8 degrees of freedom, whose quantile 0.999 is 26.1
  const double ratio = 2.0 * (v0 - obj.value_gradient_curvature(fit.optimizer.point, g, H));
  MESSAGE("gradient error ", worst, "; iterations ", fit.optimizer.iterations,
          "; likelihood ratio against the simulation's coefficients ", ratio);
  CHECK(worst <= 1e-7);
  CHECK(ratio >= 0.0);
  CHECK(ratio <= 26.1);
}

template <class Law>
void check_criterion(std::uint64_t seed) {
  using list = le::distrib_list<Law>;
  const le::row_model_spec s = simulate<Law>(90, 15, seed);
  const le::row_model m = le::build_row_model(s, Law::student ? 6 : 5, 10);
  const std::vector<le::penalty_term> pen = {engine_test::group_gaussian_prior(s, 0, 0, 1.0)};
  const std::vector<le::penalty_hyperparameter> hyper = {{engine_test::log_link()}};
  std::vector<double> x0 = truth<Law>();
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

// The Gaussian component is complete. The gamma one is observed in the units i with y2[i] > 0.
template <class Law>
le::row_model_spec second_component(const std::vector<double>& y2) {
  const int n = static_cast<int>(y2.size());
  le::row_model_spec s = simulate<Law>(n, 0, 2026122525ULL);
  for (int i = 0; i < n; ++i) {
    s.y[2 * i] = 0.1 * (i % 7);
    s.y[2 * i + 1] = y2[i] > 0.0 ? y2[i] : std::numeric_limits<double>::quiet_NaN();
  }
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

template <class Law>
void check_start_edges() {
  using list = le::distrib_list<Law>;
  // observed in 20 units of 80, its values spread by sqrt(80 / 20) = 2 about their mean 1.12 would reach -0.90
  std::vector<double> y2(80, -1.0);
  for (int i = 0; i < 20; ++i) y2[4 * i] = i == 0 ? 10.0 : 0.05 + 0.06 * i;
  double mean = 0.0, square = 0.0;
  for (int i = 0; i < 20; ++i) mean += y2[4 * i] / 20.0;
  for (int i = 0; i < 20; ++i) square += (y2[4 * i] - mean) * (y2[4 * i] - mean) / 20.0;
  double least = y2[0];
  for (int i = 0; i < 20; ++i) least = std::min(least, mean + 2.0 * (y2[4 * i] - mean));
  CHECK(least < 0.0);
  const std::vector<double> start = le::row_model_start_value<list>(le::build_row_model(second_component<Law>(y2), Law::student ? 6 : 5, 10));
  CHECK(std::fabs(start[3] - std::log(mean)) <= 1e-14 * (1.0 + std::fabs(std::log(mean))));
  CHECK(std::fabs(start[5] - std::log(square / (mean * mean))) <= 1e-13);

  // observed in one unit: no start, by name, and the objective is still defined; in none: the model is refused
  std::vector<double> single(80, -1.0);
  single[11] = 1.7;
  const le::row_model m = le::build_row_model(second_component<Law>(single), Law::student ? 6 : 5, 10);
  const std::string one = message_of([&] { le::row_model_start_value<list>(m); });
  INFO(one);
  CHECK(one.find("component 1 is observed in 1 units") != std::string::npos);
  CHECK(one.find("give x0") != std::string::npos);
  const std::vector<double> t = truth<Law>();
  le::row_model_objective<list, lo::dense_curvature_matrix> obj(m, {}, {}, le::row_curvature::observed);
  lo::optimizer_vector g("g", t.size());
  lo::dense_curvature_matrix H("H", t.size(), t.size());
  CHECK(std::isfinite(obj.value_gradient_curvature(to_vec(t), g, H)));

  const std::string none = message_of([&] { le::build_row_model(second_component<Law>(std::vector<double>(80, -1.0)), Law::student ? 6 : 5, 10); });
  INFO(none);
  CHECK(none.find("component 1 of the response is missing (NaN) in every unit") != std::string::npos);
  const Law law(corr(2), {0, 1});
  std::vector<double> par(law.param_size(0));
  const le::row_model_spec s = second_component<Law>(std::vector<double>(80, -1.0));
  CHECK(message_of([&] { law.start_value(s.y.data(), 80, par.data()); }).find("observed in 0 units") != std::string::npos);
}

}  // namespace

TEST_CASE("engine copula, missing components: the start of a positive component, and one observed in few units") {
  SUBCASE("Gaussian copula") { check_start_edges<copula_law>(); }
  SUBCASE("Student t copula") { check_start_edges<student_copula_law>(); }
}

TEST_CASE("engine copula, missing components: start, value, gradient and fit") {
  SUBCASE("Gaussian copula") { check_fit<copula_law>(2026122521ULL); }
  SUBCASE("Student t copula") { check_fit<student_copula_law>(2026122522ULL); }
}

TEST_CASE("engine copula, missing components: marginal criterion against differences") {
  SUBCASE("Gaussian copula") { check_criterion<copula_law>(2026122523ULL); }
  SUBCASE("Student t copula") { check_criterion<student_copula_law>(2026122524ULL); }
}
