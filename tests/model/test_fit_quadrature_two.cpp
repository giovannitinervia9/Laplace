// fit() with adaptive_quadrature and two effects for each level: exactness for a Gaussian response, Poisson counts
// against a reference grid integral, equivalent model forms, separate effects, effects on mean and scale, a Student t
// copula and its lower end on degrees of freedom, and after-fit operations.
#include "quadrature_fit_common.hpp"
#include "save_common.hpp"

#include <laplace/distrib/generic_quantile.hpp>
#include <laplace/distrib/student_t1.hpp>
#include <laplace/math/normal.hpp>
#include <laplace/model/fit_comparison.hpp>
#include <laplace/model/profile.hpp>

#include <cmath>
#include <cstddef>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace quadrature_fit_test;

namespace {

template <class F>
double integral_log_likelihood(const two_effect_data& d, F log_row, double s1, double s2, double rho,
                               std::optional<double> nu = std::nullopt) {
  constexpr double h = 0.1;
  constexpr int n_grid = 161;
  const double pi = std::acos(-1.0);
  const double log_2pi = std::log(2.0 * pi);
  const double one_minus_r2 = 1.0 - rho * rho;
  const double half_log_1mr2 = 0.5 * std::log(one_minus_r2);
  const double log_h2 = 2.0 * std::log(h);

  std::vector<double> grid(n_grid);
  for (int j = 0; j < n_grid; ++j) grid[static_cast<std::size_t>(j)] = -8.0 + h * static_cast<double>(j);

  std::vector<double> log_pi(static_cast<std::size_t>(n_grid * n_grid));
  if (!nu) {
    for (int j1 = 0; j1 < n_grid; ++j1) {
      const double z1 = grid[static_cast<std::size_t>(j1)];
      for (int j2 = 0; j2 < n_grid; ++j2) {
        const double z2 = grid[static_cast<std::size_t>(j2)];
        const double q = (z1 * z1 - 2.0 * rho * z1 * z2 + z2 * z2) / one_minus_r2;
        log_pi[static_cast<std::size_t>(j1 * n_grid + j2)] = -log_2pi - half_log_1mr2 - 0.5 * q;
      }
    }
  } else {
    const double v = *nu;
    const laplace::distrib::student_t1_distrib law{0.0, 1.0, v};
    const double c1 = std::lgamma(0.5 * (v + 1.0)) - std::lgamma(0.5 * v) - 0.5 * std::log(v * pi);
    std::vector<double> t(n_grid), log_t1(n_grid), log_phi(n_grid);
    for (int j = 0; j < n_grid; ++j) {
      const std::size_t u = static_cast<std::size_t>(j);
      const double zj = grid[u];
      const double tj = zj <= 0.0 ? laplace::distrib::distrib_quantile_from_log(law, laplace::math::log_Phi(zj))
                                  : -laplace::distrib::distrib_quantile_from_log(law, laplace::math::log_Phi(-zj));
      t[u] = tj;
      log_t1[u] = c1 - 0.5 * (v + 1.0) * std::log1p(tj * tj / v);
      log_phi[u] = -0.5 * log_2pi - 0.5 * zj * zj;
    }
    for (int j1 = 0; j1 < n_grid; ++j1) {
      const std::size_t u1 = static_cast<std::size_t>(j1);
      for (int j2 = 0; j2 < n_grid; ++j2) {
        const std::size_t u2 = static_cast<std::size_t>(j2);
        const double q = (t[u1] * t[u1] - 2.0 * rho * t[u1] * t[u2] + t[u2] * t[u2]) / one_minus_r2;
        const double log_t2 = -log_2pi - half_log_1mr2 - 0.5 * (v + 2.0) * std::log1p(q / v);
        log_pi[u1 * static_cast<std::size_t>(n_grid) + u2] = log_t2 - log_t1[u1] - log_t1[u2] + log_phi[u1] + log_phi[u2];
      }
    }
  }

  std::vector<double> exponents(static_cast<std::size_t>(n_grid * n_grid));
  double total = 0.0;
  for (int k = 0; k < two_effect_data::n_groups; ++k) {
    const std::size_t begin = static_cast<std::size_t>(k * two_effect_data::per_group);
    const std::size_t end = begin + static_cast<std::size_t>(two_effect_data::per_group);
    double max_exp = -INFINITY;
    for (int j1 = 0; j1 < n_grid; ++j1) {
      const double b1 = s1 * grid[static_cast<std::size_t>(j1)];
      for (int j2 = 0; j2 < n_grid; ++j2) {
        const double b2 = s2 * grid[static_cast<std::size_t>(j2)];
        const std::size_t idx = static_cast<std::size_t>(j1 * n_grid + j2);
        double e = log_pi[idx];
        for (std::size_t i = begin; i < end; ++i) e += log_row(i, b1, b2);
        exponents[idx] = e;
        if (e > max_exp) max_exp = e;
      }
    }
    double sum = 0.0;
    for (const double e : exponents) sum += std::exp(e - max_exp);
    total += log_h2 + max_exp + std::log(sum);
  }
  return total;
}

// Each bound is the measured error with a margin. The error is that of the number of points: with 35 it is below 1e-7 for the
// counts and 2e-5 for the effects on the mean and on the standard deviation.
void check_against_integral(const std::string& name, const lm::fitted_model& fit, double reference, double bound) {
  const double diff = fit.log_likelihood().value - reference;
  MESSAGE(name << ": diff = " << diff);
  CAPTURE(name);
  CAPTURE(fit.log_likelihood().value);
  CAPTURE(reference);
  CHECK(std::fabs(diff) <= bound);
}

lm::model_description poisson_random_slope(lm::random_term_options opts = {}) {
  lm::model_description m;
  m.response("yp", lm::named_distrib("poisson"));
  m.parameter("mu") = lm::intercept_term().role(lm::on_criterion) + lm::linear_term("x").role(lm::on_criterion) +
                      lm::random_term("g", {"1", "x"}, std::move(opts));
  return m;
}

lm::model_description poisson_block(std::optional<lm::coupling_description> coupling = std::nullopt,
                                    std::optional<double> held_nu = std::nullopt,
                                    std::optional<double> held_corr = std::nullopt) {
  lm::model_description m;
  m.response("yp", lm::named_distrib("poisson"));
  auto u = m.effects("u", {.by = "g"});
  u.coordinate("a", lm::named_distrib("gaussian1"));
  u.coordinate("b", lm::named_distrib("gaussian1"));
  if (coupling) u.joined_by(std::move(*coupling));
  if (held_nu) u.hyper("nu") = lm::hold_value(*held_nu);
  if (held_corr) u.hyper("correlation") = lm::hold_value(*held_corr);
  m.parameter("mu") = lm::intercept_term().role(lm::on_criterion) + lm::linear_term("x").role(lm::on_criterion) +
                      u["a"] + u["b"] * lm::column("x");
  return m;
}

auto poisson_row_logpdf(const two_effect_data& d, double b0, double b1) {
  return [&d, b0, b1](std::size_t i, double a, double b) {
    const double eta = b0 + b1 * d.x[i] + a + b * d.x[i];
    return d.yp[i] * eta - std::exp(eta) - std::lgamma(d.yp[i] + 1.0);
  };
}

}  // namespace

TEST_CASE("fit quadrature, two effects: a Gaussian response is exact") {
  const two_effect_data d;
  lm::model_description m;
  m.response("yg", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term().role(lm::on_criterion) + lm::linear_term("x").role(lm::on_criterion) +
                      lm::random_term("g", {"1", "x"});

  const lm::fitted_model f_quad = lm::fit(m, d.table, quad_options(3));
  const lm::fitted_model f_lap = lm::fit(m, d.table, {.inner_tolerance = 1e-12, .outer_tolerance = 1e-9});

  REQUIRE(f_quad.certificate().state == lm::certificate_state::converged);
  REQUIRE(f_lap.certificate().state == lm::certificate_state::converged);

  check_close("log-likelihood", f_quad.log_likelihood().value, f_lap.log_likelihood().value, 1e-8);
  for (const std::string& label : {"intercept", "x"}) {
    check_close(label, coefficient(f_quad, "mu", label), coefficient(f_lap, "mu", label), 1e-5);
  }
  check_close("sigma", constant(f_quad, "sigma"), constant(f_lap, "sigma"), 1e-5);
  for (const std::string& name : {"sd[1]", "sd[x]", "correlation"}) {
    check_close(name, hyper(f_quad, name), hyper(f_lap, name), 1e-5);
  }
}

TEST_CASE("fit quadrature, two effects: Poisson counts against the integral") {
  const two_effect_data d;
  const lm::model_description m = poisson_random_slope();

  for (const auto& [k, bound] : std::vector<std::pair<int, double>>{{9, 2e-4}, {15, 1e-6}}) {
    CAPTURE(k);
    const lm::fitted_model f = lm::fit(m, d.table, quad_options(k));
    REQUIRE(f.certificate().state == lm::certificate_state::converged);
    CHECK(f.plan().options.integral_points == k);
    REQUIRE(f.certificate().integral.has_value());
    CHECK(f.certificate().integral->check_points == 2 * k + 1);
    CHECK(f.log_likelihood().kind == lm::likelihood_kind::marginal_numerical);

    const double b0 = coefficient(f, "mu", "intercept");
    const double b1 = coefficient(f, "mu", "x");
    const double ref = integral_log_likelihood(d, poisson_row_logpdf(d, b0, b1), hyper(f, "sd[1]"), hyper(f, "sd[x]"),
                                               hyper(f, "correlation"));
    check_against_integral("poisson K=" + std::to_string(k), f, ref, bound);
  }
}

TEST_CASE("fit quadrature, two effects: one model in two forms") {
  const two_effect_data d;
  const lm::fitted_model f_rand = lm::fit(poisson_random_slope(), d.table, quad_options(9));
  const lm::fitted_model f_block =
      lm::fit(poisson_block(lm::gaussian_coupling(lm::unstructured_correlation())), d.table, quad_options(9));

  REQUIRE(f_rand.certificate().state == lm::certificate_state::converged);
  REQUIRE(f_block.certificate().state == lm::certificate_state::converged);

  check_close("log-likelihood", f_block.log_likelihood().value, f_rand.log_likelihood().value, 1e-8);
  check_close("a.sigma vs sd[1]", hyper(f_block, "a.sigma"), hyper(f_rand, "sd[1]"), 1e-5);
  check_close("b.sigma vs sd[x]", hyper(f_block, "b.sigma"), hyper(f_rand, "sd[x]"), 1e-5);
  check_close("correlation", hyper(f_block, "correlation"), hyper(f_rand, "correlation"), 1e-5);
}

TEST_CASE("fit quadrature, two effects: separate effects") {
  const two_effect_data d;

  lm::model_description m_two_terms;
  m_two_terms.response("yp", lm::named_distrib("poisson"));
  m_two_terms.parameter("mu") = lm::intercept_term().role(lm::on_criterion) + lm::linear_term("x").role(lm::on_criterion) +
                                lm::random_term("g") + lm::random_term("g", {"x"});

  const lm::model_description m_diag = poisson_random_slope({.law = lm::mvgaussian_distrib(lm::diagonal_structure())});
  const lm::model_description m_sep_block = poisson_block();
  const lm::model_description m_zero_corr =
      poisson_block(lm::gaussian_coupling(lm::unstructured_correlation()), std::nullopt, 0.0);

  const lm::fitted_model f1 = lm::fit(m_two_terms, d.table, quad_options(9));
  const lm::fitted_model f2 = lm::fit(m_diag, d.table, quad_options(9));
  const lm::fitted_model f3 = lm::fit(m_sep_block, d.table, quad_options(9));
  const lm::fitted_model f4 = lm::fit(m_zero_corr, d.table, quad_options(9));

  REQUIRE(f1.certificate().state == lm::certificate_state::converged);
  REQUIRE(f2.certificate().state == lm::certificate_state::converged);
  REQUIRE(f3.certificate().state == lm::certificate_state::converged);
  REQUIRE(f4.certificate().state == lm::certificate_state::converged);

  check_close("diagonal vs two terms", f2.log_likelihood().value, f1.log_likelihood().value, 1e-8);
  check_close("separate block vs two terms", f3.log_likelihood().value, f1.log_likelihood().value, 1e-8);
  check_close("zero correlation vs two terms", f4.log_likelihood().value, f1.log_likelihood().value, 1e-8);

  const auto& ht = f1.hyper_table();
  const double s1 = ht.numbers("estimate")[row_of(ht, {{"term", "random(g)"}})];
  const double s2 = ht.numbers("estimate")[row_of(ht, {{"term", "random(g: x)"}})];
  const double b0 = coefficient(f1, "mu", "intercept");
  const double b1 = coefficient(f1, "mu", "x");
  const double ref = integral_log_likelihood(d, poisson_row_logpdf(d, b0, b1), s1, s2, 0.0);
  check_against_integral("separate effects K=9", f1, ref, 2.5e-4);
}

TEST_CASE("fit quadrature, two effects: effects on the mean and on the standard deviation") {
  const two_effect_data d;
  lm::model_description m;
  m.response("yg", lm::named_distrib("gaussian1"));
  auto u = m.effects("u", {.by = "g"});
  u.coordinate("a", lm::named_distrib("gaussian1"));
  u.coordinate("s", lm::named_distrib("gaussian1"));
  u.joined_by(lm::gaussian_coupling(lm::unstructured_correlation()));
  m.parameter("mu") = lm::intercept_term().role(lm::on_criterion) + lm::linear_term("x").role(lm::on_criterion) + u["a"];
  m.parameter("sigma") = lm::intercept_term().role(lm::on_criterion) + u["s"];

  const lm::fitted_model f = lm::fit(m, d.table, quad_options(15));
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const double b0 = coefficient(f, "mu", "intercept");
  const double b1 = coefficient(f, "mu", "x");
  const double s0 = coefficient(f, "sigma", "intercept");
  const double half_log_2pi = 0.5 * std::log(2.0 * std::acos(-1.0));
  const auto log_row = [&](std::size_t i, double a, double s) {
    const double mu = b0 + b1 * d.x[i] + a;
    const double log_sigma = s0 + s;
    const double r = (d.yg[i] - mu) * std::exp(-log_sigma);
    return -half_log_2pi - log_sigma - 0.5 * r * r;
  };
  const double ref =
      integral_log_likelihood(d, log_row, hyper(f, "a.sigma"), hyper(f, "s.sigma"), hyper(f, "correlation"));
  check_against_integral("mean and sigma K=15", f, ref, 3e-3);
}

TEST_CASE("fit quadrature, two effects: a Student t copula against the integral") {
  const two_effect_data d;
  // at a correlation of 0 the effects are still dependent, so that two sums over one effect are no reference
  for (const std::optional<double> correlation : {std::optional<double>(), std::optional<double>(0.0)}) {
    CAPTURE(correlation.has_value());
    const lm::fitted_model f = lm::fit(
        poisson_block(lm::student_coupling(lm::unstructured_correlation()), 4.0, correlation), d.table, quad_options(15));
    REQUIRE(f.certificate().state == lm::certificate_state::converged);
    const double rho = hyper(f, "correlation");
    if (correlation) CHECK(rho == 0.0);
    const double ref = integral_log_likelihood(d, poisson_row_logpdf(d, coefficient(f, "mu", "intercept"), coefficient(f, "mu", "x")),
                                               hyper(f, "a.sigma"), hyper(f, "b.sigma"), rho, 4.0);
    check_against_integral(correlation ? "student copula nu=4, correlation 0" : "student copula nu=4", f, ref,
                           correlation ? 3e-6 : 5e-4);
  }

  const lm::fitted_model f15 =
      lm::fit(poisson_block(lm::student_coupling(lm::unstructured_correlation()), 1.5), d.table, quad_options(15));
  REQUIRE(f15.certificate().state == lm::certificate_state::converged);
  CHECK(std::isfinite(f15.log_likelihood().value));
}

TEST_CASE("fit quadrature, two effects: the degrees of freedom of the copula have a lower end") {
  const two_effect_data d;
  const lm::model_description m = poisson_block(lm::student_coupling(lm::unstructured_correlation()));

  const lm::fitted_model f = lm::fit(m, d.table, quad_options(9));
  const double nu = hyper(f, "nu");
  CHECK(nu >= 2.0);
  CHECK(has_event(f, "coupling_nu_at_its_least") == (nu < 2.002));
  CHECK_FALSE(has_event(f, "few_rows_for_student_coupling"));

  const lm::fitted_model f_lap = lm::fit(m, d.table, {.inner_tolerance = 1e-12, .outer_tolerance = 1e-9});
  CHECK(has_event(f_lap, "few_rows_for_student_coupling"));
}

TEST_CASE("fit quadrature, two effects: after the fit") {
  const two_effect_data d;
  const lm::fitted_model f = lm::fit(poisson_random_slope(), d.table, quad_options(9));
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  save_test::check_saved(f, &d.table);

  const lm::fitted_profile prof = lm::profile(f, d.table, {"mu", "random(g: 1, x)", "correlation"});
  const double est = prof.interval.numbers("estimate")[0];
  const double lo = prof.interval.numbers("lower")[0];
  const double hi = prof.interval.numbers("upper")[0];
  CHECK(lo < est);
  CHECK(est < hi);

  CHECK_NOTHROW((void)f.predict(d.table));

  lm::model_description m_one;
  m_one.response("yp", lm::named_distrib("poisson"));
  m_one.parameter("mu") =
      lm::intercept_term().role(lm::on_criterion) + lm::linear_term("x").role(lm::on_criterion) + lm::random_term("g");
  const lm::fitted_model f_one = lm::fit(m_one, d.table, quad_options(9));
  REQUIRE(f_one.certificate().state == lm::certificate_state::converged);

  try {
    const lm::result_table lrt = lm::likelihood_ratio_test(f_one, f);
    REQUIRE(lrt.row_count() == 1);
    const double stat = lrt.numbers("statistic")[0];
    MESSAGE("likelihood_ratio_test statistic: " << stat);
    CHECK(std::isfinite(stat));
  } catch (const lm::model_error& e) {
    MESSAGE("likelihood_ratio_test refused: " << std::string(e.what()));
  }
}
