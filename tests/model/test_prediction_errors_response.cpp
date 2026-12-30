// The standard errors of predict() for response quantities (mean, variance, quantiles and probabilities)
// against fourth-order central differences, closed forms under correlation, missing-error cases, and averaged effects.
#include "prediction_error_reference.hpp"

#ifdef LAPLACE_TEST_ENTER_GUMBEL
#include <laplace/distrib/gumbel.hpp>
#include <laplace/model/register_law.hpp>
#endif
#ifdef LAPLACE_TEST_ENTER_GAUSSIAN_MIXTURE2
#include <laplace/distrib/finite_mixture.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/model/register_law.hpp>
#endif

#include <cmath>
#include <string>
#include <utility>
#include <vector>

using namespace prediction_error_test;

namespace {

#ifdef LAPLACE_TEST_ENTER_GUMBEL
[[maybe_unused]] const bool entered_gumbel =
    lm::enter_law_form<laplace::distrib::gumbel_distrib, laplace::engine::distrib_list>("gumbel");
#endif
#ifdef LAPLACE_TEST_ENTER_GAUSSIAN_MIXTURE2
[[maybe_unused]] const bool entered_gaussian_mixture2 =
    lm::enter_law_form<laplace::distrib::finite_mixture_distrib<laplace::distrib::gaussian1_distrib, 2>,
                       laplace::engine::distrib_list>("gaussian1");
#endif

const lm::fit_options tight{.inner_tolerance = 1e-12, .outer_tolerance = 1e-12};

lm::data_table at_x() {
  lm::data_table t;
  t.add_column("x", numbers{-0.8, 0.1, 0.9});
  return t;
}

std::vector<lm::predicted_quantity> response_quantities(double bound) {
  return {lm::predicted_mean(), lm::predicted_variance(), lm::predicted_quantile(0.1),
          lm::predicted_quantile(0.8), lm::predicted_probability_at_most(bound)};
}

double poisson_draw(et::rng& r, double mean) {
  double count = 0.0;
  for (double t = -std::log(r.unif()); t < mean; t -= std::log(r.unif())) ++count;
  return count;
}

}  // namespace

TEST_CASE("prediction errors: response quantities of gamma1, student_t1, mixture, zero-adjusted and poisson") {
  // gamma1 with x on mu and on phi
  {
    et::rng r(101);
    numbers y, x;
    for (int i = 0; i < 250; ++i) {
      const double xi = 2.0 * r.unif() - 1.0;
      const double mu = std::exp(0.6 + 0.5 * xi), phi = std::exp(-0.8 - 0.3 * xi);
      x.push_back(xi);
      y.push_back(mu * phi * r.gamma(1.0 / phi));
    }
    lm::data_table t;
    t.add_column("y", std::move(y)), t.add_column("x", std::move(x));
    lm::model_description m;
    m.response("y", lm::named_distrib("gamma1"));
    m.parameter("mu") = lm::intercept_term() + lm::linear_term("x");
    m.parameter("phi") = lm::intercept_term() + lm::linear_term("x");
    const lm::fitted_model f = lm::fit(m, t, tight);
    REQUIRE(f.certificate().state == lm::certificate_state::converged);
    check_errors("gamma1", f, at_x(), {.quantities = response_quantities(2.0)}, joint, 1e-8);
  }

  // student_t1 with x on mu and an intercept nu, n = 400 from t_6
  {
    et::rng r(102);
    numbers y, x;
    for (int i = 0; i < 400; ++i) {
      const double xi = 2.0 * r.unif() - 1.0;
      const double t6 = r.norm() / std::sqrt(r.gamma(3.0) / 3.0);
      x.push_back(xi);
      y.push_back(1.5 + 0.8 * xi + 0.7 * t6);
    }
    lm::data_table t;
    t.add_column("y", std::move(y)), t.add_column("x", std::move(x));
    lm::model_description m;
    m.response("y", lm::named_distrib("student_t1"));
    m.parameter("mu") = lm::intercept_term() + lm::linear_term("x");
    m.parameter("nu") = lm::intercept_term();
    const lm::fitted_model f = lm::fit(m, t, tight);
    REQUIRE(f.certificate().state == lm::certificate_state::converged);
    check_errors("student_t1", f, at_x(), {.quantities = response_quantities(1.5)}, joint, 1e-8);
  }

  // mixture of two gaussian1 (constants)
  {
    et::rng r(103);
    numbers y;
    for (int i = 0; i < 300; ++i) y.push_back(r.unif() < 0.4 ? -1.5 + 0.6 * r.norm() : 2.0 + 0.9 * r.norm());
    lm::data_table t;
    t.add_column("y", std::move(y));
    lm::model_description m;
    m.response("y", lm::named_distrib("gaussian1").mixture(2));
    m.parameter("mu").per_component() = lm::intercept_term();
    m.parameter("sigma").per_component() = lm::intercept_term();
    lm::fit_options opts = tight;
    opts.starts = {{"mu[1]", "intercept", "intercept", -1.5}, {"mu[2]", "intercept", "intercept", 2.0}};
    const lm::fitted_model f = lm::fit(m, t, opts);
    REQUIRE(f.certificate().state == lm::certificate_state::converged);
    check_errors("gaussian1 mixture", f, at_x(), {.quantities = response_quantities(0.5)}, joint, 1e-8);
  }

  // zero-adjusted gamma1: mass at zero stays below 0.1 so quantile(0.1) lies in the continuous part
  {
    et::rng r(104);
    numbers y, x;
    for (int i = 0; i < 500; ++i) {
      const double xi = 2.0 * r.unif() - 1.0;
      const double mu = std::exp(0.7 + 0.4 * xi);
      x.push_back(xi);
      y.push_back(r.unif() < 0.04 ? 0.0 : mu * r.gamma(4.0) / 4.0);
    }
    lm::data_table t;
    t.add_column("y", std::move(y)), t.add_column("x", std::move(x));
    lm::model_description m;
    m.response("y", lm::named_distrib("gamma1").adjusted_at(0));
    m.parameter("mu") = lm::intercept_term() + lm::linear_term("x");
    const lm::fitted_model f = lm::fit(m, t, tight);
    REQUIRE(f.certificate().state == lm::certificate_state::converged);
    check_errors("gamma1 adjusted", f, at_x(), {.quantities = response_quantities(2.0)}, joint, 1e-8);
  }

  // poisson with x: mean, variance and probability only
  {
    et::rng r(105);
    numbers y, x;
    for (int i = 0; i < 200; ++i) {
      const double xi = 2.0 * r.unif() - 1.0;
      x.push_back(xi);
      y.push_back(poisson_draw(r, std::exp(0.8 + 0.6 * xi)));
    }
    lm::data_table t;
    t.add_column("y", std::move(y)), t.add_column("x", std::move(x));
    lm::model_description m;
    m.response("y", lm::named_distrib("poisson"));
    m.parameter("mu") = lm::intercept_term() + lm::linear_term("x");
    const lm::fitted_model f = lm::fit(m, t, tight);
    REQUIRE(f.certificate().state == lm::certificate_state::converged);
    const std::vector<lm::predicted_quantity> q{lm::predicted_mean(), lm::predicted_variance(),
                                                lm::predicted_probability_at_most(3.0)};
    check_errors("poisson", f, at_x(), {.quantities = q}, joint, 1e-8);
  }
}

TEST_CASE("prediction errors: strongly correlated parameters") {
  // gumbel with intercepts for mu (identity) and sigma (log), 300 rows
  {
    et::rng r(201);
    numbers y;
    for (int i = 0; i < 300; ++i) y.push_back(1.5 - 0.8 * std::log(-std::log(r.unif())));
    lm::data_table t;
    t.add_column("y", std::move(y));
    lm::model_description m;
    m.response("y", lm::named_distrib("gumbel"));
    m.parameter("mu") = lm::intercept_term();
    m.parameter("sigma") = lm::intercept_term();
    const lm::fitted_model f = lm::fit(m, t, tight);
    REQUIRE(f.certificate().state == lm::certificate_state::converged);

    const lm::named_covariance c = f.covariance(joint);
    REQUIRE(c.names.row_count() == 2);
    const std::size_t i_mu = c.names.text("equation")[0] == "mu" ? 0 : 1;
    const std::size_t i_sg = 1 - i_mu;
    const double c_mm = c.values[i_mu * 2 + i_mu];
    const double c_ms = c.values[i_mu * 2 + i_sg];
    const double c_ss = c.values[i_sg * 2 + i_sg];

    const lm::result_table p = f.predict(
        at_x(), {.quantities = {lm::predicted_parameters(), lm::predicted_mean(), lm::predicted_quantile(0.9)},
                 .covariance = joint, .link_covariances = true});
    const double sigma = p.numbers("sigma")[0];
    const double L = -std::log(-std::log(0.9));
    const double g_q = sigma * L;
    const double g_m = 0.57721566490153286061 * sigma;

    const double exact_q = std::sqrt(c_mm + 2.0 * g_q * c_ms + g_q * g_q * c_ss);
    const double exact_m = std::sqrt(c_mm + 2.0 * g_m * c_ms + g_m * g_m * c_ss);
    const double diag_q = std::sqrt(c_mm + g_q * g_q * c_ss);
    const double diag_m = std::sqrt(c_mm + g_m * g_m * c_ss);

    check_close("gumbel quantile(0.9) standard error", p.numbers("quantile(0.9).standard_error")[0], exact_q, 1e-10);
    check_close("gumbel mean standard error", p.numbers("mean.standard_error")[0], exact_m, 1e-10);
    // the links are the coefficients
    check_close("covariance of the links", p.numbers("link_covariance(mu, sigma)")[0], c_ms, 1e-10);
    CHECK((std::fabs(diag_q / exact_q - 1.0) > 0.05 || std::fabs(diag_m / exact_m - 1.0) > 0.05));
  }

  // gaussian1 with x in 19..21: intercept and slope correlated near -1
  {
    et::rng r(202);
    numbers y, x;
    for (int i = 0; i < 200; ++i) {
      const double xi = 19.0 + 2.0 * r.unif();
      x.push_back(xi);
      y.push_back(-15.0 + 0.9 * xi + 0.5 * r.norm());
    }
    lm::data_table t, at;
    t.add_column("y", std::move(y)), t.add_column("x", std::move(x));
    at.add_column("x", numbers{19.2, 20.0, 20.8});
    lm::model_description m;
    m.response("y", lm::named_distrib("gaussian1"));
    m.parameter("mu") = lm::intercept_term() + lm::linear_term("x");
    const lm::fitted_model f = lm::fit(m, t, tight);
    REQUIRE(f.certificate().state == lm::certificate_state::converged);
    check_errors("gaussian1 correlated", f, at, {.quantities = response_quantities(3.0)}, joint, 1e-8);
  }
}

TEST_CASE("prediction errors: what has no error") {
  // quantile of a poisson response
  {
    et::rng r(301);
    numbers y, x;
    for (int i = 0; i < 120; ++i) {
      const double xi = 2.0 * r.unif() - 1.0;
      x.push_back(xi);
      y.push_back(poisson_draw(r, std::exp(1.0 + 0.4 * xi)));
    }
    lm::data_table t;
    t.add_column("y", std::move(y)), t.add_column("x", std::move(x));
    lm::model_description m;
    m.response("y", lm::named_distrib("poisson"));
    m.parameter("mu") = lm::intercept_term() + lm::linear_term("x");
    const lm::fitted_model f = lm::fit(m, t, tight);
    REQUIRE(f.certificate().state == lm::certificate_state::converged);
    const lm::result_table p = f.predict(at_x(), {.quantities = {lm::predicted_quantile(0.5)}, .standard_errors = true});
    for (std::size_t i = 0; i < 3; ++i) {
      CHECK(std::isnan(p.numbers("quantile(0.5).standard_error")[i]));
      CHECK(p.text("no_error_because")[i].find("does not change smoothly") != std::string::npos);
    }
  }

  // variance of a student_t1 fit with nu held at 1.5
  {
    et::rng r(302);
    numbers y, x;
    for (int i = 0; i < 150; ++i) {
      const double xi = 2.0 * r.unif() - 1.0;
      const double t3 = r.norm() / std::sqrt(r.gamma(1.5) / 1.5);
      x.push_back(xi);
      y.push_back(1.0 + 0.5 * xi + 0.7 * t3);
    }
    lm::data_table t;
    t.add_column("y", std::move(y)), t.add_column("x", std::move(x));
    lm::model_description m;
    m.response("y", lm::named_distrib("student_t1").hold("nu", 1.5));
    m.parameter("mu") = lm::intercept_term() + lm::linear_term("x");
    const lm::fitted_model f = lm::fit(m, t, tight);
    REQUIRE(f.certificate().state == lm::certificate_state::converged);
    const lm::result_table p =
        f.predict(at_x(), {.quantities = {lm::predicted_mean(), lm::predicted_variance()}, .standard_errors = true});
    for (std::size_t i = 0; i < 3; ++i) {
      CHECK(std::isfinite(p.numbers("mean.standard_error")[i]));
      CHECK(p.numbers("mean.standard_error")[i] > 0.0);
      CHECK(std::isnan(p.numbers("variance.standard_error")[i]));
      CHECK_FALSE(p.text("no_error_because")[i].empty());
    }
  }
}

TEST_CASE("prediction errors: averaged over the law of the effects") {
  et::rng r(401);
  numbers y;
  std::vector<int> g;
  labels names;
  for (int k = 0; k < 20; ++k) {
    names.push_back("g" + std::to_string(k));
    const double effect = 0.7 * r.norm();
    for (int i = 0; i < 8; ++i) g.push_back(k), y.push_back(poisson_draw(r, std::exp(1.0 + effect)));
  }
  lm::data_table t, more;
  t.add_column("y", std::move(y)), t.add_factor("g", std::move(g), names);
  more.add_factor("g", std::vector<int>{0, 1, 2}, {"g0", "g5", "new"});
  lm::model_description m;
  m.response("y", lm::named_distrib("poisson"));
  m.parameter("mu") = lm::intercept_term() + lm::random_term("g");
  const lm::fitted_model f = lm::fit(m, t, tight);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const lm::result_table p = f.predict(
      more, {.quantities = {lm::predicted_parameters(), lm::predicted_mean()},
             .effects = lm::effect_reading::averaged_over_law,
             .standard_errors = true});
  CHECK(fit_test::error_of([&] {
          f.predict(more, {.effects = lm::effect_reading::averaged_over_law, .link_covariances = true});
        }).code() == lm::model_error_code::not_applicable);
  for (std::size_t i = 0; i < 3; ++i) {
    CHECK(std::isfinite(p.numbers("mean.standard_error")[i]));
    CHECK(p.numbers("mean.standard_error")[i] > 0.0);
    check_close("averaged mean standard error", p.numbers("mean.standard_error")[i], p.numbers("mu.standard_error")[i], 1e-10);
    CHECK(p.text("no_error_because")[i].empty());
  }
}

// The exponent of a transform is a parameter of the model that the law does not read: predict() must not ask for its links.
TEST_CASE("prediction errors: covariances of the links of a transformed response") {
  for (const auto kind : {lm::response_kind::box_cox, lm::response_kind::yeo_johnson}) {
    const bool positive = kind == lm::response_kind::box_cox;
    CAPTURE(positive);
    et::rng r(203);
    numbers y, x;
    for (int i = 0; i < 150; ++i) {
      x.push_back(2.0 * r.unif() - 1.0);
      const double z = 3.0 + 0.5 * x.back() + 0.4 * r.norm();
      y.push_back(positive ? (1.0 + 0.5 * z) * (1.0 + 0.5 * z) : z - 3.0);
    }
    lm::data_table t;
    t.add_column("y", std::move(y)), t.add_column("x", std::move(x));
    lm::model_description m;
    m.response(positive ? lm::box_cox_response("y") : lm::yeo_johnson_response("y"), lm::named_distrib("gaussian1"));
    m.parameter("mu") = lm::intercept_term() + lm::linear_term("x");
    const lm::fitted_model f = lm::fit(m, t, tight);
    REQUIRE(f.certificate().state == lm::certificate_state::converged);

    const lm::named_covariance c = f.covariance(joint);
    const std::size_t n = c.names.row_count();
    REQUIRE(n == 4);
    std::size_t intercept = n, slope = n, log_sigma = n;
    for (std::size_t j = 0; j < n; ++j) {
      const std::string equation = c.names.text("equation")[j], label = c.names.text("label")[j];
      if (equation == "mu") (label == "x" ? slope : intercept) = j;
      if (equation == "sigma") log_sigma = j;
    }
    REQUIRE((intercept < n && slope < n && log_sigma < n));

    const lm::data_table at = at_x();
    const lm::result_table p = f.predict(at, {.covariance = joint, .link_covariances = true});
    int covariances = 0;
    for (const lm::result_column& column : p.columns()) covariances += column.name.starts_with("link_covariance(");
    CHECK(covariances == 1);  // of mu and sigma, and none of the exponent
    const numbers at_values{-0.8, 0.1, 0.9};
    for (std::size_t i = 0; i < 3; ++i)
      check_close("covariance of the links", p.numbers("link_covariance(mu, sigma)")[i],
                  c.values[intercept * n + log_sigma] + at_values[i] * c.values[slope * n + log_sigma], 1e-10);

    const lm::model_error e = fit_test::error_of(
        [&] { (void)f.predict(at, {.quantities = {lm::predicted_predictive_quantile(0.9)}, .covariance = joint}); });
    CHECK(e.code() == lm::model_error_code::not_applicable);
    CHECK(std::string(e.what()).find(positive ? "Box-Cox transform" : "Yeo-Johnson transform") != std::string::npos);
  }
}
