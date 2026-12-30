// Predictive quantiles through predict(): the mean of the distribution function at each, over the Gaussian law with the
// estimates, the standard errors and the covariances of the link values that the same table gives, is the probability asked.
#include "prediction_error_reference.hpp"

#include <laplace/math/normal.hpp>

#include <cmath>
#include <functional>
#include <string>
#include <utility>
#include <vector>

using namespace prediction_error_test;

namespace {

const lm::fit_options tight{.inner_tolerance = 1e-12, .outer_tolerance = 1e-12};

lm::data_table at_x() {
  lm::data_table t;
  t.add_column("x", numbers{-0.8, 0.1, 0.9});
  return t;
}

bool has_column(const lm::result_table& t, const std::string& name) {
  return std::ranges::any_of(t.columns(), [&](const lm::result_column& c) { return c.name == name; });
}

lm::prediction_request interval(lm::covariance_kind kind = joint) {
  return {.quantities = {lm::predicted_link_values(), lm::predicted_quantile(0.025), lm::predicted_quantile(0.975),
                         lm::predicted_predictive_quantile(0.025), lm::predicted_predictive_quantile(0.975)},
          .covariance = kind, .link_covariances = true};
}

// E[F(q)] over two link values of row i, by a product of trapezoids
double mean_of(const lm::result_table& t, std::size_t i, const std::string& a, const std::string& b,
               const std::function<double(double, double)>& F) {
  const double sa = t.numbers("link(" + a + ").standard_error")[i], sb = t.numbers("link(" + b + ").standard_error")[i];
  const double l = t.numbers("link_covariance(" + a + ", " + b + ")")[i] / sa, rest = std::sqrt(sb * sb - l * l);
  double sum = 0.0, total = 0.0;
  for (int j = -36; j <= 36; ++j)
    for (int k = -36; k <= 36; ++k) {
      const double z = 0.25 * j, v = 0.25 * k, w = std::exp(-0.5 * (z * z + v * v));
      sum += w * F(t.numbers("link(" + a + ")")[i] + sa * z, t.numbers("link(" + b + ")")[i] + l * z + rest * v);
      total += w;
    }
  return sum / total;
}

// the mean has no slope and the data have one, so the estimates of the two equations are correlated
lm::fitted_model gaussian_fit() {
  et::rng r(201);
  numbers y, x;
  for (int i = 0; i < 40; ++i) {
    x.push_back(2.0 * r.unif() - 1.0);
    y.push_back(1.0 + 0.8 * x.back() + 0.7 * r.norm());
  }
  lm::data_table t;
  t.add_column("y", std::move(y)), t.add_column("x", std::move(x));
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term();
  m.parameter("sigma") = lm::intercept_term() + lm::linear_term("x");
  return lm::fit(m, t, tight);
}

}  // namespace

TEST_CASE("predictive quantiles of a fit: gaussian1") {
  const lm::fitted_model f = gaussian_fit();
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  const lm::result_table t = f.predict(at_x(), interval());
  for (std::size_t i = 0; i < 3; ++i) {
    for (const auto& [name, p] : {std::pair<std::string, double>{"0.025", 0.025}, {"0.975", 0.975}}) {
      const double q = t.numbers("predictive_quantile(" + name + ")")[i];
      const double got = mean_of(t, i, "mu", "sigma", [&](double mu, double s) { return laplace::math::Phi((q - mu) * std::exp(-s)); });
      check_close("gaussian1, E F at " + name, got, p, 1e-8);
    }
    const double correlation = t.numbers("link_covariance(mu, sigma)")[i] / t.numbers("link(mu).standard_error")[i] /
                               t.numbers("link(sigma).standard_error")[i];
    if (i == 0) CHECK(std::fabs(correlation) > 0.05);
    CHECK(t.numbers("predictive_quantile(0.025)")[i] < t.numbers("quantile(0.025)")[i]);
    CHECK(t.numbers("predictive_quantile(0.975)")[i] > t.numbers("quantile(0.975)")[i]);
    CHECK(t.text("no_error_because")[i].empty());
  }
  CHECK(has_column(t, "quantile(0.975).standard_error"));
  CHECK_FALSE(has_column(t, "predictive_quantile(0.975).standard_error"));

  // the other columns do not change, and the covariance kind goes with the quantity
  lm::prediction_request without = interval();
  without.quantities.resize(3);
  const lm::result_table fewer = f.predict(at_x(), without);
  for (const lm::result_column& c : fewer.columns()) CHECK(std::ranges::count(t.columns(), c) == 1);
  const lm::result_table alone = f.predict(at_x(), {.quantities = {lm::predicted_predictive_quantile(0.975)}});
  CHECK(alone.numbers("predictive_quantile(0.975)") == t.numbers("predictive_quantile(0.975)"));
  CHECK_FALSE(has_column(alone, "link_covariance(mu, sigma)"));
  CHECK(has_column(alone, "covariance"));
  const lm::result_table conditional = f.predict(at_x(), interval(lm::covariance_kind::conditional));
  for (std::size_t i = 0; i < 3; ++i)
    CHECK(conditional.numbers("predictive_quantile(0.975)")[i] <= t.numbers("predictive_quantile(0.975)")[i]);
}

TEST_CASE("predictive quantiles of a fit: poisson") {
  et::rng r(202);
  numbers y, x;
  for (int i = 0; i < 60; ++i) {
    x.push_back(2.0 * r.unif() - 1.0);
    double count = 0.0;
    for (double t = -std::log(r.unif()); t < std::exp(1.0 + 0.6 * x.back()); t -= std::log(r.unif())) ++count;
    y.push_back(count);
  }
  lm::data_table t;
  t.add_column("y", std::move(y)), t.add_column("x", std::move(x));
  lm::model_description m;
  m.response("y", lm::named_distrib("poisson"));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term("x");
  const lm::fitted_model f = lm::fit(m, t, tight);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  const lm::result_table table = f.predict(at_x(), interval());
  for (std::size_t i = 0; i < 3; ++i) {
    const double eta = table.numbers("link(mu)")[i], error = table.numbers("link(mu).standard_error")[i];
    const auto at_most = [&](double q) {
      double sum = 0.0, total = 0.0;
      for (int j = -72; j <= 72; ++j) {
        const double z = 0.125 * j, w = std::exp(-0.5 * z * z), mean = std::exp(eta + error * z);
        double term = std::exp(-mean), cdf = 0.0;
        for (double k = 0.0; k <= q; ++k) cdf += term, term *= mean / (k + 1.0);
        sum += w * cdf, total += w;
      }
      return sum / total;
    };
    for (const auto& [name, p] : {std::pair<std::string, double>{"0.025", 0.025}, {"0.975", 0.975}}) {
      const double q = table.numbers("predictive_quantile(" + name + ")")[i];
      CHECK(q == std::floor(q));
      CHECK(at_most(q) >= p);
      CHECK(at_most(q - 1.0) < p);
    }
  }
}

TEST_CASE("predictive quantiles of a fit: what is refused") {
  const lm::fitted_model f = gaussian_fit();
  const auto text_of = [](const auto& call) {
    const lm::model_error e = fit_test::error_of(call);
    return std::string(e.what());
  };
  CHECK(text_of([&] { f.fitted_value_table({lm::predicted_predictive_quantile(0.9)}); }).find("does not keep the explanatory") !=
        std::string::npos);
  CHECK(text_of([&] { f.predict(at_x(), {.quantities = {lm::predicted_predictive_quantile(1.5)}}); }).find("from 0 to 1") !=
        std::string::npos);
  CHECK(text_of([&] {
          f.predict(at_x(), {.quantities = {lm::predicted_predictive_quantile(0.9)},
                             .effects = lm::effect_reading::averaged_over_law});
        }).find("averaged over their law") != std::string::npos);
}
