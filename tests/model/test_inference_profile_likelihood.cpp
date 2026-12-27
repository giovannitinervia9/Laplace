// profile() of a fit by penalized likelihood: against the closed forms of a regression, the likelihood ratio intervals and
// fits with the coefficient held.
#include "fit_common.hpp"

#include <laplace/model/confidence_intervals.hpp>
#include <laplace/model/profile.hpp>

#include <numeric>

using namespace fit_test;

namespace {

const lm::fit_options tight{.method = lm::fit_method::penalized_likelihood, .inner_tolerance = 1e-12};
constexpr double normal_975 = 1.959963984540054;
const lm::fitted_quantity slope{"mu", "linear(x)", "x"};

const std::string& state(const lm::fitted_profile& p, const char* column) { return p.interval.text(column)[0]; }
double end(const lm::fitted_profile& p, const char* column) { return p.interval.numbers(column)[0]; }

lm::term_sum line() { return lm::intercept_term() + lm::linear_term("x"); }
lm::term_sum line_with(double held) { return lm::intercept_term() + lm::linear_term("x").hold("x", held); }

struct line_data {
  static constexpr int n = 40;
  numbers y, x;
  double b = 0.0, rss = 0.0, sxx = 0.0;  // of the regression of y on x
  lm::data_table table;
  line_data() {
    et::rng r(301);
    numbers w, positive;
    std::vector<int> g;
    for (int i = 0; i < n; ++i) {
      x.push_back(2.0 * r.unif() - 1.0), y.push_back(1.0 + 0.6 * x.back() + 0.5 * r.norm());
      w.push_back(r.unif()), positive.push_back(std::exp(y.back())), g.push_back(i % 8);
    }
    const double my = std::accumulate(y.begin(), y.end(), 0.0) / n, mx = std::accumulate(x.begin(), x.end(), 0.0) / n;
    double syy = 0.0, sxy = 0.0;
    for (std::size_t i = 0; i < y.size(); ++i)
      syy += (y[i] - my) * (y[i] - my), sxy += (x[i] - mx) * (y[i] - my), sxx += (x[i] - mx) * (x[i] - mx);
    b = sxy / sxx, rss = syy - b * sxy;
    table.add_column("y", y), table.add_column("x", x), table.add_column("w", std::move(w));
    table.add_column("positive", std::move(positive));
    table.add_factor("g", std::move(g), {"a", "b", "c", "d", "e", "f", "g", "h"});
  }
};

lm::model_description gaussian(lm::term_sum mu) {
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = std::move(mu);
  return m;
}

// every place is the minimum of a fit with the coefficient held there
template <class Fit>
void check_against_held(const std::string& what, const lm::fitted_profile& p, Fit&& fit_with) {
  REQUIRE(p.points.row_count() >= 5);
  for (std::size_t i = 0; i < p.points.row_count(); ++i) {
    CHECK(p.points.text("state")[i] == "estimated");
    const lm::fitted_model held = fit_with(p.points.numbers("value")[i]);
    REQUIRE(held.certificate().state == lm::certificate_state::converged);
    check_close(what, p.points.numbers("criterion")[i], held.criterion().value, 1e-9);
  }
}

}  // namespace

TEST_CASE("profile of a likelihood: a Gaussian regression against its closed form") {
  const line_data d;
  const lm::fitted_model f = lm::fit(gaussian(line()), d.table, tight);
  REQUIRE(f.criterion().kind == lm::criterion_kind::penalized_likelihood);
  const lm::fitted_profile p = lm::profile(f, d.table, slope);
  const lm::result_table& t = p.points;
  REQUIRE(t.row_count() >= 23);
  bool has_estimate = false;
  for (std::size_t i = 0; i < t.row_count(); ++i) {
    const double at = t.numbers("value")[i];
    CHECK(t.text("state")[i] == "estimated");
    if (i > 0) CHECK(t.numbers("free_value")[i] > t.numbers("free_value")[i - 1]);
    check_close("regression: difference", t.numbers("criterion_difference")[i],
                0.5 * d.n * std::log1p((at - d.b) * (at - d.b) * d.sxx / d.rss), 1e-9);
    if (at != end(p, "estimate")) continue;
    has_estimate = true;
    check_close("regression: minus the log-likelihood", t.numbers("criterion")[i], -f.log_likelihood().value, 1e-12);
  }
  CHECK(has_estimate);
  CHECK(state(p, "lower_state") == "found");
  CHECK(state(p, "upper_state") == "found");
  const double half = std::sqrt(d.rss * std::expm1(normal_975 * normal_975 / d.n) / d.sxx);
  check_close("regression: lower end", end(p, "lower"), d.b - half, 1e-7);
  check_close("regression: upper end", end(p, "upper"), d.b + half, 1e-7);

  const lm::fitted_profile s = lm::profile(f, d.table, {"sigma"});
  const double sigma = std::sqrt(d.rss / d.n);
  check_close("regression: sigma", end(s, "estimate"), sigma, 1e-9);
  const auto difference = [&](double at) {
    const double q = sigma * sigma / (at * at);
    return 0.5 * d.n * (q - 1.0 - std::log(q));
  };
  for (std::size_t i = 0; i < s.points.row_count(); ++i)
    check_close("regression: difference in sigma", s.points.numbers("criterion_difference")[i],
                difference(s.points.numbers("value")[i]), 1e-9);
  for (const char* side : {"lower", "upper"})
    check_close(std::string("regression: root at the end of sigma, ") + side, std::sqrt(2.0 * difference(end(s, side))), normal_975, 1e-6);
}

TEST_CASE("profile of a likelihood: counts against the likelihood ratio interval") {
  et::rng r(302);
  numbers y, x;
  for (int i = 0; i < 60; ++i) {
    x.push_back(2.0 * r.unif() - 1.0);
    double count = 0.0, p = r.unif();
    for (const double limit = std::exp(-std::exp(0.7 + 0.5 * x.back())); p > limit; p *= r.unif()) count += 1.0;
    y.push_back(count);
  }
  lm::data_table table;
  table.add_column("y", std::move(y)), table.add_column("x", std::move(x));
  const auto model = [](lm::term_sum mu) {
    lm::model_description m;
    m.response("y", lm::named_distrib("poisson"));
    m.parameter("mu") = std::move(mu);
    return m;
  };
  const lm::fitted_model f = lm::fit(model(line()), table, {.inner_tolerance = 1e-12});
  REQUIRE(f.criterion().kind == lm::criterion_kind::penalized_likelihood);  // chosen by the library
  const lm::fitted_profile p = lm::profile(f, table, slope, {.points = 0});
  const lm::result_table lrt = lm::confidence_intervals(f, table, {slope}, {.statistic = lm::lrt_statistic{}});
  for (const char* side : {"lower", "upper"}) {
    const double at = lrt.numbers(side)[0];
    check_close(std::string("counts: ") + side, end(p, side), at, 1e-7);
    const lm::fitted_model held = lm::fit(model(line_with(at)), table, tight);
    check_close(std::string("counts: rise at the end, ") + side, held.criterion().value - f.criterion().value,
                0.5 * normal_975 * normal_975, 1e-6);
  }
}

TEST_CASE("profile of a likelihood: a law with a scale, against fits with the coefficient held") {
  const line_data d;
  const auto fit_with = [&](lm::term_sum mu) {
    lm::model_description m;
    m.response("positive", lm::named_distrib("gamma1"));
    m.parameter("mu").link(lm::log_map()) = std::move(mu) + lm::linear_term("w").hold("w", 0.2);
    return lm::fit(m, d.table, tight);
  };
  const lm::fitted_model f = fit_with(line());
  check_against_held("gamma: the criterion", lm::profile(f, d.table, slope, {.points = 5}),
                     [&](double at) { return fit_with(line_with(at)); });
  const lm::model_error held = error_of([&] { (void)lm::profile(f, d.table, {"mu", "linear(w)", "w"}); });
  CHECK(held.code() == code::not_applicable);
  CHECK(held.sentence().find("held at a value") != std::string::npos);
}

TEST_CASE("profile of a likelihood: an end of the domain") {
  const double m = std::sqrt(3.0) / 2.0;  // the likelihood has a bound below the quantile as exp(eta) goes to 0
  lm::data_table table;
  table.add_column("y", numbers{m - 0.3, m - 0.1, m + 0.1, m + 0.3});
  lm::model_description model;
  model.response("y", lm::named_distrib("gaussian1"));
  model.parameter("mu").link(lm::log_map()) = lm::intercept_term();
  model.parameter("sigma") = lm::intercept_term().hold(0.0);
  lm::fit_options o = tight;
  o.starts = {{"mu", "intercept", "intercept", std::log(m)}};
  const lm::fitted_model f = lm::fit(model, table, o);
  const lm::fitted_profile p = lm::profile(f, table, {"mu", "intercept", "intercept"});
  const auto difference = [&](double at) { return 2.0 * (std::exp(at) - m) * (std::exp(at) - m); };
  CHECK(state(p, "lower_state") == "domain_end");
  CHECK(end(p, "lower") == -std::numeric_limits<double>::infinity());
  CHECK(state(p, "upper_state") == "found");
  check_close("domain: upper end", 2.0 * difference(end(p, "upper")), normal_975 * normal_975, 1e-6);
  for (std::size_t i = 0; i < p.points.row_count(); ++i)
    check_close("domain: difference", p.points.numbers("criterion_difference")[i], difference(p.points.numbers("value")[i]), 1e-9);
}

TEST_CASE("profile of a likelihood: with penalties") {
  const line_data d;
  const auto effects = [] { return lm::random_term("g", {.hyper = {{"sd", lm::hold_value(0.5)}}}); };
  const lm::fitted_model f = lm::fit(gaussian(line() + effects()), d.table, tight);
  check_against_held("penalties: the criterion", lm::profile(f, d.table, slope, {.points = 5}),
                     [&](double at) { return lm::fit(gaussian(line_with(at) + effects()), d.table, tight); });

  // what the intervals refuse is refused with the same sentence
  const auto same_refusal = [&](const lm::fitted_model& fit, const lm::fitted_quantity& q) {
    const lm::model_error a = error_of([&] { (void)lm::profile(fit, d.table, q); });
    const lm::model_error b = error_of([&] { (void)lm::confidence_intervals(fit, d.table, {q}, {.statistic = lm::lrt_statistic{}}); });
    CHECK(a.code() == code::not_applicable);
    CHECK(a.sentence() == b.sentence());
    return a.sentence();
  };
  const lm::fitted_quantity constant_of_mu{"mu", "intercept", "intercept"};
  const lm::fitted_model lasso =
      lm::fit(gaussian(lm::intercept_term() + lm::penalized_term({"x", "w"}, lm::lasso_law({.lambda = lm::hold_value(4.0)}))),
              d.table, tight);
  CHECK(same_refusal(lasso, constant_of_mu).find("kinked penalty") != std::string::npos);
  const lm::fitted_model smooth = lm::fit(
      gaussian(lm::intercept_term() + lm::smooth_term("x", {.dimension = 8, .hyper = {{"lambda", lm::hold_value(2.0)}}})), d.table, tight);
  CHECK(same_refusal(smooth, constant_of_mu).find("means of the smooths") != std::string::npos);
}

TEST_CASE("profile of a likelihood: the callback") {
  const line_data d;
  const lm::fitted_model f = lm::fit(gaussian(line()), d.table, tight);
  int calls = 0;
  const lm::fitted_profile p = lm::profile(f, d.table, slope, {.points = 3}, [&](const lm::fit_progress& at) {
    CHECK(at.iteration == ++calls);
    return lm::fit_request::proceed;
  });
  CHECK(calls == static_cast<int>(p.points.row_count()));
  CHECK(error_of([&] {
          (void)lm::profile(f, d.table, slope, {}, [](const lm::fit_progress&) { return lm::fit_request::stop; });
        }).code() == code::unsupported_combination);
}
