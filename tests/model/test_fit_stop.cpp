// fit() when its progress function asks to stop: where the fit ends, what its tables have, and that it can go on from there.
#include "description_models.hpp"
#include "fit_common.hpp"

#include <cmath>
#include <functional>
#include <limits>

using namespace fit_test;

namespace {

struct grouped_data {
  numbers y, x;
  std::vector<int> g;
  explicit grouped_data(double sd) {
    et::rng r(29);
    numbers effect;
    for (int k = 0; k < 15; ++k) effect.push_back(sd * r.norm());
    for (int i = 0; i < 120; ++i) {
      g.push_back(i % 15), x.push_back(r.norm());
      y.push_back(2.0 + 0.5 * x.back() + effect[static_cast<std::size_t>(g.back())] + 0.4 * r.norm());
    }
  }
  lm::data_table table() const {
    numbers a = y, b = x;
    labels names;
    for (int k = 0; k < 15; ++k) names.push_back("g" + std::to_string(k));
    lm::data_table t;
    t.add_column("y", std::move(a));
    t.add_column("x", std::move(b));
    t.add_factor("g", g, names);
    return t;
  }
};

lm::model_description random_slope() {
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term("x") + lm::random_term("g");
  return m;
}

struct lasso_data {
  int n = 60, p = 6;
  numbers y, x;  // x by rows
  lm::data_table table;
  lasso_data() {
    et::rng r(23);
    for (int i = 0; i < n; ++i) {
      double mean = 1.0;
      for (int j = 0; j < p; ++j) {
        x.push_back(r.norm());
        mean += (j == 0 ? 1.5 : j == 1 ? -0.8 : 0.0) * x.back();
      }
      y.push_back(mean + 0.5 * r.norm());
    }
    table.add_column("lrate", y);
    table.add_matrix("X", x, n, p, lm::matrix_order::row_major);
  }
};

lm::model_description lasso(double lambda) {
  lm::model_description m;
  m.response("lrate", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + lm::penalized_term("X", lm::lasso_law({.lambda = lm::hold_value(lambda)}));
  return m;
}

double poisson(et::rng& r, double mean) {
  double k = 0.0, p = r.unif();
  for (const double limit = std::exp(-mean); p > limit; p *= r.unif()) k += 1.0;
  return k;
}

// Asks to stop at the first step for which `when` is true, and keeps what it saw.
struct stopper {
  std::function<bool(const lm::fit_progress&)> when;
  bool stopped = false;
  int calls_after = 0;                                                  // calls after the stop
  double criterion = std::numeric_limits<double>::quiet_NaN();          // the last value of the search over the criterion
  double coefficients = std::numeric_limits<double>::quiet_NaN();       // the last value of a search over the coefficients
  lm::fit_request operator()(const lm::fit_progress& p) {
    if (stopped) ++calls_after;
    (p.phase == lm::fit_phase::criterion_search ? criterion : coefficients) = p.value;
    if (!when(p)) return lm::fit_request::proceed;
    stopped = true;
    return lm::fit_request::stop;
  }
};

void check_stopped(const lm::fitted_model& f, const stopper& s) {
  CAPTURE(f.certificate().reason);
  REQUIRE(s.stopped);
  CHECK(s.calls_after == 0);
  CHECK(f.certificate().stopped_by_request);
  CHECK(f.certificate().state == lm::certificate_state::not_converged);
  CHECK(f.certificate().reason.starts_with("The progress function asked to stop the fit. "));
  if (f.certificate().criterion_search) CHECK(f.certificate().criterion_search->status == "stopped_by_request");
  else CHECK(f.certificate().coefficient_search.status == "stopped_by_request");
  for (const double se : f.coefficient_table().numbers("standard_error")) CHECK(std::isnan(se));
  for (const double se : f.hyper_table().numbers("standard_error")) CHECK(std::isnan(se));
  CHECK(error_of([&] { f.covariance(); }).code() == code::not_applicable);
  for (const double b : f.coefficient_table().numbers("estimate")) CHECK(std::isfinite(b));
  double log_density_sum = 0.0;
  for (const double v : f.row_table().numbers("log_density")) log_density_sum += v;
  check_close("conditional log-likelihood", log_density_sum, f.conditional_log_likelihood(), 1e-12);
}

}  // namespace

TEST_CASE("fit: a stop in the search over the criterion returns the point of that step") {
  const grouped_data d(0.8);
  const lm::data_table table = d.table();
  const lm::model_description model = random_slope();
  const lm::fitted_model f = lm::fit(model, table);
  REQUIRE(f.certificate().criterion_search->iterations >= 2);
  CHECK(!f.certificate().stopped_by_request);

  stopper s{[](const lm::fit_progress& p) { return p.phase == lm::fit_phase::criterion_search && p.iteration == 1; }};
  const lm::fitted_model g = lm::fit(model, table, {}, std::ref(s));
  check_stopped(g, s);
  CHECK(g.certificate().criterion_search->iterations == 1);
  CHECK(g.certificate().reason.find(
            "The search over the criterion ended with the status `stopped_by_request` after 1 step,") != std::string::npos);
  CHECK(g.criterion().value == s.criterion);
  CHECK(g.criterion().value > f.criterion().value);
  CHECK(error_of([&] { g.criterion_covariance(); }).code() == code::not_applicable);
  CHECK(g.predict(table).numbers("mu") == g.row_table().numbers("mu"));

  const lm::fitted_model h = lm::fit(model, table, {.starts = lm::start_from(g)});
  CHECK(h.certificate().state == lm::certificate_state::converged);
  check_close("continued criterion", h.criterion().value, f.criterion().value, 1e-9);
}

TEST_CASE("fit: a stop in a search over the coefficients goes back to the last point of the criterion") {
  const grouped_data d(0.8);
  const lm::data_table table = d.table();
  const lm::model_description model = random_slope();
  stopper sg{[](const lm::fit_progress& p) { return p.phase == lm::fit_phase::criterion_search && p.iteration == 1; }};
  const lm::fitted_model g = lm::fit(model, table, {}, std::ref(sg));

  bool seen = false;
  stopper s{[&](const lm::fit_progress& p) {
    if (p.phase == lm::fit_phase::criterion_search) seen = true;
    return seen && p.phase == lm::fit_phase::coefficient_search;
  }};
  const lm::fitted_model h = lm::fit(model, table, {}, std::ref(s));
  check_stopped(h, s);
  CHECK(h.certificate().criterion_search->iterations == 1);
  CHECK(h.certificate().coefficient_search.status == "stopped_by_request");
  CHECK(h.criterion().value == s.criterion);
  check_close("criterion", h.criterion().value, g.criterion().value, 1e-12);
  const numbers& hc = h.coefficient_table().numbers("estimate");
  const numbers& gc = g.coefficient_table().numbers("estimate");
  REQUIRE(hc.size() == gc.size());
  for (std::size_t i = 0; i < hc.size(); ++i) check_close("coefficient " + std::to_string(i), hc[i], gc[i], 1e-10);
  const numbers& hh = h.hyper_table().numbers("estimate");
  const numbers& gh = g.hyper_table().numbers("estimate");
  REQUIRE(hh.size() == gh.size());
  for (std::size_t i = 0; i < hh.size(); ++i) check_close("hyper " + std::to_string(i), hh[i], gh[i], 1e-10);
}

TEST_CASE("fit: a stop before the criterion has a value returns the start") {
  const grouped_data d(0.8);
  const lm::data_table table = d.table();
  const lm::model_description model = random_slope();
  const lm::fitted_model f = lm::fit(model, table);

  stopper s{[](const lm::fit_progress&) { return true; }};
  const lm::fitted_model g = lm::fit(model, table, {}, std::ref(s));
  check_stopped(g, s);
  CHECK(g.certificate().criterion_search->iterations == 0);
  CHECK(!std::isfinite(g.criterion().value));
  CHECK(std::isfinite(g.conditional_log_likelihood()));

  const lm::fitted_model h = lm::fit(model, table, {.starts = lm::start_from(g)});
  CHECK(h.certificate().state == lm::certificate_state::converged);
  check_close("continued criterion", h.criterion().value, f.criterion().value, 1e-9);
}

TEST_CASE("fit: a stop at the step where the search would have converged is a stop") {
  const grouped_data d(0.8);
  const lm::data_table table = d.table();
  const lm::model_description model = random_slope();
  const lm::fitted_model f = lm::fit(model, table);
  const long last = f.certificate().criterion_search->iterations;

  stopper s{[last](const lm::fit_progress& p) {
    return p.phase == lm::fit_phase::criterion_search && p.iteration == last;
  }};
  const lm::fitted_model g = lm::fit(model, table, {}, std::ref(s));
  check_stopped(g, s);
  CHECK(g.criterion().value == f.criterion().value);
}

TEST_CASE("fit: a stop on the penalized likelihood") {
  const linear_data d(40);
  const lm::model_description model = model_description_test::linear_regression();
  const lm::fit_options opt{.method = lm::fit_method::penalized_likelihood};
  const lm::fitted_model f = lm::fit(model, d.table, opt);
  REQUIRE(f.certificate().coefficient_search.iterations >= 2);

  stopper s{[](const lm::fit_progress& p) { return p.iteration == 1; }};
  const lm::fitted_model g = lm::fit(model, d.table, opt, std::ref(s));
  check_stopped(g, s);
  CHECK(!g.certificate().criterion_search);
  CHECK(g.certificate().coefficient_search.iterations == 1);
  CHECK(g.criterion().value == s.coefficients);
  CHECK(g.certificate().reason.find(
            "The search over the coefficients ended with the status `stopped_by_request` after 1 step") !=
        std::string::npos);
}

TEST_CASE("fit: a stop with a penalty that has kinks, on both routes") {
  const lasso_data d;
  stopper s_marginal{[](const lm::fit_progress& p) { return p.phase == lm::fit_phase::criterion_search && p.iteration == 1; }};
  const lm::fitted_model fm = lm::fit(lasso(5.0), d.table, {}, std::ref(s_marginal));
  check_stopped(fm, s_marginal);
  CHECK(fm.criterion().value == s_marginal.criterion);

  stopper s_penalized{[](const lm::fit_progress& p) { return p.iteration == 1; }};
  const lm::fitted_model fp =
      lm::fit(lasso(20.0), d.table, {.method = lm::fit_method::penalized_likelihood}, std::ref(s_penalized));
  check_stopped(fp, s_penalized);
  CHECK(fp.criterion().value == s_penalized.coefficients);
}

TEST_CASE("fit: a stop while the starts of a recursion are compared") {
  et::rng r(61);
  numbers day, count;
  for (int i = 0; i < 200; ++i) {
    day.push_back(i);
    count.push_back(poisson(r, std::exp(1.0 + 0.5 * std::sin(0.1 * i))));
  }
  lm::data_table table;
  table.add_column("day", std::move(day));
  table.add_column("count", std::move(count));

  lm::model_description m;
  m.response("count", lm::named_distrib("poisson"));
  m.parameter("mu") = lm::intercept_term() + lm::score_driven_term({.order = "day"});

  const lm::fitted_model f = lm::fit(m, table);
  REQUIRE(f.certificate().starts_tried > 2);

  // One start can take more than one search over the coefficients: the stop comes one search later at each fit, until it
  // falls in the second start.
  int tried = 0;
  for (long search = 1; tried < 2 && search <= 20; ++search) {
    CAPTURE(search);
    stopper s{[search](const lm::fit_progress& p) {
      return p.phase == lm::fit_phase::coefficient_search && p.coefficient_searches == search;
    }};
    const lm::fitted_model g = lm::fit(m, table, {}, std::ref(s));
    check_stopped(g, s);
    CHECK(g.certificate().criterion_search->iterations == 0);
    CHECK(g.certificate().starts_tried >= tried);
    tried = g.certificate().starts_tried;
    // the best start so far: none while the first one runs, the first one during the second
    CHECK(std::isfinite(g.criterion().value) == (tried == 2));
  }
  CHECK(tried == 2);
}
