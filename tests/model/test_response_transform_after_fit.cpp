// Quantiles, their standard errors and draws of a Box-Cox or Yeo-Johnson response, against the inverse of the transform
// written here: after a fit, with an exponent that changes by row, and where the transform reaches a bounded interval.
#include "prediction_error_reference.hpp"
#include "save_common.hpp"

#include <laplace/model/break_point_test.hpp>
#include <laplace/model/simulation.hpp>

#include <cmath>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

using namespace prediction_error_test;

namespace {

constexpr double infinity = std::numeric_limits<double>::infinity();
constexpr double z90 = 1.2815515655446004;  // the standard Gaussian quantile at 0.9
const lm::fit_options tight{.inner_tolerance = 1e-12, .outer_tolerance = 1e-12};

// y with (y^e - 1) / e = u, and its limit at e = 0; the end of the response where no y has this u
double inverse_box_cox(double u, double e) {
  if (e == 0.0) return std::exp(u);
  const double base = 1.0 + e * u;
  if (base <= 0.0) return e > 0.0 ? 0.0 : infinity;
  return std::pow(base, 1.0 / e);
}
double inverse_yeo_johnson(double u, double e) {
  return u >= 0.0 ? inverse_box_cox(u, e) - 1.0 : 1.0 - inverse_box_cox(-u, 2.0 - e);
}
double inverse(bool box_cox, double u, double e) { return box_cox ? inverse_box_cox(u, e) : inverse_yeo_johnson(u, e); }

lm::response_description transformed(bool box_cox) {
  return box_cox ? lm::box_cox_response("y") : lm::yeo_johnson_response("y");
}

// u = 1 + 0.5 x + effect + noise, seen through a transform with exponent 0.5
struct row_data {
  lm::data_table table;
  numbers x;
  explicit row_data(bool box_cox) {
    et::rng r(71);
    numbers y, effect;
    std::vector<int> g;
    labels names;
    for (int k = 0; k < 10; ++k) effect.push_back(0.3 * r.norm()), names.push_back("g" + std::to_string(k));
    for (int i = 0; i < 120; ++i) {
      x.push_back(2.0 * r.unif() - 1.0), g.push_back(i % 10);
      const double u = (box_cox ? 1.0 : 0.3) + 0.5 * x.back() + effect[static_cast<std::size_t>(i % 10)] + 0.3 * r.norm();
      y.push_back(inverse(box_cox, u, 0.5));
    }
    table.add_column("y", std::move(y));
    table.add_column("x", x);
    table.add_factor("g", std::move(g), std::move(names));
  }
};

lm::model_description model_of(bool box_cox, const std::string& exponent) {
  lm::model_description m;
  m.response(transformed(box_cox), lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term("x") + lm::random_term("g");
  if (exponent == "by_row") m.parameter("exponent") = lm::intercept_term() + lm::linear_term("x");
  if (exponent == "log_link") m.parameter("exponent").link(lm::log_map()) = lm::intercept_term() + lm::linear_term("x");
  if (exponent == "held") m.parameter("exponent") = lm::intercept_term().hold(0.5);
  if (exponent == "formula") m.parameter("exponent") = lm::formula_term("exp(b * x)", {{.name = "b", .equation = lm::intercept_term(), .start = 0.0}});
  return m;
}

lm::data_table new_rows() {
  lm::data_table t;
  t.add_column("x", numbers{-0.7, 0.2, 0.8});
  t.add_factor("g", std::vector<int>{0, 1, 2}, labels{"g3", "g0", "g7"});
  return t;
}

// the exponent of a row with this x, from the coefficients of the fit
double exponent_at(const lm::fitted_model& f, const std::string& exponent, double x) {
  if (exponent == "constant") return constant(f, "exponent");
  if (exponent == "held") return 0.5;
  const double v = coefficient(f, "exponent", "intercept") + coefficient(f, "exponent", "x") * x;
  return exponent == "log_link" ? std::exp(v) : v;
}

void check_fit(bool box_cox, const std::string& exponent) {
  const std::string what = std::string(box_cox ? "Box-Cox" : "Yeo-Johnson") + ", exponent " + exponent;
  CAPTURE(what);
  const row_data d(box_cox);
  const lm::fitted_model f = lm::fit(model_of(box_cox, exponent), d.table, tight);
  CAPTURE(f.certificate().reason);
  CHECK(f.certificate().state == lm::certificate_state::converged);

  const lm::result_table& rows = f.row_table();
  const lm::result_table seen = f.fitted_value_table({lm::predicted_quantile(0.9), lm::predicted_quantile(0.5)});
  const lm::result_table again = f.predict(d.table, {.quantities = {lm::predicted_quantile(0.9)}});
  double worst_exponent = 0.0, worst = 0.0, worst_median = 0.0, worst_again = 0.0;
  for (std::size_t i = 0; i < d.x.size(); ++i) {
    const double e = exponent_at(f, exponent, d.x[i]), mu = rows.numbers("mu")[i], sigma = rows.numbers("sigma")[i];
    worst_exponent = std::fmax(worst_exponent, relative(rows.numbers("exponent")[i], e));
    worst = std::fmax(worst, relative(seen.numbers("quantile(0.9)")[i], inverse(box_cox, mu + z90 * sigma, e)));
    worst_median = std::fmax(worst_median, relative(seen.numbers("quantile(0.5)")[i], inverse(box_cox, mu, e)));
    worst_again = std::fmax(worst_again, relative(again.numbers("quantile(0.9)")[i], seen.numbers("quantile(0.9)")[i]));
  }
  check_close(what + ", exponent by row", 1.0 + worst_exponent, 1.0, 1e-14);
  check_close(what + ", quantile 0.9", 1.0 + worst, 1.0, 1e-14);
  check_close(what + ", median", 1.0 + worst_median, 1.0, 1e-14);
  check_close(what + ", rows of the fit as new rows", 1.0 + worst_again, 1.0, 1e-14);

  const lm::prediction_request ask{
      .quantities = {lm::predicted_quantile(0.1), lm::predicted_quantile(0.5), lm::predicted_quantile(0.9), lm::predicted_parameters()}};
  check_errors(what + ", conditional", f, new_rows(), ask, conditional, 1e-10);
  check_errors(what + ", joint", f, new_rows(), ask, joint, 1e-10);
}

}  // namespace

TEST_CASE("transformed response: quantiles of a fit and of new rows, with their standard errors") {
  for (const bool box_cox : {true, false})
    for (const char* exponent : {"constant", "by_row", "log_link", "held"}) check_fit(box_cox, exponent);
}

#ifdef LAPLACE_TEST_HAS_FORMULA
TEST_CASE("transformed response: the exponent from a formula") {
  const row_data d(true);
  const lm::fitted_model f = lm::fit(model_of(true, "formula"), d.table, tight);
  CHECK(f.certificate().state == lm::certificate_state::converged);
  const double b = f.coefficient_table().numbers("estimate")[row_of(f.coefficient_table(), {{"equation", "exponent.b"}})];
  const lm::result_table& rows = f.row_table();
  for (const std::size_t i : {0u, 17u, 90u})
    check_close("formula, exponent", rows.numbers("exponent")[i], std::exp(b * d.x[i]), 1e-14);
  check_errors("formula, conditional", f, new_rows(), {.quantities = {lm::predicted_quantile(0.9)}}, conditional, 1e-10);
}
#endif

TEST_CASE("transformed response: draws are the inverse of the transform of the draws of the law") {
  for (const bool box_cox : {true, false}) {
    CAPTURE(box_cox);
    const row_data d(box_cox);
    const lm::fitted_model f = lm::fit(model_of(box_cox, "by_row"), d.table, tight);
    // the law alone with the same numbers, whose draws are on the scale of the transform
    lm::model_description plain;
    plain.response("y", lm::named_distrib("gaussian1"));
    plain.parameter("mu") = lm::intercept_term() + lm::linear_term("x") + lm::random_term("g");
    for (const auto effects : {lm::simulated_effects::drawn, lm::simulated_effects::fitted}) {
      const lm::simulation_request request{.effects = effects};
      std::vector<lm::start_value> values = lm::start_from(f);
      const lm::result_table whole = lm::simulate(f.description(), d.table, values, 3, 7, request);
      std::erase_if(values, [](const lm::start_value& v) { return v.parameter == "exponent"; });
      const lm::result_table u = lm::simulate(plain, d.table, values, 3, 7, request), y = f.simulate(d.table, 3, 7, request);
      REQUIRE(y.columns().size() == 3);
      double worst = 0.0, worst_whole = 0.0;
      for (const auto& c : y.columns())
        for (std::size_t i = 0; i < d.x.size(); ++i) {
          const double v = y.numbers(c.name)[i];
          worst = std::fmax(worst, relative(v, inverse(box_cox, u.numbers(c.name)[i], f.row_table().numbers("exponent")[i])));
          worst_whole = std::fmax(worst_whole, relative(whole.numbers(c.name)[i], v));
        }
      check_close("draws of a fit", 1.0 + worst, 1.0, 1e-14);
      check_close("draws without a fit", 1.0 + worst_whole, 1.0, 1e-14);
    }
    CHECK(f.simulate(new_rows(), 2, 3, {.effects = lm::simulated_effects::fitted}).row_count() == 3);
  }
}

// mu = 0 and sigma = 1 on the scale of the transform: the part of the law beyond a bound c is that of a standard Gaussian
TEST_CASE("transformed response: the end of the response beyond the range of the transform") {
  struct setting {
    bool box_cox;
    double exponent, end, bound;  // the end of the response and the transform there; NaN: every number is reached
  };
  constexpr double none = std::numeric_limits<double>::quiet_NaN();
  lm::data_table t;
  t.add_column("x", numbers(4000, 0.0));
  for (const setting& s : {setting{true, 2.0, 0.0, -0.5}, setting{true, -1.0, infinity, 1.0}, setting{true, 0.0, none, none},
                           setting{false, -1.0, infinity, 1.0}, setting{false, 4.0, -infinity, -0.5}, setting{false, 1.0, none, none},
                           setting{false, 0.0, none, none}, setting{false, 2.0, none, none}}) {
    CAPTURE(s.box_cox);
    CAPTURE(s.exponent);
    lm::model_description m;
    m.response(transformed(s.box_cox), lm::named_distrib("gaussian1"));
    const std::vector<lm::start_value> values{{"mu", "intercept", "intercept", 0.0},
                                              {"sigma", "intercept", "intercept", 1.0},
                                              {"exponent", "intercept", "intercept", s.exponent}};
    m.parameter("sigma").link(lm::identity_map()) = lm::intercept_term();
    const numbers y = lm::simulate(m, t, values, 1, 5).numbers("draw[1]");
    const double at_end = static_cast<double>(std::ranges::count(y, s.end)) / 4000.0;
    for (const double v : y) CHECK(!std::isnan(v));
    if (std::isnan(s.bound)) {
      CHECK(std::ranges::all_of(y, [](double v) { return std::isfinite(v); }));
      CHECK(at_end == 0.0);
    } else {
      const double p = 0.5 * std::erfc(std::fabs(s.bound) / std::sqrt(2.0));
      CHECK(std::fabs(at_end - p) < 4.0 * std::sqrt(p * (1.0 - p) / 4000.0));
    }
  }
}

TEST_CASE("transformed response: a sample with a draw at the end of the response is refused by a fit, by its row") {
  lm::data_table t;
  t.add_column("x", numbers(60, 0.0));
  for (const auto& [box_cox, exponent] : {std::pair{true, 2.0}, {true, -1.0}, {false, -1.0}, {false, 4.0}}) {
    CAPTURE(box_cox);
    CAPTURE(exponent);
    lm::model_description m;
    m.response(transformed(box_cox), lm::named_distrib("gaussian1"));
    m.parameter("sigma").link(lm::identity_map()) = lm::intercept_term();
    const numbers y = lm::simulate(m, t,
                                   {{"mu", "intercept", "intercept", 0.0},
                                    {"sigma", "intercept", "intercept", 1.0},
                                    {"exponent", "intercept", "intercept", exponent}},
                                   1, 5)
                          .numbers("draw[1]");
    const auto first = std::ranges::find_if(y, [&](double v) { return std::isinf(v) || (box_cox && v == 0.0); });
    REQUIRE(first != y.end());
    lm::data_table sample;
    sample.add_column("y", y);
    const lm::model_error e = error_of([&] { (void)lm::fit(m, sample); });
    CHECK(e.code() == code::outside_support);
    CHECK(e.place().row == first - y.begin() + 1);
  }
  // the one function that fits its own draws takes no transformed response
  const row_data d(true);
  const lm::fitted_model f = lm::fit(model_of(true, "constant"), d.table, tight);
  CHECK(error_of([&] {
          (void)lm::break_point_test(f, d.table, {.equation = "mu", .column = "x", .method = lm::break_point_test_method::bootstrap});
        }).code() == code::not_applicable);
}

TEST_CASE("transformed response: quantiles at the end of the response have no standard error") {
  // the numbers of a fit moved by hand, so that the law has much probability beyond the range
  const row_data d(true);
  const lm::fitted_model f = lm::fit(model_of(true, "constant"), d.table, tight);
  auto data = std::make_shared<lm::fitted_model_data>(f.data());
  const auto place = [&](const std::string& equation) {
    for (std::size_t j = 0; j < data->lowered.coordinates.size(); ++j)
      if (data->lowered.coordinates[j].equation == equation && data->lowered.coordinates[j].label == "intercept") return j;
    FAIL("no such coordinate");
    return std::size_t{0};
  };
  data->x[place("mu")] = -1.0, data->x[place("exponent")] = 1.0;  // the response is 0 from u = -1 down
  const lm::result_table low = lm::fitted_model(data).predict(
      new_rows(), {.quantities = {lm::predicted_quantile(0.001), lm::predicted_quantile(0.0), lm::predicted_quantile(0.999)},
                   .standard_errors = true});
  CHECK(low.numbers("quantile(0.001)")[0] == 0.0);
  CHECK(low.numbers("quantile(0)")[0] == 0.0);
  CHECK(low.numbers("quantile(0.999)")[0] > 0.0);
  CHECK(std::isnan(low.numbers("quantile(0.001).standard_error")[0]));
  CHECK(std::isnan(low.numbers("quantile(0).standard_error")[0]));
  CHECK(low.numbers("quantile(0.999).standard_error")[0] > 0.0);
  CHECK(low.text("no_error_because")[0].find("an end of the range") != std::string::npos);
  data->x[place("mu")] = 1.0, data->x[place("exponent")] = -1.0;  // no response has u above 1
  const lm::result_table high = lm::fitted_model(data).predict(new_rows(), {.quantities = {lm::predicted_quantile(0.999)}});
  CHECK(high.numbers("quantile(0.999)")[2] == infinity);
}

TEST_CASE("transformed response: a saved fit, a file without the exponents, and what is refused") {
  const row_data d(true);
  const lm::fitted_model f = lm::fit(model_of(true, "by_row"), d.table, tight);
  save_test::check_saved(f);
  const lm::fitted_model loaded = lm::fitted_model_from_bytes(lm::fitted_model_to_bytes(f));
  CHECK(save_test::same_table(f.fitted_value_table({lm::predicted_quantile(0.9)}), loaded.fitted_value_table({lm::predicted_quantile(0.9)})));
  CHECK(save_test::same_table(f.simulate(d.table, 2, 1), loaded.simulate(d.table, 2, 1)));

  auto old = std::make_shared<lm::fitted_model_data>(f.data());
  std::vector<lm::result_column> columns = old->rows.columns();
  std::erase_if(columns, [](const lm::result_column& c) { return c.name == "exponent"; });
  old->rows = lm::result_table(std::move(columns));
  const lm::fitted_model before = lm::fitted_model_from_bytes(lm::fitted_model_to_bytes(lm::fitted_model(old)));
  CHECK(error_of([&] { (void)before.fitted_value_table({lm::predicted_quantile(0.9)}); }).code() == code::not_applicable);
  CHECK(before.fitted_value_table({lm::predicted_parameters()}).numbers("mu") == f.row_table().numbers("mu"));
  CHECK(save_test::same_table(before.predict(d.table, {.quantities = {lm::predicted_quantile(0.9)}}),
                              f.predict(d.table, {.quantities = {lm::predicted_quantile(0.9)}})));

  for (const lm::predicted_quantity& q : {lm::predicted_mean(), lm::predicted_variance(), lm::predicted_probability_at_most(1.0),
                                          lm::predicted_predictive_quantile(0.9)}) {
    const lm::model_error e = error_of([&] { (void)f.predict(d.table, {.quantities = {q}}); });
    CHECK(e.code() == code::not_applicable);
    CHECK(std::string(e.what()).find("Box-Cox transform") != std::string::npos);
  }
  CHECK(error_of([&] { (void)f.fitted_value_table({lm::predicted_quantile(1.5)}); }).code() == code::invalid_number);
}
