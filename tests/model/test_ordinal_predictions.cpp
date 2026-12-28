// Category probabilities of ordinal fits: constants alone, sum to one, crossing rows and refusal for other laws.
#include "ordinal_common.hpp"

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

using namespace ordinal_test;

namespace {

constexpr double probability_bound = 1e-14;

}  // namespace

TEST_CASE("ordinal predictions: constants alone match empirical proportions") {
  const lm::data_table data = oracle_table();
  const labels names{"none", "mild", "moderate", "severe"};
  numbers weights(static_cast<std::size_t>(data.rows()));
  std::vector<std::int32_t> cats(static_cast<std::size_t>(data.rows()));
  data.read_column("n", weights);
  data.read_codes("pain", cats);
  numbers totals(4, 0.0);
  double grand = 0.0;
  for (std::size_t i = 0; i < weights.size(); ++i) {
    totals[static_cast<std::size_t>(cats[i])] += weights[i];
    grand += weights[i];
  }
  numbers props(4, 0.0), cum(3, 0.0);
  double acc = 0.0;
  for (std::size_t k = 0; k < 4; ++k) {
    props[k] = totals[k] / grand;
    acc += props[k];
    if (k < 3) cum[k] = acc;
  }

  const lm::fitted_model f = lm::fit(ordinal_model(), data, {.inner_tolerance = 1e-12});
  CHECK(f.certificate().state == lm::certificate_state::converged);
  const lm::result_table params = f.fitted_value_table({lm::predicted_parameters()});
  const lm::result_table probs = f.fitted_value_table({lm::predicted_category_probabilities()});
  for (std::size_t i = 0; i < params.row_count(); ++i) {
    for (std::size_t k = 0; k < 3; ++k)
      check_close("mu[" + std::to_string(k + 1) + "]", params.numbers("mu[" + std::to_string(k + 1) + "]")[i], cum[k],
                  probability_bound);
    for (std::size_t k = 0; k < 4; ++k)
      check_close("probability[" + names[k] + "]", probs.numbers("probability[" + names[k] + "]")[i], props[k],
                  probability_bound);
  }
}

TEST_CASE("ordinal predictions: category probabilities sum to one for all three types on new rows") {
  const lm::data_table data = oracle_table();
  const labels names{"none", "mild", "moderate", "severe"};
  lm::data_table grid;
  grid.add_column("x", numbers{-0.8, 0.0, 0.8});

  for (const lm::ordinal_comparison type :
       {lm::ordinal_comparison::cumulative, lm::ordinal_comparison::adjacent, lm::ordinal_comparison::sequential}) {
    lm::model_description m = ordinal_model({.type = type});
    const auto common = m.value("common", lm::linear_term("x"));
    m.parameter("mu") = lm::intercept_term() + common;
    const lm::fitted_model f = lm::fit(m, data, {.inner_tolerance = 1e-12});
    CHECK(f.certificate().state == lm::certificate_state::converged);
    const lm::result_table p = f.predict(grid, {.quantities = {lm::predicted_category_probabilities()}});
    for (std::size_t i = 0; i < p.row_count(); ++i) {
      double sum = 0.0;
      for (const std::string& name : names) {
        const double v = p.numbers("probability[" + name + "]")[i];
        CHECK(v > 0.0);
        CHECK(v < 1.0);
        sum += v;
      }
      check_close("sum of probabilities", sum, 1.0, probability_bound);
    }

    // the response is one trial: the mean of each category is its probability, and a draw is one of them
    const lm::result_table on_fit = f.fitted_value_table({lm::predicted_mean(), lm::predicted_category_probabilities()});
    const lm::result_table on_grid = f.predict(grid, {.quantities = {lm::predicted_mean()}});
    constexpr int draws = 4000;
    const lm::result_table s = f.simulate(grid, draws, 3);
    for (const std::string& name : names) {
      const numbers &fitted = on_fit.numbers("mean(" + name + ")"), &probability = on_fit.numbers("probability[" + name + "]");
      for (std::size_t i = 0; i < fitted.size(); ++i) check_close("mean of a category", fitted[i], probability[i], probability_bound);
      for (std::size_t i = 0; i < p.row_count(); ++i) {
        const double q = p.numbers("probability[" + name + "]")[i];
        check_close("mean of a category on a new row", on_grid.numbers("mean(" + name + ")")[i], q, probability_bound);
        double share = 0.0;
        for (int d = 1; d <= draws; ++d) share += s.numbers("draw[" + std::to_string(d) + "](" + name + ")")[i] / draws;
        CHECK(std::fabs(share - q) <= 5.0 * std::sqrt(q * (1.0 - q) / draws));
      }
    }
  }
}

TEST_CASE("ordinal predictions: crossing thresholds give NaN probabilities and finite mu") {
  const lm::data_table data = oracle_table();
  const labels names{"none", "mild", "moderate", "severe"};
  lm::model_description m = ordinal_model();
  m.parameter("mu") = lm::intercept_term() + lm::linear_term("x");
  const lm::fitted_model f = lm::fit(m, data, {.inner_tolerance = 1e-12});
  CHECK(f.certificate().state == lm::certificate_state::converged);

  const double b_diff = coefficient(f, "mu[2]", "x") - coefficient(f, "mu[1]", "x");
  CHECK_MESSAGE(b_diff != 0.0, "the estimated slopes b1 and b2 are equal, so thresholds do not cross");
  const double x_cross = b_diff < 0.0 ? 1e3 : -1e3;

  lm::data_table grid;
  grid.add_column("x", numbers{0.0, x_cross});
  const lm::result_table pred =
      f.predict(grid, {.quantities = {lm::predicted_parameters(), lm::predicted_category_probabilities()}});

  for (const std::string& name : names) {
    CHECK(std::isfinite(pred.numbers("probability[" + name + "]")[0]));
    CHECK(std::isnan(pred.numbers("probability[" + name + "]")[1]));
  }
  for (int k = 1; k <= 3; ++k) {
    const std::string col = "mu[" + std::to_string(k) + "]";
    CHECK(std::isfinite(pred.numbers(col)[0]));
    CHECK(std::isfinite(pred.numbers(col)[1]));
  }
}

TEST_CASE("ordinal predictions: a law without categories refuses category probabilities") {
  const linear_data d(20);
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term("x1");
  const lm::fitted_model f = lm::fit(m, d.table);
  const lm::model_error e =
      error_of([&] { (void)f.fitted_value_table({lm::predicted_category_probabilities()}); });
  CHECK(e.code() == code::not_applicable);
  CHECK(std::string(e.what()) == "`gaussian1` has no categories, so it has no probabilities of them. Ask for the parameters");
}

TEST_CASE("ordinal predictions: residuals") {
  const lm::data_table data = oracle_table();
  const labels names{"none", "mild", "moderate", "severe"};
  lm::model_description m = ordinal_model();
  const auto common = m.value("common", lm::linear_term("x"));
  m.parameter("mu") = lm::intercept_term() + common;
  const lm::fitted_model f = lm::fit(m, data, {.inner_tolerance = 1e-12});
  CHECK(f.certificate().state == lm::certificate_state::converged);

  std::vector<std::int32_t> cats(static_cast<std::size_t>(data.rows()));
  data.read_codes("pain", cats);

  const lm::result_table q =
      f.fitted_value_table({lm::predicted_category_probabilities(), lm::predicted_mean(), lm::predicted_variance()});
  const lm::result_table r_resp = f.residual_table(lm::residual_kind::response);
  const lm::result_table r_pear = f.residual_table(lm::residual_kind::pearson);

  for (std::size_t i = 0; i < cats.size(); ++i) {
    for (std::size_t k = 0; k < names.size(); ++k) {
      const double p = q.numbers("probability[" + names[k] + "]")[i];
      const double y = cats[i] == static_cast<std::int32_t>(k) ? 1.0 : 0.0;
      check_close("mean(" + names[k] + ")", q.numbers("mean(" + names[k] + ")")[i], p, 1e-12);
      check_close("variance(" + names[k] + ")", q.numbers("variance(" + names[k] + ")")[i], p * (1.0 - p), 1e-12);
      check_close("response(" + names[k] + ")", r_resp.numbers("residual(" + names[k] + ")")[i], y - p, 1e-12);
      check_close("pearson(" + names[k] + ")", r_pear.numbers("residual(" + names[k] + ")")[i],
                  (y - p) / std::sqrt(p * (1.0 - p)), 1e-12);
    }
  }

  const auto check_refusal = [](auto&& call, const std::string& word) {
    const lm::model_error e = error_of(std::forward<decltype(call)>(call));
    CAPTURE(std::string(e.what()));
    CHECK(e.code() == code::not_applicable);
    CHECK(std::string(e.what()).find(word) != std::string::npos);
  };
  check_refusal([&] { (void)f.fitted_value_table({lm::predicted_quantile(0.5)}); }, "several numbers");
  check_refusal([&] { (void)f.fitted_value_table({lm::predicted_probability_at_most(1.0)}); }, "several numbers");
  check_refusal([&] { (void)f.residual_table(lm::residual_kind::quantile); }, "several numbers");
}
