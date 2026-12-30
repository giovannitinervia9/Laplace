// Fitting a score-driven recursion or a chain of hidden states when some rows of a series have no response.
#include "after_fit_common.hpp"

#include <laplace/model/save_fit.hpp>

#include <array>
#include <limits>

using namespace after_fit_test;

namespace {

constexpr double missing = std::numeric_limits<double>::quiet_NaN();

bool is_missing_row(std::size_t i) { return i == 0 || i == 7 || i == 8 || i == 9 || i == 31 || i == 59; }

numbers recursion_y(bool with_gaps) {
  numbers y(60);
  for (std::size_t i = 0; i < 60; ++i)
    y[i] = with_gaps && is_missing_row(i)
               ? missing
               : std::floor(3.0 + 2.0 * std::sin(0.4 * static_cast<double>(i)) +
                            static_cast<double>((i * 7) % 5) / 2.0);
  return y;
}

lm::data_table recursion_table(const numbers& y) {
  numbers time(y.size());
  for (std::size_t i = 0; i < y.size(); ++i) time[i] = static_cast<double>(i);
  lm::data_table t;
  t.add_column("y", numbers(y));
  t.add_column("time", std::move(time));
  return t;
}

lm::model_description recursion_model(bool keep = true) {
  lm::model_description m;
  m.response("y", lm::named_distrib("poisson"));
  m.parameter("mu") = lm::intercept_term() + lm::score_driven_term({.order = "time", .zero_score_if_missing = keep});
  return m;
}

lm::fit_options recursion_options() {
  return {.method = lm::fit_method::penalized_likelihood, .inner_tolerance = 1e-12};
}

struct filtered_series {
  double log_likelihood = 0.0;
  numbers means;
};

// The Poisson score-driven recursion with a score of 0 at missing rows, evaluated directly from the coordinates.
filtered_series filtered(const std::array<double, 3>& x, const numbers& y) {
  filtered_series out;
  out.means.resize(y.size());
  const double constant = x[0], kappa = x[1], phi = std::tanh(x[2]);
  double z = 0.0;
  for (std::size_t i = 0; i < y.size(); ++i) {
    const double eta = constant + z;
    const double mu = std::exp(eta);
    out.means[i] = mu;
    double score = 0.0;
    if (!std::isnan(y[i])) {
      out.log_likelihood += y[i] * eta - mu - std::lgamma(y[i] + 1.0);
      score = y[i] - mu;
    }
    z = kappa * score + phi * z;
  }
  return out;
}

const numbers counts{1, 0, 2, 9, 11, 1, 2, 8, 10, 12, 0, 1, 9, 7, 3, 1};

bool is_missing_place(std::size_t p) { return p == 0 || p == 3 || p == 4 || p == 15; }

double poisson(double y, double mu) { return std::exp(y * std::log(mu) - mu - std::lgamma(y + 1.0)); }

lm::model_description two_means(const lm::distrib_description& law) {
  lm::model_description m;
  m.response("y", law);
  m.parameter("mu").per_component() = lm::intercept_term();
  return m;
}

lm::fit_options from(std::vector<lm::start_value> starts) {
  starts.push_back({"mu[1]", "intercept", "intercept", 0.2});
  starts.push_back({"mu[2]", "intercept", "intercept", 2.2});
  return {.method = lm::fit_method::penalized_likelihood, .inner_tolerance = 1e-12, .starts = std::move(starts)};
}

std::array<double, 2> fitted_means(const lm::fitted_model& f) {
  const lm::result_table v = f.fitted_value_table();
  const numbers& m1 = v.numbers("mu[1]");
  const numbers& m2 = v.numbers("mu[2]");
  for (std::size_t i = 0; i < m1.size(); ++i)
    if (!std::isnan(m1[i]) && !std::isnan(m2[i])) return {m1[i], m2[i]};
  FAIL("every row of fitted_value_table() is NaN");
  return {0.0, 0.0};
}

// Two series of 8 rows, stored out of order: row q holds place p = (5 * q + 3) % 16.
lm::data_table two_series_data(const numbers& series_counts) {
  numbers y(16), time(16);
  std::vector<int> s(16);
  for (std::size_t q = 0; q < 16; ++q) {
    const std::size_t p = (5 * q + 3) % 16;
    s[q] = static_cast<int>(p / 8);
    time[q] = static_cast<double>(p % 8);
    y[q] = series_counts[p];
  }
  lm::data_table t;
  t.add_column("y", std::move(y));
  t.add_column("time", std::move(time));
  t.add_factor("s", std::move(s), {"one", "two"});
  return t;
}

numbers two_series_counts_with_gaps() {
  numbers y = counts;
  for (std::size_t p = 0; p < y.size(); ++p)
    if (is_missing_place(p)) y[p] = missing;
  return y;
}

// Log-likelihood of one series of `length` rows, summed over all 2^length state sequences, with factor 1 at missing rows.
double series_log_likelihood(const double* series_y, std::size_t length, const std::array<double, 2>& mu,
                             const std::array<std::array<double, 2>, 2>& move) {
  double total = 0.0;
  const std::size_t n_sequences = std::size_t{1} << length;
  for (std::size_t mask = 0; mask < n_sequences; ++mask) {
    double weight = 0.5;
    for (std::size_t r = 0; r < length; ++r) {
      const std::size_t state = (mask >> r) & 1u;
      if (r > 0) weight *= move[(mask >> (r - 1)) & 1u][state];
      if (!std::isnan(series_y[r])) weight *= poisson(series_y[r], mu[state]);
    }
    total += weight;
  }
  return std::log(total);
}

// State probabilities at 0-based position `at`, summed over all 2^steps sequences, with factor 1 at missing rows.
std::array<double, 2> sequence_state_probabilities(const double* series_y, std::size_t length, std::size_t at,
                                                   const std::array<double, 2>& mu,
                                                   const std::array<std::array<double, 2>, 2>& move,
                                                   lm::state_information given) {
  const std::size_t steps = given == lm::state_information::whole_series ? length : at + 1;
  const bool with_last = given != lm::state_information::earlier_rows;
  std::array<double, 2> total{0.0, 0.0};
  const std::size_t n_sequences = std::size_t{1} << steps;
  for (std::size_t mask = 0; mask < n_sequences; ++mask) {
    double weight = 0.5;
    for (std::size_t r = 0; r < steps; ++r) {
      const std::size_t state = (mask >> r) & 1u;
      if (r > 0) weight *= move[(mask >> (r - 1)) & 1u][state];
      if ((with_last || r + 1 < steps) && !std::isnan(series_y[r])) weight *= poisson(series_y[r], mu[state]);
    }
    total[(mask >> at) & 1u] += weight;
  }
  const double sum = total[0] + total[1];
  return {total[0] / sum, total[1] / sum};
}

}  // namespace

TEST_CASE("missing in a series: a recursion with a score of 0, against the recursion written here") {
  const numbers y = recursion_y(true);
  const lm::fitted_model f = lm::fit(recursion_model(true), recursion_table(y), recursion_options());
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  REQUIRE(f.data().x.size() == 3);
  REQUIRE(f.data().lowered.coordinates.size() == 3);
  REQUIRE(f.data().lowered.coordinates[0].equation == "mu");
  REQUIRE(f.data().lowered.coordinates[1].equation == "mu.kappa[1]");
  REQUIRE(f.data().lowered.coordinates[2].equation == "mu.xi[1]");

  const std::array<double, 3> x{f.data().x[0], f.data().x[1], f.data().x[2]};
  const filtered_series ref = filtered(x, y);
  check_close("log-likelihood", f.conditional_log_likelihood(), ref.log_likelihood, 1e-12);

  const numbers& mu = f.row_table().numbers("mu");
  REQUIRE(mu.size() == y.size());
  for (std::size_t i = 0; i < y.size(); ++i) check_close("mu", mu[i], ref.means[i], 1e-12);

  // At the estimates the direct log-likelihood is strictly smaller along every coordinate step.
  for (std::size_t j = 0; j < 3; ++j)
    for (const double h : {-1e-3, 1e-3}) {
      std::array<double, 3> moved = x;
      moved[j] += h;
      CHECK(filtered(moved, y).log_likelihood < ref.log_likelihood);
    }
}

TEST_CASE("missing in a series: what follows the fit of a recursion") {
  const numbers y = recursion_y(true);
  const lm::fitted_model f = lm::fit(recursion_model(true), recursion_table(y), recursion_options());
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const numbers& log_density = f.row_table().numbers("log_density");
  REQUIRE(log_density.size() == y.size());
  double sum_log_density = 0.0;
  for (std::size_t i = 0; i < y.size(); ++i) {
    CHECK(std::isnan(log_density[i]) == is_missing_row(i));
    if (!is_missing_row(i)) sum_log_density += log_density[i];
  }
  check_close("sum of log_density", sum_log_density, f.conditional_log_likelihood(), 1e-12);

  CHECK(f.data().observation_count == 54.0);

  const lm::result_table ic = f.information_criterion_table();
  const std::size_t bic = row_of(ic, {{"criterion", "conditional_bic"}});
  check_close("conditional_bic", ic.numbers("value")[bic],
              std::log(54.0) * ic.numbers("degrees_of_freedom")[bic] - 2.0 * ic.numbers("log_likelihood")[bic], 1e-14);

  const numbers& mu = f.row_table().numbers("mu");
  for (const lm::residual_kind kind :
       {lm::residual_kind::response, lm::residual_kind::pearson, lm::residual_kind::quantile}) {
    const lm::result_table res = f.residual_table(kind);
    const numbers& r = res.numbers("residual");
    REQUIRE(r.size() == y.size());
    for (std::size_t i = 0; i < y.size(); ++i) {
      CHECK(std::isnan(r[i]) == is_missing_row(i));
      if (kind == lm::residual_kind::response && !is_missing_row(i))
        check_close("response residual", r[i], y[i] - mu[i], 1e-12);
    }
  }

  const lm::result_table means = f.fitted_value_table({lm::predicted_mean()});
  const numbers& mean_values = means.numbers("mean");
  REQUIRE(mean_values.size() == y.size());
  for (const double v : mean_values) CHECK(std::isfinite(v));

  const lm::fitted_model loaded = lm::fitted_model_from_bytes(lm::fitted_model_to_bytes(f));
  const lm::result_table q_before = f.residual_table(lm::residual_kind::quantile);
  const lm::result_table q_after = loaded.residual_table(lm::residual_kind::quantile);
  REQUIRE(q_before.columns().size() == q_after.columns().size());
  for (std::size_t c = 0; c < q_before.columns().size(); ++c) {
    CHECK(q_before.columns()[c].name == q_after.columns()[c].name);
    const auto& a = std::get<numbers>(q_before.columns()[c].values);
    const auto& b = std::get<numbers>(q_after.columns()[c].values);
    REQUIRE(a.size() == b.size());
    for (std::size_t i = 0; i < a.size(); ++i) CHECK((std::isnan(a[i]) ? std::isnan(b[i]) : a[i] == b[i]));
  }

  const std::string expected_remark = "6 rows have no response and are kept, with a score of 0: this is a convention";
  CHECK(std::ranges::any_of(f.plan().remarks,
                            [&](const std::string& text) { return text.find(expected_remark) != std::string::npos; }));
}

TEST_CASE("missing in a series: two hidden states, against the sum over all the paths") {
  const numbers series_counts = two_series_counts_with_gaps();
  const lm::data_table t = two_series_data(series_counts);
  const lm::model_description m = two_means(lm::named_distrib("poisson").hidden_states(2, {.order = "time", .series = "s"}));
  const lm::fitted_model f = lm::fit(m, t, from({}));
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const std::array<double, 2> mu = fitted_means(f);
  const std::array<std::array<double, 2>, 2> move{
      {{constant(f, "transition[1, 1]"), constant(f, "transition[1, 2]")},
       {constant(f, "transition[2, 1]"), constant(f, "transition[2, 2]")}}};

  const double expected_log_likelihood = series_log_likelihood(series_counts.data(), 8, mu, move) +
                                         series_log_likelihood(series_counts.data() + 8, 8, mu, move);
  check_close("log-likelihood", f.conditional_log_likelihood(), expected_log_likelihood, 1e-12);

  for (const lm::state_information given :
       {lm::state_information::whole_series, lm::state_information::rows_so_far, lm::state_information::earlier_rows}) {
    const lm::result_table table = f.state_probability_table(given);
    REQUIRE(table.row_count() == 16);
    const numbers& p1 = table.numbers("state_probability[1]");
    const numbers& p2 = table.numbers("state_probability[2]");
    for (std::size_t q = 0; q < 16; ++q) {
      const std::size_t p = (5 * q + 3) % 16;
      const auto expected = sequence_state_probabilities(series_counts.data() + (p / 8) * 8, 8, p % 8, mu, move, given);
      check_close("state 1", p1[q], expected[0], 1e-12);
      check_close("state 2", p2[q], expected[1], 1e-12);
    }
  }

  CHECK(f.data().observation_count == 12.0);
  const numbers& res = f.residual_table(lm::residual_kind::response).numbers("residual");
  REQUIRE(res.size() == 16);
  for (std::size_t q = 0; q < 16; ++q) {
    const std::size_t p = (5 * q + 3) % 16;
    CHECK(std::isnan(res[q]) == is_missing_place(p));
  }
}

TEST_CASE("missing in a series: with nothing missing the option changes nothing") {
  const lm::data_table t = recursion_table(recursion_y(false));
  const lm::fitted_model with_option = lm::fit(recursion_model(true), t, recursion_options());
  const lm::fitted_model without_option = lm::fit(recursion_model(false), t, recursion_options());
  REQUIRE(with_option.certificate().state == lm::certificate_state::converged);
  REQUIRE(without_option.certificate().state == lm::certificate_state::converged);
  CHECK(with_option.data().x == without_option.data().x);
  CHECK(with_option.criterion().value == without_option.criterion().value);
  CHECK(with_option.coefficient_table().columns() == without_option.coefficient_table().columns());
}

TEST_CASE("missing in a series: a fit without values given for the start") {
  const lm::data_table t = two_series_data(two_series_counts_with_gaps());
  const lm::model_description m = two_means(lm::named_distrib("poisson").hidden_states(2, {.order = "time", .series = "s"}));
  const lm::fitted_model ref = lm::fit(m, t, from({}));
  REQUIRE(ref.certificate().state == lm::certificate_state::converged);
  const lm::fitted_model f = lm::fit(m, t, {.method = lm::fit_method::penalized_likelihood});
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  CHECK(f.conditional_log_likelihood() >= ref.conditional_log_likelihood() - 1e-6);
}
