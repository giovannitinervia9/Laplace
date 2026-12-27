// The probabilities of the components of a row or of a level, and of the states of a chain, against the sums that define them.
#include "after_fit_common.hpp"
#include "description_models.hpp"

#include <array>
#include <limits>

using namespace after_fit_test;

namespace {

const numbers counts{1, 0, 2, 9, 11, 1, 2, 8, 10, 12, 0, 1, 9, 7, 3, 1};

double poisson(double y, double mu) { return std::exp(y * std::log(mu) - mu - std::lgamma(y + 1.0)); }

lm::model_description two_means(const lm::distrib_description& law) {
  lm::model_description m;
  m.response("y", law);
  m.parameter("mu").per_component() = lm::intercept_term();
  return m;
}
lm::fit_options from(std::vector<lm::start_value> starts) {
  starts.push_back({"mu[1]", "intercept", "intercept", 0.2}), starts.push_back({"mu[2]", "intercept", "intercept", 2.2});
  return {.method = lm::fit_method::penalized_likelihood, .inner_tolerance = 1e-12, .starts = std::move(starts)};
}

labels column_names(const lm::result_table& t) {
  labels names;
  for (const auto& c : t.columns()) names.push_back(c.name);
  return names;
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
lm::data_table two_series_data() {
  numbers y(16), time(16);
  std::vector<int> s(16);
  for (std::size_t q = 0; q < 16; ++q) {
    const std::size_t p = (5 * q + 3) % 16;
    s[q] = static_cast<int>(p / 8);
    time[q] = static_cast<double>(p % 8);
    y[q] = counts[p];
  }
  lm::data_table t;
  t.add_column("y", std::move(y));
  t.add_column("time", std::move(time));
  t.add_factor("s", std::move(s), {"one", "two"});
  return t;
}

// State probabilities at 0-based position `at` of a series of `length` counts, by summing over all 2^steps sequences.
std::array<double, 2> sequence_state_probabilities(const double* series_y, std::size_t length, std::size_t at,
                                                   const std::array<double, 2>& mu, const std::array<double, 2>& initial,
                                                   const std::array<std::array<double, 2>, 2>& move,
                                                   lm::state_information given) {
  const std::size_t steps = given == lm::state_information::whole_series ? length : at + 1;
  const bool with_last = given != lm::state_information::earlier_rows;
  std::array<double, 2> total{0.0, 0.0};
  const std::size_t n_sequences = std::size_t{1} << steps;
  for (std::size_t mask = 0; mask < n_sequences; ++mask) {
    double weight = initial[mask & 1u];
    for (std::size_t r = 0; r < steps; ++r) {
      const std::size_t state = (mask >> r) & 1u;
      if (r > 0) weight *= move[(mask >> (r - 1)) & 1u][state];
      if (with_last || r + 1 < steps) weight *= poisson(series_y[r], mu[state]);
    }
    total[(mask >> at) & 1u] += weight;
  }
  const double sum = total[0] + total[1];
  return {total[0] / sum, total[1] / sum};
}

}  // namespace

TEST_CASE("component probabilities: a mixture, against the formula of Bayes") {
  numbers y = counts;
  y.insert(y.begin() + 2, std::numeric_limits<double>::quiet_NaN());
  lm::data_table t;
  t.add_column("y", y);
  lm::fit_options options = from({});
  options.missing = lm::missing_rule::drop_rows;
  const lm::fitted_model f = lm::fit(two_means(lm::named_distrib("poisson").mixture(2)), t, options);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const lm::result_table p = f.component_probability_table();
  REQUIRE(p.row_count() == 16);
  CHECK(column_names(p) == labels{"row", "component_probability[1]", "component_probability[2]"});
  CHECK(p.numbers("row") == f.row_table().numbers("row"));

  const auto [mu1, mu2] = fitted_means(f);
  const double w1 = constant(f, "component_weight[1]");
  const double w2 = constant(f, "component_weight[2]");
  const numbers& p1 = p.numbers("component_probability[1]");
  const numbers& p2 = p.numbers("component_probability[2]");
  for (std::size_t i = 0; i < counts.size(); ++i) {
    const double a = w1 * poisson(counts[i], mu1);
    const double b = w2 * poisson(counts[i], mu2);
    check_close("component 1", p1[i], a / (a + b), 1e-12);
    check_close("component 2", p2[i], b / (a + b), 1e-12);
    check_close("sum of probabilities", p1[i] + p2[i], 1.0, 1e-15);
  }
}

TEST_CASE("component probabilities: latent classes, one row for each level") {
  const std::vector<int> g{0, 0, 0, 1, 1, 2, 2, 3, 3, 3, 4, 4, 5, 5, 2, 2};
  const labels levels{"a", "b", "c", "d", "e", "f", "empty"};
  lm::data_table t;
  t.add_column("y", counts);
  t.add_factor("g", g, levels);
  const lm::fitted_model f =
      lm::fit(two_means(lm::named_distrib("poisson").latent_classes(2, {.by = "g"})), t, from({}));
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const lm::result_table p = f.component_probability_table();
  REQUIRE(p.row_count() == 7);
  CHECK(column_names(p) == labels{"grouping", "level", "component_probability[1]", "component_probability[2]"});
  CHECK(p.text("grouping") == labels(7, "g"));
  CHECK(p.text("level") == levels);

  const auto [mu1, mu2] = fitted_means(f);
  const double w1 = constant(f, "component_weight[1]");
  const double w2 = constant(f, "component_weight[2]");
  const numbers& p1 = p.numbers("component_probability[1]");
  const numbers& p2 = p.numbers("component_probability[2]");
  for (int lv = 0; lv < 6; ++lv) {
    double log1 = std::log(w1), log2 = std::log(w2);
    for (std::size_t i = 0; i < counts.size(); ++i)
      if (g[i] == lv) {
        log1 += std::log(poisson(counts[i], mu1));
        log2 += std::log(poisson(counts[i], mu2));
      }
    const double peak = std::fmax(log1, log2);
    const double a = std::exp(log1 - peak), b = std::exp(log2 - peak);
    const auto idx = static_cast<std::size_t>(lv);
    check_close("class 1", p1[idx], a / (a + b), 1e-12);
    check_close("class 2", p2[idx], b / (a + b), 1e-12);
  }
  CHECK(std::isnan(p1[6]));
  CHECK(std::isnan(p2[6]));
}

TEST_CASE("state probabilities: two series, against the sum over the sequences of states") {
  const lm::data_table t = two_series_data();
  for (const bool free_first : {false, true}) {
    lm::hidden_states_options opt{.order = "time", .series = "s"};
    if (free_first) opt.initial = lm::free_initial();
    const lm::fitted_model f = lm::fit(two_means(lm::named_distrib("poisson").hidden_states(2, opt)), t, from({}));
    REQUIRE(f.certificate().state == lm::certificate_state::converged);

    const std::array<double, 2> mu = fitted_means(f);
    const std::array<double, 2> initial =
        free_first ? std::array<double, 2>{constant(f, "initial_state[1]"), constant(f, "initial_state[2]")}
                   : std::array<double, 2>{0.5, 0.5};
    const std::array<std::array<double, 2>, 2> move{
        {{constant(f, "transition[1, 1]"), constant(f, "transition[1, 2]")},
         {constant(f, "transition[2, 1]"), constant(f, "transition[2, 2]")}}};

    const lm::result_table whole = f.state_probability_table(lm::state_information::whole_series);
    const lm::result_table so_far = f.state_probability_table(lm::state_information::rows_so_far);
    const lm::result_table earlier = f.state_probability_table(lm::state_information::earlier_rows);
    CHECK(f.state_probability_table().columns() == whole.columns());

    const std::array<std::pair<lm::state_information, const lm::result_table*>, 3> tables{{
        {lm::state_information::whole_series, &whole},
        {lm::state_information::rows_so_far, &so_far},
        {lm::state_information::earlier_rows, &earlier},
    }};
    for (const auto& [given, table] : tables) {
      REQUIRE(table->row_count() == 16);
      CHECK(column_names(*table) == labels{"row", "state_probability[1]", "state_probability[2]"});
      CHECK(table->numbers("row") == f.row_table().numbers("row"));
      const numbers& p1 = table->numbers("state_probability[1]");
      const numbers& p2 = table->numbers("state_probability[2]");
      for (std::size_t q = 0; q < 16; ++q) {
        const std::size_t p = (5 * q + 3) % 16;
        const auto expected =
            sequence_state_probabilities(counts.data() + (p / 8) * 8, 8, p % 8, mu, initial, move, given);
        check_close("state 1", p1[q], expected[0], 1e-12);
        check_close("state 2", p2[q], expected[1], 1e-12);
      }
    }
    for (std::size_t q = 0; q < 16; ++q) {
      if (((5 * q + 3) % 16) % 8 != 7) continue;
      CHECK(whole.numbers("state_probability[1]")[q] == so_far.numbers("state_probability[1]")[q]);
      CHECK(whole.numbers("state_probability[2]")[q] == so_far.numbers("state_probability[2]")[q]);
    }
  }
}

TEST_CASE("state probabilities: given the earlier rows they are those of the table of fitted values") {
  const lm::data_table t = two_series_data();
  const lm::fitted_model f =
      lm::fit(two_means(lm::named_distrib("poisson").hidden_states(2, {.order = "time", .series = "s"})), t, from({}));
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const lm::result_table states = f.state_probability_table(lm::state_information::earlier_rows);
  const lm::result_table fitted = f.fitted_value_table();
  const numbers& from_states = states.numbers("state_probability[1]");
  const numbers& from_fitted = fitted.numbers("state_probability[1]");
  REQUIRE(from_states.size() == 16);
  REQUIRE(from_fitted.size() == 16);
  for (std::size_t i = 0; i < 16; ++i) check_close("state 1", from_states[i], from_fitted[i], 1e-14);
}

TEST_CASE("component probabilities: the columns follow the numbering of the fit") {
  lm::data_table t;
  t.add_column("y", counts);
  const lm::fitted_model f =
      lm::fit(two_means(lm::named_distrib("poisson").mixture(2)), t, {.method = lm::fit_method::penalized_likelihood});
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const auto [mu1, mu2] = fitted_means(f);
  CHECK(mu1 < mu2);
  const lm::result_table p = f.component_probability_table();
  for (std::size_t i = 0; i < counts.size(); ++i) {
    if (counts[i] == 12.0) CHECK(p.numbers("component_probability[2]")[i] > 0.9);
    if (counts[i] == 0.0) CHECK(p.numbers("component_probability[1]")[i] > 0.9);
  }
}

TEST_CASE("component probabilities: a stopped fit has them, and another model is refused") {
  lm::data_table mix_data;
  mix_data.add_column("y", counts);
  const lm::fitted_model stopped =
      lm::fit(two_means(lm::named_distrib("poisson").mixture(2)), mix_data, from({}),
              [](const lm::fit_progress&) { return lm::fit_request::stop; });
  CHECK(stopped.certificate().state == lm::certificate_state::not_converged);
  const lm::result_table p = stopped.component_probability_table();
  REQUIRE(p.row_count() == counts.size());
  const numbers& p1 = p.numbers("component_probability[1]");
  const numbers& p2 = p.numbers("component_probability[2]");
  for (std::size_t i = 0; i < counts.size(); ++i) check_close("sum of probabilities", p1[i] + p2[i], 1.0, 1e-15);
  CHECK(error_of([&] { (void)stopped.state_probability_table(); }).code() == code::not_applicable);

  const std::vector<int> g{0, 0, 0, 1, 1, 2, 2, 3, 3, 3, 4, 4, 5, 5, 2, 2};
  lm::data_table class_data;
  class_data.add_column("y", counts);
  class_data.add_factor("g", g, {"a", "b", "c", "d", "e", "f"});
  const lm::fitted_model classes =
      lm::fit(two_means(lm::named_distrib("poisson").latent_classes(2, {.by = "g"})), class_data, from({}));
  CHECK(error_of([&] { (void)classes.state_probability_table(); }).code() == code::not_applicable);

  const lm::data_table series_data = two_series_data();
  const lm::fitted_model states = lm::fit(
      two_means(lm::named_distrib("poisson").hidden_states(2, {.order = "time", .series = "s"})), series_data, from({}));
  CHECK(error_of([&] { (void)states.component_probability_table(); }).code() == code::not_applicable);

  const linear_data plain_data(40);
  const lm::fitted_model plain = lm::fit(model_description_test::linear_regression(), plain_data.table);
  CHECK(error_of([&] { (void)plain.component_probability_table(); }).code() == code::not_applicable);
  CHECK(error_of([&] { (void)plain.state_probability_table(); }).code() == code::not_applicable);
}
