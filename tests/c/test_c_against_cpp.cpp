// The numbers of the C interface are those of the C++ functions, bit by bit on one thread. The program holds the library
// twice: the shared one and the static one, each with its own Kokkos.
#include "models.h"

#include <laplace/model/data_table.hpp>
#include <laplace/model/description.hpp>
#include <laplace/model/fit.hpp>
#include <laplace/model/simulation.hpp>

#include <Kokkos_Core.hpp>

#include <cstdio>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace {

namespace lm = laplace::model;

int answered = 0;  // of the questions that a model can refuse

// the table of the C interface equals `expected`
void same_table(const laplace_tables* t, const char* name, const lm::result_table& expected) {
  CHECK(rows_of(t, name) == int64_t(expected.row_count()));
  if (rows_of(t, name) != int64_t(expected.row_count())) return;
  for (const lm::result_column& c : expected.columns()) {
    const laplace_column found = column_of(t, name, c.name.c_str());
    if (const auto* numbers = std::get_if<std::vector<double>>(&c.values)) {
      CHECK(found.numbers && std::memcmp(found.numbers, numbers->data(), numbers->size() * sizeof(double)) == 0);
    } else {
      const auto& texts = std::get<std::vector<std::string>>(c.values);
      for (std::size_t i = 0; i < texts.size(); ++i) CHECK(found.texts && texts[i] == found.texts[i]);
    }
  }
}

// the question answers with the table that `expected` gives, or refuses what it refuses
template <class Expected>
void same_answer(const laplace_fitted* fit, const std::string& members, const char* name, const laplace_data* data,
                 const Expected& expected) {
  const std::string request = "{\"format\": 1, \"ask\": " + members + "}";
  laplace_tables* t = nullptr;
  const int code = laplace_query(&fit, 1, request.c_str(), data, nullptr, nullptr, &t);
  try {
    const lm::result_table table = expected();
    CHECK_CODE(code, LAPLACE_OK);
    if (t) same_table(t, name, table);
    ++answered;
  } catch (const lm::model_error& e) {
    CHECK(code != LAPLACE_OK && t == nullptr);
    CHECK_TEXT(laplace_last_error(), e.what());
  }
  laplace_tables_free(t);
}

// what the law says of the response, the residuals and the draws
void compare_responses(const laplace_fitted* fit, const lm::fitted_model& expected, const laplace_data* data,
                       const lm::data_table& table) {
  const std::vector<lm::predicted_quantity> all{lm::predicted_mean(), lm::predicted_variance(), lm::predicted_quantile(0.9),
                                                lm::predicted_probability_at_most(2.5)};
  const std::string members =
      ", \"quantities\": [\"mean\", {\"kind\": \"variance\"}, {\"kind\": \"quantile\", \"probability\": 0.9}, "
      "{\"kind\": \"probability_at_most\", \"bound\": 2.5}]";
  same_answer(fit, "\"fitted_values\"" + members, "fitted_values", nullptr, [&] { return expected.fitted_value_table(all); });
  same_answer(fit, "\"prediction\"" + members, "prediction", data, [&] { return expected.predict(table, {.quantities = all}); });
  same_answer(fit, "\"prediction\", \"quantities\": [{\"kind\": \"predictive_quantile\", \"probability\": 0.9}]", "prediction", data,
              [&] { return expected.predict(table, {.quantities = {lm::predicted_predictive_quantile(0.9)}}); });
  same_answer(fit, "\"residuals\"", "residuals", nullptr, [&] { return expected.residual_table(); });
  same_answer(fit, "\"residuals\", \"seed\": 9007199254740992", "residuals", nullptr,
              [&] { return expected.residual_table(lm::residual_kind::quantile, std::uint64_t{1} << 53); });
  for (const auto& [name, kind] : {std::pair{"response", lm::residual_kind::response}, std::pair{"pearson", lm::residual_kind::pearson}})
    same_answer(fit, std::string("\"residuals\", \"kind\": \"") + name + "\"", "residuals", nullptr,
                [&, kind = kind] { return expected.residual_table(kind); });
  same_answer(fit, "\"simulation\", \"draws\": 3, \"seed\": 5", "simulation", data, [&] { return expected.simulate(table, 3, 5); });
  same_answer(fit, "\"simulation\", \"draws\": 2, \"seed\": 6, \"effects\": \"fitted\", \"new_levels\": \"at_zero\", "
                   "\"missing\": \"drop_rows\"", "simulation", data, [&] {
    return expected.simulate(table, 2, 6, {.effects = lm::simulated_effects::fitted, .new_levels = lm::new_level_rule::at_zero,
                                           .missing = lm::missing_rule::drop_rows});
  });

  const std::vector<lm::start_value> starts = lm::start_from(expected);
  std::string request = "{\"format\": 1, \"draws\": 2, \"seed\": 5, \"effects\": \"fitted\", \"values\": [";
  for (std::size_t i = 0; i < starts.size(); ++i) {
    char number[64];
    std::snprintf(number, sizeof number, "%.17g", starts[i].value);
    if (i > 0) request += ", ";
    request += "{\"parameter\": \"" + starts[i].parameter + "\", \"term\": \"" + starts[i].term + "\", \"label\": \"" +
               starts[i].label + "\", \"value\": " + number + "}";
  }
  request += "]}";
  const std::string description = lm::description_text(expected.description());
  laplace_tables* t = nullptr;
  const int code = laplace_simulate(description.c_str(), data, request.c_str(), &t);
  try {
    const lm::result_table simulated =
        lm::simulate(expected.description(), table, starts, 2, 5, {.effects = lm::simulated_effects::fitted});
    CHECK_CODE(code, LAPLACE_OK);
    if (t) same_table(t, "simulation", simulated);
    ++answered;
  } catch (const lm::model_error& e) {
    CHECK(code != LAPLACE_OK && t == nullptr);
    CHECK_TEXT(laplace_last_error(), e.what());
  }
  laplace_tables_free(t);
}

void compare(const char* text, const laplace_data* data, const lm::data_table& table, const char* options = nullptr) {
  const lm::fitted_model expected = lm::fit(lm::description_from_text(text), table, lm::fit_options_from_text(options ? options : ""));
  laplace_fitted* fit = nullptr;
  CHECK_CODE(laplace_fit(text, data, options, nullptr, nullptr, &fit), LAPLACE_OK);
  if (!fit) return;
  laplace_tables* t = ask(fit, "{\"format\": 1, \"ask\": \"coefficients\"}", nullptr);
  same_table(t, "coefficients", expected.coefficient_table());
  laplace_tables_free(t);
  t = ask(fit, "{\"format\": 1, \"ask\": \"hyperparameters\"}", nullptr);
  same_table(t, "hyperparameters", expected.hyper_table());
  laplace_tables_free(t);
  same_answer(fit, "\"correlations\", \"interval\": {\"level\": 0.9}, \"standard_deviations\": true", "correlations", nullptr,
              [&] { return expected.correlation_table({.interval = {.level = 0.9}, .standard_deviations = true}); });
  same_answer(fit, "\"degrees_of_freedom\"", "degrees_of_freedom", nullptr,
              [&] { return expected.degrees_of_freedom_table(); });
  same_answer(fit, "\"degrees_of_freedom\"", "by_column", nullptr,
              [&] { return expected.degrees_of_freedom_by_column(); });
  t = ask(fit, "{\"format\": 1, \"ask\": \"subject_break_points\"}", nullptr);
  same_table(t, "subject_break_points", expected.subject_break_points());
  laplace_tables_free(t);
  t = ask(fit, "{\"format\": 1, \"ask\": \"break_points\"}", nullptr);
  same_table(t, "break_points", expected.break_point_table());
  laplace_tables_free(t);
  t = ask(fit, "{\"format\": 1, \"ask\": \"selection\"}", nullptr);
  same_table(t, "candidates", expected.selection_table());
  same_table(t, "coefficients", expected.selection_coefficient_table());
  CHECK(rows_of(t, "summary") == (expected.selection() ? 10 : 0));
  if (expected.selection()) CHECK(number_named(t, "summary", "chosen_row") == expected.selection()->chosen_row + 1);
  laplace_tables_free(t);
  t = ask(fit, "{\"format\": 1, \"ask\": \"certificate\"}", nullptr);
  CHECK(rows_of(t, "integration") == (expected.certificate().break_points ? 8 : 0));
  laplace_tables_free(t);
  t = ask(fit, "{\"format\": 1, \"ask\": \"likelihood\"}", nullptr);
  const double value = column_of(t, "likelihood", "value").numbers[0];
  CHECK(value == expected.log_likelihood().value);
  laplace_tables_free(t);
  if (const auto& components = expected.description().content().distrib->components) {
    if (components->kind != lm::component_kind::hidden_states) {
      t = ask(fit, "{\"format\": 1, \"ask\": \"component_probabilities\"}", nullptr);
      same_table(t, "component_probabilities", expected.component_probability_table());
      laplace_tables_free(t);
    } else {
      const auto same_states = [&](const std::string& member, const lm::result_table& states) {
        laplace_tables* found = ask(fit, ("{\"format\": 1, \"ask\": \"state_probabilities\"" + member + "}").c_str(), nullptr);
        same_table(found, "state_probabilities", states);
        laplace_tables_free(found);
      };
      same_states("", expected.state_probability_table());
      for (const auto& [name, given] : {std::pair{"whole_series", lm::state_information::whole_series},
                                        std::pair{"rows_so_far", lm::state_information::rows_so_far},
                                        std::pair{"earlier_rows", lm::state_information::earlier_rows}})
        same_states(std::string(", \"given\": \"") + name + "\"", expected.state_probability_table(given));
      t = ask(fit, "{\"format\": 1, \"ask\": \"transition_probabilities\", \"covariance\": \"conditional\"}", data);
      same_table(t, "transition_probabilities", expected.transition_probability_table(table, lm::covariance_kind::conditional));
      laplace_tables_free(t);
    }
  }
  compare_responses(fit, expected, data, table);
  laplace_fitted_free(fit);
}

}  // namespace

int main() {
  Kokkos::initialize(Kokkos::InitializationSettings().set_num_threads(1).set_disable_warnings(true));
  {
    CHECK_CODE(laplace_start(1), LAPLACE_OK);
    test_data values;
    fill(&values);
    laplace_data* data = data_of(&values);
    lm::data_table table;
    table.add_column("y", std::vector<double>(values.y, values.y + ROWS));
    table.add_column("x", std::vector<double>(values.x, values.x + ROWS));
    table.add_column("count", std::vector<double>(values.count, values.count + ROWS));
    table.add_column("signed_y", std::vector<double>(values.signed_y, values.signed_y + ROWS));
    std::vector<std::int32_t> codes(values.g, values.g + ROWS);
    for (std::int32_t& c : codes) --c;
    std::vector<std::string> labels;
    for (int i = 1; i <= LEVELS; ++i) labels.push_back((i < 10 ? "g0" : "g") + std::to_string(i));
    table.add_factor("g", codes, labels);
    for (const char* text : {REGRESSION, GROUPS, COUNTS, SMOOTH, CANDIDATES, YEO_JOHNSON}) compare(text, data, table);
    compare(CANDIDATES, data, table,
            "{\"format\": 1, \"selection\": {\"kind\": \"information_criterion\", \"criterion\": \"conditional_bic\", "
            "\"observations\": 12}}");

    // a jump at a position of its own for each group
    std::vector<double> jump(ROWS), t(ROWS);
    for (int i = 0; i < ROWS; ++i) {
      t[i] = i / LEVELS;
      jump[i] = values.y[i] + (t[i] > 4.5 + 0.2 * (i % LEVELS - 5.5) ? 3 : 0);
    }
    const auto add = [&](const char* name, const std::vector<double>& v) {
      const laplace_array a = {v.data(), LAPLACE_FLOAT64, ROWS, 8};
      CHECK_CODE(laplace_data_add_column(data, name, &a), LAPLACE_OK);
      table.add_column(name, v);
    };
    add("jump", jump);
    add("t", t);
    lm::model_description breaks;
    breaks.response("jump", lm::named_distrib("gaussian1"));
    breaks.parameter("mu") = lm::intercept_term() + lm::break_point_term("t", {.kind = lm::jump_change})
                                                        .position(lm::intercept_term() + lm::random_term("g"));
    compare(lm::description_text(breaks).c_str(), data, table);

    // two components: a mixture, classes of the groups, and states along each group
    std::vector<double> mixed(ROWS), by_level(ROWS);
    for (int i = 0; i < ROWS; ++i) {
      const int low = (i * 31) % 7 % 3, level = i % LEVELS;
      mixed[i] = low + ((i / LEVELS / 4 + level) % 2 ? 8 : 0);
      by_level[i] = low + (level % 2 ? 8 : 0);
    }
    add("mixed", mixed);
    add("by_level", by_level);
    const auto compare_components = [&](const char* response, const lm::distrib_description& law) {
      lm::model_description m;
      m.response(response, law);
      m.parameter("mu").per_component() = lm::intercept_term();
      compare(lm::description_text(m).c_str(), data, table);
    };
    compare_components("mixed", lm::named_distrib("poisson").mixture(2));
    compare_components("by_level", lm::named_distrib("poisson").latent_classes(2, {.by = "g"}));
    compare_components("mixed", lm::named_distrib("poisson").hidden_states(2, {.order = "t", .series = "g"}));
    // the two moves read the sum of two named values
    lm::model_description moves;
    moves.response("mixed", lm::named_distrib("poisson").hidden_states(2, {.order = "t", .series = "g"}));
    moves.parameter("mu").per_component() = lm::intercept_term();
    const auto level = moves.value("level", lm::intercept_term()), slope = moves.value("slope", lm::linear_term("x"));
    moves.transition(1, 2) = level + slope;
    moves.transition(2, 1) = level + slope;
    compare(lm::description_text(moves).c_str(), data, table);
    CHECK(answered >= 50);
    laplace_data_free(data);
  }
  Kokkos::finalize();
  return TEST_RESULT;
}
