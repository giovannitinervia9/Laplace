// The numbers of the C interface are those of the C++ functions, bit by bit on one thread. The program holds the library
// twice: the shared one and the static one, each with its own Kokkos.
#include "models.h"

#include <laplace/model/data_table.hpp>
#include <laplace/model/description.hpp>
#include <laplace/model/fit.hpp>

#include <Kokkos_Core.hpp>

#include <cstring>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace {

namespace lm = laplace::model;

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
  CHECK(rows_of(t, "integration") == (expected.certificate().break_points ? 5 : 0));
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
    std::vector<std::int32_t> codes(values.g, values.g + ROWS);
    for (std::int32_t& c : codes) --c;
    std::vector<std::string> labels;
    for (int i = 1; i <= LEVELS; ++i) labels.push_back((i < 10 ? "g0" : "g") + std::to_string(i));
    table.add_factor("g", codes, labels);
    for (const char* text : {REGRESSION, GROUPS, COUNTS, SMOOTH, CANDIDATES}) compare(text, data, table);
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
    laplace_data_free(data);
  }
  Kokkos::finalize();
  return TEST_RESULT;
}
