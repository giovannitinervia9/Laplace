// The questions on fitted models: a request in JSON, answered with tables.
#include "call_guard.hpp"
#include "handles.hpp"
#include "tables.hpp"
#include "../model/description_parts.hpp"
#include "../model/json_reader.hpp"
#include "../model/name_list.hpp"
#include "../model/plan_tables.hpp"

#include <laplace/model/break_point_test.hpp>
#include <laplace/model/confidence_intervals.hpp>
#include <laplace/model/description.hpp>
#include <laplace/model/fit.hpp>
#include <laplace/model/fit_comparison.hpp>
#include <laplace/model/profile.hpp>
#include <laplace/model/simulation.hpp>
#include <laplace/model/term_band.hpp>
#include <laplace/model/working_residuals.hpp>

#include <boost/json/value.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace lm = laplace::model;
using namespace laplace::c_interface;
using namespace lm::detail_json;
using lm::detail_names::listed_names;
using lm::detail_names::quoted;

using tables = std::vector<named_table>;

struct question_context {
  std::vector<const lm::fitted_model*> fits;
  const lm::data_table* new_data = nullptr;  // null unless the question reads data
  lm::fit_progress_callback progress;
  const lm::fitted_model& fit() const { return *fits.front(); }
};

// ---------------------------------------------------------------- the members of a request

template <class Enum>
Enum read_choice(const json_node& at, std::initializer_list<std::pair<const char*, Enum>> choices) {
  const std::string text = read_text(at);
  std::vector<std::string> names;
  for (const auto& [name, value] : choices) {
    if (text == name) return value;
    names.emplace_back(name);
  }
  refuse(at, "unknown value " + quoted(text), "The values are " + listed_names(names, text));
}

std::string text_or_empty(json_object& request, const char* name) {
  const auto at = request.find(name);
  return at ? read_text(*at) : std::string();
}

int count_or(json_object& request, const char* name, int otherwise) {
  const auto at = request.find(name);
  return at ? int(read_integer(*at, 1, 1000000)) : otherwise;
}

// a number of a JSON text, exact as a double
std::uint64_t seed_of(const json_node& at) { return std::uint64_t(read_integer(at, 0, std::int64_t{1} << 53)); }

// `{"kind": "mean"}`, or the kind alone as a text when it has no number of its own
lm::predicted_quantity quantity_of(const json_node& at) {
  using enum lm::predicted_quantity_kind;
  const auto kind_of = [](const json_node& kind) {
    return read_choice<lm::predicted_quantity_kind>(
        kind, {{"parameters", parameters}, {"link_values", link_values}, {"correlations", correlations},
               {"category_probabilities", category_probabilities}, {"mean", mean}, {"variance", variance},
               {"quantile", quantile}, {"probability_at_most", probability_at_most},
               {"predictive_quantile", predictive_quantile}});
  };
  const auto number_of = [](lm::predicted_quantity_kind kind) {
    return kind == quantile || kind == predictive_quantile ? "probability" : kind == probability_at_most ? "bound" : nullptr;
  };
  if (at.value->is_string()) {
    const lm::predicted_quantity_kind kind = kind_of(at);
    if (const char* number = number_of(kind))
      refuse(at, quoted(read_text(at)) + " needs a number",
             "Give an object with the members `kind` and " + quoted(number));
    return {kind};
  }
  json_object one(at);
  lm::predicted_quantity out{kind_of(one.at("kind"))};
  if (const char* number = number_of(out.kind)) out.argument = read_number(one.at(number));
  one.finish();
  return out;
}

std::vector<lm::predicted_quantity> quantities_of(json_object& request) {
  std::vector<lm::predicted_quantity> out;
  if (const auto at = request.find("quantities"))
    for (const json_node& one : read_elements(*at)) out.push_back(quantity_of(one));
  return out;
}

lm::new_level_rule new_levels_of(json_object& request) {
  using enum lm::new_level_rule;
  const auto at = request.find("new_levels");
  return at ? read_choice<lm::new_level_rule>(*at, {{"refuse", refuse}, {"at_zero", at_zero}}) : refuse;
}

lm::missing_rule missing_of(json_object& request) {
  using enum lm::missing_rule;
  const auto at = request.find("missing");
  return at ? read_choice<lm::missing_rule>(*at, {{"refuse", refuse}, {"drop_rows", drop_rows}}) : refuse;
}

// ---------------------------------------------------------------- the answers

tables one_table(const char* name, const lm::result_table& table) { return {table_of(name, table)}; }

tables all_of(const std::vector<lm::detail_tables::named_result_table>& found) {
  tables out;
  for (const auto& [name, table] : found) out.push_back(table_of(name, table));
  return out;
}

// a question without members, whose answer is one table of the fit
template <auto Member>
tables member_table(json_object& request, const question_context& c) {
  request.finish();
  return one_table(read_text(request.at("ask")).c_str(), (c.fit().*Member)());
}

// `covariance`, what the standard errors take as known; empty: what the table does by itself
std::optional<lm::covariance_kind> covariance_kind_of(json_object& request, const char* name = "covariance") {
  using enum lm::covariance_kind;
  const auto at = request.find(name);
  if (!at) return std::nullopt;
  return read_choice<lm::covariance_kind>(
      *at, {{"conditional", conditional}, {"with_criterion_uncertainty", with_criterion_uncertainty}});
}

tables coefficients(json_object& request, const question_context& c) {
  const auto kind = covariance_kind_of(request);
  request.finish();
  return one_table("coefficients", kind ? c.fit().coefficient_table(*kind) : c.fit().coefficient_table());
}

tables effects(json_object& request, const question_context& c) {
  const auto kind = covariance_kind_of(request);
  request.finish();
  return one_table("effects", c.fit().effect_table(kind));
}

tables constant_parameters(json_object& request, const question_context& c) {
  const auto kind = covariance_kind_of(request);
  request.finish();
  return one_table("constant_parameters", kind ? c.fit().constant_parameter_table(*kind) : c.fit().constant_parameter_table());
}

tables certificate(json_object& request, const question_context& c) {
  request.finish();
  return all_of(lm::detail_tables::certificate_tables(c.fit().certificate()));
}

tables plan(json_object& request, const question_context& c) {
  request.finish();
  return all_of(lm::detail_tables::plan_tables(c.fit().plan()));
}

tables likelihood(json_object& request, const question_context& c) {
  request.finish();
  const lm::fitted_model& f = c.fit();
  return all_of(lm::detail_tables::likelihood_tables(f.log_likelihood(), f.conditional_log_likelihood(), f.criterion()));
}

tables selection(json_object& request, const question_context& c) {
  request.finish();
  const lm::fitted_model& f = c.fit();
  return all_of(lm::detail_tables::selection_tables(f.selection(), f.selection_table(), f.selection_coefficient_table()));
}

tables description(json_object& request, const question_context& c) {
  request.finish();
  return {{"description", {{.name = "text", .is_text = true, .texts = {lm::description_text(c.fit().description())}}}}};
}

tables decisions(json_object& request, const question_context& c) {
  request.finish();
  table_column equation{.name = "equation", .is_text = true}, term{.name = "term", .is_text = true},
      text{.name = "text", .is_text = true};
  for (const lm::lowering_decision& d : c.fit().lowering_decisions())
    equation.texts.push_back(d.equation), term.texts.push_back(d.term), text.texts.push_back(d.text);
  return {{"decisions", {std::move(equation), std::move(term), std::move(text)}}};
}

tables starts(json_object& request, const question_context& c) {
  request.finish();
  table_column parameter{.name = "parameter", .is_text = true}, term{.name = "term", .is_text = true},
      label{.name = "label", .is_text = true}, value{.name = "value"};
  for (const lm::start_value& s : lm::start_from(c.fit()))
    parameter.texts.push_back(s.parameter), term.texts.push_back(s.term), label.texts.push_back(s.label),
        value.numbers.push_back(s.value);
  return {{"starts", {std::move(parameter), std::move(term), std::move(label), std::move(value)}}};
}

// a table, and `values`, a matrix with a row and a column for each row of the table
tables with_matrix(const char* name, const lm::result_table& of, const std::vector<double>& matrix) {
  const std::size_t n = of.row_count();
  named_table values{"values", {}};
  for (std::size_t j = 0; j < n; ++j) {
    table_column& c = values.columns.emplace_back();
    c.name = std::to_string(j + 1);
    c.numbers.reserve(n);
    for (std::size_t i = 0; i < n; ++i) c.numbers.push_back(matrix[i * n + j]);
  }
  return {table_of(name, of), std::move(values)};
}

tables covariance_tables(const lm::named_covariance& v) { return with_matrix("names", v.names, v.values); }

tables covariance(json_object& request, const question_context& c) {
  const lm::covariance_kind kind = covariance_kind_of(request, "kind").value_or(lm::covariance_kind::with_criterion_uncertainty);
  std::vector<std::string> terms;
  if (const auto at = request.find("terms"))
    for (const json_node& one : read_elements(*at)) terms.push_back(read_text(one));
  const auto equations = request.find("hyper_equations");
  const bool with_equations = equations && read_bool(*equations);
  request.finish();
  return covariance_tables(c.fit().covariance(kind, terms, with_equations));
}

tables linear_combinations(json_object& request, const question_context& c) {
  std::vector<std::vector<lm::weighted_coefficient>> combinations;
  for (const json_node& combination : read_elements(request.at("combinations"))) {
    auto& sum = combinations.emplace_back();
    for (const json_node& one : read_elements(combination)) {
      json_object w(one);
      sum.push_back({text_or_empty(w, "equation"), text_or_empty(w, "term"), text_or_empty(w, "name"),
                     read_number(w.at("weight")), text_or_empty(w, "of_term"), text_or_empty(w, "label")});
      w.finish();
    }
  }
  const auto kind = covariance_kind_of(request);
  request.finish();
  const lm::combination_estimates found = c.fit().linear_combinations(combinations, kind);
  return with_matrix("estimates", found.estimates, found.covariance);
}

tables criterion_covariance(json_object& request, const question_context& c) {
  request.finish();
  return covariance_tables(c.fit().criterion_covariance());
}

tables fitted_values(json_object& request, const question_context& c) {
  const auto quantities = quantities_of(request);
  request.finish();
  return one_table("fitted_values", c.fit().fitted_value_table(quantities));
}

tables residuals(json_object& request, const question_context& c) {
  using enum lm::residual_kind;
  lm::residual_kind kind = quantile;
  if (const auto at = request.find("kind"))
    kind = read_choice<lm::residual_kind>(*at, {{"quantile", quantile}, {"response", response}, {"pearson", pearson}});
  const auto at = request.find("seed");
  const std::uint64_t seed = at ? seed_of(*at) : 1;
  request.finish();
  return one_table("residuals", c.fit().residual_table(kind, seed));
}

// what the simulations with a fit and without one have in common
struct simulation_members {
  int draws;
  std::uint64_t seed;
  lm::simulation_request request;
};
simulation_members simulation_members_of(json_object& request) {
  using enum lm::simulated_effects;
  simulation_members out{int(read_integer(request.at("draws"), 1, 1000000)), seed_of(request.at("seed")), {}};
  if (const auto at = request.find("effects"))
    out.request.effects = read_choice<lm::simulated_effects>(*at, {{"drawn", drawn}, {"fitted", fitted}});
  out.request.missing = missing_of(request);
  return out;
}

tables simulation(json_object& request, const question_context& c) {
  simulation_members of = simulation_members_of(request);
  of.request.new_levels = new_levels_of(request);
  request.finish();
  return one_table("simulation", c.fit().simulate(*c.new_data, of.draws, of.seed, of.request));
}

tables state_probabilities(json_object& request, const question_context& c) {
  using enum lm::state_information;
  lm::state_information given = whole_series;
  if (const auto at = request.find("given"))
    given = read_choice<lm::state_information>(
        *at, {{"whole_series", whole_series}, {"rows_so_far", rows_so_far}, {"earlier_rows", earlier_rows}});
  request.finish();
  return one_table("state_probabilities", c.fit().state_probability_table(given));
}

tables prediction(json_object& request, const question_context& c) {
  lm::prediction_request r;
  r.quantities = quantities_of(request);
  if (const auto at = request.find("effects"))
    r.effects = read_choice<lm::effect_reading>(
        *at, {{"conditional", lm::effect_reading::conditional}, {"at_zero", lm::effect_reading::at_zero},
              {"averaged_over_law", lm::effect_reading::averaged_over_law}});
  r.new_levels = new_levels_of(request);
  r.missing = missing_of(request);
  if (const auto at = request.find("standard_errors")) r.standard_errors = read_bool(*at);
  if (const auto at = request.find("link_covariances")) r.link_covariances = read_bool(*at);
  r.covariance = covariance_kind_of(request);
  request.finish();
  return one_table("prediction", c.fit().predict(*c.new_data, r));
}

tables transition_probabilities(json_object& request, const question_context& c) {
  const auto kind = covariance_kind_of(request);
  request.finish();
  return one_table("transition_probabilities", c.fit().transition_probability_table(*c.new_data, kind));
}

tables term_curve(json_object& request, const question_context& c) {
  const std::string equation = read_text(request.at("equation"));
  std::vector<std::string> terms;
  if (const auto at = request.find("terms"))
    for (const json_node& one : read_elements(*at)) terms.push_back(read_text(one));
  else
    terms.push_back(read_text(request.at("term")));
  const auto kind = covariance_kind_of(request);
  request.finish();
  return one_table("term_curve", c.fit().term_sum_table(equation, terms, *c.new_data, kind));
}

tables working_residuals(json_object& request, const question_context& c) {
  const std::string equation = read_text(request.at("equation"));
  request.finish();
  return one_table("working_residuals", lm::working_residuals(c.fit(), *c.new_data, equation));
}

// a column that is a matrix, from an array of rows of the same length
void add_matrix_to(lm::data_table& table, const std::string& name, const std::vector<json_node>& rows) {
  std::vector<double> v;
  std::size_t width = 0;
  for (const json_node& row : rows) {
    const std::vector<json_node> numbers = read_elements(row);
    if (numbers.empty()) refuse(row, "the row is empty");
    if (width == 0) width = numbers.size();
    if (numbers.size() != width)
      refuse(row, "the row has length " + std::to_string(numbers.size()) + ", and the first has length " + std::to_string(width),
             "Give rows of the same length");
    for (const json_node& one : numbers) v.push_back(read_number(one));
  }
  table.add_matrix(name, lm::numeric_array(std::move(v)), std::ssize(rows), static_cast<std::int64_t>(width),
                   lm::matrix_order::row_major);
}

// a table from an object with an array for each column: of numbers; of texts, which are the levels of a factor; or of
// arrays of numbers, which are the rows of a matrix
lm::data_table table_from(const json_node& at) {
  lm::data_table table;
  for (const auto& [name, node] : read_members(at)) {
    const std::vector<json_node> elements = read_elements(node);
    if (!elements.empty() && elements.front().value->is_array()) {
      add_matrix_to(table, name, elements);
      continue;
    }
    if (elements.empty() || !elements.front().value->is_string()) {
      std::vector<double> v;
      for (const json_node& one : elements) v.push_back(read_number(one));
      table.add_column(name, std::move(v));
      continue;
    }
    std::vector<std::string> labels;
    std::vector<std::int32_t> codes;
    for (const json_node& one : elements) {
      const std::string label = read_text(one);
      const auto found = std::ranges::find(labels, label);
      codes.push_back(static_cast<std::int32_t>(found - labels.begin()));
      if (found == labels.end()) labels.push_back(label);
    }
    table.add_factor(name, std::move(codes), std::move(labels));
  }
  return table;
}

tables term_band(json_object& request, const question_context& c) {
  lm::term_band_request r;
  r.equation = read_text(request.at("equation"));
  for (const json_node& one : read_elements(request.at("terms"))) r.terms.push_back(read_text(one));
  const lm::data_table grid = table_from(request.at("grid"));
  if (const auto at = request.find("kind")) {
    using enum lm::band_kind;
    r.kind = read_choice<lm::band_kind>(
        *at, {{"standard_errors", standard_errors}, {"likelihood_ratio", likelihood_ratio}, {"both_sides", both_sides}});
  }
  if (const auto at = request.find("level")) r.level = read_number(*at);
  request.finish();
  return one_table("term_band", lm::term_band(c.fit(), *c.new_data, grid, r));
}

tables degrees_of_freedom(json_object& request, const question_context& c) {
  request.finish();
  return {table_of("degrees_of_freedom", c.fit().degrees_of_freedom_table()),
          table_of("by_column", c.fit().degrees_of_freedom_by_column())};
}

// the tables of the fits one below the other, after a column with the number of the fit
tables information_criteria(json_object& request, const question_context& c) {
  std::optional<double> observations;
  if (const auto at = request.find("observations")) observations = read_number(*at);
  request.finish();
  named_table all{"information_criteria", {{.name = "fit"}}};
  for (std::size_t i = 0; i < c.fits.size(); ++i) {
    const named_table one = table_of({}, c.fits[i]->information_criterion_table(observations));
    all.columns[0].numbers.insert(all.columns[0].numbers.end(), one.rows(), double(i + 1));
    if (i == 0) {
      all.columns.insert(all.columns.end(), one.columns.begin(), one.columns.end());
      continue;
    }
    for (std::size_t j = 0; j < one.columns.size(); ++j) {  // every fit has the same columns
      table_column& to = all.columns[j + 1];
      const table_column& from = one.columns[j];
      to.numbers.insert(to.numbers.end(), from.numbers.begin(), from.numbers.end());
      to.texts.insert(to.texts.end(), from.texts.begin(), from.texts.end());
    }
  }
  return {std::move(all)};
}

// the fits by their number, from one
tables information_criterion_comparison(json_object& request, const question_context& c) {
  std::optional<double> observations;
  if (const auto at = request.find("observations")) observations = read_number(*at);
  request.finish();
  std::vector<lm::named_fitted_model> fits;
  for (const lm::fitted_model* f : c.fits) fits.push_back({std::to_string(fits.size() + 1), *f});
  return one_table("information_criterion_comparison", lm::information_criterion_comparison(fits, observations));
}

tables likelihood_ratio_test(json_object& request, const question_context& c) {
  request.finish();
  if (c.fits.size() != 2)
    throw lm::model_error(lm::model_error_code::not_applicable, {},
                          "a likelihood ratio test takes 2 fitted models, not " + std::to_string(c.fits.size()),
                          "Give the smaller model first and the larger one after it");
  return one_table("likelihood_ratio_test", lm::likelihood_ratio_test(*c.fits[0], *c.fits[1]));
}

tables profile(json_object& request, const question_context& c) {
  const lm::fitted_quantity coordinate{text_or_empty(request, "equation"), text_or_empty(request, "term"),
                                       text_or_empty(request, "name")};
  lm::profile_request r;
  if (const auto at = request.find("level")) r.level = read_number(*at);
  r.points = count_or(request, "points", r.points);
  r.iteration_budget = count_or(request, "iteration_budget", r.iteration_budget);
  request.finish();
  const lm::fitted_profile p = lm::profile(c.fit(), *c.new_data, coordinate, r, c.progress);
  return {table_of("points", p.points), table_of("interval", p.interval)};
}

lm::interval_request interval_of(json_object& request) {
  const auto at = request.find("interval");
  return at ? lm::detail_parts::interval_request_from(*at) : lm::interval_request{};
}

tables correlations(json_object& request, const question_context& c) {
  const auto interval = request.find("interval");
  const auto sd = request.find("standard_deviations");
  if (!interval && !sd) {
    request.finish();
    return one_table("correlations", c.fit().correlation_table());
  }
  lm::correlation_request r;
  if (interval) r.interval = lm::detail_parts::interval_request_from(*interval);
  if (sd) r.standard_deviations = read_bool(*sd);
  request.finish();
  return one_table("correlations", c.fit().correlation_table(r));
}

tables hyper_values(json_object& request, const question_context& c) {
  double level = 0.95;
  if (const auto at = request.find("level")) level = read_number(*at);
  request.finish();
  return one_table("hyper_values", c.fit().hyper_value_table(level));
}

tables hyper_values_of_data(json_object& request, const question_context& c) {
  double level = 0.95;
  if (const auto at = request.find("level")) level = read_number(*at);
  request.finish();
  return one_table("hyper_values", c.fit().hyper_value_table(*c.new_data, level));
}

// of every estimate, without a restricted fit
tables wald_intervals(json_object& request, const question_context& c) {
  const lm::interval_request r = interval_of(request);
  request.finish();
  return one_table("intervals", lm::confidence_intervals(c.fit(), r));
}

tables confidence_intervals(json_object& request, const question_context& c) {
  std::vector<lm::fitted_quantity> of;
  for (const json_node& one : read_elements(request.at("of"))) {
    json_object quantity(one);
    of.push_back({text_or_empty(quantity, "equation"), text_or_empty(quantity, "term"), text_or_empty(quantity, "name")});
    quantity.finish();
  }
  const auto interval = request.find("interval");
  const lm::interval_request r = interval ? lm::detail_parts::interval_request_from(*interval) : lm::interval_request{};
  bool usual = !interval;
  if (interval) {
    usual = true;
    for (const auto& [key, node] : read_members(*interval))
      if (key == "statistic" || key == "covariance" || key == "reference") usual = false;
  }
  request.finish();
  if (usual)
    return one_table(
        "intervals",
        lm::confidence_intervals(c.fit(), *c.new_data, of, lm::usual_statistics(r.level, r.iteration_budget), c.progress));
  return one_table("intervals", lm::confidence_intervals(c.fit(), *c.new_data, of, r, c.progress));
}

tables break_point_test(json_object& request, const question_context& c) {
  lm::break_point_test_request r;
  r.equation = read_text(request.at("equation"));
  r.column = read_text(request.at("column"));
  if (const auto at = request.find("change")) {
    using enum lm::break_point_change;
    r.change = read_choice<lm::break_point_change>(
        *at, {{"slope", slope}, {"jump", jump}, {"slope_and_jump", slope_and_jump}});
  }
  if (const auto at = request.find("method")) {
    using enum lm::break_point_test_method;
    r.method = read_choice<lm::break_point_test_method>(
        *at, {{"automatic", automatic}, {"score", score}, {"bootstrap", bootstrap}});
  }
  if (const auto at = request.find("least_distinct_values_per_segment"))
    r.least_distinct_values_per_segment = int(read_integer(*at, 1, 1000000));
  if (const auto at = request.find("samples")) r.samples = int(read_integer(*at, 19, 1000000));
  if (const auto at = request.find("seed")) r.seed = seed_of(*at);
  request.finish();
  return one_table("break_point_test", lm::break_point_test(c.fit(), *c.new_data, r, c.progress));
}

// ---------------------------------------------------------------- the questions

struct question {
  const char* name;
  bool several;     // takes one fit or more; otherwise one
  bool reads_data;  // needs `new_data`; otherwise refuses it
  bool computes;    // holds `computing` while it answers; otherwise it reads what the fit holds, and needs no start
  tables (*answer)(json_object&, const question_context&);
};

using fm = lm::fitted_model;
constexpr question questions[] = {
    {"coefficients", false, false, false, coefficients},
    {"effects", false, false, false, effects},
    {"hyperparameters", false, false, false, member_table<&fm::hyper_table>},
    {"hyper_values", false, false, false, hyper_values},
    {"hyper_values_of_data", false, true, false, hyper_values_of_data},
    {"constant_parameters", false, false, false, constant_parameters},
    {"correlations", false, false, false, correlations},
    {"subject_break_points", false, false, false, member_table<&fm::subject_break_points>},
    {"break_points", false, false, false, member_table<&fm::break_point_table>},
    {"rows", false, false, false, member_table<&fm::row_table>},
    {"component_probabilities", false, false, false, member_table<&fm::component_probability_table>},
    {"state_probabilities", false, false, false, state_probabilities},
    {"certificate", false, false, false, certificate},
    {"plan", false, false, false, plan},
    {"likelihood", false, false, false, likelihood},
    {"selection", false, false, false, selection},
    {"description", false, false, false, description},
    {"decisions", false, false, false, decisions},
    {"starts", false, false, false, starts},
    {"covariance", false, false, true, covariance},
    {"linear_combinations", false, false, true, linear_combinations},
    {"criterion_covariance", false, false, true, criterion_covariance},
    {"fitted_values", false, false, true, fitted_values},
    {"residuals", false, false, true, residuals},
    {"prediction", false, true, true, prediction},
    {"simulation", false, true, true, simulation},
    {"term_curve", false, true, true, term_curve},
    {"working_residuals", false, true, true, working_residuals},
    {"term_band", false, true, true, term_band},
    {"transition_probabilities", false, true, true, transition_probabilities},
    {"degrees_of_freedom", false, false, true, degrees_of_freedom},
    {"term_tests", false, false, true, member_table<&fm::term_test_table>},
    {"information_criteria", true, false, true, information_criteria},
    {"information_criterion_comparison", true, false, true, information_criterion_comparison},
    {"likelihood_ratio_test", true, false, true, likelihood_ratio_test},
    {"profile", false, true, true, profile},
    {"wald_intervals", false, false, true, wald_intervals},
    {"confidence_intervals", false, true, true, confidence_intervals},
    {"break_point_test", false, true, true, break_point_test},
};

question question_of(const json_node& at) {
  const std::string ask = read_text(at);
  std::vector<std::string> names;
  for (const question& q : questions) {
    if (ask == q.name) return q;
    names.emplace_back(q.name);
  }
  refuse(at, "unknown question " + quoted(ask), "The questions are " + listed_names(names, ask));
}

}  // namespace

int laplace_query(const laplace_fitted* const* fits, int count, const char* request, const laplace_data* new_data,
                  laplace_progress_function progress, void* user, laplace_tables** out) {
  static constexpr const char* f = "laplace_query";
  if (out) *out = nullptr;
  return guarded([&] {
    laplace_tables*& answer = required(out, f, "out");
    const char* text = &required(request, f, "request");
    if (count < 1) refuse_argument(f, "`count` is " + std::to_string(count) + ", and must be at least 1");
    required(fits, f, "fits");
    question_context c;
    for (int i = 0; i < count; ++i) {
      if (!fits[i]) refuse_argument(f, "fit " + std::to_string(i + 1) + " is null");
      c.fits.push_back(&fits[i]->fit);
    }

    const boost::json::value root = parse_json(text);
    json_object object(json_node{&root, {}});
    read_integer(object.at("format"), 1, lm::description_format);
    const question q = question_of(object.at("ask"));
    if (!q.several && count != 1)
      refuse_argument(f, "`count` is " + std::to_string(count) + ", and the question " + quoted(q.name) + " takes 1 fitted model");
    if (q.reads_data && !new_data) refuse_argument(f, "`new_data` is null, and the question " + quoted(q.name) + " reads data");
    if (!q.reads_data && new_data)
      refuse_argument(f, "`new_data` is given, and the question " + quoted(q.name) + " reads no data");
    if (new_data) c.new_data = &new_data->table;
    if (progress)
      // the profile and the intervals make restricted fits, which their `iteration` counts
      c.progress = [&](const lm::fit_progress& p) {
        const laplace_progress now = progress_of(p, p.iteration, 0);
        if (progress(&now, user)) throw call_error(LAPLACE_STOPPED, "laplace_query: stopped by the progress function");
        return lm::fit_request::proceed;
      };

    std::optional<computing> hold;
    if (q.computes) hold.emplace(f);
    answer = finish_tables(q.answer(object, c));
  });
}

int laplace_simulate(const char* description, const laplace_data* data, const char* request, laplace_tables** out) {
  static constexpr const char* f = "laplace_simulate";
  if (out) *out = nullptr;
  return guarded([&] {
    laplace_tables*& answer = required(out, f, "out");
    const lm::model_description model = lm::description_from_text(&required(description, f, "description"));
    const lm::data_table& table = required(data, f, "data").table;
    const boost::json::value root = parse_json(&required(request, f, "request"));
    json_object object(json_node{&root, {}});
    read_integer(object.at("format"), 1, lm::description_format);
    std::vector<lm::start_value> values;
    for (const json_node& one : read_elements(object.at("values"))) {
      json_object value(one);
      values.push_back({read_text(value.at("parameter")), read_text(value.at("term")), read_text(value.at("label")),
                        read_number(value.at("value"))});
      value.finish();
    }
    const simulation_members of = simulation_members_of(object);
    object.finish();
    const computing hold(f);
    answer = finish_tables(one_table("simulation", lm::simulate(model, table, values, of.draws, of.seed, of.request)));
  });
}
