// The reader of the canonical text of a model description and of the options of a fit (laplace/model/description.hpp):
// the inverse of description_text() and fit_options_text().
#include <laplace/model/description.hpp>

#include "description_names.hpp"
#include "description_parts.hpp"
#include "json_reader.hpp"
#include "name_list.hpp"
#include "optimizer_settings.hpp"

#include <array>
#include <charconv>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace laplace::model {
namespace {

using detail_json::json_node;
using detail_json::json_object;
using detail_json::read_bool;
using detail_json::read_elements;
using detail_json::read_integer;
using detail_json::read_members;
using detail_json::read_number;
using detail_json::read_text;
using detail_json::read_unsigned;
using detail_json::refuse;

// ---------------------------------------------------------------- numbers, strings, enumerators

void read(const json_node& at, bool& out) { out = read_bool(at); }
void read(const json_node& at, std::string& out) { out = read_text(at); }
void read(const json_node& at, response_description& out);  // before the lists that read it
void read(const json_node& at, double& out) { out = read_number(at); }
void read(const json_node& at, int& out) {
  out = static_cast<int>(read_integer(at, std::numeric_limits<int>::min(), std::numeric_limits<int>::max()));
}
void read(const json_node& at, std::uint64_t& out) { out = read_unsigned(at); }

template <class E>
  requires std::is_enum_v<E>
void read(const json_node& at, E& out) {
  const std::string text = read_text(at);
  const auto table = detail_description_names::names_of(E{});
  std::vector<std::string> names;
  names.reserve(table.size());
  for (const auto& [value, name] : table) {
    if (text == name) {
      out = value;
      return;
    }
    names.emplace_back(name);
  }
  refuse(at, "unknown value " + detail_names::quoted(text),
         "The values are " + detail_names::listed_names(names, text));
}

int read_positive_int_key(const json_node& at, std::string_view key) {
  int value = 0;
  if (!key.empty() && key[0] >= '1' && key[0] <= '9') {
    const auto [ptr, ec] = std::from_chars(key.data(), key.data() + key.size(), value);
    if (ec == std::errc{} && ptr == key.data() + key.size() && value >= 1) return value;
  }
  refuse(at, "expected a whole number from 1, found " + detail_names::quoted(key));
}

// ---------------------------------------------------------------- declarations: the types contain each other

void read(const json_node& at, hyper_setting& out);
void read(const json_node& at, map_description& out);
void read(const json_node& at, structure_description& out);
void read(const json_node& at, coupling_description& out);
void read(const json_node& at, truncation_bounds& out);
void read(const json_node& at, atom_description& out);
void read(const json_node& at, component_description& out);
void read(const json_node& at, ordinal_options& out);
void read(const json_node& at, distrib_description& out);
void read(const json_node& at, term_sum& out);
void read(const json_node& at, model_term& out);
void read(const json_node& at, smooth_penalty& out);
void read(const json_node& at, smooth_margin& out);
void read(const json_node& at, value_range& out);
void read(const json_node& at, nonlinear_parameter& out);
void read(const json_node& at, recursion_start& out);
void read(const json_node& at, parameter_equation& out);
void read(const json_node& at, parameter_description& out);
void read(const json_node& at, block_coordinate& out);
void read(const json_node& at, across_levels_description& out);
void read(const json_node& at, block_hyper& out);
void read(const json_node& at, coefficient_block& out);
void read(const json_node& at, recursion_level& out);
void read(const json_node& at, score_driven_recursion& out);
void read(const json_node& at, selection_rule& out);
void read(const json_node& at, start_value& out);
void read(const json_node& at, break_point_fit_settings& out);
void read(const json_node& at, adaptive_quadrature& out);
void read(const json_node& at, engine::interval_request& out);
void read(const json_node& at, optimizers::any_optimizer_choice& out);
void read(const json_node& at, optimizers::smooth_optimizer_choice& out);

void read(const json_node& at, std::pair<int, int>& out) {
  const auto elements = read_elements(at);
  if (elements.size() != 2)
    refuse(at, "expected an array of 2 integers, found " + std::to_string(elements.size()));
  read(elements[0], out.first);
  read(elements[1], out.second);
}

template <class T>
void read(const json_node& at, std::vector<T>& out) {
  const auto elements = read_elements(at);
  out.clear();
  out.reserve(elements.size());
  for (const auto& element : elements) {
    T item{};
    read(element, item);
    out.push_back(std::move(item));
  }
}

template <class T>
void read(const json_node& at, std::map<std::string, T>& out) {
  out.clear();
  for (const auto& [name, node] : read_members(at)) {
    T item{};
    read(node, item);
    out.insert_or_assign(name, std::move(item));
  }
}

template <class T>
void read(const json_node& at, std::map<int, T>& out) {
  out.clear();
  for (const auto& [name, node] : read_members(at)) {
    const int key = read_positive_int_key(at, name);
    T item{};
    read(node, item);
    out.insert_or_assign(key, std::move(item));
  }
}

template <class T>
void take(json_object& object, std::string_view name, T& out) {
  if (const auto node = object.find(name)) read(*node, out);
}

template <class T>
void take(json_object& object, std::string_view name, std::optional<T>& out) {
  if (const auto node = object.find(name)) {
    T value{};
    read(*node, value);
    out = std::move(value);
  }
}

template <class T>
void require(json_object& object, std::string_view name, T& out) {
  read(object.at(name), out);
}

void read_format(json_object& object) {
  const json_node node = object.at("format");
  int version = 0;
  read(node, version);
  if (version > description_format)
    refuse(node, "the format " + std::to_string(version) + " is newer than " + std::to_string(description_format) +
                     ", the newest that this library reads");
  if (version < 1) refuse(node, "the format " + std::to_string(version) + " is below 1");
}

// ---------------------------------------------------------------- laws

void read(const json_node& at, hyper_setting& out) {
  json_object object(at);
  require(object, "state", out.state);
  const auto single = object.find("value");
  const auto many = object.find("values");
  if (single && many) refuse(at, "cannot have both `value` and `values`");
  if (single) {
    double v = 0.0;
    read(*single, v);
    out.values = {v};
  } else if (many) {
    read(*many, out.values);
  }
  if (const auto node = object.find("log_grid")) {
    json_object g(*node);
    log_spaced_values grid{};
    require(g, "from", grid.from);
    require(g, "to", grid.to);
    require(g, "count", grid.count);
    g.finish();
    out.grid = grid;
  }
  if (const auto node = object.find("grid_from_data")) {
    json_object g(*node);
    data_spaced_values grid{};
    require(g, "count", grid.count);
    require(g, "ratio", grid.ratio);
    g.finish();
    out.data_grid = grid;
  }
  take(object, "shared", out.shared_name);
  object.finish();
}

void read(const json_node& at, map_description& out) {
  json_object object(at);
  require(object, "name", out.name);
  take(object, "numbers", out.numbers);
  object.finish();
}

void read(const json_node& at, structure_description& out) {
  json_object object(at);
  require(object, "name", out.name);
  take(object, "order", out.order);
  take(object, "factors", out.factors);
  take(object, "edges", out.edges);
  take(object, "matrix", out.matrix);
  if (const auto node = object.find("correlation")) {
    if (node->value->is_object()) {
      structure_description one{};
      read(*node, one);
      out.correlation = {std::move(one)};
    } else if (node->value->is_array()) {
      read(*node, out.correlation);
    } else {
      refuse(*node, "expected an object or an array");
    }
  }
  object.finish();
}

void read(const json_node& at, coupling_description& out) {
  json_object object(at);
  require(object, "name", out.name);
  require(object, "correlation", out.correlation);
  object.finish();
}

void read(const json_node& at, truncation_bounds& out) {
  json_object object(at);
  take(object, "above", out.above);
  take(object, "from", out.from);
  take(object, "below", out.below);
  take(object, "to", out.to);
  object.finish();
}

void read(const json_node& at, atom_description& out) {
  json_object object(at);
  require(object, "kind", out.kind);
  require(object, "point", out.point);
  object.finish();
}

void read(const json_node& at, component_description& out) {
  json_object object(at);
  require(object, "kind", out.kind);
  require(object, "count", out.count);
  take(object, "by", out.by);
  take(object, "order", out.order);
  take(object, "series", out.series);
  take(object, "initial", out.initial);
  object.finish();
}

void read(const json_node& at, ordinal_options& out) {
  json_object object(at);
  require(object, "type", out.type);
  require(object, "link", out.link);
  take(object, "reverse", out.reverse);
  object.finish();
}

void read(const json_node& at, distrib_description& out) {
  json_object object(at);
  require(object, "name", out.name);
  take(object, "matrix", out.matrix);
  take(object, "parameters", out.parameters);
  take(object, "links", out.links);
  take(object, "structure", out.structure);
  take(object, "reference", out.reference);
  take(object, "margins", out.margins);
  take(object, "coupling", out.coupling);
  take(object, "transformed", out.transformation);
  take(object, "truncated", out.truncation);
  take(object, "atoms", out.atoms);
  take(object, "components", out.components);
  take(object, "ordinal", out.ordinal);
  object.finish();
}

// ---------------------------------------------------------------- terms

void read(const json_node& at, smooth_penalty& out) {
  json_object object(at);
  require(object, "kind", out.kind);
  take(object, "order", out.order);
  take(object, "period", out.period);
  take(object, "harmonics", out.harmonics);
  object.finish();
}

template <class T>
void take_basis_members(json_object& object, T& out) {
  take(object, "basis", out.basis);
  take(object, "dimension", out.dimension);
  take(object, "degree", out.degree);
  take(object, "penalty", out.penalty);
}

template <class T>
void take_period_members(json_object& object, T& out) {
  take(object, "period", out.period);
  take(object, "origin", out.origin);
  take(object, "range", out.range);
}

void read(const json_node& at, smooth_margin& out) {
  json_object object(at);
  take_basis_members(object, out);
  take_period_members(object, out);
  object.finish();
}

void read(const json_node& at, value_range& out) {
  const auto elements = read_elements(at);
  if (elements.size() != 2)
    refuse(at, "expected an array of 2 numbers, found " + std::to_string(elements.size()));
  // null: an end that is not given
  if (!elements[0].value->is_null()) read(elements[0], out.from.emplace());
  if (!elements[1].value->is_null()) read(elements[1], out.to.emplace());
}

void read(const json_node& at, nonlinear_parameter& out) {
  json_object object(at);
  require(object, "name", out.name);
  take(object, "link", out.link);
  take(object, "start", out.start);
  require(object, "terms", out.equation);
  object.finish();
}

void read(const json_node& at, recursion_start& out) {
  json_object object(at);
  require(object, "kind", out.kind);
  take(object, "column", out.column);
  take(object, "terms", out.equation);
  object.finish();
}

void take_break_point_equations(json_object& object, std::string_view name, std::map<int, term_sum>& out) {
  const auto node = object.find(name);
  if (!node) return;
  out.clear();
  for (const auto& [key_text, child] : read_members(*node)) {
    const int key = key_text == "all" ? 0 : read_positive_int_key(*node, key_text);
    term_sum terms{};
    read(child, terms);
    out.insert_or_assign(key, std::move(terms));
  }
}

void read(const json_node& at, model_term& out) {
  static constexpr std::array<std::string_view, 16> term_kinds = {
      "intercept",     "linear",     "offset",          "smooth",         "tensor_smooth",    "random",
      "penalized",     "formula",    "curve",           "value",          "parameter_value",  "block_coordinate",
      "recursion_level", "smooth_of", "score_driven",   "break_point"};
  json_object object(at);
  const json_node kind_node = object.at("kind");
  const std::string kind = read_text(kind_node);
  if (kind == "intercept") {
    out.content = intercept_content{};
  } else if (kind == "linear") {
    linear_content c{};
    require(object, "columns", c.columns);
    take(object, "coding", c.options.coding);
    out.content = std::move(c);
  } else if (kind == "offset") {
    offset_content c{};
    require(object, "column", c.column);
    out.content = std::move(c);
  } else if (kind == "smooth") {
    smooth_content c{};
    require(object, "column", c.column);
    take_basis_members(object, c.options);
    take_period_members(object, c.options);
    take(object, "by", c.options.by);
    take(object, "common_to_levels", c.options.common_to_levels);
    take(object, "hyper", c.options.hyper);
    take(object, "shared_curve", c.options.shared_curve);
    out.content = std::move(c);
  } else if (kind == "tensor_smooth") {
    tensor_smooth_content c{};
    require(object, "columns", c.columns);
    take(object, "margins", c.options.margins);
    take(object, "common_to_margins", c.options.common_to_margins);
    take(object, "by", c.options.by);
    take(object, "common_to_levels", c.options.common_to_levels);
    take(object, "hyper", c.options.hyper);
    out.content = std::move(c);
  } else if (kind == "random") {
    random_content c{};
    require(object, "grouping", c.grouping);
    require(object, "columns", c.columns);
    take(object, "structure", c.options.structure);
    take(object, "law", c.options.law);
    take(object, "hyper", c.options.hyper);
    out.content = std::move(c);
  } else if (kind == "penalized") {
    penalized_content c{};
    require(object, "columns", c.columns);
    require(object, "law", c.law);
    take(object, "groups", c.options.groups);
    take(object, "weights", c.options.weights);
    take(object, "difference_order", c.options.difference_order);
    take(object, "centered", c.options.centered);
    take(object, "joined", c.joined_name);
    out.content = std::move(c);
  } else if (kind == "formula") {
    formula_content c{};
    require(object, "text", c.text);
    take(object, "parameters", c.parameters);
    out.content = std::move(c);
  } else if (kind == "curve") {
    curve_content c{};
    require(object, "name", c.name);
    require(object, "columns", c.columns);
    take(object, "parameters", c.parameters);
    out.content = std::move(c);
  } else if (kind == "value") {
    value_content c{};
    require(object, "value", c.value);
    out.content = std::move(c);
  } else if (kind == "parameter_value") {
    parameter_value_content c{};
    require(object, "parameter", c.parameter);
    take(object, "component", c.component);
    out.content = std::move(c);
  } else if (kind == "block_coordinate") {
    block_coordinate_content c{};
    require(object, "block", c.block);
    require(object, "coordinate", c.coordinate);
    take(object, "copy", c.copy);
    take(object, "at", c.index_column);
    take(object, "multipliers", c.multipliers);
    take(object, "subtracted", c.subtracted);
    out.content = std::move(c);
  } else if (kind == "recursion_level") {
    recursion_level_content c{};
    require(object, "recursion", c.recursion);
    require(object, "level", c.level);
    out.content = std::move(c);
  } else if (kind == "smooth_of") {
    smooth_of_content c{};
    require(object, "argument", c.argument);
    take_basis_members(object, c.options);
    take(object, "range", c.options.range);
    take(object, "by", c.options.by);
    take(object, "hyper", c.options.hyper);
    out.content = std::move(c);
  } else if (kind == "score_driven") {
    score_driven_content c{};
    take(object, "order", c.options.order);
    take(object, "series", c.options.series);
    take(object, "score_lags", c.options.score_lags);
    take(object, "state_lags", c.options.state_lags);
    take(object, "scaling", c.options.scaling);
    take(object, "zero_score_if_missing", c.options.zero_score_if_missing);
    take(object, "start", c.options.start);
    take(object, "coefficients", c.coefficients);
    out.content = std::move(c);
  } else if (kind == "break_point") {
    break_point_content c{};
    require(object, "column", c.column);
    require(object, "change", c.options.kind);
    require(object, "count", c.options.count);
    take_break_point_equations(object, "positions", c.positions);
    take_break_point_equations(object, "changes", c.changes);
    take_break_point_equations(object, "jumps", c.jumps);
    out.content = std::move(c);
  } else {
    std::string list;
    for (std::size_t i = 0; i < term_kinds.size(); ++i)
      list += (i ? ", " : "") + detail_names::quoted(term_kinds[i]);
    refuse(kind_node, "unknown kind " + detail_names::quoted(kind), "The kinds are " + list);
  }
  take(object, "identifier", out.identifier);
  take(object, "role", out.assigned_role);
  take(object, "coefficient_roles", out.coefficient_roles);
  take(object, "hold", out.held_values);
  take(object, "coefficient_holds", out.held_coefficients);
  take(object, "shared_coefficients", out.shared_coefficients);
  object.finish();
}

void read(const json_node& at, term_sum& out) { read(at, out.terms); }

// ---------------------------------------------------------------- the model

void read(const json_node& at, parameter_equation& out) {
  json_object object(at);
  take(object, "link", out.link);
  take(object, "terms", out.terms);
  object.finish();
}

void read(const json_node& at, parameter_description& out) {
  json_object object(at);
  take(object, "link", out.equation.link);
  take(object, "per_component", out.per_component);
  take(object, "terms", out.equation.terms);
  take(object, "components", out.components);
  object.finish();
}

void read(const json_node& at, block_coordinate& out) {
  json_object object(at);
  require(object, "name", out.name);
  take(object, "law", out.law);
  object.finish();
}

void read(const json_node& at, across_levels_description& out) {
  json_object object(at);
  require(object, "structure", out.structure);
  take(object, "order", out.order);
  object.finish();
}

void read(const json_node& at, block_hyper& out) {
  if (at.value->is_object() && at.value->as_object().contains("terms")) {
    json_object object(at);
    term_sum terms{};
    require(object, "terms", terms);
    object.finish();
    out = std::move(terms);
  } else {
    hyper_setting setting{};
    read(at, setting);
    out = std::move(setting);
  }
}

void read(const json_node& at, coefficient_block& out) {
  json_object object(at);
  take(object, "by", out.by);
  take(object, "size", out.size);
  take(object, "copies", out.copies);
  take(object, "coordinates", out.coordinates);
  take(object, "law", out.law);
  take(object, "coupling", out.coupling);
  take(object, "across_levels", out.across_levels);
  take(object, "hyper", out.hyper);
  take(object, "coefficient_holds", out.held_coefficients);
  take(object, "role", out.assigned_role);
  object.finish();
}

void read(const json_node& at, recursion_level& out) {
  json_object object(at);
  take(object, "score_of", out.score_of);
  take(object, "level_of", out.level_of);
  take(object, "inside", out.inside);
  take(object, "coefficients", out.coefficients);
  take(object, "start", out.start);
  object.finish();
}

void read(const json_node& at, score_driven_recursion& out) {
  json_object object(at);
  take(object, "order", out.order);
  take(object, "series", out.series);
  take(object, "scaling", out.scaling);
  take(object, "zero_score_if_missing", out.zero_score_if_missing);
  take(object, "start", out.start);
  take(object, "levels", out.levels);
  object.finish();
}

// the members of a response, without its law
void take_response(json_object& object, response_description& resp) {
  take(object, "kind", resp.kind);
  switch (resp.kind) {
    case response_kind::columns:
      require(object, "columns", resp.columns);
      break;
    case response_kind::interval:
      if (const auto cols = object.find("columns")) {
        read(*cols, resp.columns);
      } else {
        std::string lower, upper;
        require(object, "lower", lower);
        require(object, "upper", upper);
        resp.columns = {std::move(lower), std::move(upper)};
      }
      break;
    case response_kind::right_censored:
    case response_kind::left_censored:
      if (const auto cols = object.find("columns")) {
        read(*cols, resp.columns);
      } else {
        std::string time, event;
        require(object, "time", time);
        require(object, "event", event);
        resp.columns = {std::move(time), std::move(event)};
      }
      break;
    case response_kind::box_cox:
    case response_kind::yeo_johnson:
      if (const auto cols = object.find("columns")) {
        read(*cols, resp.columns);
      } else {
        std::string column;
        require(object, "column", column);
        resp.columns = {std::move(column)};
      }
      break;
    case response_kind::joint: {
      std::vector<response_description> responses;
      require(object, "responses", responses);
      resp = joint_response(std::move(responses));
      break;
    }
  }
  take(object, "entry", resp.entry_column);
  take(object, "exit", resp.exit_column);
  take(object, "fields", resp.fields);
}

void read(const json_node& at, response_description& out) {
  json_object object(at);
  out = {};
  take_response(object, out);
  object.finish();
}

void read_response(const json_node& at, model_content& out) {
  json_object object(at);
  bool has_other = false;
  for (const auto& entry : at.value->as_object()) {
    if (entry.key() != "distrib") {
      has_other = true;
      break;
    }
  }
  if (!has_other) {
    take(object, "distrib", out.distrib);
    object.finish();
    return;
  }
  response_description resp{};
  take_response(object, resp);
  take(object, "distrib", out.distrib);
  object.finish();
  out.response = std::move(resp);
}

void read(const json_node& at, model_content& out) {
  json_object object(at);
  read_format(object);
  if (const auto node = object.find("response")) read_response(*node, out);
  take(object, "parameters", out.parameters);
  take(object, "component_weight", out.component_weight);
  if (const auto node = object.find("transitions")) {
    for (const auto& element : read_elements(*node)) {
      json_object t(element);
      int from = 0;
      int to = 0;
      term_sum terms{};
      require(t, "from", from);
      require(t, "to", to);
      require(t, "terms", terms);
      t.finish();
      if (!out.transitions.emplace(std::pair{from, to}, std::move(terms)).second)
        refuse(element, "duplicate transition from " + std::to_string(from) + " to " + std::to_string(to));
    }
  }
  take(object, "weights", out.weights);
  take(object, "values", out.values);
  take(object, "blocks", out.blocks);
  take(object, "recursions", out.recursions);
  object.finish();
}

// ---------------------------------------------------------------- the options of a fit

void read(const json_node& at, selection_rule& out) {
  json_object object(at);
  require(object, "kind", out.kind);
  take(object, "folds", out.folds);
  take(object, "criterion", out.criterion);
  take(object, "by", out.by);
  take(object, "one_standard_error", out.one_standard_error);
  take(object, "observations", out.observations);
  object.finish();
}

void read(const json_node& at, start_value& out) {
  json_object object(at);
  require(object, "parameter", out.parameter);
  require(object, "term", out.term);
  require(object, "label", out.label);
  require(object, "value", out.value);
  object.finish();
}

void read(const json_node& at, engine::interval_request& out) {
  json_object object(at);
  std::string statistic = std::holds_alternative<engine::wald_statistic>(out.statistic) ? "wald" : "lrt";
  take(object, "statistic", statistic);
  if (statistic == "wald") {
    engine::wald_statistic wald;
    std::string covariance, reference = "chi_squared";
    take(object, "covariance", covariance);
    take(object, "reference", reference);
    if (covariance == "with_criterion_uncertainty") wald.covariance = engine::covariance_kind::with_criterion_uncertainty;
    else if (covariance == "conditional") wald.covariance = engine::covariance_kind::conditional;
    else if (!covariance.empty()) refuse(at, "unknown covariance \"" + covariance + "\"");
    if (reference == "satterthwaite") wald.reference = engine::wald_reference::satterthwaite;
    else if (reference != "chi_squared") refuse(at, "unknown reference \"" + reference + "\"");
    out.statistic = wald;
  } else if (statistic == "lrt") {
    out.statistic = engine::lrt_statistic{};
  } else if (statistic == "score") {
    out.statistic = engine::score_statistic{};
  } else if (statistic == "gradient") {
    out.statistic = engine::gradient_statistic{};
  } else {
    refuse(at, "unknown statistic \"" + statistic + "\"", "The statistics are \"wald\", \"lrt\", \"score\" and \"gradient\"");
  }
  take(object, "level", out.level);
  take(object, "iteration_budget", out.iteration_budget);
  object.finish();
}

// The settings of the alternative of `out` that has the name in `kind`.
template <class... Settings>
void read_optimizer(const json_node& at, std::variant<Settings...>& out) {
  json_object object(at);
  std::string kind;
  require(object, "kind", kind);
  const auto read_as = [&]<class One>(std::type_identity<One>) {
    if (kind != One::name) return false;
    One settings;
    detail_optimizers::each_setting(settings, [&](const char* name, auto& value, detail_optimizers::setting_range) {
      take(object, name, value);
    });
    out = settings;
    return true;
  };
  if (!(read_as(std::type_identity<Settings>{}) || ...)) {
    const std::vector<std::string> names{std::string(Settings::name)...};
    refuse(at, "unknown optimizer " + detail_names::quoted(kind), "The optimizers are " + detail_names::listed_names(names, kind));
  }
  object.finish();
}
void read(const json_node& at, optimizers::any_optimizer_choice& out) { read_optimizer(at, out); }
void read(const json_node& at, optimizers::smooth_optimizer_choice& out) { read_optimizer(at, out); }

void read(const json_node& at, adaptive_quadrature& out) {
  json_object object(at);
  take(object, "points", out.points);
  object.finish();
}

void read(const json_node& at, break_point_fit_settings& out) {
  json_object object(at);
  take(object, "points", out.points);
  take(object, "max_points", out.max_points);
  take(object, "tolerance", out.tolerance);
  take(object, "places", out.places);
  take(object, "intervals", out.intervals);
  take(object, "refine_standard_errors", out.refine_standard_errors);
  take(object, "interval", out.interval);
  object.finish();
}

void read(const json_node& at, fit_options& out) {
  json_object object(at);
  read_format(object);
  take(object, "method", out.method);
  take(object, "determinant_information", out.determinant_information);
  take(object, "inner_curvature", out.inner_curvature);
  take(object, "kink_correction", out.kink_correction);
  take(object, "kink_integral", out.kink_integral);
  take(object, "kink_orthant_limit", out.kink_orthant_limit);
  take(object, "integral", out.integral);
  take(object, "inner_optimizer", out.inner_optimizer);
  take(object, "outer_optimizer", out.outer_optimizer);
  take(object, "inner_tolerance", out.inner_tolerance);
  take(object, "outer_tolerance", out.outer_tolerance);
  take(object, "iteration_budget", out.iteration_budget);
  take(object, "starts", out.starts);
  take(object, "restarts", out.restarts);
  take(object, "break_points", out.break_points);
  take(object, "least_distinct_values_per_segment", out.least_distinct_values_per_segment);
  take(object, "selection", out.selection);
  take(object, "missing", out.missing);
  take(object, "memory_limit", out.memory_limit);
  take(object, "seed", out.seed);
  take(object, "threads", out.threads);
  take(object, "device", out.device);
  object.finish();
}

}  // namespace

model_description description_from_text(std::string_view text) {
  const boost::json::value root = detail_json::parse_json(text);
  model_description model;
  read(detail_json::json_node{&root, {}}, model.content());
  return model;
}

fit_options fit_options_from_text(std::string_view text) {
  if (text.empty()) return {};
  const boost::json::value root = detail_json::parse_json(text);
  fit_options options;
  read(detail_json::json_node{&root, {}}, options);
  return options;
}

namespace detail_parts {
template <class T>
T part_from_text(std::string_view text) {
  const boost::json::value root = detail_json::parse_json(text);
  T part{};
  read(detail_json::json_node{&root, {}}, part);
  return part;
}
engine::interval_request interval_request_from(const detail_json::json_node& at, engine::interval_request otherwise) {
  read(at, otherwise);
  return otherwise;
}
#define LAPLACE_PART(T) template T part_from_text<T>(std::string_view);
LAPLACE_DESCRIPTION_PARTS(LAPLACE_PART)
#undef LAPLACE_PART
}  // namespace detail_parts

}  // namespace laplace::model
