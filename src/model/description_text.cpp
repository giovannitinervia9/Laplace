// The canonical text of a model description and of the options of a fit (laplace/model/description.hpp): JSON written
// by hand, two spaces per level and one member per line. A member is written only when it is not at its default, always in
// the same order, so that equal descriptions give the same bytes.
#include <laplace/model/description.hpp>

#include "description_names.hpp"
#include "description_parts.hpp"
#include "optimizer_settings.hpp"

#include <charconv>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>

namespace laplace::model {
namespace {

// Writes values in sequence and keeps the depth and whether a comma is due.
class json_writer {
 public:
  void begin(char bracket) {
    out_ += bracket;
    ++depth_;
    empty_ = true;
  }
  void end(char bracket) {
    --depth_;
    if (!empty_) new_line();
    out_ += bracket;
    empty_ = false;
  }
  // before each element of an array and each member of an object
  void next() {
    if (!empty_) out_ += ',';
    new_line();
    empty_ = false;
  }
  void key(std::string_view name) {
    next();
    string(name);
    out_ += ": ";
  }
  void raw(std::string_view text) { out_ += text; }
  void string(std::string_view s) {
    static constexpr char hex[] = "0123456789abcdef";
    out_ += '"';
    for (const char ch : s) {
      const auto b = static_cast<unsigned char>(ch);
      switch (ch) {
        case '"': out_ += "\\\""; break;
        case '\\': out_ += "\\\\"; break;
        case '\n': out_ += "\\n"; break;
        case '\r': out_ += "\\r"; break;
        case '\t': out_ += "\\t"; break;
        case '\b': out_ += "\\b"; break;
        case '\f': out_ += "\\f"; break;
        default:
          if (b < 0x20) {
            out_ += "\\u00";
            out_ += hex[b >> 4];
            out_ += hex[b & 15];
          } else {
            out_ += ch;
          }
      }
    }
    out_ += '"';
  }
  std::string take() { return std::move(out_); }

 private:
  void new_line() {
    out_ += '\n';
    out_.append(static_cast<std::size_t>(2 * depth_), ' ');
  }
  std::string out_;
  int depth_ = 0;
  bool empty_ = true;
};

// ---------------------------------------------------------------- numbers, strings, enumerators

template <std::integral T>
  requires(!std::same_as<T, bool>)
void write(json_writer& w, T v) {
  w.raw(std::to_string(v));
}
void write(json_writer& w, bool v) { w.raw(v ? "true" : "false"); }
void write(json_writer& w, const std::string& s) { w.string(s); }
void write(json_writer& w, double v) {
  if (std::isnan(v))
    throw model_error(model_error_code::invalid_number, {}, "description_text: a number is not a number (NaN)");
  if (std::isinf(v)) return w.string(v > 0 ? "inf" : "-inf");
  if (v == 0.0) return w.raw("0");  // 0 and -0 are equal and must have the same text
  char buffer[32];
  const auto r = std::to_chars(buffer, buffer + sizeof buffer, v);
  w.raw(std::string_view(buffer, static_cast<std::size_t>(r.ptr - buffer)));
}

template <class E>
  requires std::is_enum_v<E>
void write(json_writer& w, E v) {
  for (const auto& [value, name] : detail_description_names::names_of(v))
    if (value == v) return w.string(name);
  throw std::logic_error("description_text: unknown enumerator");
}

// ---------------------------------------------------------------- declarations: the types contain each other

void write(json_writer& w, const hyper_setting& v);
void write(json_writer& w, const map_description& v);
void write(json_writer& w, const structure_description& v);
void write(json_writer& w, const coupling_description& v);
void write(json_writer& w, const truncation_bounds& v);
void write(json_writer& w, const atom_description& v);
void write(json_writer& w, const component_description& v);
void write(json_writer& w, const ordinal_options& v);
void write(json_writer& w, const distrib_description& v);
void write(json_writer& w, const term_sum& v);  // the array of its terms
void write(json_writer& w, const model_term& v);
void write(json_writer& w, const smooth_penalty& v);
void write(json_writer& w, const smooth_margin& v);
void write(json_writer& w, const value_range& v);
void write(json_writer& w, const nonlinear_parameter& v);
void write(json_writer& w, const recursion_start& v);
void write(json_writer& w, const parameter_equation& v);
void write(json_writer& w, const parameter_description& v);
void write(json_writer& w, const block_coordinate& v);
void write(json_writer& w, const across_levels_description& v);
void write(json_writer& w, const block_hyper& v);
void write(json_writer& w, const coefficient_block& v);
void write(json_writer& w, const recursion_level& v);
void write(json_writer& w, const score_driven_recursion& v);
void write(json_writer& w, const break_point_fit_settings& v);
void write(json_writer& w, const adaptive_quadrature& v);
void write(json_writer& w, const selection_rule& v);
void write(json_writer& w, const start_value& v);
void write(json_writer& w, const std::pair<int, int>& v) {
  w.begin('[');
  w.next();
  write(w, v.first);
  w.next();
  write(w, v.second);
  w.end(']');
}

const std::string& key_text(const std::string& key) { return key; }
std::string key_text(int key) { return std::to_string(key); }

template <class T>
void write(json_writer& w, const std::vector<T>& v) {
  w.begin('[');
  for (const T& x : v) {
    w.next();
    write(w, x);
  }
  w.end(']');
}
template <class K, class T>
void write(json_writer& w, const std::map<K, T>& v) {
  w.begin('{');
  for (const auto& [name, x] : v) {
    w.key(key_text(name));
    write(w, x);
  }
  w.end('}');
}

// a member that is always written, and one that is written when it is set or not empty
template <class T>
void member(json_writer& w, std::string_view key, const T& v) {
  w.key(key);
  write(w, v);
}
template <class T>
void optional_member(json_writer& w, std::string_view key, const std::optional<T>& v) {
  if (v) member(w, key, *v);
}
template <class T>
  requires requires(const T& v) { v.empty(); }
void optional_member(json_writer& w, std::string_view key, const T& v) {
  if (!v.empty()) member(w, key, v);
}
void optional_member(json_writer& w, std::string_view key, const term_sum& v) {
  if (!v.terms.empty()) member(w, key, v);
}

// ---------------------------------------------------------------- laws

void write(json_writer& w, const hyper_setting& v) {
  w.begin('{');
  member(w, "state", v.state);
  if (v.state == hyper_state::hold && v.values.size() == 1) {
    member(w, "value", v.values[0]);
  } else {
    optional_member(w, "values", v.values);
  }
  if (v.grid) {
    w.key("log_grid");
    w.begin('{');
    member(w, "from", v.grid->from);
    member(w, "to", v.grid->to);
    member(w, "count", v.grid->count);
    w.end('}');
  }
  if (v.data_grid) {
    w.key("grid_from_data");
    w.begin('{');
    member(w, "count", v.data_grid->count);
    member(w, "ratio", v.data_grid->ratio);
    w.end('}');
  }
  optional_member(w, "shared", v.shared_name);
  w.end('}');
}
void write(json_writer& w, const map_description& v) {
  w.begin('{');
  member(w, "name", v.name);
  optional_member(w, "numbers", v.numbers);
  w.end('}');
}
void write(json_writer& w, const structure_description& v) {
  w.begin('{');
  member(w, "name", v.name);
  if (v.order != 0) member(w, "order", v.order);
  if (v.factors != 0) member(w, "factors", v.factors);
  optional_member(w, "edges", v.edges);
  optional_member(w, "matrix", v.matrix);
  if (v.correlation.size() == 1) {
    member(w, "correlation", v.correlation[0]);
  } else {
    optional_member(w, "correlation", v.correlation);
  }
  w.end('}');
}
void write(json_writer& w, const coupling_description& v) {
  w.begin('{');
  member(w, "name", v.name);
  member(w, "correlation", v.correlation);
  w.end('}');
}
void write(json_writer& w, const truncation_bounds& v) {
  w.begin('{');
  optional_member(w, "above", v.above);
  optional_member(w, "from", v.from);
  optional_member(w, "below", v.below);
  optional_member(w, "to", v.to);
  w.end('}');
}
void write(json_writer& w, const atom_description& v) {
  w.begin('{');
  member(w, "kind", v.kind);
  member(w, "point", v.point);
  w.end('}');
}
void write(json_writer& w, const component_description& v) {
  w.begin('{');
  member(w, "kind", v.kind);
  member(w, "count", v.count);
  optional_member(w, "by", v.by);
  optional_member(w, "order", v.order);
  optional_member(w, "series", v.series);
  if (v.initial != chain_initial_law::uniform) member(w, "initial", v.initial);
  w.end('}');
}
void write(json_writer& w, const ordinal_options& v) {
  w.begin('{');
  member(w, "type", v.type);
  member(w, "link", v.link);
  if (v.reverse) member(w, "reverse", true);
  w.end('}');
}
void write(json_writer& w, const distrib_description& v) {
  w.begin('{');
  member(w, "name", v.name);
  optional_member(w, "matrix", v.matrix);
  optional_member(w, "reference", v.reference);
  optional_member(w, "ordinal", v.ordinal);
  optional_member(w, "parameters", v.parameters);
  optional_member(w, "links", v.links);
  optional_member(w, "structure", v.structure);
  optional_member(w, "margins", v.margins);
  optional_member(w, "coupling", v.coupling);
  optional_member(w, "transformed", v.transformation);
  optional_member(w, "truncated", v.truncation);
  optional_member(w, "atoms", v.atoms);
  optional_member(w, "components", v.components);
  w.end('}');
}

// ---------------------------------------------------------------- terms

void write(json_writer& w, const smooth_penalty& v) {
  w.begin('{');
  member(w, "kind", v.kind);
  if (v.order != 0) member(w, "order", v.order);
  if (v.period != 0.0) member(w, "period", v.period);
  if (v.harmonics != 0) member(w, "harmonics", v.harmonics);
  w.end('}');
}
// the members common to a smooth, a margin and a smooth of a value
template <class T>
void basis_members(json_writer& w, const T& v) {
  optional_member(w, "basis", v.basis);
  optional_member(w, "dimension", v.dimension);
  optional_member(w, "degree", v.degree);
  optional_member(w, "penalty", v.penalty);
}
// the members common to a smooth and a margin
template <class T>
void period_members(json_writer& w, const T& v) {
  optional_member(w, "period", v.period);
  optional_member(w, "origin", v.origin);
  optional_member(w, "range", v.range);
}
void write(json_writer& w, const smooth_margin& v) {
  w.begin('{');
  basis_members(w, v);
  period_members(w, v);
  w.end('}');
}
void write(json_writer& w, const value_range& v) {
  w.begin('[');
  for (const std::optional<double>& end : {v.from, v.to}) {
    w.next();
    if (end) write(w, *end);
    else w.raw("null");
  }
  w.end(']');
}
void write(json_writer& w, const nonlinear_parameter& v) {
  w.begin('{');
  member(w, "name", v.name);
  optional_member(w, "link", v.link);
  optional_member(w, "start", v.start);
  member(w, "terms", v.equation);
  w.end('}');
}
void write(json_writer& w, const recursion_start& v) {
  w.begin('{');
  member(w, "kind", v.kind);
  optional_member(w, "column", v.column);
  optional_member(w, "terms", v.equation);
  w.end('}');
}

// the kind of a term and its own members
struct content_writer {
  json_writer& w;
  void kind(const char* name) const {
    w.key("kind");
    w.string(name);
  }
  void operator()(const intercept_content&) const { kind("intercept"); }
  void operator()(const linear_content& c) const {
    kind("linear");
    member(w, "columns", c.columns);
    optional_member(w, "coding", c.options.coding);
  }
  void operator()(const offset_content& c) const {
    kind("offset");
    member(w, "column", c.column);
  }
  void operator()(const smooth_content& c) const {
    kind("smooth");
    member(w, "column", c.column);
    basis_members(w, c.options);
    period_members(w, c.options);
    optional_member(w, "by", c.options.by);
    if (c.options.common_to_levels) member(w, "common_to_levels", true);
    optional_member(w, "hyper", c.options.hyper);
    optional_member(w, "shared_curve", c.options.shared_curve);
  }
  void operator()(const tensor_smooth_content& c) const {
    kind("tensor_smooth");
    member(w, "columns", c.columns);
    optional_member(w, "margins", c.options.margins);
    if (c.options.common_to_margins) member(w, "common_to_margins", true);
    optional_member(w, "by", c.options.by);
    if (c.options.common_to_levels) member(w, "common_to_levels", true);
    optional_member(w, "hyper", c.options.hyper);
  }
  void operator()(const random_content& c) const {
    kind("random");
    member(w, "grouping", c.grouping);
    member(w, "columns", c.columns);
    optional_member(w, "structure", c.options.structure);
    optional_member(w, "law", c.options.law);
    optional_member(w, "hyper", c.options.hyper);
  }
  void operator()(const penalized_content& c) const {
    kind("penalized");
    member(w, "columns", c.columns);
    member(w, "law", c.law);
    optional_member(w, "groups", c.options.groups);
    optional_member(w, "weights", c.options.weights);
    optional_member(w, "difference_order", c.options.difference_order);
    if (c.options.centered) member(w, "centered", true);
    optional_member(w, "joined", c.joined_name);
  }
  void operator()(const formula_content& c) const {
    kind("formula");
    member(w, "text", c.text);
    optional_member(w, "parameters", c.parameters);
  }
  void operator()(const curve_content& c) const {
    kind("curve");
    member(w, "name", c.name);
    member(w, "columns", c.columns);
    optional_member(w, "parameters", c.parameters);
  }
  void operator()(const value_content& c) const {
    kind("value");
    member(w, "value", c.value);
  }
  void operator()(const parameter_value_content& c) const {
    kind("parameter_value");
    member(w, "parameter", c.parameter);
    if (c.component != 0) member(w, "component", c.component);
  }
  void operator()(const block_coordinate_content& c) const {
    kind("block_coordinate");
    member(w, "block", c.block);
    member(w, "coordinate", c.coordinate);
    if (c.copy != 0) member(w, "copy", c.copy);
    optional_member(w, "at", c.index_column);
    optional_member(w, "multipliers", c.multipliers);
    if (c.subtracted) member(w, "subtracted", true);
  }
  void operator()(const recursion_level_content& c) const {
    kind("recursion_level");
    member(w, "recursion", c.recursion);
    member(w, "level", c.level);
  }
  void operator()(const smooth_of_content& c) const {
    kind("smooth_of");
    member(w, "argument", c.argument);
    basis_members(w, c.options);
    optional_member(w, "range", c.options.range);
    optional_member(w, "by", c.options.by);
    optional_member(w, "hyper", c.options.hyper);
  }
  void operator()(const score_driven_content& c) const {
    kind("score_driven");
    optional_member(w, "order", c.options.order);
    optional_member(w, "series", c.options.series);
    optional_member(w, "score_lags", c.options.score_lags);
    optional_member(w, "state_lags", c.options.state_lags);
    optional_member(w, "scaling", c.options.scaling);
    if (c.options.zero_score_if_missing) member(w, "zero_score_if_missing", true);
    optional_member(w, "start", c.options.start);
    optional_member(w, "coefficients", c.coefficients);
  }
  void operator()(const break_point_content& c) const {
    kind("break_point");
    member(w, "column", c.column);
    member(w, "change", c.options.kind);
    member(w, "count", c.options.count);
    equations("positions", c.positions);
    equations("changes", c.changes);
    equations("jumps", c.jumps);
  }
  // equations by break-point, 0 standing for every one
  void equations(const char* key, const std::map<int, term_sum>& v) const {
    if (v.empty()) return;
    w.key(key);
    w.begin('{');
    for (const auto& [k, terms] : v) member(w, k == 0 ? "all" : std::to_string(k), terms);
    w.end('}');
  }
};

void write(json_writer& w, const model_term& v) {
  w.begin('{');
  std::visit(content_writer{w}, v.content);
  optional_member(w, "identifier", v.identifier);
  optional_member(w, "role", v.assigned_role);
  optional_member(w, "coefficient_roles", v.coefficient_roles);
  optional_member(w, "hold", v.held_values);
  optional_member(w, "coefficient_holds", v.held_coefficients);
  optional_member(w, "shared_coefficients", v.shared_coefficients);
  w.end('}');
}
void write(json_writer& w, const term_sum& v) { write(w, v.terms); }

// ---------------------------------------------------------------- the model

void equation_members(json_writer& w, const parameter_equation& v, bool per_component) {
  optional_member(w, "link", v.link);
  if (per_component) member(w, "per_component", true);
  optional_member(w, "terms", v.terms);
}
void write(json_writer& w, const parameter_equation& v) {
  w.begin('{');
  equation_members(w, v, false);
  w.end('}');
}
void write(json_writer& w, const parameter_description& v) {
  w.begin('{');
  equation_members(w, v.equation, v.per_component);
  optional_member(w, "components", v.components);
  w.end('}');
}
void write(json_writer& w, const block_coordinate& v) {
  w.begin('{');
  member(w, "name", v.name);
  optional_member(w, "law", v.law);
  w.end('}');
}
void write(json_writer& w, const across_levels_description& v) {
  w.begin('{');
  member(w, "structure", v.structure);
  optional_member(w, "order", v.order);
  w.end('}');
}
void write(json_writer& w, const block_hyper& v) {
  if (const auto* setting = std::get_if<hyper_setting>(&v)) return write(w, *setting);
  w.begin('{');
  member(w, "terms", std::get<term_sum>(v));
  w.end('}');
}
void write(json_writer& w, const coefficient_block& v) {
  w.begin('{');
  optional_member(w, "by", v.by);
  if (v.size != 0) member(w, "size", v.size);
  if (v.copies != 1) member(w, "copies", v.copies);
  optional_member(w, "coordinates", v.coordinates);
  optional_member(w, "law", v.law);
  optional_member(w, "coupling", v.coupling);
  optional_member(w, "across_levels", v.across_levels);
  optional_member(w, "hyper", v.hyper);
  optional_member(w, "coefficient_holds", v.held_coefficients);
  optional_member(w, "role", v.assigned_role);
  w.end('}');
}
void write(json_writer& w, const recursion_level& v) {
  w.begin('{');
  optional_member(w, "score_of", v.score_of);
  optional_member(w, "level_of", v.level_of);
  optional_member(w, "inside", v.inside);
  optional_member(w, "coefficients", v.coefficients);
  optional_member(w, "start", v.start);
  w.end('}');
}
void write(json_writer& w, const score_driven_recursion& v) {
  w.begin('{');
  optional_member(w, "order", v.order);
  optional_member(w, "series", v.series);
  optional_member(w, "scaling", v.scaling);
  if (v.zero_score_if_missing) member(w, "zero_score_if_missing", true);
  optional_member(w, "start", v.start);
  optional_member(w, "levels", v.levels);
  w.end('}');
}

void response_members(json_writer& w, const response_description& v);

void write(json_writer& w, const response_description& v) {
  w.begin('{');
  response_members(w, v);
  w.end('}');
}

// the keys of the columns of a response, by kind
void response_members(json_writer& w, const response_description& v) {
  static constexpr const char* interval_keys[] = {"lower", "upper"};
  static constexpr const char* censored_keys[] = {"time", "event"};
  static constexpr const char* transform_keys[] = {"column"};
  const char* const* keys = nullptr;
  std::size_t n = 0;
  switch (v.kind) {
    case response_kind::columns:
    case response_kind::joint: break;
    case response_kind::interval: keys = interval_keys, n = 2; break;
    case response_kind::right_censored:
    case response_kind::left_censored: keys = censored_keys, n = 2; break;
    case response_kind::box_cox:
    case response_kind::yeo_johnson: keys = transform_keys, n = 1; break;
  }
  if (v.kind != response_kind::columns) member(w, "kind", v.kind);
  if (v.kind == response_kind::joint) {
    member(w, "responses", v.responses);
  } else if (keys != nullptr && v.columns.size() == n) {
    for (std::size_t i = 0; i < n; ++i) member(w, keys[i], v.columns[i]);
  } else {
    member(w, "columns", v.columns);
  }
  optional_member(w, "entry", v.entry_column);
  optional_member(w, "exit", v.exit_column);
  optional_member(w, "fields", v.fields);
}

void write(json_writer& w, const model_content& v) {
  w.begin('{');
  member(w, "format", description_format);
  if (v.response || v.distrib) {
    w.key("response");
    w.begin('{');
    if (v.response) response_members(w, *v.response);
    optional_member(w, "distrib", v.distrib);
    w.end('}');
  }
  optional_member(w, "parameters", v.parameters);
  if (v.component_weight != parameter_description{}) member(w, "component_weight", v.component_weight);
  if (!v.transitions.empty()) {
    w.key("transitions");
    w.begin('[');
    for (const auto& [states, terms] : v.transitions) {
      w.next();
      w.begin('{');
      member(w, "from", states.first);
      member(w, "to", states.second);
      member(w, "terms", terms);
      w.end('}');
    }
    w.end(']');
  }
  optional_member(w, "weights", v.weights);
  optional_member(w, "values", v.values);
  optional_member(w, "blocks", v.blocks);
  optional_member(w, "recursions", v.recursions);
  w.end('}');
}

// ---------------------------------------------------------------- the options of a fit

void write(json_writer& w, const adaptive_quadrature& v) {
  w.begin('{');
  optional_member(w, "points", v.points);
  w.end('}');
}

void write(json_writer& w, const break_point_fit_settings& v) {
  const break_point_fit_settings def;
  w.begin('{');
  if (v.points != def.points) member(w, "points", v.points);
  if (v.max_points != def.max_points) member(w, "max_points", v.max_points);
  if (v.tolerance != def.tolerance) member(w, "tolerance", v.tolerance);
  if (v.places != def.places) member(w, "places", v.places);
  if (v.intervals != def.intervals) member(w, "intervals", v.intervals);
  if (v.refine_standard_errors != def.refine_standard_errors) member(w, "refine_standard_errors", v.refine_standard_errors);
  break_point_fit_settings only_interval;
  only_interval.interval = v.interval;
  if (only_interval != def) {
    w.key("interval");
    w.begin('{');
    const std::string stat = std::holds_alternative<engine::wald_statistic>(v.interval.statistic)      ? "wald"
                             : std::holds_alternative<engine::lrt_statistic>(v.interval.statistic)     ? "lrt"
                             : std::holds_alternative<engine::score_statistic>(v.interval.statistic)   ? "score"
                                                                                                       : "gradient";
    member(w, "statistic", stat);
    if (const auto* wald = std::get_if<engine::wald_statistic>(&v.interval.statistic)) {
      if (wald->covariance)
        member(w, "covariance", std::string(*wald->covariance == engine::covariance_kind::conditional ? "conditional"
                                                                                                      : "with_criterion_uncertainty"));
      if (wald->reference == engine::wald_reference::satterthwaite)
        member(w, "reference", std::string("satterthwaite"));
    }
    if (v.interval.level != def.interval.level) member(w, "level", v.interval.level);
    if (v.interval.iteration_budget != def.interval.iteration_budget)
      member(w, "iteration_budget", v.interval.iteration_budget);
    w.end('}');
  }
  w.end('}');
}

void write(json_writer& w, const selection_rule& v) {
  w.begin('{');
  member(w, "kind", v.kind);
  if (v.folds != 0) member(w, "folds", v.folds);
  optional_member(w, "criterion", v.criterion);
  optional_member(w, "by", v.by);
  if (v.one_standard_error) member(w, "one_standard_error", true);
  optional_member(w, "observations", v.observations);
  w.end('}');
}
template <class... Settings>
void write(json_writer& w, const std::variant<Settings...>& choice) {
  w.begin('{');
  member(w, "kind", std::string(optimizers::optimizer_name(choice)));
  std::visit([&](const auto& settings) {
    detail_optimizers::each_changed_setting(settings, [&](const char* name, const auto& value) {
      if constexpr (requires { value.has_value(); }) optional_member(w, name, value);
      else member(w, name, value);
    });
  }, choice);
  w.end('}');
}
void write(json_writer& w, const start_value& v) {
  w.begin('{');
  member(w, "parameter", v.parameter);
  member(w, "term", v.term);
  member(w, "label", v.label);
  member(w, "value", v.value);
  w.end('}');
}

}  // namespace

std::string description_text(const model_description& model) {
  json_writer w;
  write(w, model.content());
  return w.take();
}

std::string fit_options_text(const fit_options& v) {
  json_writer w;
  w.begin('{');
  member(w, "format", description_format);
  optional_member(w, "method", v.method);
  optional_member(w, "determinant_information", v.determinant_information);
  optional_member(w, "inner_curvature", v.inner_curvature);
  optional_member(w, "kink_correction", v.kink_correction);
  optional_member(w, "kink_integral", v.kink_integral);
  optional_member(w, "kink_orthant_limit", v.kink_orthant_limit);
  optional_member(w, "integral", v.integral);
  if (v.inner_optimizer) w.key("inner_optimizer"), write(w, *v.inner_optimizer);
  if (v.outer_optimizer) w.key("outer_optimizer"), write(w, *v.outer_optimizer);
  optional_member(w, "inner_tolerance", v.inner_tolerance);
  optional_member(w, "outer_tolerance", v.outer_tolerance);
  optional_member(w, "iteration_budget", v.iteration_budget);
  optional_member(w, "starts", v.starts);
  optional_member(w, "restarts", v.restarts);
  optional_member(w, "break_points", v.break_points);
  optional_member(w, "least_distinct_values_per_segment", v.least_distinct_values_per_segment);
  optional_member(w, "selection", v.selection);
  optional_member(w, "missing", v.missing);
  optional_member(w, "memory_limit", v.memory_limit);
  optional_member(w, "seed", v.seed);
  optional_member(w, "threads", v.threads);
  optional_member(w, "device", v.device);
  w.end('}');
  return w.take();
}

namespace detail_parts {
template <class T>
std::string part_text(const T& part) {
  json_writer w;
  write(w, part);
  return w.take();
}
#define LAPLACE_PART(T) template std::string part_text<T>(const T&);
LAPLACE_DESCRIPTION_PARTS(LAPLACE_PART)
#undef LAPLACE_PART
}  // namespace detail_parts

}  // namespace laplace::model
