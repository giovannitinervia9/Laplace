// The canonical text of a model description and of the options of a fit (laplace/model/description.hpp): JSON written
// by hand, two spaces per level and one member per line. A member is written only when it is not at its default, always in
// the same order, so that equal descriptions give the same bytes.
#include <laplace/model/description.hpp>

#include <charconv>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>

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

#define LAPLACE_ENUM_CASE(type, value) \
  case type::value:                    \
    return w.string(#value)
void write(json_writer& w, hyper_state v) {
  switch (v) {
    LAPLACE_ENUM_CASE(hyper_state, estimate);
    LAPLACE_ENUM_CASE(hyper_state, hold);
    LAPLACE_ENUM_CASE(hyper_state, candidates);
  }
}
void write(json_writer& w, atom_kind v) {
  switch (v) {
    LAPLACE_ENUM_CASE(atom_kind, inflated);
    LAPLACE_ENUM_CASE(atom_kind, adjusted);
  }
}
void write(json_writer& w, component_kind v) {
  switch (v) {
    LAPLACE_ENUM_CASE(component_kind, mixture);
    LAPLACE_ENUM_CASE(component_kind, latent_classes);
    LAPLACE_ENUM_CASE(component_kind, hidden_states);
  }
}
void write(json_writer& w, chain_initial_law v) {
  switch (v) {
    LAPLACE_ENUM_CASE(chain_initial_law, uniform);
    LAPLACE_ENUM_CASE(chain_initial_law, free);
  }
}
void write(json_writer& w, coordinate_role v) {
  switch (v) {
    LAPLACE_ENUM_CASE(coordinate_role, integrated);
    LAPLACE_ENUM_CASE(coordinate_role, on_criterion);
  }
}
void write(json_writer& w, factor_coding v) {
  switch (v) {
    LAPLACE_ENUM_CASE(factor_coding, treatment);
    LAPLACE_ENUM_CASE(factor_coding, sum);
    LAPLACE_ENUM_CASE(factor_coding, full);
  }
}
void write(json_writer& w, smooth_basis v) {
  switch (v) {
    LAPLACE_ENUM_CASE(smooth_basis, bspline);
    LAPLACE_ENUM_CASE(smooth_basis, cyclic);
    LAPLACE_ENUM_CASE(smooth_basis, fourier);
    LAPLACE_ENUM_CASE(smooth_basis, legendre);
  }
}
void write(json_writer& w, smooth_penalty_kind v) {
  switch (v) {
    LAPLACE_ENUM_CASE(smooth_penalty_kind, derivative);
    LAPLACE_ENUM_CASE(smooth_penalty_kind, oscillator);
    LAPLACE_ENUM_CASE(smooth_penalty_kind, harmonic);
    LAPLACE_ENUM_CASE(smooth_penalty_kind, difference);
  }
}
void write(json_writer& w, recursion_start_kind v) {
  switch (v) {
    LAPLACE_ENUM_CASE(recursion_start_kind, stationary);
    LAPLACE_ENUM_CASE(recursion_start_kind, given);
    LAPLACE_ENUM_CASE(recursion_start_kind, free);
  }
}
void write(json_writer& w, break_point_change v) {
  switch (v) {
    LAPLACE_ENUM_CASE(break_point_change, slope);
    LAPLACE_ENUM_CASE(break_point_change, jump);
    LAPLACE_ENUM_CASE(break_point_change, slope_and_jump);
  }
}
void write(json_writer& w, response_kind v) {
  switch (v) {
    LAPLACE_ENUM_CASE(response_kind, columns);
    LAPLACE_ENUM_CASE(response_kind, interval);
    LAPLACE_ENUM_CASE(response_kind, right_censored);
    LAPLACE_ENUM_CASE(response_kind, left_censored);
    LAPLACE_ENUM_CASE(response_kind, box_cox);
  }
}
void write(json_writer& w, fit_method v) {
  switch (v) {
    LAPLACE_ENUM_CASE(fit_method, marginal_laplace);
    LAPLACE_ENUM_CASE(fit_method, penalized_likelihood);
  }
}
void write(json_writer& w, information_kind v) {
  switch (v) {
    LAPLACE_ENUM_CASE(information_kind, observed);
    LAPLACE_ENUM_CASE(information_kind, expected);
  }
}
void write(json_writer& w, curvature_kind v) {
  switch (v) {
    LAPLACE_ENUM_CASE(curvature_kind, observed);
    LAPLACE_ENUM_CASE(curvature_kind, expected);
    LAPLACE_ENUM_CASE(curvature_kind, observed_else_expected);
  }
}
void write(json_writer& w, kink_correction_kind v) {
  switch (v) {
    LAPLACE_ENUM_CASE(kink_correction_kind, none);
    LAPLACE_ENUM_CASE(kink_correction_kind, cubic);
  }
}
void write(json_writer& w, kink_integral_kind v) {
  switch (v) {
    LAPLACE_ENUM_CASE(kink_integral_kind, orthant_sum);
    LAPLACE_ENUM_CASE(kink_integral_kind, expectation_propagation);
  }
}
void write(json_writer& w, missing_rule v) {
  switch (v) {
    LAPLACE_ENUM_CASE(missing_rule, refuse);
    LAPLACE_ENUM_CASE(missing_rule, drop_rows);
    LAPLACE_ENUM_CASE(missing_rule, keep_observed);
  }
}
void write(json_writer& w, device_kind v) {
  switch (v) {
    LAPLACE_ENUM_CASE(device_kind, cpu);
    LAPLACE_ENUM_CASE(device_kind, gpu);
  }
}
void write(json_writer& w, selection_kind v) {
  switch (v) {
    LAPLACE_ENUM_CASE(selection_kind, cross_validation);
    LAPLACE_ENUM_CASE(selection_kind, information_criterion);
    LAPLACE_ENUM_CASE(selection_kind, marginal_criterion);
  }
}
#undef LAPLACE_ENUM_CASE

// ---------------------------------------------------------------- declarations: the types contain each other

void write(json_writer& w, const hyper_setting& v);
void write(json_writer& w, const map_description& v);
void write(json_writer& w, const structure_description& v);
void write(json_writer& w, const coupling_description& v);
void write(json_writer& w, const truncation_bounds& v);
void write(json_writer& w, const atom_description& v);
void write(json_writer& w, const component_description& v);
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
void write(json_writer& w, const distrib_description& v) {
  w.begin('{');
  member(w, "name", v.name);
  optional_member(w, "matrix", v.matrix);
  optional_member(w, "reference", v.reference);
  optional_member(w, "parameters", v.parameters);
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
void write(json_writer& w, const value_range& v) { write(w, std::vector<double>{v.from, v.to}); }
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
  optional_member(w, "start", v.start);
  optional_member(w, "levels", v.levels);
  w.end('}');
}

// the keys of the columns of a response, by kind
void response_members(json_writer& w, const response_description& v) {
  static constexpr const char* interval_keys[] = {"lower", "upper"};
  static constexpr const char* censored_keys[] = {"time", "event"};
  static constexpr const char* box_cox_keys[] = {"column"};
  const char* const* keys = nullptr;
  std::size_t n = 0;
  switch (v.kind) {
    case response_kind::columns: break;
    case response_kind::interval: keys = interval_keys, n = 2; break;
    case response_kind::right_censored:
    case response_kind::left_censored: keys = censored_keys, n = 2; break;
    case response_kind::box_cox: keys = box_cox_keys, n = 1; break;
  }
  if (v.kind != response_kind::columns) member(w, "kind", v.kind);
  if (keys != nullptr && v.columns.size() == n) {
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

void write(json_writer& w, const break_point_fit_settings& v) {
  const break_point_fit_settings def;
  w.begin('{');
  if (v.points != def.points) member(w, "points", v.points);
  if (v.max_points != def.max_points) member(w, "max_points", v.max_points);
  if (v.tolerance != def.tolerance) member(w, "tolerance", v.tolerance);
  if (v.places != def.places) member(w, "places", v.places);
  if (v.intervals != def.intervals) member(w, "intervals", v.intervals);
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
      if (wald->covariance == engine::covariance_kind::with_criterion_uncertainty)
        member(w, "covariance", std::string("with_criterion_uncertainty"));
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
  optional_member(w, "inner_tolerance", v.inner_tolerance);
  optional_member(w, "outer_tolerance", v.outer_tolerance);
  optional_member(w, "iteration_budget", v.iteration_budget);
  optional_member(w, "starts", v.starts);
  optional_member(w, "restarts", v.restarts);
  optional_member(w, "break_points", v.break_points);
  optional_member(w, "selection", v.selection);
  optional_member(w, "missing", v.missing);
  optional_member(w, "memory_limit", v.memory_limit);
  optional_member(w, "seed", v.seed);
  optional_member(w, "threads", v.threads);
  optional_member(w, "device", v.device);
  w.end('}');
  return w.take();
}

}  // namespace laplace::model
