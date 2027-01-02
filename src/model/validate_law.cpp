// validate(), first part: the response, its law and the properties stated on it, and the settings of hyperparameters.
#include "map_values.hpp"
#include "name_list.hpp"
#include "ordinal_response.hpp"
#include "shared_rules.hpp"
#include "validate_checks.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace laplace::model::detail_validate {

using detail_names::listed_names;
using detail_names::number_text;
using detail_names::quoted;

namespace {

constexpr double infinity = std::numeric_limits<double>::infinity();

std::string setting_text(const hyper_setting& s) {
  if (s.state == hyper_state::estimate) return "estimated";
  if (s.state == hyper_state::candidates) return "chosen among candidate values";
  return "held" + (s.values.empty() ? "" : " at " + number_text(s.values.front()));
}

distrib_description without_settings(distrib_description law) {
  law.parameters.clear();
  for (distrib_description& margin : law.margins) margin.parameters.clear();
  return law;
}

bool is_one_response(const response_description& r) {
  return (r.kind != response_kind::columns && r.kind != response_kind::joint) || r.columns.size() == 1;
}

// a Gaussian law with a matrix whose correlation a Gaussian copula takes
bool is_gaussian_copula(const distrib_description& law) {
  if (law.name != "mvgaussian") return false;
  if (!law.structure || law.structure->name == "unstructured") return true;
  if (law.structure->name != "scaled" || law.structure->correlation.size() != 1) return false;
  const std::string& inner = law.structure->correlation.front().name;
  return inner == "unstructured_correlation" || inner == "ar1_correlation" || inner == "compound_symmetry_correlation" ||
         inner == "toeplitz_correlation" || inner == "graph_correlation";
}

bool is_circular(const distrib_catalogue_entry& e) {
  return std::ranges::any_of(e.parameters, [](const distrib_parameter& p) { return p.circular; });
}

// The structure of a response with the same parameters and limits: the laws of coefficients take some that those of a
// response do not, and describe_block_law() refuses what does not suit them.
structure_description as_of_response(structure_description s) {
  if (s.name == "matrix_log") return unstructured_structure();
  if (s.name == "matrix_log_correlation") return unstructured_correlation();
  if (s.correlation.size() != 1) return s;
  structure_description inner = as_of_response(std::move(s.correlation.front()));
  if (s.name == "correlation_inverse") return inner;
  s.correlation.front() = std::move(inner);
  return s;
}

}  // namespace

bool value_interval::contains(double v) const {
  return std::isfinite(v) && (v > lower || (with_lower && v == lower)) && (v < upper || (with_upper && v == upper)) &&
         (!integers || v == std::floor(v));
}

std::string value_interval::text() const {
  const std::string kind = integers ? "integers" : "numbers";
  const bool from = std::isfinite(lower), to = std::isfinite(upper);
  const std::string low = (with_lower ? "from " : "above ") + number_text(lower);
  const std::string high = (with_upper ? "up to " : "below ") + number_text(upper);
  if (from && to) return kind + " " + low + " and " + high;
  if (from) return kind + " " + low + (with_lower ? " on" : "");
  if (to) return kind + " " + high;
  return integers ? "the integers" : "the real numbers";
}

// ---------------------------------------------------------------- settings

void model_check::check_setting(const std::string& name, const hyper_setting& s, const check_place& at) {
  const std::string who = quoted(name);
  if (s.state == hyper_state::estimate && (!s.values.empty() || s.grid || s.data_grid))
    refuse(model_error_code::contradictory_statement, at, who + " is estimated and is given numbers");
  if (s.state == hyper_state::hold && (s.values.size() != 1 || s.grid || s.data_grid))
    refuse(model_error_code::contradictory_statement, at, who + " is held, which takes exactly one number");
  if (s.state == hyper_state::candidates && s.values.empty() && !s.grid && !s.data_grid)
    refuse(model_error_code::missing_statement, at, who + " has no candidate values");
  if (s.state == hyper_state::candidates && !s.values.empty() && (s.grid || s.data_grid))
    refuse(model_error_code::contradictory_statement, at, who + " has both a list and a grid of candidate values");
  if (s.grid && s.data_grid)
    refuse(model_error_code::contradictory_statement, at, who + " has two grids of candidate values");
  if (s.data_grid && (!(s.data_grid->ratio > 0.0 && s.data_grid->ratio < 1.0) || s.data_grid->count < 2))
    refuse(model_error_code::invalid_number, at,
           who + ": a grid from the data needs 0 < ratio < 1 and at least 2 values");
  if (s.data_grid && !s.shared_name.empty())
    refuse(model_error_code::not_applicable, at,
           who + " is the shared hyperparameter " + quoted(s.shared_name) +
               ", and a grid from the data is made for one block of coefficients",
           "Give the candidates as numbers");
  if (s.grid && (!(s.grid->from > 0.0) || !(s.grid->to > s.grid->from) || !std::isfinite(s.grid->to) ||
                 s.grid->count < 2))
    refuse(model_error_code::invalid_number, at,
           who + ": a grid of candidate values needs 0 < from < to and at least 2 values");
  for (const double v : s.values)
    if (!std::isfinite(v)) {
      refuse(model_error_code::invalid_number, at, who + " is given " + number_text(v) + ", which is not a finite number");
      break;
    }
  if (s.shared_name.empty()) return;
  const auto [first, added] = shared_.try_emplace(s.shared_name, s, at.where);
  if (!added && first->second.first != s)
    refuse(model_error_code::contradictory_statement, at,
           who + " is the shared hyperparameter " + quoted(s.shared_name) + ", " + setting_text(s) + " here and " +
               setting_text(first->second.first) + " in " + first->second.second,
           "Give every setting of a shared hyperparameter the same state and numbers");
}

void model_check::check_settings(const hyper_settings& settings, const check_place& at) {
  for (const auto& [name, setting] : settings) check_setting(name, setting, at);
}

void model_check::check_two_settings(const hyper_settings& of_law, const std::string& name, const hyper_setting& other,
                                     const check_place& at) {
  const auto first = of_law.find(name);
  if (first != of_law.end() && first->second != other)
    refuse(model_error_code::contradictory_statement, at,
           quoted(name) + " is " + setting_text(first->second) + " in the law and " + setting_text(other) +
               " beside it",
           "State the hyperparameter once");
}

// The settings of the parameters of the law of a response: each held or candidate value is in the domain.
void model_check::check_law_settings(const distrib_description& law, const std::vector<std::string>& coordinates,
                                     const check_place& at) {
  if (!law.links.empty()) {
    const std::string& name = law.links.begin()->first;
    refuse(model_error_code::not_applicable, at,
           quoted(name) + " of " + quoted(law.name) + ": the link of a parameter of a response is given in its equation",
           "Give the link to the equation of " + quoted(name), {.parameter = name});
  }
  check_settings(law.parameters, at);
  const std::vector<described_parameter> rows = described_parameters(without_settings(law), coordinates);
  for (const auto& [name, setting] : law.parameters)
    for (const double v : setting.values) {
      const auto outside = std::ranges::find_if(rows, [&](const described_parameter& p) {
        return (p.name == name || p.bare_name == name) && !p.circular && !(p.lower < v && v < p.upper);
      });
      if (outside == rows.end() || !std::isfinite(v)) continue;
      refuse(model_error_code::invalid_number, at,
             quoted(name) + " of " + quoted(law.name) + " is given the value " + number_text(v) +
                 ", and its values are " + value_interval{outside->lower, outside->upper}.text(),
             {}, {.parameter = name});
    }
  for (std::size_t k = 0; k < law.margins.size(); ++k) {
    check_place margin = at;
    margin.where += ", margin of " + quoted(coordinates[k]);
    check_law_settings(law.margins[k], {}, margin);
  }
}

// The law of coefficients. Its name is not looked up: the ready penalty laws are not laws of the catalogue.
void model_check::check_block_law(const distrib_description& law, const check_place& at) {
  if (law.name == "flat")
    return refuse(model_error_code::not_applicable, at, "`flat` is the law of a whole block without a grouping",
                  "Columns without a penalty go in a linear term");
  check_settings(law.parameters, at);
  for (const auto& [name, link] : law.links) check_map(link, at);
  for (const distrib_description& margin : law.margins) check_settings(margin.parameters, at);
  for (const char* kinked : {"lasso", "elastic_net", "scad", "mcp", "group_lasso"}) {
    if (law.name != kinked) continue;
    with_kinks_ = true;
    for (const auto& [name, setting] : law.parameters)
      if (setting.state == hyper_state::estimate)
        refuse(model_error_code::unsupported_combination, at,
               quoted(name) + " of " + quoted(law.name) + " cannot be estimated in this version",
               "Hold it, or give candidate values and a rule that chooses among them");
  }
  if (law.name == "quadratic") {
    if (law.matrix.empty())
      refuse(model_error_code::missing_statement, at, "the law `quadratic` needs the name of a matrix of the data");
    else if (data_)
      attempt(at, [&] {
        if (data_->auxiliary_rows(law.matrix) != data_->auxiliary_columns(law.matrix))
          throw model_error(model_error_code::invalid_shape, {.column = law.matrix},
                            "the auxiliary matrix " + quoted(law.matrix) + " of the law `quadratic` must be square");
      });
  }
}

// The matrix of the coordinates of a level: the catalogue refuses what does not suit it.
void model_check::check_structure(const structure_description& of_block, const std::vector<std::string>& coordinates,
                                  const check_place& at) {
  const structure_description s = as_of_response(of_block);
  const structure_description& correlation = s.correlation.empty() ? s : s.correlation.front();
  if (correlation.name == "graph_correlation" && coordinates.size() > graph_limit)
    refuse(model_error_code::capacity_exceeded, at,
           "a graph correlation has at most " + std::to_string(graph_limit) + " coordinates, and here there are " +
               std::to_string(coordinates.size()),
           {}, {.capacity = exceeded_capacity("graph_coordinates", coordinates.size(), graph_limit)});
  attempt(at, [&] { described_parameters(mvgaussian_distrib(s), coordinates); });
}

bool model_check::check_map(const map_description& map, const check_place& at) {
  const auto known = detail_maps::map_table().find(map.name);
  if (known == detail_maps::map_table().end()) {
    std::vector<std::string> names;
    for (const auto& [name, count] : detail_maps::map_table()) names.push_back(name);
    refuse(model_error_code::unknown_name, at,
           "there is no map " + quoted(map.name) + "; the maps are " + listed_names(names, map.name));
    return false;
  }
  std::string fault;
  if (static_cast<int>(map.numbers.size()) != known->second)
    fault = "it takes " + std::to_string(known->second) + " numbers, not " + std::to_string(map.numbers.size());
  else
    fault = detail_maps::map_fault(map);
  if (!fault.empty()) refuse(model_error_code::invalid_number, at, "the map " + quoted(map.name) + ": " + fault);
  return fault.empty();
}

// ---------------------------------------------------------------- the law of the response

int model_check::component_count() const {
  return m_.distrib && m_.distrib->components ? m_.distrib->components->count : 0;
}

// The transformation, the truncation and the points of mass of the law of one number, and the values it is left with.
bool model_check::check_law_properties(const distrib_description& law, const check_place& at, value_interval& values) {
  const std::size_t before = found_.size();
  const distrib_catalogue_entry& e = distrib_catalogue().entry(law.name);
  const bool discrete = e.kind == distrib_value_kind::discrete, circular = is_circular(e);
  const double top = e.support_upper_field.empty() ? e.support_upper : infinity;
  values = {e.support_lower, top, discrete || circular, discrete || circular, discrete};

  if (law.transformation) {
    if (discrete || circular) {
      refuse(model_error_code::not_applicable, at,
             quoted(law.name) + (discrete ? " is a discrete law" : " is the law of an angle") +
                 " and takes no transformation");
    } else if (check_map(*law.transformation, at)) {
      const auto [from, to] = detail_maps::map_domain(*law.transformation);
      const double lo = std::max(values.lower, from);
      const double hi = std::min(values.upper, to);
      if (!(lo < hi)) {
        refuse(model_error_code::not_applicable, at,
               "the map " + quoted(law.transformation->name) + " takes " + value_interval{from, to}.text() +
                   ", and no value of " + quoted(law.name) + " is in it");
      } else {
        const double a = detail_maps::map_value(*law.transformation, lo);
        const double b = detail_maps::map_value(*law.transformation, hi);
        values.lower = std::min(a, b);
        values.upper = std::max(a, b);
      }
    }
  }

  if (law.truncation && circular) {
    refuse(model_error_code::not_applicable, at, quoted(law.name) + " is the law of an angle and takes no truncation");
  } else if (law.truncation) {
    const truncation_bounds& t = *law.truncation;
    bool finite = true;
    for (const auto& bound : {t.above, t.from, t.below, t.to}) finite = finite && (!bound || std::isfinite(*bound));
    if (!finite) {
      refuse(model_error_code::invalid_number, at, "the bounds of a truncation must be finite");
    } else {
      const std::string whole = values.text();
      if (const auto low = t.above ? t.above : t.from; low && *low >= values.lower) {
        values.with_lower = t.from.has_value() && (*low > values.lower || values.with_lower);
        values.lower = *low;
      }
      if (const auto high = t.below ? t.below : t.to; high && *high <= values.upper) {
        values.with_upper = t.to.has_value() && (*high < values.upper || values.with_upper);
        values.upper = *high;
      }
      double first = values.lower, last = values.upper;
      if (discrete) {
        first = std::ceil(first) + (!values.with_lower && first == std::ceil(first) ? 1.0 : 0.0);
        last = std::floor(last) - (!values.with_upper && last == std::floor(last) ? 1.0 : 0.0);
      }
      if (discrete ? first > last : first >= last)
        refuse(model_error_code::outside_support, at,
               "the truncation leaves no value to " + quoted(law.name) + ", whose values are " + whole);
    }
  }

  if (law.atoms.size() > atom_limit)
    refuse(model_error_code::capacity_exceeded, at,
           "the law has " + std::to_string(law.atoms.size()) + " points of mass and the engine holds " +
               std::to_string(atom_limit),
           {}, {.capacity = exceeded_capacity("mass_points", law.atoms.size(), atom_limit)});
  for (const atom_description& atom : law.atoms) {
    if (!discrete && atom.kind == atom_kind::inflated)
      refuse(model_error_code::not_applicable, at,
             quoted(law.name) + " is a continuous law and gives no mass to " + number_text(atom.point) +
                 " that could be inflated",
             "Use an adjusted law, which adds a point of mass to a continuous one");
    if (discrete && atom.point != std::floor(atom.point))
      refuse(model_error_code::invalid_number, at,
             quoted(law.name) + " takes integers, and the point of mass " + number_text(atom.point) + " is not one");
  }
  return found_.size() == before;
}

void model_check::check_components(const component_description& c) {
  const check_place at{"response"};
  const bool chain = c.kind == component_kind::hidden_states;
  const int limit = chain ? hidden_state_limit : component_limit;
  if (c.count < 2)
    refuse(model_error_code::invalid_number, at, "at least 2 components are needed");
  if (c.count > limit)
    refuse(model_error_code::capacity_exceeded, at,
           "the law has " + std::to_string(c.count) + (chain ? " hidden states" : " components") +
               " and the engine holds " + std::to_string(limit),
           {}, {.capacity = exceeded_capacity(chain ? "hidden_states" : "components", c.count, limit)});
  if (chain) check_order(c.order, c.series, at);
  if (c.kind != component_kind::latent_classes) return;
  if (c.by.empty())
    refuse(model_error_code::missing_statement, at, "the latent classes need the grouping `by`");
  else if (use_factor(c.by, at))
    groupings_.insert(c.by);
}

void model_check::check_law() {
  const check_place at{"response"};
  if (!m_.distrib) {
    if (m_.response) refuse(model_error_code::missing_statement, at, "the response has no law");
    return;
  }
  const distrib_description& law = *m_.distrib;
  if (!attempt(at, [&] { entry_ = &distrib_catalogue().entry(law.name); }) || !m_.response) return;
  const std::vector<std::string>& columns = m_.response->columns;
  const bool one_of_counts = entry_->vector && entry_->kind == distrib_value_kind::discrete && columns.size() == 1;
  choices_ = one_of_counts && data_ && data_->has_column(columns[0]) && data_->kind(columns[0]) == column_kind::factor;
  coordinates_ = choices_ ? data_->labels(columns[0]) : entry_->vector ? columns : std::vector<std::string>{};

  if (detail_ordinal::is_ordinal(law)) {
    const std::string needs = "`ordinal` needs one factor, whose labels are the categories in their order, and ";
    if (columns.size() != 1)
      return refuse(model_error_code::length_mismatch, at, needs + std::to_string(columns.size()) + " columns are given",
                    "Write counts as one row for each category, with the count as the weight of the row");
    if (!choices_ && data_ && data_->has_column(columns[0]))
      return refuse(model_error_code::wrong_kind, at, needs + quoted(columns[0]) + " is not one", {}, {.column = columns[0]});
  }

  if (entry_->takes_margins && is_one_response(*m_.response))
    return refuse(model_error_code::length_mismatch, at,
                  quoted(law.name) + " is the law of several responses, and only one is given");

  if (law.components) check_components(*law.components);
  if (entry_->vector) {
    if (law.components)
      refuse(model_error_code::unsupported_combination, at,
             quoted(law.name) + " is the law of a vector, which has no components in this version");
    const int limit = entry_->takes_margins ? copula_limit : vector_response_limit;
    if (static_cast<int>(coordinates_.size()) > limit)
      refuse(model_error_code::capacity_exceeded, at,
             "the response has " + std::to_string(coordinates_.size()) + (choices_ ? " categories" : " columns") +
                 ", and " + quoted(law.name) + " takes at most " + std::to_string(limit),
             {},
             {.capacity = exceeded_capacity(choices_ ? "response_categories" : "response_columns",
                                            coordinates_.size(), limit)});
    const structure_description* innermost = law.structure ? &*law.structure : nullptr;
    while (innermost && !innermost->correlation.empty()) innermost = &innermost->correlation.front();
    if (columns.size() > graph_limit && !entry_->takes_margins && innermost && innermost->name == "graph_correlation")
      refuse(model_error_code::capacity_exceeded, at,
             "a graph correlation has at most " + std::to_string(graph_limit) + " coordinates, and here there are " +
                 std::to_string(columns.size()),
             {}, {.capacity = exceeded_capacity("graph_coordinates", columns.size(), graph_limit)});
  }
  if (one_of_counts && !data_) return;

  const distrib_description bare = without_settings(law);
  if (!attempt(at, [&] { table_ = described_parameters(bare, coordinates_); })) return;
  free_ = table_;
  if (!attempt(at, [&] { free_ = described_parameters(law, coordinates_); })) return;
  check_law_settings(law, coordinates_, at);

  if (entry_->vector) {
    const bool counts = entry_->kind == distrib_value_kind::discrete;
    values_.assign(coordinates_.size(), {entry_->support_lower, entry_->support_upper, counts, counts, counts});
    for (std::size_t k = 0; entry_->takes_margins && k < law.margins.size(); ++k)
      check_law_properties(law.margins[k], {at.where + ", margin of " + quoted(columns[k])}, values_[k]);
  } else {
    values_.resize(1);
    if (!check_law_properties(law, at, values_[0])) values_.clear();
  }
}

// unstructured_structure(), the one structure with which a law of a vector takes missing components
static bool has_free_matrix(const distrib_description& law) { return law.structure && law.structure->name == "unstructured"; }

bool model_check::rows_may_have_gaps() const {
  if (!entry_ || !m_.distrib) return false;
  const bool keeps = missing_ == missing_rule::keep_observed;  // check_response() refuses it with another structure
  return (entry_->takes_missing_components && (keeps || has_free_matrix(*m_.distrib))) || (entry_->name == "copula" && keeps);
}

bool model_check::goes_on_without_response() const {
  if (!entry_ || entry_->vector || !m_.distrib) return false;
  if (m_.distrib->components && m_.distrib->components->kind == component_kind::hidden_states) return true;
  bool found = std::ranges::any_of(m_.recursions, [](const auto& r) { return r.second.zero_score_if_missing; });
  for_each_sum(m_, [&](const term_sum& sum) {
    for (const model_term& t : sum.terms)
      if (const auto* c = std::get_if<score_driven_content>(&t.content)) found = found || c->options.zero_score_if_missing;
  });
  return found;
}

// The responses of a joint one. Whether each has the columns that it needs.
bool model_check::check_joined_responses(const response_description& r) {
  const check_place at{"response"};
  if (r.columns.size() != r.responses.size()) {
    refuse(model_error_code::length_mismatch, at,
           "a response joined with others has one name: there are " + std::to_string(r.responses.size()) + " responses and " +
               std::to_string(r.columns.size()) + " names");
    return false;
  }
  bool complete = true;
  for (std::size_t k = 0; k < r.columns.size(); ++k) {
    if (r.responses[k].columns.empty() || r.columns[k] == r.responses[k].columns.front()) continue;
    refuse(model_error_code::contradictory_statement, at,
           "a response joined with others has the name of its first column: response " + std::to_string(k + 1) + " is " +
               quoted(r.responses[k].columns.front()) + ", and the description calls it " + quoted(r.columns[k]));
    complete = false;
  }
  if (!complete) return false;
  const std::vector<distrib_description>& margins = m_.distrib ? m_.distrib->margins : std::vector<distrib_description>{};
  const bool student = m_.distrib && m_.distrib->coupling && m_.distrib->coupling->name == "student";
  for (std::size_t k = 0; k < r.responses.size(); ++k) {
    const response_description& one = r.responses[k];
    const bool two = detail_shared::has_two_columns(one.kind);
    const std::size_t given = one.columns.size();
    if (one.kind == response_kind::joint || given != (two ? 2 : 1)) {
      refuse(model_error_code::length_mismatch, at,
             "a response joined with others is one column, or the two columns of a censored one, and response " +
                 std::to_string(k + 1) + " has " + std::to_string(given) + (given == 1 ? " column" : " columns"));
      complete = false;
      continue;
    }
    const std::string& name = r.columns[k];
    const model_error_place place{.column = name};
    const auto untaken = [&](const std::string& what) {
      refuse(model_error_code::not_applicable, at,
             quoted(name) + what + ", which a response joined with others does not take in this version", {}, place);
      complete = false;
    };
    for (const std::string& limit : {one.entry_column, one.exit_column})
      if (!limit.empty()) untaken(" is limited to a window by the column " + quoted(limit));
    if (const char* const transform = detail_shared::transform_name(one.kind))
      untaken(std::string(" has a ") + transform + " transform");
    for (const auto& [field, column] : one.fields) untaken(" has the field " + quoted(field));
    if (two && student)
      refuse(model_error_code::not_applicable, at,
             quoted(m_.distrib->name) + ": the response " + quoted(name) +
                 " is censored, and a Student t copula joins only values observed exactly in this version",
             "Take the Gaussian copula", place);
    if (two && k < margins.size() && distrib_catalogue().contains(margins[k].name) &&
        is_circular(distrib_catalogue().entry(margins[k].name)))
      refuse(model_error_code::not_applicable, at,
             quoted(margins[k].name) + " is the law of an angle: it is neither censored nor limited to a window", {}, place);
    for (const std::string& column : one.columns) complete = use_numeric(column, at) && complete;
  }
  return complete;
}

void model_check::check_response() {
  const check_place at{"response"};
  if (!m_.response) {
    refuse(model_error_code::missing_statement, at, "the model has no response",
           "Say what is observed and its law");
    return;
  }
  const response_description& r = *m_.response;
  const bool two = detail_shared::has_two_columns(r.kind), joint = r.kind == response_kind::joint;
  const std::size_t needed = two ? 2 : 1, given = r.columns.size();
  bool complete = r.kind == response_kind::columns || joint ? given >= 1 : given == needed;
  if (!complete)
    refuse(model_error_code::length_mismatch, at,
           "it needs " + std::string(two ? "two columns" : "one column") + ", and " + std::to_string(given) +
               " are given");
  const bool one_of_counts = entry_ && entry_->vector && entry_->kind == distrib_value_kind::discrete && given == 1;
  if (joint && complete) complete = check_joined_responses(r);
  else for (const std::string& name : r.columns)
    complete = (choices_                    ? use_factor(name, at)
                : (!data_ && one_of_counts) ? use_column(name, {column_kind::numeric, column_kind::factor}, at)
                                            : use_numeric(name, at)) &&
               complete;
  // a row of these models is used when one of its values is there, or none in a series that goes on without it, so the
  // columns are not among those of every row
  if (rows_may_have_gaps() || goes_on_without_response()) columns_.clear();
  for (const std::string& name : {r.entry_column, r.exit_column})
    if (!name.empty()) complete = use_numeric(name, at) && complete;
  if (!entry_) return;

  if (missing_ == missing_rule::keep_observed) {
    const check_place option{"option `missing`"};
    const std::string remedy = goes_on_without_response() ? "Leave the option out: a row without a response is kept"
                                                          : "Drop the rows with missing values instead";
    if (!rows_may_have_gaps())
      refuse(model_error_code::not_applicable, option,
             "`keep_observed` keeps the rows with some components of a vector, and " + quoted(entry_->name) +
                 (entry_->vector ? " needs every component" : " is the law of one number"),
             remedy);
    else if (given < 2)
      refuse(model_error_code::not_applicable, option,
             "`keep_observed` keeps the rows with some components of a vector, and the response has one column", remedy);
    else if (entry_->takes_missing_components && !has_free_matrix(*m_.distrib))
      refuse(model_error_code::not_applicable, option,
             "`keep_observed` keeps the rows with some components of a vector, and " + quoted(entry_->name) +
                 " takes a missing one only with the structure `unstructured`",
             "Use that structure, or drop the rows with missing values");
  }

  const bool window = !r.entry_column.empty() || !r.exit_column.empty();
  const std::string law = quoted(entry_->name);
  if (entry_->takes_margins && is_one_response(r)) return;  // refused with the law
  if (entry_->vector && ((r.kind != response_kind::columns && !(joint && entry_->takes_margins)) || window)) {
    refuse(model_error_code::unsupported_combination, at,
           law + " is the law of a vector, whose values cannot be censored, limited to a window or transformed in this "
                 "version",
           joint && !window && is_gaussian_copula(*m_.distrib)
               ? "Take a Gaussian copula with `gaussian1` margins, which is the same law"
               : "");
    complete = false;
  }
  if (!entry_->vector && (r.kind == response_kind::columns || joint) && given > 1) {
    refuse(model_error_code::length_mismatch, at,
           law + " is the law of one number, and the response has " + std::to_string(given) + " columns",
           "Use the law of a vector, such as `copula`");
    complete = false;
  }
  if (is_circular(*entry_) && (two || window))
    refuse(model_error_code::not_applicable, at, law + " is the law of an angle: it is neither censored nor limited to a "
                                                       "window");
  if (const char* const name = detail_shared::transform_name(r.kind);
      name && entry_->kind == distrib_value_kind::discrete)
    refuse(model_error_code::not_applicable, at,
           law + " is a discrete law, and a " + name + " transform is continuous");

  for (const distrib_data_field& field : entry_->data_fields) {
    const auto column = r.fields.find(field.name);
    if (column != r.fields.end()) {
      if (field.name == "size" && choices_) {
        refuse(model_error_code::contradictory_statement, at,
               "the response is a factor, one choice for each row, so its `size` is 1 and takes no column",
               "Leave `size` out");
        complete = false;
        continue;
      }
      complete = use_numeric(column->second, at) && complete;
      continue;
    }
    if (field.name == "size" && (choices_ || (!data_ && one_of_counts))) continue;
    refuse(model_error_code::missing_statement, at, law + " needs " + quoted(field.name) + ", the " + field.meaning,
           "Name the column of the data that has it");
    complete = false;
  }
  for (const auto& [name, column] : r.fields)
    if (std::ranges::none_of(entry_->data_fields, [&](const distrib_data_field& f) { return f.name == name; }))
      refuse(model_error_code::unknown_name, at, law + " asks for no datum " + quoted(name), {}, {.column = column});
  if (complete && !values_.empty()) on_rows_.push_back([this] { check_response_values(); });
}

void model_check::check_order(const std::string& order, const std::string& series, const check_place& at) {
  if (order.empty()) {
    refuse(model_error_code::missing_statement, at, "the column `order`, which orders the rows, is missing");
    return;
  }
  const bool ordered = use_numeric(order, at), separated = series.empty() || use_factor(series, at);
  if (!ordered || !separated) return;
  if (std::ranges::find(orders_, std::pair(order, series)) != orders_.end()) return;
  orders_.emplace_back(order, series);
  on_rows_.push_back([=, this] { check_order_values(order, series, at); });
}

std::vector<const described_parameter*> model_check::rows_of(const std::string& name) const {
  std::vector<const described_parameter*> rows;
  for (const described_parameter& p : table_)
    if ((p.role == described_parameter_role::law || p.role == described_parameter_role::atom_mass) && p.component <= 1 &&
        (p.name == name || p.bare_name == name))
      rows.push_back(&p);
  return rows;
}

std::vector<std::string> model_check::parameter_names() const {
  std::vector<std::string> names;
  const auto add = [&](const std::string& name) {
    if (!name.empty() && std::ranges::find(names, name) == names.end()) names.push_back(name);
  };
  for (const described_parameter& p : table_) {
    if (p.role != described_parameter_role::law && p.role != described_parameter_role::atom_mass) continue;
    add(p.bare_name);
    add(p.name);
  }
  if (m_.response && detail_shared::transform_name(m_.response->kind)) add("exponent");
  return names;
}

}  // namespace laplace::model::detail_validate
