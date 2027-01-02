// The catalogue of laws and the parameters of a described law: see include/laplace/model/distrib_catalogue.hpp.
#include <laplace/model/distrib_catalogue.hpp>

#include <laplace/model/block_laws.hpp>

#include "name_list.hpp"
#include "ordinal_response.hpp"
#include "structure_parameters.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iterator>
#include <limits>
#include <tuple>
#include <utility>

namespace laplace::model {
namespace {

using detail_names::listed_names;
using detail_names::number_text;
using detail_names::quoted;

described_parameter probability(described_parameter_role role, std::string name, map_description link,
                                std::string meaning, int component = 0, int to = 0) {
  return {{std::move(name), 0.0, 1.0, false, std::move(link), std::move(meaning)}, role, component, to};
}

map_description log_ratio_map() { return {"alr", {}}; }

// The graph under `correlation_inverse`, the one correlation that the laws of a response take there.
const structure_description& graph_of_inverse(const distrib_description& law, const structure_description& inverse) {
  if (inverse.correlation.size() != 1)
    throw model_error(model_error_code::missing_statement, {},
                      "correlation_inverse_structure: one correlation is needed");
  if (inverse.correlation.front().name != "graph_correlation")
    throw model_error(model_error_code::unsupported_combination, {},
                      quoted(law.name) + ": the inverse of its correlation takes the structure `graph_correlation` only",
                      "Without zeros, give the correlation itself");
  return inverse.correlation.front();
}

std::vector<described_parameter> atom_masses(const distrib_description& law) {
  std::vector<described_parameter> masses;
  for (const atom_description& atom : law.atoms) {
    const std::string point = number_text(atom.point), name = "mass_at_" + point;
    if (!std::isfinite(atom.point))
      throw model_error(model_error_code::invalid_number, {},
                        quoted(law.name) + ": a point of mass must be finite, not " + point);
    for (const described_parameter& other : masses)
      if (other.name == name)
        throw model_error(model_error_code::contradictory_statement, {},
                          quoted(law.name) + ": the point of mass " + point + " is given twice");
    masses.push_back(probability(described_parameter_role::atom_mass, name,
                                 law.atoms.size() == 1 ? logit_map() : log_ratio_map(),
                                 atom.kind == atom_kind::inflated
                                     ? "probability added to that of the law at " + point
                                     : "probability of the value " + point));
  }
  return masses;
}

void add_component_weights(std::vector<described_parameter>& table, int count) {
  for (int k = 1; k < count; ++k)
    table.push_back(probability(described_parameter_role::component_weight, "component_weight", log_ratio_map(),
                                "probability of component " + std::to_string(k), k));
}

void add_chain(std::vector<described_parameter>& table, const component_description& chain) {
  for (int from = 1; from <= chain.count; ++from)
    for (int to = 1; to <= chain.count; ++to)
      if (to != from)
        table.push_back(probability(described_parameter_role::transition, "transition", log_ratio_map(),
                                    "probability of a move from state " + std::to_string(from) + " to state " +
                                        std::to_string(to),
                                    from, to));
  if (chain.initial == chain_initial_law::free)
    for (int k = 1; k < chain.count; ++k)
      table.push_back(probability(described_parameter_role::initial_state, "initial_state", log_ratio_map(),
                                  "probability of state " + std::to_string(k) + " at the first row", k));
}

void check_coordinates(const distrib_catalogue_entry& entry, const std::vector<std::string>& coordinates) {
  // a share alone is 1 and a copula joins at least two; the other vector laws may have one coordinate
  const std::size_t least = entry.takes_structure ? 1 : 2;
  if (coordinates.empty())
    throw model_error(model_error_code::missing_statement, {},
                      quoted(entry.name) + " is the law of a vector: its parameters need the names of the coordinates");
  if (coordinates.size() < least)
    throw model_error(model_error_code::length_mismatch, {}, quoted(entry.name) + " needs at least two coordinates");
  for (std::size_t i = 0; i < coordinates.size(); ++i) {
    if (coordinates[i].empty())
      throw model_error(model_error_code::empty_name, {}, quoted(entry.name) + ": a coordinate has the empty name");
    if (std::find(coordinates.begin(), coordinates.begin() + static_cast<std::ptrdiff_t>(i), coordinates[i]) !=
        coordinates.begin() + static_cast<std::ptrdiff_t>(i))
      throw model_error(model_error_code::duplicate_name, {},
                        quoted(entry.name) + ": the coordinate " + quoted(coordinates[i]) + " is given twice");
  }
}

void add_margins(std::vector<described_parameter>& table, const distrib_description& law,
                 const std::vector<std::string>& coordinates) {
  if (law.margins.size() != coordinates.size())
    throw model_error(model_error_code::length_mismatch, {},
                      quoted(law.name) + " has " + std::to_string(law.margins.size()) + " margins for " +
                          std::to_string(coordinates.size()) + " coordinates");
  if (!law.coupling)
    throw model_error(model_error_code::missing_statement, {}, quoted(law.name) + ": the correlation is missing");
  if (law.coupling->name != "gaussian" && law.coupling->name != "student")
    throw model_error(model_error_code::unknown_name, {},
                      "there is no copula " + quoted(law.coupling->name) + "; the copulas are `gaussian` and `student`");
  for (std::size_t k = 0; k < coordinates.size(); ++k) {
    const distrib_description& margin = law.margins[k];
    const distrib_catalogue_entry& entry = distrib_catalogue().entry(margin.name);
    const std::string margin_of =
        quoted(law.name) + ": the margin of " + quoted(coordinates[k]) + ", " + quoted(margin.name);
    if (entry.vector)
      throw model_error(model_error_code::not_applicable, {.column = coordinates[k]},
                        margin_of + (margin.name == "ordinal"
                                         ? ", is a law of categories, which a margin does not take"
                                         : ", is a law of several numbers, and a margin takes a law of one"),
                        margin.name == "ordinal" ? "With two categories, take `bernoulli`" : "");
    if (margin.components)
      throw model_error(model_error_code::not_applicable, {.column = coordinates[k]},
                        margin_of + ", has components, which a margin does not take", "Leave them out");
    if (!entry.data_fields.empty())
      throw model_error(model_error_code::not_applicable, {.column = coordinates[k]},
                        margin_of + ", needs " + quoted(entry.data_fields.front().name) +
                            ", a number for each row, which a margin does not take in this version",
                        "With one trial for each row, take `bernoulli`");
    if (entry.kind == distrib_value_kind::discrete && law.coupling->name == "student")
      throw model_error(model_error_code::not_applicable, {.column = coordinates[k]},
                        margin_of + ", is discrete, and a Student t copula joins continuous laws only",
                        "Take the Gaussian copula");
    if (!margin.atoms.empty() && law.coupling->name == "student")
      throw model_error(model_error_code::not_applicable, {.column = coordinates[k]},
                        margin_of + ", has a point of mass, and a Student t copula joins laws without one",
                        "Take the Gaussian copula");
    for (std::size_t j = 0; j < k && !margin.atoms.empty(); ++j)
      if (margin_text(law.margins[j]) == margin_text(margin) && !std::ranges::equal(law.margins[j].atoms, margin.atoms))
        throw model_error(model_error_code::unsupported_combination, {.column = coordinates[k]},
                          margin_of + ", has other points of mass than that of " + quoted(coordinates[j]) +
                              ", and two margins with the same law have the same points, in the same order, in this version",
                          "Give both margins the same points, or take another law for one of them");
    for (described_parameter& p : described_parameters(margin)) {
      p.name = coordinates[k] + "." + p.name;
      p.meaning = coordinates[k] + ": " + p.meaning;
      table.push_back(std::move(p));
    }
  }
}

std::vector<described_parameter> vector_parameters(const distrib_catalogue_entry& entry,
                                                   const distrib_description& law,
                                                   const std::vector<std::string>& coordinates) {
  if (law.transformation || law.truncation || !law.atoms.empty())
    throw model_error(model_error_code::not_applicable, {},
                      quoted(law.name) + " is the law of a vector: a transformation, a truncation and a point of mass "
                                         "are properties of the law of one number");
  if (detail_ordinal::is_ordinal(law))
    return detail_ordinal::comparison_parameters(entry.parameters.front(), law, coordinates);
  check_coordinates(entry, coordinates);
  if (!law.reference.empty() && std::ranges::find(coordinates, law.reference) == coordinates.end())
    throw model_error(model_error_code::unknown_name, {},
                      quoted(law.name) + " has no coordinate " + quoted(law.reference) + "; its coordinates are " +
                          listed_names(coordinates, law.reference));

  const std::string& reference = law.reference.empty() ? coordinates.back() : law.reference;
  std::vector<described_parameter> table, last;
  for (const distrib_parameter& p : entry.parameters) {
    if (p.extent == parameter_extent::one) {
      last.push_back({p});
      continue;
    }
    const bool labels = p.extent == parameter_extent::per_label;  // the share of the reference follows from the others
    for (std::size_t k = 0; k < coordinates.size(); ++k) {
      if (labels && coordinates[k] == reference) continue;
      described_parameter copy{p};
      copy.name = labels ? detail_structure::copy_name(p.name, coordinates[k]) : coordinates[k] + "." + p.name;
      copy.bare_name = p.name;
      copy.meaning = coordinates[k] + ": " + p.meaning;
      copy.extent = parameter_extent::one;
      table.push_back(std::move(copy));
    }
  }
  if (entry.takes_margins) {
    add_margins(table, law, coordinates);
    const structure_description& corr = law.coupling->correlation;
    if (corr.name == "correlation_inverse") {
      std::vector<described_parameter> matrix;
      detail_structure::add_correlation(matrix, graph_of_inverse(law, corr), coordinates);
      detail_structure::name_as_precision(matrix);
      std::ranges::move(matrix, std::back_inserter(table));
    } else {
      detail_structure::add_correlation(table, corr, coordinates);
    }
    if (law.coupling->name == "student")
      last.push_back({{"nu", 0.0, std::numeric_limits<double>::infinity(), false, log_map(),
                       "degrees of freedom of the copula"}});
  }
  if (entry.takes_structure) {
    structure_description s = law.structure.value_or(scaled_structure(unstructured_correlation()));
    const bool inverse_scales = detail_block::scales_an_inverse(s);
    if (inverse_scales) {
      if (!entry.matrix_is_precision)
        throw model_error(model_error_code::not_applicable, {},
                          quoted(law.name) + ": the scales over `correlation_inverse` are standard deviations only in a law "
                                             "whose matrix is a precision",
                          "Use " + quoted(law.name + "2"));
      structure_description graph = graph_of_inverse(law, s.correlation.front());
      s.correlation.front() = std::move(graph);
    }
    std::vector<described_parameter> matrix;
    detail_structure::add_structure(matrix, s, coordinates);
    if (entry.matrix_is_precision) detail_structure::name_as_precision(matrix, inverse_scales);
    std::ranges::move(matrix, std::back_inserter(table));
  }
  std::ranges::move(last, std::back_inserter(table));
  return table;
}

}  // namespace

map_description default_link_map(double lower, double upper, bool circular) {
  if (!(lower < upper))
    throw model_error(model_error_code::invalid_number, {}, "default_link_map: the domain needs lower < upper");
  const bool from = std::isfinite(lower), to = std::isfinite(upper);
  if (circular || (!from && !to)) return identity_map();
  if (!to) return lower == 0.0 ? log_map() : lower_bounded_map(lower);
  if (!from) return upper_bounded_map(upper);
  return lower == 0.0 && upper == 1.0 ? logit_map() : bounded_map(lower, upper);
}

void distrib_registry::add(distrib_catalogue_entry entry) {
  if (entry.name.empty())
    throw model_error(model_error_code::empty_name, {}, "a law needs a name: the name given is empty");
  const std::string name = entry.name;
  if (!entries_.try_emplace(name, std::move(entry)).second)
    throw model_error(model_error_code::duplicate_name, {}, "the catalogue already has a law " + quoted(name));
  if (auto waiting = waiting_.extract(name))
    for (distrib_compiled_form& form : waiting.mapped()) add_form(name, std::move(form));
}

void distrib_registry::add_form(const std::string& name, distrib_compiled_form form) {
  const auto at = entries_.find(name);
  if (at == entries_.end()) {
    waiting_[name].push_back(std::move(form));
    return;
  }
  distrib_catalogue_entry& entry = at->second;
  if (!entry.vector && !std::ranges::equal(form.law_parameters, entry.parameters, {}, {}, &distrib_parameter::name))
    throw model_error(model_error_code::contradictory_statement, {},
                      "the form " + quoted(form_text(form.form)) + " given for " + quoted(name) +
                          " wraps a law with other parameters");
  for (const distrib_compiled_form& other : entry.forms)
    if (other.form == form.form && other.capabilities == form.capabilities)
      throw model_error(model_error_code::duplicate_name, {},
                        quoted(name) + " has already the form " + quoted(form_text(form.form)) + " compiled for " +
                            engine::law_capabilities_text(form.capabilities));
  // units enter their forms in any order: the list has one order of its own
  const auto key = [](const distrib_compiled_form& f) {
    const engine::law_capabilities& c = f.capabilities;
    return std::tuple(form_text(f.form), c.smooth_of_value + c.response_through_node + c.score_recursion +
                                             (c.hidden_states > 0) + (c.latent_classes > 0),
                      engine::law_capabilities_text(c));
  };
  entry.forms.insert(std::ranges::upper_bound(entry.forms, key(form), {}, key), std::move(form));
}

const distrib_catalogue_entry& distrib_registry::entry(std::string_view name) const {
  const auto at = entries_.find(name);
  if (at != entries_.end()) return at->second;
  const std::string sentence = "the catalogue has no law " + quoted(name);
  if (entries_.empty())
    throw model_error(model_error_code::unknown_name, {}, sentence + "; it is empty",
                      "Link the program with the CMake target laplace_catalogue");
  throw model_error(model_error_code::unknown_name, {}, sentence + "; its laws are " + listed_names(names(), name));
}

std::vector<std::string> distrib_registry::names() const {
  std::vector<std::string> list;
  for (const auto& [name, entry] : entries_) list.push_back(name);
  return list;
}

std::vector<std::string> distrib_registry::add_all(const distrib_registry& other) {
  std::vector<std::string> added;
  const auto note = [&](const std::string& name, const distrib_compiled_form& form) {
    added.push_back(quoted(name) + " in the form " + quoted(form_text(form.form)) + " for " +
                    engine::law_capabilities_text(form.capabilities));
  };
  for (const auto& [name, entry] : other.entries_) {
    add(entry);
    for (const distrib_compiled_form& form : entry.forms) note(name, form);
  }
  for (const auto& [name, forms] : other.waiting_) {
    static_cast<void>(entry(name));  // refuses a law that nobody has
    for (const distrib_compiled_form& form : forms) add_form(name, form), note(name, form);
  }
  return added;
}

namespace {
distrib_registry*& catalogue_in_use() {
  static distrib_registry own;
  static distrib_registry* in_use = &own;
  return in_use;
}
}  // namespace

distrib_registry& distrib_catalogue() { return *catalogue_in_use(); }

void detail_catalogue::use(distrib_registry& catalogue) { catalogue_in_use() = &catalogue; }

std::vector<described_parameter> described_parameters(const distrib_description& law,
                                                      const std::vector<std::string>& coordinates) {
  const distrib_catalogue_entry& entry = distrib_catalogue().entry(law.name);
  if (law.ordinal && law.name != "ordinal")
    throw model_error(model_error_code::not_applicable, {},
                      quoted(law.name) + " is not the ordinal law, so it takes no comparison of ordered categories");
  if (!law.reference.empty() &&
      std::ranges::none_of(entry.parameters, [](const distrib_parameter& p) { return p.extent == parameter_extent::per_label; }))
    throw model_error(model_error_code::not_applicable, {},
                      quoted(law.name) + " has no shares, so it takes no reference");
  std::vector<described_parameter> one;  // the parameters of one component
  if (entry.vector) {
    one = vector_parameters(entry, law, coordinates);
  } else {
    if (coordinates.size() > 1)
      throw model_error(model_error_code::length_mismatch, {},
                        quoted(law.name) + " is the law of one number, and " + std::to_string(coordinates.size()) +
                            " coordinates are given");
    for (const distrib_parameter& p : entry.parameters) one.push_back({p});
    for (described_parameter& mass : atom_masses(law)) one.push_back(std::move(mass));
  }

  std::vector<std::string> names;
  for (const described_parameter& p : one) {
    if (!p.bare_name.empty() && std::ranges::find(names, p.bare_name) == names.end()) names.push_back(p.bare_name);
    names.push_back(p.name);
  }
  for (const auto& [name, setting] : law.parameters)
    if (std::ranges::find(names, name) == names.end())
      throw model_error(model_error_code::unknown_name, {.parameter = name},
                        quoted(law.name) + " has no parameter " + quoted(name) + "; its parameters are " +
                            listed_names(names, name));
  std::erase_if(one, [&](const described_parameter& p) {
    auto at = law.parameters.find(p.name);
    if (at == law.parameters.end() && !p.bare_name.empty()) at = law.parameters.find(p.bare_name);
    return at != law.parameters.end() && at->second.state == hyper_state::hold;
  });

  if (!law.components) return one;
  std::vector<described_parameter> table;
  for (int k = 1; k <= law.components->count; ++k)
    for (described_parameter p : one) {
      p.component = k;
      table.push_back(std::move(p));
    }
  if (law.components->kind == component_kind::hidden_states)
    add_chain(table, *law.components);
  else
    add_component_weights(table, law.components->count);
  return table;
}

}  // namespace laplace::model
