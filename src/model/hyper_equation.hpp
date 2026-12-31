// The laws of a block with everything that is said of its hyperparameters. An equation enters as a hyperparameter that is
// estimated, so the names and the laws that cannot have one are refused by describe_block_law(), as for a setting. Shared by
// check() and lower_penalties().
#pragma once

#include <laplace/model/block_laws.hpp>
#include <laplace/model/description.hpp>

#include "name_list.hpp"

#include <algorithm>
#include <string>
#include <variant>

namespace laplace::model::detail_hyper {

inline bool has_own_laws(const coefficient_block& b) {
  return std::ranges::any_of(b.coordinates, [](const block_coordinate& c) { return c.law.has_value(); });
}

inline bool is_equation(const block_hyper& said) { return std::holds_alternative<term_sum>(said); }

// Fills `d.laws` for the coordinates `d.coordinates`; the levels of the block are independent.
// Throws model_error, whose sentence does not name the block.
inline void give_laws(const coefficient_block& b, block_description& d) {
  using detail_names::quoted;
  const auto setting = [](const block_hyper& said) {
    const auto* s = std::get_if<hyper_setting>(&said);
    return s ? *s : estimate_value();
  };
  if (!has_own_laws(b)) {
    distrib_description law = b.law.value_or(mvgaussian_distrib());
    for (const auto& [name, said] : b.hyper) law.hyper(name, setting(said));
    d.laws = {std::move(law)};
    return;
  }
  d.laws.clear();
  for (const block_coordinate& c : b.coordinates) d.laws.push_back(*c.law);
  if (b.coupling) d.score_correlation = b.coupling->correlation, d.student_coupling = b.coupling->name == "student";
  for (const auto& [name, said] : b.hyper) {
    std::size_t k = 0;
    while (k < d.coordinates.size() && !name.starts_with(d.coordinates[k] + ".")) ++k;
    if (k == d.coordinates.size() && b.coupling &&
        (name == "correlation" || name.starts_with("correlation[") || (d.student_coupling && name == "nu"))) {
      d.correlation_settings[name] = setting(said);
      continue;
    }
    if (k == d.coordinates.size())
      throw model_error(model_error_code::unknown_name, {},
                        "it has no hyperparameter " + quoted(name) + ": each coordinate has a law, and its hyperparameters "
                        "have the name of the coordinate in front, as in " + quoted(d.coordinates.front() + ".sigma") +
                        (d.student_coupling ? "; those of the coupling are `correlation` and `nu`"
                         : b.coupling       ? "; that of the coupling is `correlation`"
                                            : ""));
    const std::string own = name.substr(d.coordinates[k].size() + 1);
    if (is_equation(said) && d.laws[k].parameters.contains(own))
      throw model_error(model_error_code::contradictory_statement, {},
                        "its hyperparameter " + quoted(name) + " has a setting in the law and an equation");
    d.laws[k].hyper(own, setting(said));
  }
}

// The equation of a hyperparameter of the table made from `d`, or null. What is said of `sd[x]` counts before what is said
// of `sd`, as for the settings.
inline const term_sum* equation_of(const coefficient_block& b, const block_description& d, const block_hyperparameter& h) {
  if (h.law < 0) {  // of the correlation of the normal scores
    auto said = b.hyper.find(h.name);
    if (said == b.hyper.end() && !h.bare_name.empty()) said = b.hyper.find(h.bare_name);
    return said == b.hyper.end() ? nullptr : std::get_if<term_sum>(&said->second);
  }
  const std::string prefix = has_own_laws(b) ? d.coordinates[static_cast<std::size_t>(h.law)] + "." : "";
  // the table of a block with one law does not put the name of the coordinate in front
  const std::string own = h.name.starts_with(prefix) ? h.name.substr(prefix.size()) : h.name;
  const bool named = d.laws[static_cast<std::size_t>(h.law)].parameters.contains(own);
  const auto said = b.hyper.find(prefix + (named ? own : h.bare_name));
  return said == b.hyper.end() ? nullptr : std::get_if<term_sum>(&said->second);
}

}  // namespace laplace::model::detail_hyper
