// check(), third part: the role of every coefficient, the hyperparameters, what the fit maximizes, its options and where
// its starting values come from.
#include "curve_names.hpp"
#include "hyper_equation.hpp"
#include "name_list.hpp"
#include "optimizer_settings.hpp"
#include "ordinal_response.hpp"
#include "plan_checks.hpp"
#include "shared_rules.hpp"

#include <algorithm>
#include <cmath>

namespace laplace::model::detail_plan {

using detail_names::listed_names;
using detail_names::number_text;
using detail_names::quoted;
using code = model_error_code;

namespace {

template <class T>
bool is(const model_term& t) {
  return std::holds_alternative<T>(t.content);
}

const char* const has_law = "its coefficients have a law";
const char* const by_user = "chosen by the user";
const char* const of_likelihood = "a break-point term: maximum likelihood in the coefficients that the subjects share";
const char* const of_step = "a coefficient of a recursion";

distrib_description with_settings(distrib_description law, const hyper_settings& settings) {
  for (const auto& [name, setting] : settings) law.hyper(name, setting);
  return law;
}

std::vector<std::string> numbered(std::size_t count) {
  std::vector<std::string> names;
  for (std::size_t k = 1; k <= count; ++k) names.push_back(std::to_string(k));
  return names;
}

kink_kind kink_of(const std::string& law) {
  if (law == "scad" || law == "mcp") return kink_kind::no_density;
  if (law == "mvpowerexp1" || law == "mvpowerexp2") return kink_kind::radial;
  if (law == "powerexp") return kink_kind::cusp;
  return law == "laplace1" || law == "laplace2" || law == "enet" ? kink_kind::finite : kink_kind::none;
}

}  // namespace

// ---------------------------------------------------------------- roles

void plan_check::find_locations(const term_sum& sum) {
  for (const model_term& t : sum.terms) {
    if (const auto* v = std::get_if<value_content>(&t.content); v && feeds_location_.insert(v->value).second)
      find_locations(m_.values.at(v->value));
    if (const auto* c = std::get_if<block_coordinate_content>(&t.content))
      blocks_in_locations_.insert(c->block + "[" + c->coordinate + "]");
    for (const auto& [label, name] : t.shared_coefficients) shared_in_locations_.insert(name);
    curves_in_locations_.insert(detail_shared::shared_curve_of(t));
    for_each_inner_sum(t, [&](const term_sum& inner) { find_locations(inner); });
  }
}

void plan_check::add_role(const std::string& equation, const std::string& term, std::optional<coordinate_role> role,
                          const std::string& reason, std::int64_t count, std::vector<std::string> coefficients) {
  if (role == on_criterion) on_criterion_ += count;
  plan_.terms.push_back({equation, term, std::move(coefficients), role, reason});
}

void plan_check::assign_term(const placed& t, bool location, const std::string& why) {
  if (!assigned_.emplace(t.equation, t.term).second) return;
  const model_term& term = *t.term;
  if (is<offset_content>(term) || is<parameter_value_content>(term) || is<block_coordinate_content>(term) ||
      is<recursion_level_content>(term))
    return;  // no coefficients, or those of a block or of a recursion, which are read once
  const std::string name = term_identifier(term);
  const auto inner = [&](const term_sum& sum, const std::string& part) {
    assign_sum(sum, t.equation + "." + part, location, why);
  };
  if (const auto* f = std::get_if<formula_content>(&term.content)) {
    for (const nonlinear_parameter& p : f->parameters) inner(p.equation, p.name);
    return;
  }
  if (const auto* c = std::get_if<curve_content>(&term.content)) {
    for (const std::string& p : detail_curves::curve_table().at(c->name).parameters) {
      const auto said = std::ranges::find(c->parameters, p, &nonlinear_parameter::name);
      inner(said == c->parameters.end() ? term_sum(intercept_term()) : said->equation, p);
    }
    return;
  }
  if (const auto* c = std::get_if<score_driven_content>(&term.content)) return assign_step(levels_of(*c, t.equation));
  if (const auto* c = std::get_if<break_point_content>(&term.content)) {
    if (!by_subject_) return assign_common_break_points(t, location, why);
    for (const detail_shared::break_point_part& part : detail_shared::break_point_parts(*c)) inner(*part.equation, part.name);
    return;
  }
  if (const auto* s = std::get_if<smooth_of_content>(&term.content)) inner(s->argument, "argument");

  const bool penalized = is<smooth_content>(term) || is<tensor_smooth_content>(term) || is<random_content>(term) ||
                         is<penalized_content>(term) || is<smooth_of_content>(term);
  const std::string& shared_curve = detail_shared::shared_curve_of(term);
  const bool curve_counted = !shared_curve.empty() && !assigned_curves_.insert(shared_curve).second;  // at another place
  if (!shared_curve.empty()) location = curves_in_locations_.contains(shared_curve);
  if (penalized && !curve_counted) read_law_of(t);
  if (penalized && !is<random_content>(term))
    penalized_beside_.push_back({"equation of " + quoted(t.equation) + ", term " + quoted(name), t.equation, name});
  const bool likelihood = options_.method == fit_method::penalized_likelihood;
  if (likelihood && (term.assigned_role == on_criterion ||
                     std::ranges::any_of(term.coefficient_roles, [](const auto& r) { return r.second == on_criterion; })))
    refuse(code::contradictory_statement, {"equation of " + quoted(t.equation) + ", term " + quoted(name), t.equation, name},
           "its coefficients are put on the criterion, and the options ask for the penalized likelihood, which has none");

  if (by_subject_ && !penalized && !(restricted() && location) &&
      (term.assigned_role == integrated ||
       std::ranges::any_of(term.coefficient_roles, [](const auto& r) { return r.second == integrated; })))
    refuse(code::not_applicable, {"equation of " + quoted(t.equation) + ", term " + quoted(name), t.equation, name},
           restricted() ? "the restricted likelihood of a model with a break-point term integrates only the coefficients that feed the "
                          "location"
                        : "with a break-point term the effects of the subjects are integrated and every other coefficient is estimated by "
                          "maximum likelihood",
           "Leave the role out");

  // single coefficients first, those with one role together
  std::vector<std::string> held, inside, outside;
  for (const auto& [label, value] : term.held_coefficients) held.push_back(label);
  for (const auto& [label, role] : term.coefficient_roles) (role == integrated ? inside : outside).push_back(label);
  const auto single = [&](std::vector<std::string>& labels, std::optional<coordinate_role> role, const char* reason) {
    const auto n = static_cast<std::int64_t>(labels.size());
    if (n) add_role(t.equation, name, role, reason, n, std::move(labels));
  };
  const std::int64_t count = is<random_content>(term) ? 1 : curve_counted ? 0 : coefficients_of(t);
  std::int64_t others = count - static_cast<std::int64_t>(term.held_coefficients.size() + term.coefficient_roles.size());
  single(held, {}, "held");
  single(inside, integrated, by_user);
  single(outside, on_criterion, by_user);
  for (const auto& [label, shared] : term.shared_coefficients) {
    const bool counted = !shared_assigned_.insert(shared).second;  // it has its coordinate in another term
    if (const auto said = term.coefficient_roles.find(label); said != term.coefficient_roles.end()) {
      if (counted && said->second == on_criterion) --on_criterion_;
      continue;
    }
    if (term.held_coefficients.contains(label)) continue;
    const bool in_location = shared_in_locations_.contains(shared);
    const bool inner = likelihood || in_location;
    add_role(t.equation, name, term.assigned_role ? term.assigned_role : std::optional(inner ? integrated : on_criterion),
             (term.assigned_role ? std::string(by_user)
              : likelihood       ? "the penalized likelihood has no criterion"
              : in_location      ? "it feeds a location"
                                 : why) + "; shared as " + quoted(shared),
             counted ? 0 : 1, {label});
    --others;
  }
  if ((is<intercept_content>(term) || is<linear_content>(term)) && others <= 0) return;  // each was named
  if (!term.held_values.empty()) return add_role(t.equation, name, {}, "held", others);
  // what the penalty of a smooth leaves free is like a coefficient without a law
  const bool curve = is<smooth_content>(term) || is<tensor_smooth_content>(term);
  if (curve && !likelihood && !by_subject_ && term.held_coefficients.empty() && term.coefficient_roles.empty() &&
      (term.assigned_role ? term.assigned_role == on_criterion : !location)) {
    std::vector<std::string> labels;
    const std::int64_t of_curve = free_functions_of(t);
    for (std::int64_t k = 1; k <= of_curve; ++k) labels.push_back("free[" + std::to_string(k) + "]");
    const std::string& by = is<smooth_content>(term) ? std::get<smooth_content>(term.content).options.by
                                                     : std::get<tensor_smooth_content>(term.content).options.by;
    const std::int64_t free = of_curve * (!by.empty() && data_->kind(by) == column_kind::factor ? levels_used(by) : 1);
    const std::string also = shared_curve.empty() ? "" : "; shared as " + quoted(shared_curve);
    if (free > 0) add_role(t.equation, name, on_criterion, (term.assigned_role ? by_user : why) + also, curve_counted ? 0 : free, std::move(labels));
    add_role(t.equation, name, integrated, has_law + also, curve_counted ? 0 : others - free);
    plan_.terms.back().free_on_criterion = true;
    return;
  }
  if (term.assigned_role) return add_role(t.equation, name, term.assigned_role, by_user, others);
  if (penalized) return add_role(t.equation, name, integrated, has_law, others);
  if (by_subject_ && !restricted()) return add_role(t.equation, name, on_criterion, of_likelihood, others);
  if (likelihood) return add_role(t.equation, name, integrated, "the penalized likelihood has no criterion", others);
  if (location) return add_role(t.equation, name, integrated, "it feeds a location", others);
  add_role(t.equation, name, on_criterion, why, others);
}

// The place of a slope has a coordinate, which is on the criterion exactly when the coefficients of its change are: they have
// one role then. That of a jump is held.
void plan_check::assign_common_break_points(const placed& t, bool location, const std::string& why) {
  const auto& c = std::get<break_point_content>(t.term->content);
  const bool slope = c.options.kind == break_point_change::slope;
  const coordinate_role by_default = options_.method == fit_method::penalized_likelihood || location ? integrated : on_criterion;
  std::set<coordinate_role> roles;  // of the coefficients of the change
  for (const detail_shared::break_point_part& part : detail_shared::break_point_parts(c)) {
    const std::string equation = t.equation + "." + part.name;
    if (part.is_position) {
      if (roles.size() > 1)
        refuse(code::unsupported_combination, {"equation of " + quoted(t.equation) + ", term " + quoted(term_identifier(*t.term)), t.equation,
                                               term_identifier(*t.term)},
               "the coefficients of the change at " + quoted(part.name) + " have two roles, and with a place common to all the rows they have one",
               "Give all of them the same role");
      if (slope && !part.equation->terms.empty())
        add_role(equation, term_identifier(part.equation->terms.front()), roles.empty() ? by_default : *roles.begin(),
                 "it is a place, which follows the coefficients of its change", 1);
      jump_integrated_ = jump_integrated_ || (!slope && roles.contains(integrated));
      roles.clear();
      continue;
    }
    for (const placed& one : placed_terms(*part.equation, equation)) {
      const model_term& term = *one.term;
      if ((!is<intercept_content>(term) && !is<linear_content>(term)) || !term.held_values.empty()) continue;
      for (const auto& [label, role] : term.coefficient_roles) roles.insert(role);
      if (coefficients_of(one) > std::ssize(term.coefficient_roles) + std::ssize(term.held_coefficients))
        roles.insert(term.assigned_role.value_or(by_default));
    }
    assign_sum(*part.equation, equation, location, why);
  }
}

void plan_check::assign_sum(const term_sum& sum, const std::string& equation, bool location, const std::string& why) {
  for (const placed& t : placed_terms(sum, equation))
    // a value has one role for all that read it: that of the location if it feeds one
    assign_term(t, location || feeds_location_.contains(t.equation), why);
}

void plan_check::assign_step(const std::map<std::string, recursion_level>& levels) {
  static const term_sum constant{intercept_term()};
  for (const auto& [parameter, level] : levels) {
    const auto row = std::ranges::find(rows_, parameter, &law_row::name);
    const bool location = row != rows_.end() && row->location;
    const auto lags = [&](const char* letter, const std::map<std::string, std::vector<int>>& drivers) {
      std::map<std::string, std::vector<int>> all = drivers;
      if (!all.contains(parameter)) all[parameter] = {1};
      for (const auto& [from, list] : all)
        for (const int lag : list) {
          const std::string name =
              std::string(letter) + "[" + (from == parameter ? "" : from + ", ") + std::to_string(lag) + "]";
          const auto said = level.coefficients.find(name);
          assign_sum(said == level.coefficients.end() ? constant : said->second, parameter + "." + name, false, of_step);
        }
    };
    lags("kappa", level.score_of);
    lags("xi", level.level_of);
    const std::string why = "it feeds " + quoted(parameter) + ", which is not a location";
    assign_sum(level.inside, parameter + ".step", location, why);
    if (level.start) assign_sum(level.start->equation, parameter + ".start", location, why);
  }
}

void plan_check::assign_flat_block(const std::string& name, const coefficient_block& b) {
  const bool likelihood = options_.method == fit_method::penalized_likelihood;
  if (likelihood && b.assigned_role == on_criterion)
    refuse(code::contradictory_statement, {"block " + quoted(name), {}, name},
           "its coefficients are put on the criterion, and the options ask for the penalized likelihood, which has none");
  std::vector<std::string> coordinates;
  for (int k = 1; k <= b.size; ++k) coordinates.push_back(std::to_string(k));
  for (const block_coordinate& c : b.coordinates) coordinates.push_back(c.name);
  const std::vector<std::string> labels = detail_shared::coefficient_labels(b);
  const std::size_t size = coordinates.size();
  for (std::size_t i = 0; i < labels.size(); ++i) {
    const std::string& label = labels[i];
    if (b.held_coefficients.contains(label)) {
      add_role({}, name, {}, "held", 1, {label});
      continue;
    }
    if (b.assigned_role) {
      add_role({}, name, b.assigned_role, by_user, 1, {label});
      continue;
    }
    if (likelihood) {
      add_role({}, name, integrated, "the penalized likelihood has no criterion", 1, {label});
      continue;
    }
    const bool location = blocks_in_locations_.contains(name + "[" + coordinates[i % size] + "]");
    add_role({}, name, location ? integrated : on_criterion,
             location ? "it feeds a location" : "it feeds no location", 1, {label});
  }
}

void plan_check::assign_roles() {
  for (const law_row& row : rows_)
    if (row.location && row.terms()) find_locations(*row.terms());
  static const term_sum constant{intercept_term()};
  for (const law_row& row : rows_)
    if (!row.held)
      assign_sum(row.terms() ? *row.terms() : constant, row.name, row.location,
                 row.parameter ? "it feeds " + quoted(row.parameter->name) + ", which is not a location"
                               : "it feeds a weight of the components");
  if (chain_) {
    const int states = component_count();
    for (int from = 1; from <= states; ++from)
      for (int to = 1; to <= states; ++to) {
        if (from == to) continue;
        const auto said = m_.transitions.find({from, to});
        assign_sum(said == m_.transitions.end() ? constant : said->second,
                   "transition[" + std::to_string(from) + ", " + std::to_string(to) + "]", false, "it feeds a transition");
      }
    if (m_.distrib->components->initial == chain_initial_law::free)
      for (int k = 1; k < states; ++k)
        assign_sum(constant, "initial_state[" + std::to_string(k) + "]", false, "it feeds the law of the first state");
  }
  for (const auto& [name, r] : m_.recursions) {
    std::map<std::string, recursion_level> levels = r.levels;
    for (auto& [parameter, level] : levels)
      if (!level.start) level.start = r.start;
    assign_step(levels);
  }
  for (const auto& [equation, term] : assigned_)
    if (m_.values.contains(equation)) values_in_predictors_.insert(equation);
  for (const auto& [name, b] : m_.blocks) {
    if (detail_shared::is_flat(b)) {
      assign_flat_block(name, b);
      continue;
    }
    add_role({}, name, integrated, has_law, 1);
    read_block(name, b);
  }
  std::set<std::string> shared;
  for (const planned_hyperparameter& h : plan_.hyperparameters)
    if (h.state == hyper_state::estimate && h.terms.empty() && (h.shared_name.empty() || shared.insert(h.shared_name).second)) ++estimated_;
}

// ---------------------------------------------------------------- the laws of the coefficients

void plan_check::read_law(const planned_hyperparameter& place, const block_description& block, const coefficient_block* b,
                          bool groups) {
  const std::string where = place.equation.empty() ? (m_.blocks.contains(place.term) ? "block " : "terms joined as ")
                                                   : "equation of " + quoted(place.equation) + ", term ";
  const check_place at{where + quoted(place.term), place.equation, place.term};
  attempt(at, [&] {
    const block_law_table table = describe_block_law(block);
    if (groups && table.laws.front().form != block_law_form::elliptical &&
        detail_shared::known_precision_matrix(block.laws.front()).empty())
      refuse(code::not_applicable, at,
             "its columns are in groups, and the law " + quoted(block.laws.front().name) +
                 " gives independent coefficients, on which groups have no effect",
             "Leave the groups out, or use a joint law such as `group_lasso`");
    for (const block_hyperparameter& h : table.hyperparameters) {
      planned_hyperparameter one = place;
      one.name = h.name;
      one.state = h.setting.state;
      one.shared_name = h.setting.shared_name;
      if (one.state == hyper_state::candidates) {
        const hyper_setting& c = h.setting;
        one.candidates = c.data_grid ? c.data_grid->count : c.grid ? c.grid->count : static_cast<std::int64_t>(c.values.size());
        data_grid_ = data_grid_ || c.data_grid;
      }
      if (const term_sum* equation = b ? detail_hyper::equation_of(*b, block, h) : nullptr) read_equation(one, *equation, at);
      plan_.hyperparameters.push_back(std::move(one));
    }
    if (const std::string why = why_no_points(table); !why.empty()) without_points_.emplace_back(at, why);
    for (std::size_t k = 0; k < table.laws.size(); ++k)
      if (const kink_kind kind = kink_of(table.laws[k].law); kind != kink_kind::none)
        kinks_.push_back({block.laws[k].name, kind, at});
  });
}

void plan_check::read_law_of(const placed& t) {
  planned_hyperparameter place{.equation = t.equation, .term = term_identifier(*t.term)};
  const auto curves = [&](const std::string& by, const hyper_settings& settings,
                          const std::vector<std::string>& variables, bool common_to_levels) {
    const int matrices = std::max<int>(1, static_cast<int>(variables.size()));
    const auto read = [&](const std::vector<std::string>& levels, const std::string& level) {
      const std::string where = place.equation.empty() ? (m_.blocks.contains(place.term) ? "block " : "terms joined as ")
                                                       : "equation of " + quoted(place.equation) + ", term ";
      const check_place at{where + quoted(place.term), place.equation, place.term};
      hyper_settings own;
      if (attempt(at, [&] { own = detail_shared::curve_settings(settings, variables, levels, level); }))
        read_law(place, {.laws = {with_settings(named_distrib("quadratic"), own)}, .coordinates = {"basis"},
                         .matrices = matrices});
    };
    if (by.empty() || common_to_levels || data_->kind(by) != column_kind::factor) return read({}, {});
    std::set<double> levels;
    for (const std::int64_t row : kept_) levels.insert(numbers(by)[static_cast<std::size_t>(row)]);
    std::vector<std::string> labels;
    for (const double level : levels) labels.push_back(data_->labels(by)[static_cast<std::size_t>(level)]);
    for (const std::string& label : labels) {
      place.part = by + "[" + label + "]";
      read(labels, label);
    }
  };
  if (const auto* s = std::get_if<smooth_content>(&t.term->content)) {
    curves(s->options.by, s->options.hyper, {}, s->options.common_to_levels);
  } else if (const auto* surface = std::get_if<tensor_smooth_content>(&t.term->content)) {
    curves(surface->options.by, surface->options.hyper,
           surface->options.common_to_margins ? std::vector<std::string>{} : surface->columns,
           surface->options.common_to_levels);
  } else if (const auto* of_value = std::get_if<smooth_of_content>(&t.term->content)) {
    curves({}, of_value->options.hyper, {}, false);
  } else if (const auto* effects = std::get_if<random_content>(&t.term->content)) {
    distrib_description law = effects->options.law.value_or(mvgaussian_distrib());
    if (effects->options.structure) law.structure = effects->options.structure;
    read_law(place, {.laws = {with_settings(std::move(law), effects->options.hyper)}, .coordinates = effects->columns});
  } else {
    const auto& p = std::get<penalized_content>(t.term->content);
    if (!p.joined_name.empty()) {  // the coefficients of a column in all the terms are one copy of the law
      if (!joined_done_.insert(p.joined_name).second) return;
      if (!p.options.weights.empty() || !p.options.groups.empty() || p.options.difference_order || p.law.name == "quadratic")
        return refuse(code::unsupported_combination, {"terms joined as " + quoted(p.joined_name), {}, p.joined_name},
                      "their law joins the coefficients of a column, and takes no weights, groups, differences or matrix");
      std::vector<std::string> equations = joined_equations(p.joined_name);
      if (equations.empty()) equations = numbered(static_cast<std::size_t>(joined_.at(p.joined_name).second));
      return read_law({.equation = {}, .term = p.joined_name}, {.laws = {p.law}, .coordinates = std::move(equations)});
    }
    const penalized_term_options& o = p.options;
    const check_place at{"equation of " + quoted(place.equation) + ", term " + quoted(place.term), place.equation, place.term};
    if (!o.groups.empty()) {
      if (o.difference_order || !o.weights.empty())
        refuse(code::unsupported_combination, at, "groups cannot be together with weights or differences in this version");
      std::map<int, std::size_t> size_of;
      for (const int g : o.groups) ++size_of[g];
      std::set<std::size_t> sizes;
      for (const auto& [group, size] : size_of) sizes.insert(size);
      if (sizes.size() > 1 && p.law.name != "group_lasso")
        return refuse(code::unsupported_combination, at,
                      "its groups have different numbers of columns, and the law " + quoted(p.law.name) +
                          " has parameters that depend on that number",
                      "Give the groups the same number of columns, or use the law `group_lasso`");
      for (const std::size_t size : sizes) {
        if (sizes.size() > 1) place.part = "groups of " + std::to_string(size);
        read_law(place, {.laws = {p.law}, .coordinates = numbered(size)}, nullptr, true);
      }
      return;
    }
    block_description block{.laws = {p.law}, .coordinates = {}, .difference_order = o.difference_order.value_or(0)};
    for (const double w : o.weights)
      if (w != 0.0) block.weights.push_back(w);
    if (!o.weights.empty() && block.weights.empty())
      return refuse(code::contradictory_statement, at, "every weight of the penalty is zero",
                    "Use a linear term for these columns, which has no penalty");
    block.coordinates = numbered(o.weights.empty() ? static_cast<std::size_t>(coefficients_of(t)) : block.weights.size());
    read_law(place, block);
  }
}

void plan_check::read_block(const std::string& name, const coefficient_block& b) {
  const check_place at{"block " + quoted(name), {}, name};
  block_description block;
  block.coordinates = numbered(static_cast<std::size_t>(b.size));
  for (const block_coordinate& c : b.coordinates) block.coordinates.push_back(c.name);
  const planned_hyperparameter place{.equation = {}, .term = name};
  if (b.across_levels) {
    hyper_settings settings;
    for (const auto& [parameter, said] : b.hyper) {
      if (detail_hyper::is_equation(said))
        return refuse(code::unsupported_combination, at,
                      "one copy of its law spans the levels, so its hyperparameter " + quoted(parameter) +
                          " cannot change with the level",
                      "Estimate it or hold it");
      settings.emplace(parameter, std::get<hyper_setting>(said));
    }
    // one copy of the law spans the levels, for each coordinate
    distrib_description law = with_settings(b.law.value_or(mvgaussian_distrib()), settings);
    const bool independent = law.structure && law.structure->name == "diagonal";
    if (detail_hyper::has_own_laws(b) || law.name != "mvgaussian" || (block.coordinates.size() > 1 && !independent))
      return refuse(code::unsupported_combination, at,
                    "its levels depend on each other, and the law of its coordinates is not Gaussian and independent",
                    "Give the block the law `mvgaussian` with the structure `diagonal`, or a block for each coordinate");
    const structure_description& across = b.across_levels->structure;
    law.structure = across.name == "ar1_correlation" ? common_scale_structure(across) : across;
    const std::vector<std::string> levels = numbered(static_cast<std::size_t>(levels_used(b.by)));
    const hyper_settings all = law.parameters;
    for (const std::string& coordinate : block.coordinates) {
      planned_hyperparameter own = place;
      if (block.coordinates.size() > 1) {  // `sd[slope]` is the `sd` of the coordinate `slope`
        own.part = coordinate;
        law.parameters.clear();
        const std::string suffix = "[" + coordinate + "]";
        for (const auto& [parameter, setting] : all)
          if (!parameter.ends_with("]")) law.hyper(parameter, setting);
        for (const auto& [parameter, setting] : all)
          if (parameter.ends_with(suffix)) law.hyper(parameter.substr(0, parameter.size() - suffix.size()), setting);
      }
      read_law(own, {.laws = {law}, .coordinates = levels});
    }
    return;
  }
  if (!attempt(at, [&] { detail_hyper::give_laws(b, block); })) return;
  read_law(place, block, &b);
}

// The coefficients of an equation are on the criterion in the place of the hyperparameter.
void plan_check::read_equation(planned_hyperparameter& h, const term_sum& equation, const check_place& at) {
  equations_ = true;
  const std::string name = h.term + "." + h.name;
  h.state = hyper_state::hold;  // unless a coefficient is estimated
  assign_sum(equation, name, false, "it feeds a hyperparameter");
  for (const placed& t : placed_terms(equation, name)) {
    const std::string term = term_identifier(*t.term);
    h.terms.push_back(term);
    if (!is<offset_content>(*t.term) && values_in_predictors_.contains(t.equation))
      refuse(code::unsupported_combination, at,
             "the equation of " + quoted(h.name) + " reads the value " + quoted(t.equation) +
                 ", which an equation of the model reads too: its coefficients would be on the criterion and in the "
                 "predictors at once",
             "Declare another value with the same terms");
    for (const planned_term& p : plan_.terms) {
      if (p.equation != t.equation || p.term != term || !p.role) continue;
      h.state = hyper_state::estimate;
      if (p.role == integrated && p.reason == by_user)
        refuse(code::not_applicable, at,
               "the equation of " + quoted(h.name) + ", term " + quoted(term) +
                   ": its coefficients are on the criterion and cannot be integrated");
    }
  }
}

// ---------------------------------------------------------------- what is maximized

// As a component empties, the integral over its coefficients grows without end, and the criterion falls: with nothing else
// that needs it, a law with components is fitted by maximum likelihood.
void plan_check::choose_likelihood() {
  if (component_count() == 0 || options_.method || estimated_ > 0 || on_criterion_ == 0 || compares_by_criterion()) return;
  const auto chosen = [](const planned_term& t) { return t.role == on_criterion && t.reason == by_user; };
  if (std::ranges::any_of(plan_.terms, chosen)) return;
  // a hyperparameter with an equation is estimated through its coefficients
  const auto estimated = [](const planned_hyperparameter& h) { return h.state == hyper_state::estimate; };
  if (std::ranges::any_of(plan_.hyperparameters, estimated)) return;
  for (std::size_t k = plan_.terms.size(); k-- > 0;) {  // the free part of a smooth is then one with the rest
    if (!plan_.terms[k].free_on_criterion) continue;
    plan_.terms[k].free_on_criterion = false;
    if (k > 0 && plan_.terms[k - 1].role == on_criterion && plan_.terms[k - 1].equation == plan_.terms[k].equation &&
        plan_.terms[k - 1].term == plan_.terms[k].term)
      plan_.terms.erase(plan_.terms.begin() + static_cast<std::ptrdiff_t>(--k));
  }
  for (planned_term& t : plan_.terms)
    if (t.role == on_criterion) t.role = integrated, t.reason = "a law with components is fitted by maximum likelihood";
  on_criterion_ = 0;
  remark("components_by_maximum_likelihood",
         "The law has components and no hyperparameter is estimated: every coefficient is fitted by maximum likelihood. A "
         "standard deviation is then the root of the mean of the squared residuals, without the correction for the coefficients "
         "of the mean that the marginal criterion gives.");
}

void plan_check::choose_route() {
  const std::string criterion = number_of(estimated_, "estimated hyperparameter") + " and " +
                                number_of(on_criterion_, "coefficient") + " on the criterion";
  if (by_subject_) {
    plan_.route = fit_route::break_points;
    plan_.route_reason = "a break-point term" + (groupings_.empty() ? "" : " with effects of " + quoted(*groupings_.begin()));
    if (options_.method == fit_method::penalized_likelihood)
      refuse(code::not_applicable, {"option `method`"},
             "a model with a break-point term is fitted by maximum likelihood, or by restricted likelihood with `marginal_laplace`",
             "Leave it out");
    if (restricted()) check_restricted_likelihood();
    add_count("numbers on the criterion", estimated_ + on_criterion_, {});
    return remark_break_points();
  }
  const bool compared = compares_by_criterion();
  const bool something = estimated_ + on_criterion_ > 0 || compared;
  if (!options_.method) {
    plan_.route = something ? fit_route::marginal_criterion : fit_route::penalized_likelihood;
    plan_.route_reason = something               ? criterion
                         : component_count() > 0 ? "the law has components and no hyperparameter is estimated"
                                                 : "no hyperparameter is estimated and no coefficient is on the criterion";
  } else {
    plan_.route = options_.method == fit_method::penalized_likelihood ? fit_route::penalized_likelihood
                                                                     : fit_route::marginal_criterion;
    plan_.route_reason = by_user;
    if (plan_.route == fit_route::marginal_criterion && !something)
      refuse(code::not_applicable, {},
             "the options ask for the marginal criterion, and nothing is on it: no hyperparameter is estimated and no "
             "coefficient is on the criterion",
             "Leave `method` out");
  }
  if (plan_.route == fit_route::penalized_likelihood) {
    for (const planned_hyperparameter& h : plan_.hyperparameters)
      if (h.state == hyper_state::estimate)
        refuse(code::missing_statement, {},
               quoted(h.name) + " of " + quoted(h.term) + " is estimated, and the penalized likelihood has no criterion for it",
               "Hold it, or use `marginal_laplace`", {.parameter = h.equation, .term = h.term});
    if (with_break_point_) remark_common_break_points();
    return;
  }
  if (with_break_point_) remark_common_break_points();
  if (jump_integrated_ && !kinks_.empty())
    refuse(code::unsupported_combination, {},
           "the marginal criterion integrates the coefficients of a jump at a place common to all the rows and those of a penalty "
           "with kinks, which is not in this version",
           "Give the change the role `on_criterion`; or hold the hyperparameters and use `method = penalized_likelihood`");
  add_count("numbers on the criterion", estimated_ + on_criterion_, {});
  // the pass of a chain with constant moves; every limit of the criterion on such a chain is here
  if (plan_.step == recursion_step_choice::several_states && estimated_ + on_criterion_ > long_chain_criterion_limit)
    refuse(code::capacity_exceeded, {},
           "a chain of hidden states with constant transitions holds " + std::to_string(long_chain_criterion_limit) +
               " numbers on the criterion in this version, and here " + criterion,
           estimated_ == 0 ? "Leave `method` and the roles out: the model is then fitted by maximum likelihood"
                           : "Hold the hyperparameters, and the model is fitted by maximum likelihood; or use fewer hidden "
                             "states; or give the coefficients the role `integrated`, and starts by hand",
           {.capacity = exceeded_capacity("criterion_numbers", estimated_ + on_criterion_,
                                          long_chain_criterion_limit)});
  if (component_count() > 0)
    remark("components_without_minimum",
           "The marginal criterion of a law with components has no minimum: it falls without end as a component "
           "empties, and the fit looks for a minimum with every component in use.");
  if (estimated_ + on_criterion_ > 10)
    remark("many_criterion_numbers", "The criterion is maximized over " + std::to_string(estimated_ + on_criterion_) +
                                         " numbers, which takes many evaluations.");
}

void plan_check::remark_slopes_without_line() {
  // the slope before the first break-point is that of a linear term of the same equation
  const std::function<void(const term_sum&, const std::string&)> walk = [&](const term_sum& sum, const std::string& equation) {
    const std::vector<placed> terms = placed_terms(sum, equation);
    for (const placed& t : terms) {
      if (is<formula_content>(*t.term) || is<curve_content>(*t.term))
        for_each_inner_sum(*t.term, [&](const term_sum& inner) { walk(inner, t.equation); });
      const auto* c = std::get_if<break_point_content>(&t.term->content);
      if (!c || c->options.kind == break_point_change::jump) continue;
      if (std::ranges::none_of(terms, [&](const placed& other) {
            const auto* l = std::get_if<linear_content>(&other.term->content);
            return l && std::ranges::find(l->columns, c->column) != l->columns.end();
          }))
        remark("slope_without_linear_term",
               "The equation of " + quoted(t.equation) + " has a change of slope in " + quoted(c->column) +
                   " and no linear term of it: the slope before the first break-point is then zero on average.");
    }
  };
  for (const law_row& row : rows_)
    if (row.terms()) walk(*row.terms(), row.name);
}

bool plan_check::is_equation_constant(const model_term& t) const {
  if (is<intercept_content>(t)) return true;
  const auto* lin = std::get_if<linear_content>(&t.content);
  return lin && lin->options.coding == factor_coding::full &&
         std::ranges::any_of(lin->columns, [&](const std::string& col) { return data_->kind(col) == column_kind::factor; });
}

bool plan_check::is_constant_on_criterion(const std::string& equation, const model_term& t) const {
  if (!is_equation_constant(t)) return false;
  const std::string id = term_identifier(t);
  return std::ranges::any_of(plan_.terms, [&](const planned_term& pt) {
    return pt.equation == equation && pt.term == id && pt.role == coordinate_role::on_criterion;
  });
}

void plan_check::remark_columns_not_centered() {
  if (plan_.route != fit_route::marginal_criterion) return;
  const auto start_of = [&](const std::string& equation) {  // of the recursion of the equation; stationary without one
    for (const auto& [other_eq, other_term] : assigned_) {
      if (other_eq != equation) continue;
      if (const auto* sd = std::get_if<score_driven_content>(&other_term->content);
          sd && sd->options.start)
        return sd->options.start->kind;
    }
    for (const auto& [name, r] : m_.recursions) {
      const auto at = r.levels.find(equation);
      if (at == r.levels.end()) continue;
      const std::optional<recursion_start>& start = at->second.start ? at->second.start : r.start;
      if (start) return start->kind;
    }
    return recursion_start_kind::stationary;
  };
  for (const auto& [equation, term] : assigned_) {
    const auto* p = std::get_if<penalized_content>(&term->content);
    if (!p || !p->options.centered) continue;
    const model_term* constant = nullptr;
    for (const auto& [other_eq, other_term] : assigned_) {
      if (other_eq == equation && other_term != term && is_equation_constant(*other_term)) {
        constant = other_term;
        break;
      }
    }
    if (!constant) continue;
    const std::string prefix = "The means of the columns of " + quoted(term_identifier(*term)) +
                               " in the equation of " + quoted(equation) + " are not subtracted, because ";
    if (!constant->held_values.empty() || !constant->held_coefficients.empty()) {
      remark("columns_not_centered_held_constant", prefix + "the constant of the equation is held at a value.");
      continue;
    }
    // an estimated start takes the shift with an integrated constant; a given one never does
    const recursion_start_kind start = start_of(equation);
    if (start == recursion_start_kind::given ||
        (start == recursion_start_kind::free && is_constant_on_criterion(equation, *constant))) {
      remark("columns_not_centered_start",
             prefix + "the recursion has a start of its own, and the fit depends on the origin of these columns. "
                      "Subtract their means in the data, or give the recursion a stationary start.");
      continue;
    }
    const bool shared_elsewhere = std::ranges::any_of(constant->shared_coefficients, [&](const auto& sc) {
      return std::ranges::any_of(assigned_, [&](const auto& other) {
        return other.first != equation &&
               std::ranges::any_of(other.second->shared_coefficients,
                                   [&](const auto& os) { return os.second == sc.second; });
      });
    });
    if (shared_elsewhere)
      remark("columns_not_centered_shared_constant", prefix + "another equation reads the same constant.");
  }
}

void plan_check::remark_common_break_points() {
  remark_slopes_without_line();
  const bool jump = std::ranges::any_of(break_points_, [](const placed& t) {
    return std::get<break_point_content>(t.term->content).options.kind != break_point_change::slope;
  });
  if (jump)
    remark("jump_place_taken_as_known",
           "The place of a jump is taken as known in the standard errors: the likelihood does not change while the place "
           "moves between two values of its column, and jumps when it passes one.");
  remark("places_counted_in_criteria",
         "The information criteria count one number for each place of a break-point common to all the rows. A model with "
         "one break-point more is not compared by a likelihood ratio with its usual law.");
}

// The engine also computes it by weighted points; the model layer asks for that only with effects of another law or equation.
void plan_check::check_restricted_likelihood() {
  int count = 0;
  for (const placed& t : break_points_) count += std::get<break_point_content>(t.term->content).options.count;
  const std::string with = break_points_.size() > 1       ? "several break-point terms"
                           : count > 2                    ? std::to_string(count) + " break-points"
                           : weights_                     ? "weights"
                           : entry_->name != "gaussian1"  ? "the law " + quoted(entry_->name)
                                                          : "";
  if (!with.empty())
    refuse(code::unsupported_combination, {"option `method`"},
           "the restricted likelihood takes one term with one or two break-points of each subject, the law `gaussian1` and no "
           "weights: with " + with + " the effects of a subject are integrated by weighted points, and by points it is not "
           "reliable where the standard deviation of a position is small",
           "Leave `method` out: the model is then fitted by maximum likelihood");
}

void plan_check::remark_break_points() {
  if (restricted()) {
    remark("restricted_likelihood",
           "The fit is by restricted likelihood: after a fit by maximum likelihood the coefficients that feed the location "
           "are integrated too, by the Laplace approximation. Its log-likelihood is comparable only with that of a "
           "model that integrates the same coefficients.");
    const break_point_fit_settings used = options_.break_points.value_or(break_point_fit_settings{});
    if (used.intervals && !std::holds_alternative<engine::wald_statistic>(used.interval.statistic))
      remark("intervals_by_maximum_likelihood",
             "The intervals of the average positions are by maximum likelihood; those of `wald_statistic` are by "
             "restricted likelihood.");
  } else {
    remark("subjects_by_maximum_likelihood",
           "The fit is by maximum likelihood in the coefficients that the subjects share: its log-likelihood is not "
           "comparable with the marginal criterion of a model without break-points.");
  }
  int count = 0;
  for (const placed& t : break_points_) count += std::get<break_point_content>(t.term->content).options.count;
  // what the engine's exact route does not take, or takes more slowly than the points
  if (entry_->name != "gaussian1" || weights_ || break_points_.size() > 1 || count > 2) {
    remark("integral_by_points",
           "The integral over the effects of a subject is computed by weighted points, and the fit can take minutes: the "
           "faster route is for one term with one or two break-points and the law `gaussian1` without weights.");
    const int points = options_.break_points.value_or(break_point_fit_settings{}).points;
    if (points < break_point_fit_settings{}.points)
      remark("few_points",
             "The option `points` asks for " + std::to_string(points) + " points of each subject, fewer than the " +
                 std::to_string(break_point_fit_settings{}.points) +
                 " of the default. The estimates hold well before the standard errors do: in a Poisson model of 40 "
                 "subjects a standard error was 12 per cent off with 1024 points, and none more than 1.4 per cent with 4096.");
  }
  remark_slopes_without_line();
  if (groupings_.empty()) return;
  std::set<std::string> columns;
  for (const placed& t : break_points_) columns.insert(std::get<break_point_content>(t.term->content).column);
  for (const std::string& column : columns) {
    const std::vector<double>&z = numbers(column), &subject = numbers(*groupings_.begin());
    std::set<double> subjects;
    std::set<std::pair<double, double>> values;
    for (const std::int64_t row : kept_) {
      const auto i = static_cast<std::size_t>(row);
      subjects.insert(subject[i]), values.emplace(subject[i], z[i]);
    }
    if (values.size() < 3 * subjects.size())
      remark("few_values_by_subject",
             "The subjects have fewer than 3 different values of " + quoted(column) +
                 " on average, which say little of where a change happens.");
  }
}

void plan_check::check_kinks() {
  if (plan_.route == fit_route::break_points) {
    for (const kinked& k : kinks_)
      refuse(code::unsupported_combination, k.at,
             "the law " + quoted(k.law) + " has a kink, and the effects of the subjects have a smooth law with a break-point term in "
             "this version",
             "Use a smooth law, such as `mvgaussian`");
    return;
  }
  if (plan_.route == fit_route::penalized_likelihood) return;
  for (const kinked& k : kinks_) {
    if (const std::string why = off_criterion(k.kind); !why.empty())
      refuse(code::unsupported_combination, k.at,
             "the law " + quoted(k.law) + " is not on the marginal criterion in this version: " + why,
             "Use `method = penalized_likelihood`, with every hyperparameter held");
  }
}

// ---------------------------------------------------------------- options

// what keeps the expected information out of the determinant and of the inner fit; empty: nothing
std::string plan_check::part_without_expected() const {
  return recursion_ ? "a score-driven recursion" : chain_ ? "hidden states" : classes_ ? "latent classes"
         : transform_ ? std::string("a ") + transform_ + " response"
         : windowed_  ? "a censored response, or one with limits by row" : "";
}

void plan_check::check_numbers() {
  const auto wrong = [&](bool is_wrong, const std::string& option, const std::string& what) {
    if (is_wrong) refuse(code::invalid_number, {"option " + quoted(option)}, what);
  };
  const auto& o = options_;
  wrong(o.kink_orthant_limit && (*o.kink_orthant_limit < 0 || *o.kink_orthant_limit > 4), "kink_orthant_limit",
        "it goes from 0 to 4");
  wrong(o.integral && o.integral->points && (*o.integral->points < 3 || *o.integral->points > 100), "integral",
        "`points` goes from 3 to 100");
  for (const auto& [value, name] : {std::pair(o.inner_tolerance, "inner_tolerance"), std::pair(o.outer_tolerance, "outer_tolerance")})
    wrong(value && !(*value > 0.0 && std::isfinite(*value)), name, "it must be a number above 0");
  for (const auto& [value, name] : {std::pair(o.iteration_budget, "iteration_budget"), std::pair(o.restarts, "restarts"),
                                    std::pair(o.threads, "threads"),
                                    std::pair(o.least_distinct_values_per_segment, "least_distinct_values_per_segment")})
    wrong(value && *value < 1, name, "it must be at least 1");
  wrong(o.memory_limit && *o.memory_limit == 0, "memory_limit", "it must be at least 1");
  const auto check_settings = [&](const auto& choice, const std::string& option) {
    if (!choice) return;
    std::visit([&](const auto& settings) {
      detail_optimizers::each_setting(settings, [&](const char* name, const auto& value, detail_optimizers::setting_range range) {
        if (const char* what = detail_optimizers::wrong_setting(value, range)) wrong(true, option + "." + name, what);
      });
    }, *choice);
  };
  check_settings(o.inner_optimizer, "inner_optimizer");
  check_settings(o.outer_optimizer, "outer_optimizer");
  if (o.break_points) {
    const break_point_fit_settings& b = *o.break_points;
    wrong(b.points < 16, "break_points", "`points` must be at least 16");
    wrong(b.max_points < b.points, "break_points", "`max_points` must be at least `points`");
    wrong(!(b.tolerance > 0.0 && std::isfinite(b.tolerance)), "break_points", "`tolerance` must be a number above 0");
    wrong(b.places < 1 || b.places > 100, "break_points", "`places` goes from 1 to 100");
    wrong(!(b.interval.level > 0.0 && b.interval.level < 1.0), "break_points",
          "the level of the interval is between 0 and 1");
    wrong(b.interval.iteration_budget < 1, "break_points", "the budget of the interval must be at least 1");
  }
}

void plan_check::refuse_break_point_options() {
  const fit_options& o = options_;
  const auto refused = [&](bool set, const std::string& name, const std::string& why) {
    if (set) refuse(code::not_applicable, {"option " + quoted(name)}, why, "Leave it out");
  };
  const std::string likelihood = "with a break-point term the fit maximizes a likelihood without the Laplace approximation";
  refused(o.determinant_information.has_value(), "determinant_information", likelihood);
  refused(o.inner_curvature.has_value(), "inner_curvature", likelihood);
  refused(o.kink_correction.has_value(), "kink_correction", likelihood);
  refused(o.kink_integral.has_value(), "kink_integral", likelihood);
  refused(o.kink_orthant_limit.has_value(), "kink_orthant_limit", likelihood);
  refused(o.integral.has_value(), "integral", likelihood + "; its points are those of `break_points`");
  refused(o.inner_tolerance.has_value(), "inner_tolerance", likelihood);
  refused(o.outer_tolerance.has_value(), "outer_tolerance",
          "the search of a fit with break-points fixes its own tolerance; `break_points.tolerance` is that of the estimates, "
          "in standard errors");
  refused(o.seed.has_value(), "seed",
          "a fit with break-points fixes the seeds of its points, so that it gives the same numbers each time");
  refused(o.selection.has_value(), "selection", "with a break-point term no choice among candidate values is made in this version");
  if (o.break_points)
    if (const auto* w = std::get_if<engine::wald_statistic>(&o.break_points->interval.statistic))
      refused(w->covariance == engine::covariance_kind::with_criterion_uncertainty ||
                  w->reference == engine::wald_reference::satterthwaite,
              "break_points",
              "the likelihood of a model with break-points has every number in it: its Wald interval has no other uncertainty "
              "to add and no degrees of freedom");
}

// The points integrate the effects of one grouping, one for each level, and nothing else.
void plan_check::choose_integral() {
  const check_place at{"option `integral`"};
  const auto unsupported = [&](const std::string& what, const std::string& remedy = "Leave the option out") {
    refuse(code::unsupported_combination, at, "the points integrate the effects of one grouping, and " + what, remedy);
  };
  const std::int64_t effects = in_level_.empty() ? 0 : in_level_.begin()->second;
  plan_.options.integral_points = options_.integral->points.value_or(effects == 2 ? 9 : 15);
  if (plan_.route == fit_route::penalized_likelihood)
    return refuse(code::not_applicable, at, "the penalized likelihood has no integral", "Leave it out");
  if (options_.determinant_information)
    refuse(code::contradictory_statement, at, "with points the criterion has no determinant, and `determinant_information` is given",
           "Leave one of the two out");
  if (options_.device && *options_.device != device_kind::cpu) unsupported("they are computed on the processor only");
  const std::string part = recursion_ ? "a score-driven recursion" : chain_ ? "hidden states" : classes_ ? "latent classes"
                           : vector_ ? "the law of a vector" : transform_ ? std::string("a ") + transform_ + " response"
                           : !break_points_.empty() ? "a break-point term" : "";
  if (!part.empty()) return unsupported("with " + part + " they are not available");
  if (!penalized_beside_.empty())
    return unsupported("the coefficients of " + penalized_beside_.front().where + " have a law too, which joins the groups");
  std::size_t groupings = 0;
  for (const auto& [factor, columns] : level_columns_) groupings += columns.size();
  if (groupings != 1)
    return unsupported(groupings == 0 ? "the model has none" : "the model has " + std::to_string(groupings));
  for (const auto& [name, b] : m_.blocks)
    if (b.across_levels) return unsupported("the levels of the block " + quoted(name) + " depend on each other");
  if (effects > 2)
    return unsupported("here each level has " + std::to_string(effects) + " effects: they take one or two");
  if (equations_) return unsupported("a parameter of their law has an equation");
  for (const auto& [place, why] : without_points_) refuse(code::unsupported_combination, place, "with the option `integral`, " + why);
  for (const planned_term& t : plan_.terms)
    if (t.role == integrated && t.reason != has_law)
      return unsupported("the restricted likelihood integrates also the coefficients of " + quoted(t.term) +
                             (t.equation.empty() ? "" : " in the equation of " + quoted(t.equation)),
                         "Fit by maximum likelihood: give these coefficients the role `on_criterion`");
}

// The optimizers, and those that the model cannot have: one that reads no penalty with kinks would leave it out.
void plan_check::choose_optimizers() {
  const fit_options& o = options_;
  planned_options& p = plan_.options;
  const bool marginal = plan_.route == fit_route::marginal_criterion, kinks = !kinks_.empty();
  const auto said = [&](const char* option, const auto& choice) {
    return check_place{"option " + quoted(std::string(option) + " = " + std::string(optimizers::optimizer_name(choice)))};
  };
  const auto twice = [&](const auto& choice, const char* option, bool tolerance, const char* of_tolerance) {
    std::visit([&](const auto& settings) {
      if (tolerance && settings.tolerance)
        refuse(code::contradictory_statement, said(option, choice),
               "its `tolerance` and the option " + quoted(of_tolerance) + " are both given", "Leave one of the two out");
      if (o.iteration_budget && settings.max_iterations)
        refuse(code::contradictory_statement, said(option, choice),
               "its `max_iterations` and the option `iteration_budget` are both given", "Leave one of the two out");
    }, choice);
  };
  const auto is = []<class Settings>(const auto& choice, std::type_identity<Settings>) { return std::holds_alternative<Settings>(choice); };
  using namespace optimizers;

  if (by_subject_) {
    p.outer_optimizer = o.outer_optimizer ? *o.outer_optimizer : smooth_optimizer_choice(bfgs_settings{});
    if (o.inner_optimizer)
      refuse(code::not_applicable, {"option `inner_optimizer`"},
             "with break-points of each subject the effects are integrated by points, and there is no inner fit", "Leave it out");
    if (is(*p.outer_optimizer, std::type_identity<newton_settings>{}) || is(*p.outer_optimizer, std::type_identity<trust_region_settings>{}))
      refuse(code::unsupported_combination, said("outer_optimizer", *p.outer_optimizer),
             "it needs the second derivatives of the likelihood, which are not computed in the search of a model with break-points "
             "of each subject",
             "Use `bfgs`, `lbfgs`, `conjugate_gradient`, `barzilai_borwein`, `gradient_descent`, `adam`, `bundle`, `nelder_mead` or `compass`");
  } else {
    p.inner_optimizer = o.inner_optimizer ? *o.inner_optimizer
                        : kinks           ? any_optimizer_choice(proximal_newton_settings{})
                                          : any_optimizer_choice(newton_settings{});
    if (marginal) p.outer_optimizer = o.outer_optimizer ? *o.outer_optimizer : smooth_optimizer_choice(newton_settings{});
    else if (o.outer_optimizer)
      refuse(code::not_applicable, {"option `outer_optimizer`"}, "the penalized likelihood has no search over a criterion",
             "Use `inner_optimizer`, or leave it out");
  }

  if (o.inner_optimizer && p.inner_optimizer) {
    const any_optimizer_choice& inner = *p.inner_optimizer;
    const bool newton = is(inner, std::type_identity<newton_settings>{}) || is(inner, std::type_identity<proximal_newton_settings>{});
    // the tolerance of another one is where Newton takes over, and both can be said
    twice(inner, "inner_optimizer", o.inner_tolerance && newton, "inner_tolerance");
    const bool smooth = smooth_choice_of(inner).has_value();
    if (smooth && kinks)
      refuse(code::unsupported_combination, said("inner_optimizer", inner),
             "the law " + quoted(kinks_.front().law) + " has a kink, and this optimizer would leave its penalty out of the fit",
             "Use `proximal_newton` or `proximal_gradient`");
    else if (!smooth && !kinks)
      refuse(code::not_applicable, said("inner_optimizer", inner), "it is for a penalty with a kink, and the model has none",
             "Use `newton`, or another of the optimizers for a smooth function");
    const double n = integrated_coefficients();
    if (is(inner, std::type_identity<brent_settings>{}) && n != 1.0)
      refuse(code::not_applicable, said("inner_optimizer", inner),
             "it searches over one number, and the inner fit has " + number_of(static_cast<std::int64_t>(n), "coefficient"),
             "Use `newton`, or another of the optimizers for a smooth function");
    // the matrices of n rows and n columns that each of them keeps
    const double matrices = is(inner, std::type_identity<trust_region_settings>{})                                                       ? 2.0
                            : is(inner, std::type_identity<bfgs_settings>{}) || is(inner, std::type_identity<bundle_settings>{})
                                  || is(inner, std::type_identity<nelder_mead_settings>{}) ? 1.0
                                                                                           : 0.0;
    const double bytes = 8.0 * matrices * n * n;
    const std::uint64_t limit = o.memory_limit.value_or(default_memory);
    if (bytes > static_cast<double>(limit))
      refuse(code::capacity_exceeded, said("inner_optimizer", inner),
             "it keeps dense matrices with a row for each of the " + std::to_string(static_cast<std::int64_t>(n)) +
                 " coefficients, which take " + bytes_text(bytes) + ", above the limit of " + bytes_text(static_cast<double>(limit)),
             "Use `newton` or `lbfgs`, or raise `memory_limit`", {.capacity = exceeded_capacity("memory_bytes", bytes, limit)});
  }
  if (o.outer_optimizer && p.outer_optimizer) {
    const smooth_optimizer_choice& outer = *p.outer_optimizer;
    const bool by_length = is(outer, std::type_identity<nelder_mead_settings>{}) || is(outer, std::type_identity<compass_settings>{}) ||
                           is(outer, std::type_identity<brent_settings>{});
    // with break-points of each subject the two budgets count different things
    if (!by_subject_) twice(outer, "outer_optimizer", o.outer_tolerance && !by_length, "outer_tolerance");
    if (const std::int64_t n = estimated_ + on_criterion_; is(outer, std::type_identity<brent_settings>{}) && n != 1)
      refuse(code::not_applicable, said("outer_optimizer", outer),
             "it searches over one number, and the criterion has " + std::to_string(n), "Use `newton` or `bfgs`");
  }
}

void plan_check::choose_options() {
  check_numbers();
  if (plan_.route == fit_route::break_points) refuse_break_point_options();
  const fit_options& o = options_;
  planned_options& p = plan_.options;
  const bool marginal = plan_.route == fit_route::marginal_criterion;
  const auto no_effect = [&](const std::string& option, const std::string& why) {
    refuse(code::not_applicable, {"option " + quoted(option)}, why, "Leave it out");
  };
  const auto not_available = [&](const std::string& option, const std::string& with) {
    refuse(code::unsupported_combination, {"option " + quoted(option)}, "it is not available with " + with, "Leave it out");
  };

  const bool approximated = plan_.route != fit_route::break_points;  // otherwise these options are refused above
  if (approximated && o.determinant_information) {
    p.determinant_information = *o.determinant_information;
    std::string with = part_without_expected();
    if (with.empty() && vector_) with = "the law of a vector";
    if (with.empty() && !kinks_.empty()) with = "a penalty with kinks";
    if (!marginal) no_effect("determinant_information", "the penalized likelihood has no determinant");
    else if (p.determinant_information == information_kind::expected && !with.empty())
      not_available("determinant_information = expected", with);
  }
  if (approximated && o.inner_curvature) {
    p.inner_curvature = *o.inner_curvature;
    if (p.inner_curvature == curvature_kind::expected && !part_without_expected().empty())
      not_available("inner_curvature = expected", part_without_expected());
  } else if (approximated && !marginal && has_component(component_kind::mixture) && entry_->kind == distrib_value_kind::continuous) {
    p.inner_curvature = curvature_kind::observed;  // the expected information of these mixtures is an integral for each row
  }

  choose_optimizers();
  if (approximated && o.integral) choose_integral();

  const bool kinks = !kinks_.empty();
  for (const auto& [set, name] : {std::pair(o.kink_correction.has_value(), "kink_correction"),
                                  std::pair(o.kink_integral.has_value(), "kink_integral"),
                                  std::pair(o.kink_orthant_limit.has_value(), "kink_orthant_limit")})
    if (approximated && set && !(kinks && marginal))
      no_effect(name, kinks ? "the penalized likelihood has no integral of a penalty" : "no penalty of the model has kinks");
  p.kink_orthant_limit = o.kink_orthant_limit.value_or(p.kink_orthant_limit);
  if (kinks && marginal) {
    p.kink_integral = o.kink_integral;
    p.kink_correction = o.kink_correction;
    const bool through_node = vector_ && formulas_ + value_smooths_ > 0;
    const std::string with = recursion_ ? "a score-driven recursion" : entry_->takes_margins ? "the law `copula`"
                             : through_node ? "a parameter of the law of a vector read through a formula, a curve or a smooth" : "";
    if (!with.empty() && p.kink_correction == kink_correction_kind::cubic) {
      not_available("kink_correction = cubic", with);
    } else if (!with.empty() && !p.kink_correction) {
      p.kink_correction = kink_correction_kind::none;
      remark("no_cubic_correction",
             "The criterion has no cubic correction for the penalty with kinks: it is not available with " + with + ".");
    } else if (!p.kink_correction && p.kink_integral == kink_integral_kind::expectation_propagation) {
      p.kink_correction = kink_correction_kind::none;
    }
  }

  p.least_distinct_values_per_segment = least_values();
  if (o.least_distinct_values_per_segment && (break_points_.empty() || by_subject_))
    no_effect("least_distinct_values_per_segment", "the model has no break-point at places common to all the rows");
  if (approximated && o.break_points) no_effect("break_points", "the model has no break-point term");
  if (o.restarts && !recursion_ && component_count() == 0)
    no_effect("restarts", "the model has no recursion and no components, and starts from one point");
  if (approximated || !o.selection) check_selection();
  if (o.device == device_kind::gpu)
    refuse(code::unsupported_combination, {"option `device`"}, "this library runs on the processor", "Leave it out");

  const auto candidates = [&](const distrib_description& law) {
    for (const auto& [name, setting] : law.parameters)
      if (setting.state == hyper_state::candidates)
        refuse(code::unsupported_combination, {"response"},
               "the parameter " + quoted(name) + " of " + quoted(law.name) +
                   " has candidate values, and the choice among them is not in this version",
               "Hold it at one value");
  };
  candidates(*m_.distrib);
  for (const distrib_description& margin : m_.distrib->margins) candidates(margin);
  for (const law_row& row : rows_)
    if (row.held && row.parameter && row.parameter->default_link.name == "alr")
      refuse(code::unsupported_combination, {"response"},
             quoted(row.parameter->name) + " of " + quoted(m_.distrib->name) +
                 " is a share, which the law reads together with the others, and it cannot be held at a value",
             "Leave it free");
  const bool radial = entry_->name.starts_with("mvpowerexp");  // one point for all the coordinates: one remark
  bool remarked = false;
  for (const law_row& row : rows_) {
    if (!row.parameter || row.held || row.parameter->role != described_parameter_role::law || !row.parameter->continuous_order) continue;
    if (with_break_point_ && *row.parameter->continuous_order < 2)
      refuse(code::unsupported_combination, {"response"},
             "the log-density of " + quoted(entry_->name) + " has no two continuous derivatives in " + quoted(row.name) +
                 ", which a model with a break-point term needs",
             "Use a law that has them, or leave the term out");
    else if (radial) {
      const auto shape = m_.distrib->parameters.find("beta");
      const bool held = shape != m_.distrib->parameters.end() && shape->second.state == hyper_state::hold;
      const double beta = held ? shape->second.values.at(0) : 0.0;
      const std::string at = " not finite with `beta` held at " + number_text(beta) + ".";
      if (!remarked && beta < 1.0)
        remark("density_not_smooth",
               "The log-density of " + quoted(entry_->name) + " is not smooth at a row whose response equals " +
                   "the location in every coordinate: there its " +
                   (!held        ? "gradient in the location is not finite with `beta` at 1/2 or less, and its Hessian with "
                                   "`beta` below 1."
                    : beta > 0.5 ? "Hessian in the location is" + at
                                 : "gradient and its Hessian in the location are" + at));
      remarked = true;
    } else
      remark("density_not_smooth",
             "The log-density of " + quoted(entry_->name) + " is not smooth in " + quoted(row.name) +
                 ", and the steps of the fit and the Laplace approximation assume that it is.");
  }
  if (const auto text = detail_ordinal::separate_coefficients_remark(m_, table_)) remark("thresholds_can_cross", *text);
}

// ---------------------------------------------------------------- starts

// Places common to all the rows start where the user says, all those of a term or none.
void plan_check::check_starts_of_places() {
  for (const placed& t : break_points_) {
    const auto& c = std::get<break_point_content>(t.term->content);
    std::vector<double> places;
    for (int k = 1; k <= c.options.count; ++k)
      for (const start_value& s : options_.starts)
        if (s.parameter == t.equation + ".position[" + std::to_string(k) + "]") places.push_back(s.value);
    if (places.empty()) continue;
    const check_place at{"starts of the positions of " + quoted(term_identifier(*t.term)), t.equation, term_identifier(*t.term)};
    if (std::ssize(places) != c.options.count) {
      refuse(code::missing_statement, at, "there are " + number_of(std::ssize(places), "start") + " for " + number_of(c.options.count, "place"),
             "Give one for each position, or none");
      continue;
    }
    std::vector<double> z;
    for (const std::int64_t row : kept_) z.push_back(numbers(c.column)[static_cast<std::size_t>(row)]);
    if (!detail_shared::places_are_admissible(std::move(z), places, least_values()))
      refuse(code::invalid_number, at,
             "they must increase, with at least " + std::to_string(least_values()) + " different values of " +
                 quoted(c.column) + " before the first, between two and after the last",
             "Move the starts, or leave them out");
  }
}

void plan_check::choose_starts() {
  std::vector<std::string> equations;
  std::map<std::string, std::vector<std::string>> terms;
  for (const planned_term& t : plan_.terms) {
    if (!terms.contains(t.equation) && !t.equation.empty()) equations.push_back(t.equation);
    terms[t.equation].push_back(t.term);
  }
  for (const planned_hyperparameter& h : plan_.hyperparameters) terms[h.equation].push_back(h.term);
  if (!by_subject_)
    for (const placed& t : break_points_)  // the place of a jump has no coefficient, and takes a start
      for (const detail_shared::break_point_part& part : detail_shared::break_point_parts(std::get<break_point_content>(t.term->content)))
        if (part.is_position && !terms.contains(t.equation + "." + part.name) && !part.equation->terms.empty()) {
          equations.push_back(t.equation + "." + part.name);
          terms[equations.back()].push_back(term_identifier(part.equation->terms.front()));
        }
  std::set<std::vector<std::string>> given;
  for (const start_value& s : options_.starts) {
    const check_place at{"start of " + (s.parameter.empty() ? "" : quoted(s.parameter) + ", ") + quoted(s.term) +
                             (s.label.empty() ? "" : ", " + quoted(s.label)), s.parameter, s.term};
    if (!std::isfinite(s.value)) refuse(code::invalid_number, at, "it is not a finite number");
    if (!s.parameter.empty() && !terms.contains(s.parameter)) {
      refuse(code::unknown_name, at, "the model has no equation " + quoted(s.parameter) + "; its equations are " +
                                         listed_names(equations, s.parameter));
      continue;
    }
    std::vector<std::string> names = terms[s.parameter];
    std::ranges::sort(names);
    names.erase(std::unique(names.begin(), names.end()), names.end());
    if (std::ranges::find(names, s.term) == names.end()) {
      const std::string place = s.parameter.empty() ? "the model has no block or joint law " : "the equation has no term ";
      refuse(code::unknown_name, at,
             place + quoted(s.term) + (names.empty() ? "" : "; there are " + listed_names(names, s.term)));
      continue;
    }
    if (!given.insert({s.parameter, s.term, s.label}).second) refuse(code::contradictory_statement, at, "it is given twice");
    const bool held =
        std::ranges::any_of(plan_.terms, [&](const planned_term& t) {
          return t.equation == s.parameter && t.term == s.term && !t.role &&
                 (t.coefficients.empty() || std::ranges::find(t.coefficients, s.label) != t.coefficients.end());
        }) ||
        std::ranges::any_of(plan_.hyperparameters, [&](const planned_hyperparameter& h) {
          return h.equation == s.parameter && h.term == s.term && h.name == s.label && h.state == hyper_state::hold;
        });
    if (held) refuse(code::contradictory_statement, at, "it is held at a value, and takes no start");
  }

  if (with_break_point_ && !by_subject_) check_starts_of_places();
  const auto by_hand = [&](const std::string& equation) {
    return std::ranges::any_of(options_.starts, [&](const start_value& s) { return s.parameter == equation; });
  };
  std::string without;
  bool curves = false;  // in an equation: the model then starts from the law, at one point
  for (const law_row& row : rows_) {
    if (row.held) continue;
    bool nonlinear = false;
    // the parameters of the formulas and curves of an equation, each with its own start
    const std::function<void(const term_sum&, const std::string&)> walk = [&](const term_sum& sum, const std::string& where) {
      for (const placed& t : placed_terms(sum, where)) {
        if (const auto* c = std::get_if<break_point_content>(&t.term->content))
          for (const detail_shared::break_point_part& part : detail_shared::break_point_parts(*c)) {
            const std::string equation = t.equation + "." + part.name;
            plan_.starts.push_back({equation, by_hand(equation) ? start_origin::user : start_origin::break_point});
          }
        const auto parameters = [&](const std::vector<nonlinear_parameter>& said, const std::vector<std::string>& names) {
          nonlinear = true;
          for (const std::string& name : names) {
            const std::string equation = t.equation + "." + name;
            const auto p = std::ranges::find(said, name, &nonlinear_parameter::name);
            const planned_start one{equation, (p != said.end() && p->start) || by_hand(equation) ? start_origin::user
                                                                                                 : start_origin::curve};
            if (std::ranges::find(plan_.starts, one) == plan_.starts.end()) plan_.starts.push_back(one);
            if (p != said.end()) walk(p->equation, equation);
          }
        };
        if (const auto* f = std::get_if<formula_content>(&t.term->content)) {
          std::vector<std::string> names;
          for (const nonlinear_parameter& p : f->parameters) names.push_back(p.name);
          parameters(f->parameters, names);
        } else if (const auto* c = std::get_if<curve_content>(&t.term->content)) {
          parameters(c->parameters, detail_curves::curve_table().at(c->name).parameters);
        }
      }
    };
    if (row.terms()) walk(*row.terms(), row.name);
    curves = curves || nonlinear;
    if (nonlinear) continue;
    const start_origin origin = by_hand(row.name)         ? start_origin::user
                                : component_count() > 0   ? start_origin::components
                                : entry_->takes_margins   ? start_origin::margins
                                                          : start_origin::law;
    plan_.starts.push_back({row.name, origin});
    if (origin == start_origin::law && !entry_->has_start_value) without += (without.empty() ? "" : ", ") + quoted(row.name);
  }
  if (!without.empty())
    refuse(code::missing_statement, {},
           quoted(entry_->name) + " computes no starting values, and none is given for " + without,
           "Give a start for the constant of each parameter");

  if (component_count() == 0 || curves) return;
  const bool component_given =
      std::ranges::any_of(options_.starts, [](const start_value& s) { return s.parameter.find('[') != std::string::npos; });
  const bool likelihood = plan_.route == fit_route::penalized_likelihood;
  plan_.options.restarts = options_.restarts.value_or(!likelihood || component_given       ? 1
                                                      : chain_ && component_count() >= 3 ? 10
                                                                                          : 5);
  if (plan_.options.restarts > 1)
    remark("several_starts", "The search runs from " + std::to_string(plan_.options.restarts) +
                                 " automatic starts, and the best end is kept.");
}

}  // namespace laplace::model::detail_plan
