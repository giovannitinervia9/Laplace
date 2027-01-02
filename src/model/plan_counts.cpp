// check(), second part: the parameters of the law with their equations, the step of a recursion or chain, and what the
// model uses of the capacities of the engine. The counts follow lower_plain_model(): one linear predictor for the terms of
// a sum that are linear in their coefficients, one node for each other term, one more for their sum.
#include "curve_names.hpp"
#include "name_list.hpp"
#include "plan_checks.hpp"
#include "shared_rules.hpp"

#include <algorithm>
#include <cstdio>
#include <thread>

namespace laplace::model::detail_plan {

using detail_names::quoted;
using code = model_error_code;

namespace {

template <class T>
bool is(const model_term& t) {
  return std::holds_alternative<T>(t.content);
}

// the term is a node, or reads one, instead of being a part of a linear predictor
bool is_node(const model_term& t) {
  return is<formula_content>(t) || is<curve_content>(t) || is<smooth_of_content>(t) || is<parameter_value_content>(t);
}

std::string text(std::int64_t n) { return std::to_string(n); }

const term_sum& constant() {
  static const term_sum one{intercept_term()};
  return one;
}

const term_sum& equation_of(const std::map<std::string, term_sum>& equations, const std::string& name) {
  const auto at = equations.find(name);
  return at == equations.end() ? constant() : at->second;
}

}  // namespace

// ---------------------------------------------------------------- the parameters

void plan_check::find_rows() {
  const auto add = [&](const described_parameter& p) {
    law_row row{.name = p.name, .parameter = &p, .location = p.location};
    auto said = m_.parameters.find(p.name);
    if (said == m_.parameters.end() && !p.bare_name.empty()) said = m_.parameters.find(p.bare_name);
    if (said != m_.parameters.end()) {
      const parameter_description& d = said->second;
      const auto own = d.components.find(p.component);
      row.said = own != d.components.end() ? &own->second : &d.equation;
      if (p.component > 0 && (d.per_component || own != d.components.end()))
        row.name += "[" + std::to_string(p.component) + "]", row.component = p.component;
    }
    if (std::ranges::find(rows_, row.name, &law_row::name) != rows_.end()) return;  // shared by the components
    row.owner = quoted(p.name);
    row.held = &p != &exponent_ && std::ranges::none_of(free_, [&](const described_parameter& f) {
      return f.name == p.name && f.component == p.component;
    });
    const bool wrote = row.said && row.said->link;
    const bool mass = p.role == described_parameter_role::atom_mass && p.default_link.name != "alr";
    const bool other_link = mass && wrote && *row.said->link != p.default_link;
    if (other_link && !detail_shared::is_mass_link(*row.said->link))
      refuse(code::unsupported_combination, {"equation of " + quoted(row.name), row.name},
             detail_shared::refused_mass_link(*row.said->link), "Leave the link out");
    row.own_scale = p.on_link_scale || p.default_link.name == "alr" || p.of_matrix || (mass && !other_link);
    if (row.own_scale && wrote && *row.said->link != p.default_link)
      refuse(code::unsupported_combination, {"equation of " + quoted(row.name), row.name},
             "the law takes it on the scale of " + quoted(p.default_link.name) + ", and no other link",
             p.on_link_scale ? "Give the link to the law" : "Leave the link out");
    if (!row.held)
      plan_.links.push_back({row.name, wrote ? *row.said->link : p.default_link, !wrote, !row.terms()});
    rows_.push_back(std::move(row));
  };
  for (const described_parameter& p : table_)
    if (p.role == described_parameter_role::law || p.role == described_parameter_role::atom_mass) add(p);
  if (transform_) {
    exponent_.name = "exponent";
    exponent_.default_link = identity_map();
    add(exponent_);
  }
  if (component_count() == 0 || chain_) return;
  const parameter_description& w = m_.component_weight;
  for (int k = 1; k < component_count(); ++k) {
    const auto own = w.components.find(k);
    rows_.push_back({.name = "component_weight[" + std::to_string(k) + "]", .owner = "the weights",
                     .said = own != w.components.end() ? &own->second : &w.equation, .component = k});
    if (classes_ && rows_.back().terms())
      for (const placed& t : placed_terms(*rows_.back().terms(), {}))
        if (is_node(*t.term))
          refuse(code::unsupported_combination, {"equation of `component_weight[" + std::to_string(k) + "]`"},
                 "the weight of a latent class is a sum of terms linear in their coefficients, without formulas, curves, "
                 "smooths of a value and values of parameters");
  }
}

// ---------------------------------------------------------------- the step of a recursion

void plan_check::choose_step() {
  if (chain_) {
    const bool varying = std::ranges::any_of(m_.transitions, [&](const auto& t) { return !is_constant(t.second); });
    plan_.step = varying ? recursion_step_choice::two_states : recursion_step_choice::several_states;
    if (varying && component_count() != 2)
      refuse(code::unsupported_combination, {"transitions"},
             "one has an equation beyond a constant, which needs 2 hidden states, and the law has " + text(component_count()),
             "Leave the transitions constant");
    return;
  }
  if (!recursion_) return;
  if (component_count() > 0)
    return refuse(code::unsupported_combination, {}, "a recursion driven by scores does not go with a mixture in this version");
  std::vector<std::pair<std::string, std::map<std::string, recursion_level>>> all;
  for (const law_row& row : rows_)
    if (row.terms())
      for (const model_term* t : expanded(*row.terms()))
        if (const auto* c = std::get_if<score_driven_content>(&t->content))
          all.push_back({term_identifier(*t), levels_of(*c, row.name)});
  for (const auto& [name, r] : m_.recursions) {
    all.push_back({name, r.levels});
    for (auto& [parameter, level] : all.back().second) {
      if (!level.score_of.contains(parameter)) level.score_of[parameter] = {1};
      if (!level.level_of.contains(parameter)) level.level_of[parameter] = {1};
      if (!level.start) level.start = r.start;
    }
  }
  if (all.size() > 1)
    return refuse(code::unsupported_combination, {},
                  "the model has " + text(static_cast<std::int64_t>(all.size())) + " score-driven recursions and the engine holds one",
                  "Declare one recursion, with a level in each parameter");
  if (all.empty() || !data_) return;
  const std::size_t before = found_.size();
  check_step_of(all.front().first, all.front().second);
  if (found_.size() == before) check_scores();
}

void plan_check::check_step_of(const std::string& recursion, const std::map<std::string, recursion_level>& levels) {
  const check_place at{"recursion " + quoted(recursion)};
  const auto first_lags = [](std::vector<int> lags) {  // 1, 2, ... without a gap
    std::ranges::sort(lags);
    for (std::size_t k = 0; k < lags.size(); ++k)
      if (lags[k] != static_cast<int>(k) + 1) return false;
    return !lags.empty() && lags.size() <= static_cast<std::size_t>(detail_validate::term_lag_limit);
  };
  std::int64_t coefficients = 0, columns = 0, states = 0;
  bool simple = levels.size() == 1;
  bool varying = false;
  const auto kind = [](const recursion_level& l) { return l.start ? l.start->kind : recursion_start_kind::stationary; };
  for (const auto& [parameter, level] : levels) {
    check_place one{at.where + ", level of " + quoted(parameter), parameter};
    std::int64_t moved_by = 0;
    int largest = 0;
    for (const auto* drivers : {&level.score_of, &level.level_of})
      for (const auto& [from, lags] : *drivers) {
        moved_by += static_cast<std::int64_t>(lags.size());
        for (const int lag : lags) largest = std::max(largest, lag);
        simple = simple && (from == parameter ? first_lags(lags) : lags.empty());
      }
    if (moved_by == 0)
      refuse(code::not_applicable, one, "nothing moves the level: it has no lag of a score and none of a level",
             "Give it a lag of a score or of a level");
    if (kind(level) != kind(levels.begin()->second))
      refuse(code::unsupported_combination, one,
             "its start is not of the same kind as that of the level of " + quoted(levels.begin()->first) +
                 ", and the engine has one kind for all the levels",
             "Give all the levels a stationary start, or all a given one, or all a free one");
    coefficients += moved_by, states += largest;
    for (const model_term* t : expanded(level.inside)) {
      simple = false;
      columns += coefficients_of({t, {}});
      if (!is<linear_content>(*t))
        refuse(code::unsupported_combination, one,
               "terms inside the step: " + quoted(term_identifier(*t)) + " is not a linear term, the only kind that the step holds");
      else if (const auto& c = std::get<linear_content>(t->content); c.options.coding == factor_coding::full &&
               std::ranges::any_of(c.columns, [&](const auto& x) { return data_->kind(x) == column_kind::factor; }))
        refuse(code::not_identified, one,
               "terms inside the step: " + quoted(term_identifier(*t)) + " contains the constant, which is that of the equation",
               "Give the factor the coding `treatment` or `sum`");
    }
    for (const auto& [name, equation] : level.coefficients)
      if (!is_constant(equation)) varying = true;
  }
  if (varying && simple && coefficients == 2) {
    plan_.step = recursion_step_choice::one_lag;
    return;
  }
  plan_.step = simple ? recursion_step_choice::several_lags : recursion_step_choice::joint_levels;
  if (simple) return;
  const auto beyond = [&](const char* counted, std::int64_t count, int limit, const std::string& has) {
    if (count > limit)
      refuse(code::capacity_exceeded, at, has + " " + text(count) + " and the engine holds " + text(limit), {},
             {.capacity = exceeded_capacity(counted, count, limit)});
  };
  beyond("recursion_coefficients", coefficients, joint_coefficient_limit, "the number of its coefficients is");
  beyond("recursion_columns", columns, joint_coefficient_limit, "the number of columns inside its steps is");
  beyond("recursion_states", states, joint_state_limit, "the sum of the largest lags of its levels is");
}

// A score is the derivative in a linear predictor, which must be there and be that of one parameter.
void plan_check::check_scores() {
  using key = std::set<std::pair<std::string, const model_term*>>;
  std::map<std::string, std::pair<int, const law_row*>> predictor_of;  // by parameter; -1: no linear term
  std::map<key, int> of_terms;
  std::set<std::string> placed_levels;
  std::map<std::string, const score_driven_content*> own;
  int predictors = 0;
  std::set<int> whole;  // the predictors that are a parameter by themselves
  for (const law_row& row : rows_) {
    key linear;
    bool nodes = false;
    if (row.terms())
      for (const placed& t : placed_terms(*row.terms(), row.name)) {
        if (is_node(*t.term)) nodes = true;
        else linear.emplace(t.equation, t.term);
        if (const auto* l = std::get_if<recursion_level_content>(&t.term->content); l && !placed_levels.insert(l->level).second)
          refuse(code::contradictory_statement, {"recursion of " + quoted(l->level), l->level}, "its level is twice in the equation",
                 "Keep one of them");
        const auto* c = std::get_if<score_driven_content>(&t.term->content);
        if (!c) continue;
        own[row.name] = c;
        if (!t.term->held_values.empty() || !t.term->held_coefficients.empty())
          refuse(code::not_applicable, {"recursion of " + quoted(row.name), row.name},
                 "its coefficients are held in their own equations",
                 "Hold a coefficient in the recursion: give `kappa[1]`, for example, an equation whose constant is held");
      }
    int value = -1;
    if (row.held || !row.terms()) {
      value = predictors++;
    } else if (!linear.empty()) {
      const auto [at, added] = of_terms.try_emplace(linear, predictors);
      value = added || (!nodes && !whole.insert(at->second).second) ? predictors++ : at->second;
      if (!nodes) whole.insert(value);
    }
    predictor_of[row.name] = {value, &row};
  }
  const auto read = [&](const std::string& level, const std::string& source) {
    const int value = predictor_of.at(source).first;
    const check_place at{"recursion of " + quoted(level), level};
    if (value < 0)
      refuse(code::unsupported_combination, at,
             "it needs the score of " + quoted(source) + ", whose equation has no term linear in its coefficients",
             "Add a constant to the equation of " + quoted(source));
    for (const auto& [name, other] : predictor_of)
      if (value >= 0 && name != source && other.first == value)
        refuse(code::unsupported_combination, at,
               "it needs the score of " + quoted(source) + ", whose linear terms are also those of " + quoted(name) +
                   ", so the two scores are one");
  };
  for (const auto& [parameter, c] : own) {
    read(parameter, parameter);
    check_level(levels_of(*c, parameter).at(parameter), parameter, false, c->options.order, c->options.series);
  }
  for (const auto& [name, r] : m_.recursions)
    for (auto [parameter, level] : r.levels) {
      read(parameter, parameter);
      for (const auto* drivers : {&level.score_of, &level.level_of})
        for (const auto& [from, lags] : *drivers) read(parameter, from);
      if (!level.start) level.start = r.start;
      check_level(level, parameter, true, r.order, r.series);
    }
}

// whether the coefficients of its own past states are on the scale that keeps the recursion stationary: see
// find_stationary() in lower_recursion.cpp
bool plan_check::keeps_stationary(const recursion_level& level, const std::string& parameter, bool declared) const {
  const auto moved_by = [&](const std::string& from) {
    std::set<std::string> sources;
    for (const auto& [name, r] : m_.recursions)
      if (const auto at = r.levels.find(from); declared && at != r.levels.end())
        for (const auto& [source, lags] : at->second.level_of)
          if (source != from && !lags.empty()) sources.insert(source);
    return sources;
  };
  std::set<std::string> reached = moved_by(parameter);
  for (std::size_t size = 0; size != reached.size();) {
    size = reached.size();
    for (const std::string& from : std::set<std::string>(reached)) reached.merge(moved_by(from));
  }
  const auto said = level.level_of.find(parameter);
  std::vector<int> lags = said == level.level_of.end() ? std::vector<int>{1} : said->second;
  std::ranges::sort(lags);
  const bool first = lags.empty() || lags.back() == static_cast<int>(lags.size());
  return !reached.contains(parameter) && (lags.size() < 2 || first);
}

std::set<std::string> plan_check::coefficients_read(const recursion_level& level, const std::string& parameter,
                                                    bool declared) const {
  std::set<std::string> read;
  for (const auto& [name, equation] : level.coefficients)
    if (!is_constant(equation)) read.insert(name);
  if (!keeps_stationary(level, parameter, declared)) return read;
  const auto said = level.level_of.find(parameter);
  const std::vector<int> lags = said == level.level_of.end() ? std::vector<int>{1} : said->second;
  if (lags.size() <= 1) return read;
  if (std::ranges::any_of(lags, [&](int lag) { return read.contains("xi[" + text(lag) + "]"); }))
    for (const int lag : lags) read.insert("xi[" + text(lag) + "]");
  return read;
}

// The equations of the coefficients of a level and of its start.
void plan_check::check_level(const recursion_level& level, const std::string& parameter, bool declared, const std::string& order,
                             const std::string& series) {
  const std::string of = "recursion of " + quoted(parameter);
  for (const auto& [name, equation] : level.coefficients)
    for (const placed& t : placed_terms(equation, parameter + "." + name))
      if (detail_shared::has_positive_effects(m_, *t.term))
        check_positive(t);
      else if (is_node(*t.term))
        refuse(code::unsupported_combination, {of + ", coefficient " + quoted(name), parameter},
               quoted(term_identifier(*t.term)) + " is not a term linear in its coefficients, the only kind that it takes");

  const auto said = level.level_of.find(parameter);
  std::vector<int> lags = said == level.level_of.end() ? std::vector<int>{1} : said->second;
  std::ranges::sort(lags);
  if (plan_.step != recursion_step_choice::one_lag && keeps_stationary(level, parameter, declared))
    for (const int lag : lags) {
      const std::string name = "xi[" + text(lag) + "]";
      const auto at = level.coefficients.find(name);
      if (at == level.coefficients.end() || at->second.terms.empty()) continue;
      const check_place place{of + ", coefficient " + quoted(name), parameter};
      const auto refuse_held = [&] {
        refuse(code::not_applicable, place,
               "it cannot be held alone: the " + number_of(static_cast<std::int64_t>(lags.size()), "coefficient") +
                   " of the past states are on one scale, which keeps the recursion stationary");
      };
      if (is_constant(at->second)) {
        const model_term& t = at->second.terms.front();
        if (is<value_content>(t))
          refuse(code::unsupported_combination, place,
                 "it is read from a declared value, and it is estimated on a scale of its own, which keeps the recursion "
                 "stationary",
                 "Write its equation here");
        else if (lags.size() > 1 && (!t.held_values.empty() || !t.held_coefficients.empty()))
          refuse_held();
      } else if (lags.size() > 1) {
        for (const model_term* t : expanded(at->second))
          if (is<intercept_content>(*t) && (!t->held_values.empty() || !t->held_coefficients.empty())) refuse_held();
      }
    }

  if (!level.start || level.start->kind != recursion_start_kind::free) return;
  const check_place start{of + ", start", parameter};
  const std::vector<placed> terms = placed_terms(level.start->equation, parameter + ".start");
  for (const placed& t : terms) {
    const std::string name = quoted(term_identifier(*t.term));
    if (!detail_shared::is_term_of_start(*t.term)) {
      refuse(code::unsupported_combination, start, name + detail_shared::not_a_term_of_start);
      continue;
    }
    const auto* c = std::get_if<linear_content>(&t.term->content);
    if (!c || c->options.coding != factor_coding::full ||
        std::ranges::none_of(c->columns, [&](const std::string& x) { return data_->kind(x) == column_kind::factor; }))
      continue;
    if (is_start_of_levels(terms, *c)) {
      const std::string& column = c->columns.front();
      std::set<double> begins;
      for (const std::size_t row : first_rows(order, series)) begins.insert(numbers(column)[row]);
      const std::vector<std::string>& labels = data_->labels(column);
      for (std::size_t k = 0; k < labels.size(); ++k)
        if (!begins.contains(static_cast<double>(k)))
          return refuse(code::not_identified, start,
                        "no series begins in the level " + quoted(labels[k]) + " of " + quoted(column) + ", whose start has no data",
                        "Give the starts a law, with a random effect of `" + column + "`");
    } else {
      refuse(code::unsupported_combination, start, name + detail_shared::full_coding_in_start, detail_shared::full_coding_remedy);
    }
  }
}

// one free start for each level of a factor
bool plan_check::is_start_of_levels(const std::vector<placed>& terms, const linear_content& c) {
  return terms.size() == 1 && c.columns.size() == 1 && c.options.coding == factor_coding::full &&
         data_->kind(c.columns.front()) == column_kind::factor;
}

std::vector<std::size_t> plan_check::first_rows(const std::string& order, const std::string& series) {
  const std::vector<double>& time = numbers(order);
  std::map<double, std::size_t> first;
  for (const std::int64_t kept : kept_) {
    const auto row = static_cast<std::size_t>(kept);
    const auto [at, added] = first.try_emplace(series.empty() ? 0.0 : numbers(series)[row], row);
    if (!added && time[row] < time[at->second]) at->second = row;
  }
  std::vector<std::size_t> rows;
  for (const auto& [code, row] : first) rows.push_back(row);
  return rows;
}

// ---------------------------------------------------------------- predictors and nodes

void plan_check::count_predictor(const value_key& key) {
  if (!predictors_.insert(key).second) return;
  const auto at = std::ranges::find(spent_, owner_, &std::pair<std::string, int>::first);
  if (at == spent_.end()) spent_.emplace_back(owner_, 1);
  else ++at->second;
}

void plan_check::count_link(const counted_value& value, const map_description& link) {
  if (link.name == "identity") return;
  std::string map = link.name;
  for (const double v : link.numbers) map += " " + detail_names::number_text(v);
  links_.emplace(value.key, map);
}

plan_check::counted_value plan_check::count_row(std::size_t index) {
  if (const auto at = counted_rows_.find(index); at != counted_rows_.end()) return at->second;
  const law_row& row = rows_[index];
  const std::string before = std::exchange(owner_, row.owner);
  const auto reader = std::exchange(reader_, {row.name, row.component});
  counted_value v;
  if (row.held || !row.terms()) {
    v.key = {{row.name, nullptr}};
    v.predictors = {v.key};
    count_predictor(v.key);
    if (!row.held) count_ordinary(row.name, 1);
  } else {
    v = count_sum(*row.terms(), row.name, component_count() == 0);
  }
  if (row.parameter && !row.held && !row.own_scale) {
    const map_description link = row.said && row.said->link ? *row.said->link : row.parameter->default_link;
    count_link(v, row.parameter->role == described_parameter_role::atom_mass ? detail_shared::log_odds_map(link) : link);
  }
  owner_ = before, reader_ = reader;
  counted_rows_.emplace(index, v);
  return v;
}

plan_check::counted_value plan_check::count_sum(const term_sum& sum, const std::string& equation, bool of_parameter, bool argument) {
  counted_value v;
  value_key linear;
  std::vector<placed> nodes;
  std::int64_t positive = 0;  // effects, each with a predictor of its own, which one node reads with that of the linear terms
  for (const placed& t : placed_terms(sum, equation)) {
    v.key.emplace(t.equation, t.term);
    if (is_node(*t.term)) {
      nodes.push_back(t);
    } else if (detail_shared::has_positive_effects(m_, *t.term)) {
      check_positive(t);
      count_coefficients(t);
      const auto* random = std::get_if<random_content>(&t.term->content);
      const std::int64_t columns = random                          ? static_cast<std::int64_t>(random->columns.size())
                                   : is<penalized_content>(*t.term) ? coefficients_of(t)
                                                                   : 1;
      for (std::int64_t k = 1; k <= columns; ++k) {
        const value_key own{{t.equation + " " + text(k), t.term}};
        count_predictor(own);
        v.predictors.insert(own);
      }
      positive += columns;
    } else {
      linear.emplace(t.equation, t.term);
      count_coefficients(t);
    }
  }
  if (positive > 0) {
    if (linear.empty()) linear.emplace(equation + ", without linear terms", nullptr);
    positive_sums_.insert(v.key);
    if (positive > detail_shared::positive_effect_limit)
      refuse(code::capacity_exceeded, {"equation of " + quoted(equation), equation},
             "it has " + text(positive) + " positive effects, and the engine holds " + text(detail_shared::positive_effect_limit) +
                 " in one equation",
             "Give a Gaussian law to some of them",
             {.capacity = exceeded_capacity("positive_effects", positive, detail_shared::positive_effect_limit)});
  }
  if (nodes.empty() && positive == 0 && of_parameter && !parameter_values_.insert(v.key).second) {
    linear.emplace(equation, nullptr);  // two parameters share a predictor only in a law with components
    v.key = linear;
  }
  if (!linear.empty()) {
    count_predictor(linear);
    v.predictors.insert(linear);
  }
  for (const placed& t : nodes) v.predictors.merge(count_node(t).predictors);
  read_equations_.push_back({placed_terms(sum, equation), argument});
  const std::size_t parts = nodes.size() + (linear.empty() ? 0 : 1);
  if (parts > 1 && !nodes.empty()) sums_.insert(v.key);
  if (parts > static_cast<std::size_t>(detail_validate::formula_input_limit))
    refuse(code::capacity_exceeded, {"equation of " + quoted(equation), equation},
           "the sum has " + text(static_cast<std::int64_t>(parts)) + " parts that are not linear in the coefficients, the linear "
           "ones together counting as one, and the engine holds " + text(detail_validate::formula_input_limit),
           {}, {.capacity = exceeded_capacity("formula_inputs", parts, detail_validate::formula_input_limit)});
  return v;
}

// What positive effects do not go with in this version.
void plan_check::check_positive(const placed& t) {
  const std::string name = quoted(term_identifier(*t.term));
  const check_place at{"equation of " + quoted(t.equation) + ", term " + name, t.equation, term_identifier(*t.term)};
  const char* with = recursion_ ? "a score-driven recursion" : chain_ ? "hidden states" : classes_ ? "latent classes"
                     : with_break_point_ ? "a break-point term" : nullptr;
  if (with)
    refuse(code::unsupported_combination, at,
           std::string("its effects have a law of positive values, which does not go with ") + with + " in this version",
           "Transform the law by `log`, and the exponential of the effect has it, or use a Gaussian effect");
  if (const auto* c = std::get_if<block_coordinate_content>(&t.term->content); c && c->subtracted)
    refuse(code::unsupported_combination, at, "a positive effect is subtracted from the equation, which is not in this version",
           "Add it");
}

plan_check::counted_value plan_check::count_node(const placed& t) {
  if (const auto* c = std::get_if<parameter_value_content>(&t.term->content)) {
    const auto reads = [&](const law_row& row) {
      return row.parameter && (row.parameter->name == c->parameter || row.parameter->bare_name == c->parameter) &&
             (c->component == 0 || row.parameter->component <= 1 || row.parameter->component == c->component);
    };
    auto at = std::ranges::find_if(rows_, [&](const law_row& row) {
      return reads(row) && c->component > 0 && row.parameter->component == c->component;
    });
    if (at == rows_.end()) at = std::ranges::find_if(rows_, reads);
    if (c->component == 0 && at->component > 0) {  // without a number, that of the component of the equation that reads it
      if (reader_.second == 0 || (t.equation != reader_.first && !t.equation.starts_with(reader_.first + ".")))
        refuse(code::unsupported_combination,
               {"equation of " + quoted(t.equation) + ", term " + quoted(term_identifier(*t.term)), t.equation, term_identifier(*t.term)},
               quoted(c->parameter) + " differs between the components, and an equation that they share reads it",
               "Say which component is read, or give each component an equation of its own");
    }
    if (at->own_scale && at->parameter->default_link.name == "alr")
      refuse(code::unsupported_combination,
             {"equation of " + quoted(t.equation) + ", term " + quoted(term_identifier(*t.term)), t.equation, term_identifier(*t.term)},
             quoted(c->parameter) + " is a share, which depends on the equations of all the shares, and cannot be read in this version");
    counted_value v = count_row(static_cast<std::size_t>(at - rows_.begin()));
    if (at->own_scale) count_link(v, at->parameter->default_link);
    else if (at->parameter->role == described_parameter_role::atom_mass) count_link(v, *at->said->link);
    return v;
  }
  const std::pair<std::string, const model_term*> key{t.equation, t.term};
  if (const auto at = nodes_.find(key); at != nodes_.end()) return at->second;
  counted_value v{{key}, {}};
  const auto read = [&](const term_sum& sum, const std::string& name, bool argument = false) {
    const counted_value part = count_sum(sum, t.equation + "." + name, false, argument);
    v.predictors.insert(part.predictors.begin(), part.predictors.end());
    return part;
  };
  if (const auto* f = std::get_if<formula_content>(&t.term->content)) {
    for (const nonlinear_parameter& p : f->parameters) {
      const counted_value part = read(p.equation, p.name);
      if (p.link) count_link(part, *p.link);
    }
  } else if (const auto* c = std::get_if<curve_content>(&t.term->content)) {
    for (const std::string& name : detail_curves::curve_table().at(c->name).parameters) {
      const auto said = std::ranges::find(c->parameters, name, &nonlinear_parameter::name);
      const bool own = said != c->parameters.end();
      const counted_value part = read(own ? said->equation : constant(), name);
      if (own && said->link && said->link->name != "log") count_link(part, *said->link);  // the curve holds its logarithms
    }
  } else {
    const smooth_of_content& s = std::get<smooth_of_content>(t.term->content);
    attempt({"equation of " + quoted(t.equation) + ", term " + quoted(term_identifier(*t.term)), t.equation, term_identifier(*t.term)},
            [&] { detail_shared::choose_value_basis(s.options); });
    read(s.argument, "argument", true);
    count_coefficients(t);
  }
  nodes_.emplace(key, v);
  return v;
}

// ---------------------------------------------------------------- coefficients

std::int64_t plan_check::levels_used(const std::string& factor) {
  const std::vector<double>& codes = numbers(factor);
  std::set<double> levels;
  for (const std::int64_t row : kept_) levels.insert(codes[static_cast<std::size_t>(row)]);
  return static_cast<std::int64_t>(levels.size());
}

std::int64_t plan_check::coefficients_of(const placed& one) {
  const model_term& t = *one.term;
  const int constant = std::ranges::find(without_constant_, one) != without_constant_.end();
  const auto curves = [&](const std::string& by) {
    return !by.empty() && data_->kind(by) == column_kind::factor ? levels_used(by) : 1;
  };
  if (is<intercept_content>(t)) return 1;
  if (const auto* c = std::get_if<linear_content>(&t.content)) {
    std::int64_t count = 0;
    for (const std::string& column : c->columns)
      count += data_->kind(column) == column_kind::factor
                   ? levels_used(column) - (c->options.coding == factor_coding::full ? 0 : 1)
                   : data_->width(column);
    return count;
  }
  if (const auto* c = std::get_if<penalized_content>(&t.content)) return width_of(c->columns).value_or(0);
  if (const auto* c = std::get_if<smooth_content>(&t.content))
    return (detail_shared::choose_basis({c->options.basis, c->options.dimension, c->options.degree, c->options.penalty}, false).dimension -
            constant) * curves(c->options.by);
  if (const auto* c = std::get_if<smooth_of_content>(&t.content)) {  // the engine holds the whole basis, the constant included
    const auto& o = c->options;
    return detail_shared::choose_basis({o.basis, o.dimension, o.degree, o.penalty}, false).dimension;
  }
  if (const auto* c = std::get_if<tensor_smooth_content>(&t.content)) {
    std::int64_t count = 1;
    for (std::size_t k = 0; k < c->columns.size(); ++k)
      count *= detail_shared::choose_basis(c->options.margins.empty() ? smooth_margin{} : c->options.margins[k], true).dimension;
    return (count - constant) * curves(c->options.by);
  }
  return 0;
}

std::int64_t plan_check::free_functions_of(const placed& one) {
  std::vector<smooth_margin> margins;
  if (const auto* c = std::get_if<smooth_content>(&one.term->content))
    margins = {{c->options.basis, c->options.dimension, c->options.degree, c->options.penalty, c->options.period}};
  else if (const auto* s = std::get_if<tensor_smooth_content>(&one.term->content))
    margins = s->options.margins, margins.resize(s->columns.size());
  else
    return 0;
  std::vector<detail_shared::chosen_basis> basis;
  std::vector<double> period;
  for (const smooth_margin& m : margins) basis.push_back(detail_shared::choose_basis(m, margins.size() > 1)), period.push_back(m.period.value_or(0.0));
  return detail_shared::free_function_count(basis, period, std::ranges::find(without_constant_, one) != without_constant_.end());
}

std::int64_t plan_check::shared_elsewhere(const placed& t) {
  return std::ranges::count_if(t.term->shared_coefficients, [&](const auto& s) { return !shared_counted_.insert(s.second).second; });
}

void plan_check::count_ordinary(const std::string& term, std::int64_t coefficients) {
  ordinary_ += coefficients;
  if (coefficients > largest_.first) largest_ = {coefficients, term};
}

void plan_check::count_in_level(const std::string& factor, const std::string& column, std::int64_t coefficients) {
  in_level_[factor] += coefficients;
  level_columns_[factor].insert(column);
}

void plan_check::count_coefficients(const placed& t) {
  if (!counted_terms_.emplace(t.equation, t.term).second) return;
  if (const auto* c = std::get_if<random_content>(&t.term->content)) {
    count_in_level(c->grouping, c->grouping, static_cast<std::int64_t>(c->columns.size()));
  } else if (const auto* u = std::get_if<block_coordinate_content>(&t.term->content)) {
    const coefficient_block& b = m_.blocks.at(u->block);
    const std::int64_t size = counted_blocks_.insert(u->block).second ? b.size + static_cast<std::int64_t>(b.coordinates.size()) : 0;
    if (b.by.empty()) count_ordinary(u->block, size * b.copies);
    else count_in_level(b.by, u->index_column.empty() ? b.by : u->index_column, size);
  } else if (const auto* c = std::get_if<break_point_content>(&t.term->content)) {
    break_points_.push_back(t);
    for (const detail_shared::break_point_part& part : detail_shared::break_point_parts(*c))
      for (const placed& one : placed_terms(*part.equation, t.equation + "." + part.name)) count_coefficients(one);
  } else if (is<smooth_content>(*t.term) || is<tensor_smooth_content>(*t.term)) {
    const std::string& curve = detail_shared::shared_curve_of(*t.term);
    if (curve.empty() || counted_curves_.insert(curve).second) smooths_.push_back(t);
  } else {
    count_ordinary(term_identifier(*t.term), coefficients_of(t) - shared_elsewhere(t));
  }
}

// ---------------------------------------------------------------- the counts

void plan_check::add_count(const std::string& what, std::int64_t count, std::optional<std::int64_t> limit, std::string detail) {
  plan_.counts.push_back({what, count, limit, std::move(detail)});
}

void plan_check::count() {
  for (std::size_t k = 0; k < rows_.size(); ++k) {
    const auto read = static_cast<std::int64_t>(count_row(k).predictors.size());
    if (vector_ && read > vector_value_limit)
      refuse(code::capacity_exceeded, {"parameter " + quoted(rows_[k].name), rows_[k].name},
             "it reads " + text(read) + " linear predictors, and the engine holds " + text(vector_value_limit) +
                 " for a parameter of the law of a vector",
             {}, {.capacity = exceeded_capacity("parameter_predictors", read, vector_value_limit)});
  }
  using enum recursion_step_choice;
  if (chain_) {
    owner_ = "the states";
    for (int k = 1; k < component_count(); ++k) count_predictor({{"state[" + std::to_string(k) + "]", nullptr}});
    owner_ = "the transitions";
    const int states = component_count();
    const auto elsewhere = counted_terms_;  // what the equations that are not of a move read
    std::set<std::string> refused;
    for (int from = 1; from <= states; ++from)
      for (int to = 1; to <= states; ++to) {
        if (to == from || (plan_.step == two_states && states > 2)) continue;  // the latter is refused by choose_step()
        const auto at = m_.transitions.find({from, to});
        const term_sum& equation = at == m_.transitions.end() ? constant() : at->second;
        const std::string name = "transition[" + text(from) + ", " + text(to) + "]";
        if (plan_.step == several_states)  // coordinates that the step reads; moves with one declared value share them
          for (const placed& t : placed_terms(equation, name)) {
            const std::string where = "equation of " + quoted(t.equation) + ", term " + quoted(term_identifier(*t.term));
            if (elsewhere.contains({t.equation, t.term}) && refused.insert(where).second)
              refuse(code::unsupported_combination, {where, t.equation, term_identifier(*t.term)},
                     "a constant is read by a move between states and by an equation that is not of a move",
                     "Give each its own constant");
            count_coefficients(t);
          }
        else  // the step reads the logarithm of staying over moving, the opposite of the transition
          count_link(count_sum(equation, name), affine_map(0.0, -1.0));
      }
    if (const component_description& c = *m_.distrib->components; c.initial == chain_initial_law::free) {
      count_ordinary("the first state", states - 1);
      if (first_rows(c.order, c.series).size() < 2)
        refuse(code::not_identified, {"equation of `initial_state[1]`"},
               "there is one series, and one first state says nothing of its probability",
               "Leave `initial` out, and the states have equal probabilities in the first row");
    }
  }
  if (recursion_) {
    owner_ = "the coefficients of the recursion";
    const auto value_of = [&](const term_sum& equation, const std::string& name) {
      const std::size_t before = predictors_.size();
      count_sum(equation, name);
      // the lowering never shares a predictor between coefficients
      if (predictors_.size() == before) count_predictor({{name, nullptr}});
    };
    const auto coefficients = [&](const std::string& parameter, const recursion_level& level, bool declared,
                                  const std::map<std::string, term_sum>& said, std::int64_t number,
                                  const recursion_start* start, const term_sum* inside) {
      if (plan_.step == one_lag) {
        const bool k_varies = said.contains("kappa[1]") && !is_constant(said.at("kappa[1]"));
        const bool x_varies = said.contains("xi[1]") && !is_constant(said.at("xi[1]"));
        const std::string other = k_varies ? "xi[1]" : "kappa[1]";
        const auto at = said.find(other);
        const bool other_value =
            at != said.end() && !at->second.terms.empty() && is<value_content>(at->second.terms.front());
        if (k_varies != x_varies && !other_value && static_cast<int>(predictors_.size()) + 2 > structured_predictor_limit)
          plan_.step = several_lags;
      }
      if (plan_.step == one_lag) {
        value_of(equation_of(said, "kappa[1]"), parameter + ".kappa[1]");
        value_of(equation_of(said, "xi[1]"), parameter + ".xi[1]");
        count_link({{{parameter + ".xi[1]", nullptr}}, {}}, atanh_map());
      } else {
        const std::set<std::string> read = coefficients_read(level, parameter, declared);
        for (const std::string& name : read) value_of(equation_of(said, name), parameter + "." + name);
        if (keeps_stationary(level, parameter, declared)) {
          int own_xi = 0;
          const auto own = level.level_of.find(parameter);
          for (const int lag : own == level.level_of.end() ? std::vector<int>{1} : own->second) {
            const std::string name = "xi[" + text(lag) + "]";
            if (!read.contains(name)) continue;
            count_link({{{parameter + "." + name, nullptr}}, {}}, atanh_map());
            ++own_xi;
          }
          if (own_xi > 1) recursion_formulas_ += own_xi - 1;
        }
        // an equation not read is one constant, which another may read too
        std::int64_t unread_said = 0;
        for (const auto& [name, equation] : said) {
          if (read.contains(name)) continue;
          ++unread_said;
          for (const placed& t : placed_terms(equation, parameter + "." + name)) count_coefficients(t);
        }
        count_ordinary("the coefficients of the recursion",
                       number - unread_said - static_cast<std::int64_t>(read.size()));
      }
      if (start && start->kind == recursion_start_kind::free)
        for (const std::vector<placed> terms = placed_terms(start->equation, parameter + ".start"); const placed& t : terms) {
          const auto* c = std::get_if<linear_content>(&t.term->content);
          if (!c || !is_start_of_levels(terms, *c)) count_coefficients(t);  // the free starts of the levels of a factor are in a grouping
          else if (counted_terms_.emplace(t.equation, t.term).second) count_in_level(c->columns.front(), c->columns.front(), 1);
        }
      if (inside)
        for (const placed& t : placed_terms(*inside, parameter + ".step")) count_coefficients(t);
    };
    for (const law_row& row : rows_)
      if (row.terms())
        for (const model_term* t : expanded(*row.terms()))
          if (const auto* c = std::get_if<score_driven_content>(&t->content))
            coefficients(row.name, levels_of(*c, row.name).at(row.name), false, c->coefficients,
                         c->options.score_lags.value_or(1) + c->options.state_lags.value_or(1),
                         c->options.start ? &*c->options.start : nullptr, nullptr);
    for (const auto& [name, r] : m_.recursions)
      for (const auto& [parameter, level] : r.levels) {
        std::int64_t number = !level.score_of.contains(parameter) + !level.level_of.contains(parameter);
        for (const auto* drivers : {&level.score_of, &level.level_of})
          for (const auto& [from, lags] : *drivers) number += static_cast<std::int64_t>(lags.size());
        coefficients(parameter, level, true, level.coefficients, number,
                     level.start ? &*level.start : r.start ? &*r.start : nullptr, &level.inside);
      }
  }

  without_constant_ = detail_shared::find_constants(read_equations_, *data_).without_constant;
  for (const placed& t : smooths_) count_ordinary(term_identifier(*t.term), coefficients_of(t));
  // the grouping of the latent classes is one of the engine's also without effects of it
  if (classes_ && in_level_.empty()) count_in_level(m_.distrib->components->by, m_.distrib->components->by, 0);

  // ---- linear predictors
  std::string holder = "the engine holds ";
  int limit = vector_ ? detail_validate::vector_predictor_limit : detail_validate::predictor_limit;
  if (recursion_) holder = "a score-driven recursion holds ", limit = structured_predictor_limit;
  if (chain_) {
    holder = "a chain of " + text(component_count()) + " states holds ";
    limit = component_count() > 2 ? long_chain_predictor_limit : structured_predictor_limit;
  }
  if (by_subject_) holder = "one with a break-point term holds ", limit = detail_shared::break_point_predictor_limit;
  std::string detail;
  for (const auto& [owner, n] : spent_) detail += (detail.empty() ? "" : ", ") + text(n) + " for " + owner;
  const auto predictors = static_cast<std::int64_t>(predictors_.size());
  add_count("linear predictors", predictors, limit, detail);
  const bool recursion_predictors =
      std::ranges::any_of(spent_, [](const auto& p) { return p.first == "the coefficients of the recursion"; });
  if (predictors > limit)
    refuse(code::capacity_exceeded, {},
           "the model needs " + text(predictors) + " linear predictors and " + holder + text(limit) + ": " + detail,
           component_count()      ? "Share a parameter between the components, or use fewer of them"
           : recursion_predictors ? "Leave the coefficients of the recursion constant"
                                  : "",
           {.capacity = exceeded_capacity("linear_predictors", predictors, limit)});

  // ---- nodes
  std::int64_t formulas = static_cast<std::int64_t>(sums_.size() + positive_sums_.size()) + recursion_formulas_, smooths = 0;
  for (const auto& [key, value] : nodes_) {
    const auto* smooth = std::get_if<smooth_of_content>(&key.second->content);
    ++(smooth ? smooths : formulas);
    if (smooth && !smooth->options.by.empty()) ++formulas;  // the product
  }
  const std::int64_t nodes = static_cast<std::int64_t>(links_.size()) + formulas + smooths + (transform_ ? 2 : 0);
  detail = text(static_cast<std::int64_t>(links_.size())) + " for links, " + text(formulas) +
           (recursion_formulas_ > 0 ? " for formulas, curves, sums that contain them and coefficients of a recursion, "
            : !positive_sums_.empty() ? " for formulas, curves, sums that contain them and positive effects, "
                                    : " for formulas, curves and sums that contain them, ") +
           text(smooths) + " for smooths of a value" +
           (transform_ ? std::string(", 2 for the ") + transform_ + " transform" : "");
  add_count("nodes", nodes, vector_ ? std::nullopt : std::optional<std::int64_t>(detail_validate::node_limit),
            nodes ? detail : "");
  if (!vector_ && nodes > detail_validate::node_limit)
    refuse(code::capacity_exceeded, {},
           "the model needs " + text(nodes) + " nodes and the engine holds " + text(detail_validate::node_limit) + ": " + detail,
           "Write a formula that is read by another inside it, or give a parameter the link `identity`",
           {.capacity = exceeded_capacity("nodes", nodes, detail_validate::node_limit)});

  // ---- the parameters of the law, the weights of the components included
  std::int64_t parameters = std::max(component_count() - 1, 0);
  for (const described_parameter& p : table_)
    parameters += p.role == described_parameter_role::law || p.role == described_parameter_role::atom_mass;
  const bool structured = recursion_ || chain_;
  limit = structured ? structured_parameter_limit
          : vector_ ? detail_validate::vector_predictor_limit : detail_validate::law_parameter_limit;
  add_count("parameters of the law", parameters, limit, component_count() ? "the weights of the components included" : "");
  if (parameters > limit)
    refuse(code::capacity_exceeded, {},
           "the law of the response has " + text(parameters) + " parameters" +
               (component_count() ? ", the weights of the components included" : "") + ", and " +
               (structured ? holder : "the engine holds ") + text(limit),
           {}, {.capacity = exceeded_capacity("law_parameters", parameters, limit)});

  // ---- groupings and coefficients
  std::int64_t groupings = 0;
  for (const auto& [factor, columns] : level_columns_) groupings += static_cast<std::int64_t>(columns.size());
  add_count("groupings", groupings, by_subject_ ? 1 : detail_validate::grouping_limit);
  if (groupings > detail_validate::grouping_limit)
    refuse(code::capacity_exceeded, {},
           "the model needs " + text(groupings) + " groupings, one for each column that gives the level of a row, and the engine "
           "holds " + text(detail_validate::grouping_limit),
           {}, {.capacity = exceeded_capacity("groupings", groupings, detail_validate::grouping_limit)});
  add_count("coefficients outside groupings", ordinary_, {});
  if (by_subject_) count_starts();
}

// Every choice of as many places as a term has break-points is a start; a position whose equation has no constant is not
// moved. A start that the user gives for the constant of a position is the only one.
void plan_check::count_starts() {
  const break_point_fit_settings settings = options_.break_points.value_or(break_point_fit_settings{});
  std::int64_t starts = 1;
  bool given = false;
  for (const placed& t : break_points_) {
    const auto& c = std::get<break_point_content>(t.term->content);
    bool moved = true;
    for (const detail_shared::break_point_part& part : detail_shared::break_point_parts(c)) {
      if (!part.is_position) continue;
      const std::vector<const model_term*> terms = expanded(*part.equation);
      moved = moved && std::ranges::any_of(terms, [](const model_term* one) { return is<intercept_content>(*one); });
      given = given || std::ranges::any_of(options_.starts, [&](const start_value& s) {
                return s.parameter == t.equation + "." + part.name && s.term == "intercept";
              });
    }
    if (!moved) continue;
    const std::int64_t K = c.options.count, places = std::max<std::int64_t>(settings.places, K + 1);
    std::int64_t choices = 1;
    for (std::int64_t k = 1; k <= K; ++k) choices = choices * (places - K + k) / k;
    starts = std::min<std::int64_t>(starts * choices, 1000000);
  }
  if (given) starts = 1;
  add_count("starts", starts, break_point_start_limit);
  if (starts > break_point_start_limit)
    refuse(code::capacity_exceeded, {},
           "the break-points are searched from " + text(starts) + " starts, and the limit is " + text(break_point_start_limit),
           "Give a start for the constant of each position",
           {.capacity = exceeded_capacity("starts", starts, break_point_start_limit)});
}

double plan_check::integrated_coefficients() {
  double n = static_cast<double>(ordinary_ - on_criterion_);
  for (const auto& [factor, coefficients] : in_level_)
    for (const std::string& column : level_columns_.at(factor)) n += static_cast<double>(coefficients * levels_used(column));
  return n;
}

void plan_check::check_memory() {
  std::int64_t block = ordinary_;
  for (const auto& [factor, coefficients] : in_level_)  // each grouping reads all those of a level
    block += coefficients * static_cast<std::int64_t>(level_columns_.at(factor).size());
  // as in row_block_scratch_bytes(): two vectors and one triangle of numbers for each thread
  const double n = static_cast<double>(block), bytes = 8.0 * (2.0 * n + n * (n + 1.0) / 2.0);
  const int threads = std::max(1, options_.threads.value_or(static_cast<int>(std::thread::hardware_concurrency())));
  const std::uint64_t limit = options_.memory_limit.value_or(default_memory);
  add_count("bytes of the dense block of a thread", static_cast<std::int64_t>(bytes), {},
            text(block) + " coefficients");
  double filled = 0.0, largest_filled = 0.0;
  std::string largest_filled_term, largest_filled_equation;
  if (plan_.route == fit_route::marginal_criterion) {
    for (const auto& [equation, term] : assigned_) {
      const auto* p = std::get_if<penalized_content>(&term->content);
      if (!p || !p->options.centered) continue;
      if (std::ranges::none_of(p->columns, [&](const std::string& col) { return data_->kind(col) == column_kind::sparse_matrix; }))
        continue;
      const bool has_constant_on_criterion = std::ranges::any_of(assigned_, [&](const auto& other) {
        return other.first == equation && is_constant_on_criterion(equation, *other.second);
      });
      if (!has_constant_on_criterion) continue;
      std::int64_t width = 0;
      for (const std::string& col : p->columns) width += data_->width(col);
      const double term_bytes = 12.0 * static_cast<double>(plan_.rows.size()) * static_cast<double>(width);
      filled += term_bytes;
      if (term_bytes > largest_filled) {
        largest_filled = term_bytes;
        largest_filled_term = term_identifier(*term);
        largest_filled_equation = equation;
      }
    }
  }
  if (filled > 0.0) add_count("bytes of the centered columns", static_cast<std::int64_t>(filled), {}, "");
  if (bytes * threads > static_cast<double>(limit))
    refuse(code::capacity_exceeded, {},
           "the largest part of a dense block of " + text(block) + " is " + number_of(largest_.first, "coefficient") + " of " + quoted(largest_.second) +
               "; it takes " + bytes_text(bytes) + " per thread and " + bytes_text(bytes * threads) + " on " +
               text(threads) + (threads == 1 ? " thread" : " threads") + ", above the limit of " +
               bytes_text(static_cast<double>(limit)),
           "Declare them as effects of a grouping, reduce them, or raise `memory_limit`",
           {.capacity = exceeded_capacity("memory_bytes", bytes * threads, limit)});
  else if (filled > 0.0 && bytes * threads + filled > static_cast<double>(limit))
    refuse(code::capacity_exceeded, {},
           "the columns of " + quoted(largest_filled_term) + " in the equation of " + quoted(largest_filled_equation) +
               " take " + bytes_text(filled) +
               " when their means are subtracted, because every row then reads all of them, above the limit of " +
               bytes_text(static_cast<double>(limit)),
           "Write `standardize = FALSE` in that term, or raise `memory_limit`",
           {.parameter = largest_filled_equation, .term = largest_filled_term,
            .capacity = exceeded_capacity("memory_bytes", bytes * threads + filled, limit)});
}

}  // namespace laplace::model::detail_plan
