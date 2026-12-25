// check(), second part: the parameters of the law with their equations, the step of a recursion or chain, and what the
// model uses of the capacities of the engine. The counts follow lower_plain_model(): one linear predictor for the terms of
// a sum that are linear in their coefficients, one node for each other term, one more for their sum.
#include "curve_names.hpp"
#include "name_list.hpp"
#include "plan_checks.hpp"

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

std::string bytes_text(double bytes) {
  const char* const units[] = {"bytes", "kB", "MB", "GB", "TB"};
  int unit = 0;
  while (bytes >= 1000.0 && unit < 4) bytes /= 1000.0, ++unit;
  char buffer[32];
  std::snprintf(buffer, sizeof buffer, "%.3g %s", bytes, units[unit]);
  return buffer;
}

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
        row.name += "[" + std::to_string(p.component) + "]";
    }
    if (std::ranges::find(rows_, row.name, &law_row::name) != rows_.end()) return;  // shared by the components
    row.owner = quoted(p.name);
    row.held = &p != &exponent_ && std::ranges::none_of(free_, [&](const described_parameter& f) {
      return f.name == p.name && f.component == p.component;
    });
    row.own_scale = p.default_link.name == "alr" || p.role == described_parameter_role::atom_mass ||
                    (vector_ && (!p.bare_name.empty() ? !p.location : p.name == "correlation"));
    const bool wrote = row.said && row.said->link;
    if (!row.held)
      plan_.links.push_back({row.name, wrote ? *row.said->link : p.default_link, !wrote, !row.terms()});
    rows_.push_back(std::move(row));
  };
  for (const described_parameter& p : table_)
    if (p.role == described_parameter_role::law || p.role == described_parameter_role::atom_mass) add(p);
  if (box_cox_) {
    exponent_.name = "exponent";
    exponent_.default_link = identity_map();
    add(exponent_);
  }
  if (component_count() == 0 || chain_) return;
  const parameter_description& w = m_.component_weight;
  for (int k = 1; k < component_count(); ++k) {
    const auto own = w.components.find(k);
    rows_.push_back({.name = "weight[" + std::to_string(k) + "]", .owner = "the weights",
                     .said = own != w.components.end() ? &own->second : &w.equation});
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
                  "Declare one with `score_driven()` and give it a level in each parameter");
  if (!all.empty()) check_step_of(all.front().first, all.front().second);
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
  std::string varying;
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
             "Give it a lag in `score_of()` or in `level_of()`");
    if (kind(level) != kind(levels.begin()->second))
      refuse(code::unsupported_combination, one,
             "its start is not of the same kind as that of the level of " + quoted(levels.begin()->first) +
                 ", and the engine has one kind for all the levels",
             "Give all the levels a stationary start, or all a given one, or all a free one");
    coefficients += moved_by, states += largest;
    for (const model_term* t : expanded(level.inside)) {
      simple = false;
      columns += coefficients_of(*t);
      if (!is<linear_content>(*t))
        refuse(code::unsupported_combination, one,
               "terms inside the step: " + quoted(term_identifier(*t)) + " is not a linear term, the only kind that the step holds");
    }
    for (const auto& [name, equation] : level.coefficients)
      if (varying.empty() && !is_constant(equation)) varying = "level of " + quoted(parameter) + ", coefficient " + quoted(name);
  }
  if (!varying.empty()) {
    plan_.step = recursion_step_choice::one_lag;
    if (!simple || coefficients != 2)
      refuse(code::unsupported_combination, {at.where + ", " + varying},
             "it has an equation beyond a constant, which needs a recursion with one level, one lag of its score, one of its "
             "state and no terms inside the step",
             "Leave the coefficients constant, or keep only the first lags");
    return;
  }
  plan_.step = simple ? recursion_step_choice::several_lags : recursion_step_choice::joint_levels;
  if (simple) return;
  const auto beyond = [&](std::int64_t count, int limit, const std::string& has) {
    if (count > limit)
      refuse(code::capacity_exceeded, at, has + " " + text(count) + " and the engine holds " + text(limit));
  };
  beyond(coefficients, joint_coefficient_limit, "the number of its coefficients is");
  beyond(columns, joint_coefficient_limit, "the number of columns inside its steps is");
  beyond(states, joint_state_limit, "the sum of the largest lags of its levels is");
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
  counted_value v;
  if (row.held || !row.terms()) {
    v.key = {{row.name, nullptr}};
    v.predictors = {v.key};
    count_predictor(v.key);
    if (!row.held) count_ordinary(row.name, 1);
  } else {
    v = count_sum(*row.terms(), row.name, component_count() == 0);
  }
  if (row.parameter && !row.held && !row.own_scale)
    count_link(v, row.said && row.said->link ? *row.said->link : row.parameter->default_link);
  owner_ = before;
  counted_rows_.emplace(index, v);
  return v;
}

plan_check::counted_value plan_check::count_sum(const term_sum& sum, const std::string& equation, bool of_parameter) {
  counted_value v;
  value_key linear;
  std::vector<placed> nodes;
  for (const placed& t : placed_terms(sum, equation)) {
    v.key.emplace(t.equation, t.term);
    if (is_node(*t.term)) {
      nodes.push_back(t);
    } else {
      linear.emplace(t.equation, t.term);
      count_coefficients(t);
    }
  }
  if (nodes.empty() && of_parameter && !parameter_values_.insert(v.key).second) {
    linear.emplace(equation, nullptr);  // two parameters share a predictor only in a law with components
    v.key = linear;
  }
  if (!linear.empty()) {
    count_predictor(linear);
    v.predictors.insert(linear);
  }
  for (const placed& t : nodes) v.predictors.merge(count_node(t).predictors);
  if (nodes.size() + (linear.empty() ? 0 : 1) > 1 && !nodes.empty()) sums_.insert(v.key);
  return v;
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
    counted_value v = count_row(static_cast<std::size_t>(at - rows_.begin()));
    if (at->own_scale) count_link(v, at->parameter->default_link);
    return v;
  }
  const std::pair<std::string, const model_term*> key{t.equation, t.term};
  if (const auto at = nodes_.find(key); at != nodes_.end()) return at->second;
  counted_value v{{key}, {}};
  const auto read = [&](const term_sum& sum, const std::string& name) {
    const counted_value part = count_sum(sum, t.equation + "." + name);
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
    read(std::get<smooth_of_content>(t.term->content).argument, "argument");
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

std::int64_t plan_check::coefficients_of(const model_term& t) {
  const auto functions = [](const auto& s, int usual) {
    return static_cast<std::int64_t>(s.dimension.value_or(s.basis == smooth_basis::fourier ? std::max(usual, 5) : usual));
  };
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
  if (const auto* c = std::get_if<smooth_content>(&t.content)) return (functions(c->options, 10) - 1) * curves(c->options.by);
  if (const auto* c = std::get_if<smooth_of_content>(&t.content)) return functions(c->options, 10) - 1;
  if (const auto* c = std::get_if<tensor_smooth_content>(&t.content)) {
    std::int64_t count = 1;
    for (std::size_t k = 0; k < c->columns.size(); ++k)
      count *= c->options.margins.empty() ? 5 : functions(c->options.margins[k], 5);
    return (count - 1) * curves(c->options.by);
  }
  return 0;
}

void plan_check::count_ordinary(const std::string& term, std::int64_t coefficients) {
  ordinary_ += coefficients;
  if (coefficients > largest_.first) largest_ = {coefficients, term};
}

void plan_check::count_coefficients(const placed& t) {
  if (!counted_terms_.emplace(t.equation, t.term).second) return;
  if (const auto* c = std::get_if<random_content>(&t.term->content)) {
    in_level_[c->grouping] += static_cast<std::int64_t>(c->columns.size());
  } else if (const auto* u = std::get_if<block_coordinate_content>(&t.term->content)) {
    const coefficient_block& b = m_.blocks.at(u->block);
    const std::string& by = u->index_column.empty() ? b.by : u->index_column;
    if (!counted_blocks_.insert(u->block + "\n" + by).second) return;
    const std::int64_t size = b.size + static_cast<std::int64_t>(b.coordinates.size());
    if (by.empty()) count_ordinary(u->block, size * b.copies);
    else in_level_[by] += size;
  } else {
    count_ordinary(term_identifier(*t.term), coefficients_of(*t.term));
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
                 " for a parameter of the law of a vector");
  }
  using enum recursion_step_choice;
  if (chain_) {
    owner_ = "the states";
    for (int k = 1; k < component_count(); ++k) count_predictor({{"state[" + std::to_string(k) + "]", nullptr}});
    owner_ = "the transitions";
    const int states = component_count();
    for (int from = 1; from <= states; ++from)
      for (int to = 1; to <= states; ++to) {
        if (to == from || (plan_.step == two_states && states > 2)) continue;  // the latter is refused by choose_step()
        const auto at = m_.transitions.find({from, to});
        const term_sum& equation = at == m_.transitions.end() ? constant() : at->second;
        const std::string name = "transition[" + text(from) + ", " + text(to) + "]";
        if (plan_.step == several_states)  // coordinates that the step reads; moves with one declared value share them
          for (const placed& t : placed_terms(equation, name)) count_coefficients(t);
        else  // the step reads the logarithm of staying over moving, the opposite of the transition
          count_link(count_sum(equation, name), affine_map(0.0, -1.0));
      }
    if (m_.distrib->components->initial == chain_initial_law::free) count_ordinary("the first state", states - 1);
  }
  if (recursion_) {
    owner_ = "the coefficients of the recursion";
    const auto coefficients = [&](const std::string& parameter, const std::map<std::string, term_sum>& said,
                                  std::int64_t number, const recursion_start* start, const term_sum* inside) {
      if (plan_.step == one_lag) {
        count_sum(equation_of(said, "kappa[1]"), parameter + ".kappa[1]");
        count_link(count_sum(equation_of(said, "xi[1]"), parameter + ".xi[1]"), atanh_map());
      } else {
        count_ordinary("the coefficients of the recursion", number);
      }
      if (start && start->kind == recursion_start_kind::free)
        for (const placed& t : placed_terms(start->equation, parameter + ".start")) count_coefficients(t);
      if (inside)
        for (const placed& t : placed_terms(*inside, parameter + ".step")) count_coefficients(t);
    };
    for (const law_row& row : rows_)
      if (row.terms())
        for (const model_term* t : expanded(*row.terms()))
          if (const auto* c = std::get_if<score_driven_content>(&t->content))
            coefficients(row.name, c->coefficients, c->options.score_lags.value_or(1) + c->options.state_lags.value_or(1),
                         c->options.start ? &*c->options.start : nullptr, nullptr);
    for (const auto& [name, r] : m_.recursions)
      for (const auto& [parameter, level] : r.levels) {
        std::int64_t number = !level.score_of.contains(parameter) + !level.level_of.contains(parameter);
        for (const auto* drivers : {&level.score_of, &level.level_of})
          for (const auto& [from, lags] : *drivers) number += static_cast<std::int64_t>(lags.size());
        coefficients(parameter, level.coefficients, number, level.start ? &*level.start : r.start ? &*r.start : nullptr,
                     &level.inside);
      }
  }

  // ---- linear predictors
  std::string holder = "the engine holds ";
  int limit = detail_validate::predictor_limit;
  if (recursion_) holder = "a score-driven recursion holds ", limit = structured_predictor_limit;
  if (classes_) holder = "latent classes hold ", limit = structured_predictor_limit;
  if (chain_) {
    holder = "a chain of " + text(component_count()) + " states holds ";
    limit = component_count() > 2 ? long_chain_predictor_limit : structured_predictor_limit;
  }
  std::string detail;
  for (const auto& [owner, n] : spent_) detail += (detail.empty() ? "" : ", ") + text(n) + " for " + owner;
  const auto predictors = static_cast<std::int64_t>(predictors_.size());
  add_count("linear predictors", predictors, limit, detail);
  if (predictors > limit)
    refuse(code::capacity_exceeded, {},
           "the model needs " + text(predictors) + " linear predictors and " + holder + text(limit) + ": " + detail,
           component_count() ? "Share a parameter between the components, or use fewer of them"
           : recursion_ && plan_.step == one_lag ? "Leave the coefficients of the recursion constant" : "");

  // ---- nodes
  std::int64_t formulas = static_cast<std::int64_t>(sums_.size()), smooths = 0;
  for (const auto& [key, value] : nodes_) ++(is<smooth_of_content>(*key.second) ? smooths : formulas);
  const std::int64_t nodes = static_cast<std::int64_t>(links_.size()) + formulas + smooths + (box_cox_ ? 2 : 0);
  detail = text(static_cast<std::int64_t>(links_.size())) + " for links, " + text(formulas) +
           " for formulas, curves and sums that contain them, " + text(smooths) + " for smooths of a value" +
           (box_cox_ ? ", 2 for the Box-Cox transform" : "");
  add_count("nodes", nodes, detail_validate::node_limit, nodes ? detail : "");
  if (nodes > detail_validate::node_limit)
    refuse(code::capacity_exceeded, {},
           "the model needs " + text(nodes) + " nodes and the engine holds " + text(detail_validate::node_limit) + ": " + detail,
           "Write a formula that is read by another inside it, or give a parameter the link `identity_map()`");

  // ---- the parameters of the law, the weights of the components included
  std::int64_t parameters = box_cox_ + std::max(component_count() - 1, 0);
  for (const described_parameter& p : table_)
    parameters += p.role == described_parameter_role::law || p.role == described_parameter_role::atom_mass;
  const bool structured = recursion_ || chain_ || classes_;
  limit = structured ? structured_parameter_limit : detail_validate::law_parameter_limit;
  add_count("parameters of the law", parameters, limit, component_count() ? "the weights of the components included" : "");
  if (parameters > limit)
    refuse(code::capacity_exceeded, {},
           "the law of the response has " + text(parameters) + " parameters" +
               (component_count() ? ", the weights of the components included" : "") + ", and " +
               (structured ? holder : "the engine holds ") + text(limit));

  // ---- groupings and coefficients
  add_count("groupings", static_cast<std::int64_t>(groupings_.size()), detail_validate::grouping_limit);
  add_count("coefficients outside groupings", ordinary_, {});
}

void plan_check::check_memory() {
  std::int64_t block = ordinary_;
  for (const auto& [grouping, coefficients] : in_level_) block += coefficients;
  if (classes_ && block > class_coefficient_limit)
    refuse(code::capacity_exceeded, {},
           "latent classes hold " + text(class_coefficient_limit) + " coefficients in a block, and here there are " + text(block) +
               ": those outside groupings and those of one level");
  // as in row_block_scratch_bytes(): two vectors and one triangle of numbers for each thread
  const double n = static_cast<double>(block), bytes = 8.0 * (2.0 * n + n * (n + 1.0) / 2.0);
  const int threads = std::max(1, options_.threads.value_or(static_cast<int>(std::thread::hardware_concurrency())));
  const std::uint64_t limit = options_.memory_limit.value_or(default_memory);
  add_count("bytes of the dense block of a thread", static_cast<std::int64_t>(bytes), {},
            text(block) + " coefficients");
  if (bytes * threads > static_cast<double>(limit))
    refuse(code::capacity_exceeded, {},
           "the largest part of a dense block of " + text(block) + " is " + number_of(largest_.first, "coefficient") + " of " + quoted(largest_.second) +
               "; it takes " + bytes_text(bytes) + " per thread and " + bytes_text(bytes * threads) + " on " +
               text(threads) + (threads == 1 ? " thread" : " threads") + ", above the limit of " +
               bytes_text(static_cast<double>(limit)),
           "Declare them as effects of a grouping, reduce them, or raise `memory_limit`");
}

}  // namespace laplace::model::detail_plan
