// validate(), second part: the equations and their terms, the declared values, blocks and recursions, what cannot be
// fitted together, and the counts against what the engine holds.
#include "curve_names.hpp"
#include "name_list.hpp"
#include "shared_rules.hpp"
#include "validate_checks.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <iterator>
#include <tuple>

namespace laplace::model::detail_validate {

using detail_names::listed_names;
using detail_names::number_text;
using detail_names::quoted;

namespace {

template <class... F>
struct overloaded : F... {
  using F::operator()...;
};

template <class T>
bool is(const model_term& t) {
  return std::holds_alternative<T>(t.content);
}

bool is_formula(const model_term& t) { return is<formula_content>(t) || is<curve_content>(t); }

// the term reads a value and has no coefficient that multiplies a column of the data
bool reads_only(const model_term& t) {
  return is_formula(t) || is<value_content>(t) || is<parameter_value_content>(t) || is<smooth_of_content>(t);
}

template <class T>
std::vector<std::string> keys(const std::map<std::string, T>& m) {
  std::vector<std::string> names;
  for (const auto& [name, value] : m) names.push_back(name);
  return names;
}

// "the model has no value `x`; its values are ..."
std::string no_such(const std::string& kind, const std::string& name, const std::vector<std::string>& names) {
  const std::string sentence = "the model has no " + kind + " " + quoted(name);
  return names.empty() ? sentence + ", and declares none" : sentence + "; its " + kind + "s are " + listed_names(names, name);
}

std::string all_quoted(const std::vector<std::string>& names) {
  std::string text;
  for (const std::string& n : names) text += (text.empty() ? "" : ", ") + quoted(n);
  return text;
}

check_place inside(const check_place& at, const std::string& part) {
  check_place p = at;
  p.where += ", " + part;
  p.of_parameter = false;
  return p;
}

std::vector<std::string> coordinate_names(const coefficient_block& b) {
  std::vector<std::string> names;
  for (int k = 1; k <= b.size; ++k) names.push_back(std::to_string(k));
  for (const block_coordinate& c : b.coordinates) names.push_back(c.name);
  return names;
}

// a letter, an underscore or a byte of a letter outside ASCII, as in the names that compile_formula() reads
bool name_start(char c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_' || static_cast<unsigned char>(c) >= 0x80;
}
bool digit(char c) { return c >= '0' && c <= '9'; }

}  // namespace

std::vector<std::string> formula_names(const std::string& text) {
  std::vector<std::string> names;
  for (std::size_t i = 0; i < text.size();) {
    if (digit(text[i]) || (text[i] == '.' && i + 1 < text.size() && digit(text[i + 1]))) {
      double v = 0.0;  // so that the e of 1e5 is not a name
      i = static_cast<std::size_t>(std::from_chars(text.data() + i, text.data() + text.size(), v).ptr - text.data());
    } else if (name_start(text[i]) || (text[i] == '.' && i + 1 < text.size() && name_start(text[i + 1]))) {
      const std::size_t start = i;
      while (i < text.size() && (name_start(text[i]) || digit(text[i]) || text[i] == '.')) ++i;
      const std::string name = text.substr(start, i - start);
      const std::size_t next = text.find_first_not_of(" \t\r\n", i);
      const bool function = next != std::string::npos && text[next] == '(';
      if (!function && std::ranges::find(names, name) == names.end()) names.push_back(name);
    } else {
      ++i;
    }
  }
  return names;
}

void for_each_inner_sum(const model_term& term, const std::function<void(const term_sum&)>& f) {
  const auto nonlinear = [&](const auto& c) {
    for (const nonlinear_parameter& p : c.parameters) f(p.equation);
  };
  std::visit(overloaded{[&](const formula_content& c) { nonlinear(c); }, [&](const curve_content& c) { nonlinear(c); },
                        [&](const smooth_of_content& c) { f(c.argument); },
                        [&](const score_driven_content& c) {
                          for (const auto& [name, equation] : c.coefficients) f(equation);
                          if (c.options.start) f(c.options.start->equation);
                        },
                        [&](const break_point_content& c) {
                          for (const auto* part : {&c.positions, &c.changes, &c.jumps})
                            for (const auto& [k, equation] : *part) f(equation);
                        },
                        [](const auto&) {}},
             term.content);
}

void for_each_sum(const model_content& m, const std::function<void(const term_sum&)>& f) {
  const std::function<void(const term_sum&)> walk = [&](const term_sum& sum) {
    f(sum);
    for (const model_term& t : sum.terms) for_each_inner_sum(t, walk);
  };
  const auto equations = [&](const parameter_description& p) {
    if (p.equation.terms) walk(*p.equation.terms);
    for (const auto& [k, e] : p.components)
      if (e.terms) walk(*e.terms);
  };
  for (const auto& [name, p] : m.parameters) equations(p);
  equations(m.component_weight);
  for (const auto& [move, terms] : m.transitions) walk(terms);
  for (const auto& [name, terms] : m.values) walk(terms);
  for (const auto& [name, r] : m.recursions) {
    if (r.start) walk(r.start->equation);
    for (const auto& [parameter, level] : r.levels) {
      walk(level.inside);
      for (const auto& [coefficient, terms] : level.coefficients) walk(terms);
      if (level.start) walk(level.start->equation);
    }
  }
}

std::vector<const model_term*> model_check::expanded(const term_sum& sum) const {
  std::vector<const model_term*> terms;
  std::set<std::string> open;  // a value that reads itself is reported by check_cycles()
  const std::function<void(const term_sum&)> walk = [&](const term_sum& s) {
    for (const model_term& t : s.terms) {
      const auto* v = std::get_if<value_content>(&t.content);
      const auto at = v ? m_.values.find(v->value) : m_.values.end();
      if (at == m_.values.end()) {
        terms.push_back(&t);
      } else if (open.insert(v->value).second) {
        walk(at->second);
        open.erase(v->value);
      }
    }
  };
  walk(sum);
  return terms;
}

std::set<std::string> model_check::columns_read(const term_sum& sum) const {
  std::set<std::string> columns, open;
  const std::function<void(const term_sum&)> walk = [&](const term_sum& s) {
    for (const model_term& t : s.terms) {
      const auto add = [&](const std::string& c) {
        if (!c.empty()) columns.insert(c);
      };
      std::visit(overloaded{[&](const linear_content& c) { columns.insert(c.columns.begin(), c.columns.end()); },
                            [&](const offset_content& c) { add(c.column); },
                            [&](const smooth_content& c) { add(c.column), add(c.options.by); },
                            [&](const tensor_smooth_content& c) {
                              columns.insert(c.columns.begin(), c.columns.end());
                              add(c.options.by);
                            },
                            [&](const smooth_of_content& c) { add(c.options.by); },
                            [&](const random_content& c) {
                              add(c.grouping);
                              for (const std::string& name : c.columns)
                                if (name != "1") add(name);
                            },
                            [&](const penalized_content& c) { columns.insert(c.columns.begin(), c.columns.end()); },
                            [&](const formula_content& c) {
                              for (const std::string& name : formula_names(c.text))
                                if (name != "pi" && std::ranges::none_of(c.parameters, [&](const auto& p) {
                                      return p.name == name;
                                    }))
                                  add(name);
                            },
                            [&](const curve_content& c) { columns.insert(c.columns.begin(), c.columns.end()); },
                            [&](const value_content& c) {
                              const auto at = m_.values.find(c.value);
                              if (at != m_.values.end() && open.insert(c.value).second) walk(at->second);
                            },
                            [&](const block_coordinate_content& c) {
                              const auto at = m_.blocks.find(c.block);
                              add(c.index_column.empty() && at != m_.blocks.end() ? at->second.by : c.index_column);
                              columns.insert(c.multipliers.begin(), c.multipliers.end());
                            },
                            [&](const break_point_content& c) { add(c.column); }, [](const auto&) {}},
                 t.content);
      for_each_inner_sum(t, walk);
    }
  };
  walk(sum);
  return columns;
}

// ---------------------------------------------------------------- equations

void model_check::check_equations() {
  for (const auto& [name, p] : m_.parameters) check_parameter(name, p);

  const std::optional<component_description> components =
      m_.distrib ? m_.distrib->components : std::optional<component_description>{};
  const bool chain = components && components->kind == component_kind::hidden_states;
  const int count = component_count();
  const parameter_description& weight = m_.component_weight;
  const check_place at{"component weights"};
  if (weight != parameter_description{}) {
    if (m_.distrib && (!components || chain))
      refuse(model_error_code::not_applicable, at,
             chain ? "hidden states have no weights" : "the law has no components",
             chain ? "Give equations to the transitions between the states" : "");
    if (weight.equation.terms) check_equation(weight.equation, nullptr, at);
    for (const auto& [k, equation] : weight.components) {
      const check_place one{"weight of component " + std::to_string(k)};
      if (components && !chain && (k < 1 || k >= count))
        refuse(model_error_code::invalid_number, one,
               k == count ? "the weight of the last component follows from the others and has no equation"
                          : "the law has " + std::to_string(count) + " components");
      check_equation(equation, nullptr, one);
    }
    if (components && components->kind == component_kind::latent_classes && data_ && data_->has_column(components->by)) {
      const auto constant = [&](const parameter_equation& e, const check_place& where) {
        if (!e.terms) return;
        for (const std::string& column : columns_read(*e.terms))
          if (data_->has_column(column) && column != components->by)
            on_rows_.push_back([=, this, by = components->by] { check_constant_within(column, by, where); });
      };
      constant(weight.equation, at);
      for (const auto& [k, equation] : weight.components)
        constant(equation, {"weight of component " + std::to_string(k)});
    }
  }

  for (const auto& [move, terms] : m_.transitions) {
    const auto [from, to] = move;
    const check_place one{"transition from state " + std::to_string(from) + " to state " + std::to_string(to)};
    if (m_.distrib && !chain)
      refuse(model_error_code::not_applicable, one, "the law has no hidden states");
    else if (chain && (from < 1 || to < 1 || from > count || to > count))
      refuse(model_error_code::invalid_number, one, "the law has " + std::to_string(count) + " hidden states");
    else if (from == to)
      refuse(model_error_code::not_applicable, one,
             "the probability of staying in a state follows from the others and has no equation");
    check_equation({std::nullopt, terms}, nullptr, one);
    refuse_shared(terms, one);
  }

  if (components && !m_.parameters.empty() && !table_.empty() &&
      std::ranges::none_of(m_.parameters, [](const auto& p) {
        return p.second.per_component || !p.second.components.empty();
      }))
    refuse(model_error_code::not_identified, {"response"},
           "no parameter differs between the " + std::to_string(count) + " components, which are then one law",
           "Give a parameter one equation per component");
}

void model_check::check_parameter(const std::string& name, const parameter_description& p) {
  const check_place at{"parameter " + quoted(name), name, {}, true};
  const bool exponent = name == "exponent" && m_.response && detail_shared::transform_name(m_.response->kind);
  const std::vector<const described_parameter*> rows = rows_of(name);
  const int count = exponent ? 0 : component_count();
  if (has_parameter_table() && rows.empty() && !exponent) {
    const std::vector<std::string> names = parameter_names();
    refuse(model_error_code::unknown_name, {{}, name},
           quoted(entry_->name) + " has no parameter " + quoted(name) + "; its parameters are " +
               listed_names(names, name));
  }
  if (!rows.empty()) {
    const bool free = std::ranges::any_of(
        free_, [&](const described_parameter& f) { return f.name == name || f.bare_name == name; });
    const auto setting = m_.distrib->parameters.find(name);
    const bool chosen = setting != m_.distrib->parameters.end() && setting->second.state == hyper_state::candidates;
    if (!free || chosen)
      refuse(model_error_code::contradictory_statement, at,
             std::string("it is ") + (chosen ? "chosen among candidate values" : "held at a value") +
                 " and has an equation",
             "Remove the setting of the law or the equation");
  }
  if (m_.distrib && count == 0 && (p.per_component || !p.components.empty()))
    refuse(model_error_code::not_applicable, at, exponent ? "the exponent is one for all the components"
                                                          : "it has an equation per component, and the law has no "
                                                            "components");
  const described_parameter* target = rows.empty() ? nullptr : rows.front();
  if (p.equation != parameter_equation{}) check_equation(p.equation, target, at);
  for (const auto& [k, equation] : p.components) {
    check_place one = at;
    one.where += " of component " + std::to_string(k);
    if (count > 0 && (k < 1 || k > count))
      refuse(model_error_code::invalid_number, one, "the law has " + std::to_string(count) + " components");
    check_equation(equation, target, one);
  }
}

void model_check::check_equation(const parameter_equation& e, const described_parameter* target, const check_place& at) {
  if (e.link) {
    if (target && target->default_link.name == "alr")
      refuse(model_error_code::not_applicable, at,
             "it is a share of a whole: its scale is the logarithm of its ratio to the reference, and it takes no link");
    else if (target && target->on_link_scale && *e.link != target->default_link)
      refuse(model_error_code::unsupported_combination, at,
             "the law takes it on the scale of " + quoted(target->default_link.name) + ", and no other link", "Give the link to the law");
    else
      check_map(*e.link, at);
  }
  if (!e.terms) return;
  if (e.terms->terms.empty()) {
    refuse(model_error_code::missing_statement, at, "its equation has no terms", "Give it a constant at least");
    return;
  }
  check_sum(*e.terms, at);
}

void model_check::check_sum(const term_sum& sum, const check_place& at, bool of_rows) {
  std::set<std::string> identifiers;
  for (const model_term& t : sum.terms) {
    if (!t.identifier.empty() && !identifiers.insert(t.identifier).second)
      refuse(model_error_code::duplicate_name, at, "two terms are named " + quoted(t.identifier));
    check_term(t, at);
  }

  // the constant, and the columns that have a coefficient, enter once
  std::vector<const model_term*> constants;
  std::map<std::string, std::vector<const model_term*>> with_coefficient;
  const std::vector<const model_term*> terms = expanded(sum);
  check_shared_functions(terms, sum, at, of_rows);
  record_free_coefficients(terms, at);
  for (const model_term* t : terms) {
    if (is<intercept_content>(*t)) constants.push_back(t);
    const auto* linear = std::get_if<linear_content>(&t->content);
    if (!linear) continue;
    const bool full = linear->options.coding == factor_coding::full;
    for (const std::string& column : linear->columns) {
      with_coefficient[column].push_back(t);
      if (full && (!data_ || (data_->has_column(column) && data_->kind(column) == column_kind::factor)))
        constants.push_back(t);
    }
  }
  for (const auto& [column, who] : with_coefficient) check_repeated(column, who, sum, at, of_rows);
  check_repeated({}, constants, sum, at, of_rows);
  if (std::ranges::any_of(sum.terms, [](const model_term& t) { return is<intercept_content>(t) && t.held_values.empty(); }))
    for (const model_term& t : sum.terms)
      if (is_free_number(t))
        refuse(model_error_code::not_identified, at,
               quoted(term_identifier(t)) + " is the same number in all the rows, so it cannot be told from the constant of "
                                            "the equation",
               "Remove one of the two");
  if (data_ && !constants.empty())
    for (const auto& [column, who] : with_coefficient)
      if (data_->has_column(column) && data_->kind(column) == column_kind::numeric)
        on_rows_.push_back([=, this] { check_varies(column, at, "it cannot be told from the constant of the equation"); });
}

// A formula without columns whose parameters are constants, one of them free and of its own.
bool model_check::is_free_number(const model_term& t) const {
  const auto* f = std::get_if<formula_content>(&t.content);
  if (!f) return false;
  bool own = false;
  for (const nonlinear_parameter& p : f->parameters) {
    for (const model_term* one : expanded(p.equation))
      if (!is<intercept_content>(*one)) return false;
    own = own || std::ranges::any_of(p.equation.terms, [](const model_term& one) {
            return is<intercept_content>(one) && one.held_values.empty();
          });
  }
  return own && std::ranges::all_of(formula_names(f->text), [&](const std::string& name) {
           return name == "pi" || std::ranges::any_of(f->parameters, [&](const auto& p) { return p.name == name; });
         });
}

// `who` are the terms of an equation that contain a function: a column, or the constant if `column` is empty. Two terms
// of the equation itself are refused. A term of a named value stands in every equation that reads the value, and these
// together may tell it from the others, which is decided when they are all known.
void model_check::check_repeated(const std::string& column, const std::vector<const model_term*>& who, const term_sum& sum,
                                 const check_place& at, bool of_rows) {
  std::string names;
  std::size_t own = 0;
  for (std::size_t i = 0; i < who.size(); ++i) {
    const model_term* t = who[i];
    const bool held = !t->held_values.empty() || (!column.empty() && t->held_coefficients.contains(column));
    if (!held) {
      auto& equations = equations_of_[column][t];
      if (of_rows) equations[&sum] = 1.0;
    }
    names += (names.empty() ? "" : ", ") + name_in(sum, t);
    if (stands_in(sum, t)) {
      ++own;
      continue;
    }
    if (std::find(who.begin(), who.begin() + static_cast<std::ptrdiff_t>(i), t) != who.begin() + static_cast<std::ptrdiff_t>(i))
      return refuse(model_error_code::not_identified, at, "it reads the value " + quoted(value_of(t)) + " twice",
                    "Read it once; a multiple of it is a formula");
  }
  if (who.size() < 2) return;
  if (own < 2) {
    when_all_are_known_.push_back([=, this] {
      if (any_undetermined(equations_of_[column], who))
        refuse(model_error_code::not_identified, at,
               (column.empty() ? "the constant" : "the column " + quoted(column)) + " enters more than once, in " + names +
                   not_told_apart,
               "Keep one of them", {.column = column});
    });
  } else if (column.empty()) {
    refuse(model_error_code::not_identified, at, "the constant enters more than once, in " + names,
           "Keep one of them; a factor beside a constant takes the coding `treatment` or `sum`");
  } else {
    refuse(model_error_code::not_identified, at,
           "the column " + quoted(column) + " enters twice, with a coefficient each time", {}, {.column = column});
  }
}

// Where each coefficient of one function stands in the equations: the data see their sum in each equation, so one of them
// is determined if and only if the rank of the equations that contain it falls without it.
bool model_check::any_undetermined(const equations_by_term& all, const std::vector<const model_term*>& who) {
  const auto rank_without = [&](const model_term* left_out) {
    std::vector<std::map<const term_sum*, double>> rows;
    for (const auto& [t, one] : all)
      if (t != left_out) rows.push_back(one);
    return detail_shared::rank_of(std::move(rows));
  };
  const int whole = rank_without(nullptr);
  return std::ranges::any_of(who, [&](const model_term* t) { return all.contains(t) && rank_without(t) == whole; });
}

bool model_check::stands_in(const term_sum& sum, const model_term* t) {
  return std::ranges::any_of(sum.terms, [&](const model_term& one) { return &one == t; });
}

std::string model_check::name_in(const term_sum& sum, const model_term* t) const {
  const std::string name = quoted(term_identifier(*t));
  if (stands_in(sum, t)) return name;
  return name + " of " + quoted(value_of(t));
}

const std::string& model_check::value_of(const model_term* t) const {
  return std::ranges::find_if(m_.values, [&](const auto& v) { return stands_in(v.second, t); })->first;
}

// ---------------------------------------------------------------- terms

void model_check::check_term(const model_term& term, const check_place& at) {
  check_place one = at;
  one.term = term_identifier(term);
  one.where += ", term " + quoted(one.term);
  std::visit([&](const auto& content) { check(content, term, one); }, term.content);
  check_term_statements(term, one);
}

// The role and the held values stated on a term.
void model_check::check_term_statements(const model_term& t, const check_place& at) {
  if (!t.shared_coefficients.empty()) check_shared_statements(t, at);
  const bool holds = !t.held_values.empty() || !t.held_coefficients.empty();
  const bool has_role = t.assigned_role || !t.coefficient_roles.empty();
  if (!holds && !has_role) return;
  if (is<offset_content>(t) || is<block_coordinate_content>(t) || is<recursion_level_content>(t) || reads_only(t)) {
    if (!is<smooth_of_content>(t)) {
      refuse(model_error_code::not_applicable, at, "it has no coefficients of its own, so it takes no role and no held value",
             is<offset_content>(t) ? "" : "State them on the terms or on the block that have the coefficients");
      return;
    }
  }
  if (!t.held_values.empty() && (t.assigned_role || !t.held_coefficients.empty()))
    refuse(model_error_code::contradictory_statement, at,
           t.assigned_role ? "its coefficients are held and are given a role"
                           : "all its coefficients are held, and some are held again by label");
  for (const auto& [label, role] : t.coefficient_roles)
    if (t.held_coefficients.contains(label))
      refuse(model_error_code::contradictory_statement, at,
             "its coefficient " + quoted(label) + " is held and is given a role");
  bool finite = std::ranges::all_of(t.held_values, [](double v) { return std::isfinite(v); });
  for (const auto& [label, v] : t.held_coefficients) finite = finite && std::isfinite(v);
  if (!finite) refuse(model_error_code::invalid_number, at, "a held value is not a finite number");

  // a coefficient with a law is integrated: on the criterion its law would be maximized together with it. The role of a smooth is
  // that of the part without a penalty.
  const bool curve = is<smooth_content>(t) || is<tensor_smooth_content>(t);
  if (curve && t.assigned_role == on_criterion && !t.held_coefficients.empty())
    refuse(model_error_code::contradictory_statement, at,
           "some of its coefficients are held by their labels, which name the functions of the whole basis, and its role puts the "
           "part without a penalty on the criterion");
  const bool on_the_criterion = (!curve && t.assigned_role == on_criterion) ||
                                std::ranges::any_of(t.coefficient_roles, [](const auto& r) { return r.second == on_criterion; });
  if (on_the_criterion && (is<smooth_content>(t) || is<tensor_smooth_content>(t) || is<random_content>(t) ||
                           is<penalized_content>(t) || is<smooth_of_content>(t)))
    refuse(model_error_code::not_applicable, at,
           "its coefficients have a law and are always integrated: they cannot be on the criterion");

  std::optional<std::int64_t> count;
  if (is<intercept_content>(t)) count = 1;
  if (const auto* linear = std::get_if<linear_content>(&t.content); linear && data_) {
    count = 0;
    for (const std::string& column : linear->columns) {
      if (!data_->has_column(column)) return;
      const bool factor = data_->kind(column) == column_kind::factor;
      *count += factor ? static_cast<std::int64_t>(data_->labels(column).size()) -
                             (linear->options.coding == factor_coding::full ? 0 : 1)
                       : data_->width(column);
    }
  }
  if (const auto* penalized = std::get_if<penalized_content>(&t.content)) count = width_of(penalized->columns);
  const auto held = static_cast<std::int64_t>(t.held_values.size());
  if (count && held > 1 && held != *count)
    refuse(model_error_code::length_mismatch, at,
           "it has " + std::to_string(*count) + (*count == 1 ? " coefficient" : " coefficients") + ", and " +
               std::to_string(held) + " held values are given");
}

// one term in the equations of all the components, or of all the columns of the response, is a use for each
bool model_check::stands_in_copies(const check_place& at) const {
  const auto parameter = m_.parameters.find(at.parameter);
  return (parameter != m_.parameters.end() && parameter->second.per_component) ||
         std::ranges::count(free_, at.parameter, &described_parameter::bare_name) > 1;
}

void model_check::check_shared_curve(const smooth_content& c, const model_term& t, const check_place& at) {
  const std::string& name = c.options.shared_curve;
  if (!c.options.by.empty())
    refuse(model_error_code::unsupported_combination, at,
           "a curve that several terms share is not multiplied by a column, nor has one curve for each level, in this version", "Leave out `by`");
  if (!t.held_values.empty() || !t.held_coefficients.empty() || !t.coefficient_roles.empty())
    refuse(model_error_code::unsupported_combination, at,
           "single coefficients of a curve that several terms share are not held and take no role in this version");
  const auto [one, added] = shared_curves_.try_emplace(name, shared_curve{&t, at, {}, false});
  one->second.uses.insert(&t);
  one->second.copied = one->second.copied || (stands_in_copies(at) && !at.parameter.empty());
  if (added) return;
  const model_term& first = *one->second.first;
  if (std::get<smooth_content>(first.content).options != c.options || first.assigned_role != t.assigned_role)
    refuse(model_error_code::contradictory_statement, at,
           "it is the curve " + quoted(name) + ", which has other options in " + one->second.place.where, "Say the same in both");
}

void model_check::check_shared_statements(const model_term& t, const check_place& at) {
  if (!is<intercept_content>(t) && !is<linear_content>(t))
    return refuse(model_error_code::not_applicable, at,
                  "only the coefficients of a constant and of a linear term can be equal to others",
                  "Declare a block of coefficients, whose coordinates enter any number of equations");
  if (!t.held_values.empty())
    return refuse(model_error_code::contradictory_statement, at, "all its coefficients are held, and some have a shared name",
                  "Hold them by label");
  const bool copied = stands_in_copies(at);
  for (const auto& [label, name] : t.shared_coefficients) {
    if (name.empty()) {
      refuse(model_error_code::empty_name, at, "the shared name of the coefficient " + quoted(label) + " is empty");
      continue;
    }
    const auto held = t.held_coefficients.find(label);
    const auto role = t.coefficient_roles.find(label);
    const std::optional<double> value = held == t.held_coefficients.end() ? std::nullopt : std::optional(held->second);
    const std::optional<coordinate_role> own = role == t.coefficient_roles.end() ? t.assigned_role : std::optional(role->second);
    const auto [one, added] = shared_names_.try_emplace(name, shared_coefficient{{}, value, own, at, false});
    one->second.uses.emplace(&t, label);
    one->second.copied = one->second.copied || (copied && !at.parameter.empty());
    if (!added && (one->second.held != value || one->second.role != own))
      refuse(model_error_code::contradictory_statement, at,
             "the coefficient " + quoted(label) + " is " + quoted(name) + ", which has another " +
                 (one->second.held != value ? "held value" : "role") + " in " + one->second.first.where,
             "Say the same in both");
  }
}

void model_check::check_shared_names() {
  for (const auto& [name, one] : shared_curves_)
    if (one.uses.size() < 2 && !one.copied)
      refuse(model_error_code::missing_statement, one.place,
             "only one smooth is the curve " + quoted(name) + ", and a shared curve needs at least two");
  for (const auto& [name, one] : shared_names_) {
    if (one.uses.size() < 2 && !one.copied)
      refuse(model_error_code::missing_statement, one.first,
             "only one coefficient has the shared name " + quoted(name) + ", and it needs at least two");
    if (with_break_point_)
      refuse(model_error_code::unsupported_combination, one.first,
             "a model with a break-point term has no coefficient that two terms share in this version");
  }
}

void model_check::refuse_shared(const term_sum& sum, const check_place& at) {
  for (const model_term* t : expanded(sum)) {
    if (!t->shared_coefficients.empty())
      refuse(model_error_code::unsupported_combination, at,
             quoted(term_identifier(*t)) + " has a coefficient with a shared name, which only the equations of the parameters "
                                           "of the response can have in this version");
    if (!detail_shared::shared_curve_of(*t).empty())
      refuse(model_error_code::unsupported_combination, at,
             quoted(term_identifier(*t)) + " is a curve that several terms share, which only the equations of the parameters of the "
                                           "response can have in this version");
    for_each_inner_sum(*t, [&](const term_sum& inner) { refuse_shared(inner, at); });
  }
}

void model_check::check_labels_differ(const std::vector<std::string>& columns, const check_place& at) {
  if (!data_) return;
  bool named_matrix = false;
  for (const std::string& name : columns) {
    if (!data_->has_column(name)) return;
    const column_kind kind = data_->kind(name);
    if ((kind == column_kind::dense_matrix || kind == column_kind::sparse_matrix) &&
        !data_->matrix_column_names(name).empty())
      named_matrix = true;
  }
  if (!named_matrix) return;
  std::set<std::string> seen_columns, seen_labels;
  const auto add = [&](const std::string& label) {
    if (seen_labels.insert(label).second) return true;
    refuse(model_error_code::duplicate_name, at, "two of its coefficients have the label " + quoted(label),
           "Give one of the columns another name");
    return false;
  };
  for (const std::string& name : columns) {
    if (!seen_columns.insert(name).second) continue;
    const column_kind kind = data_->kind(name);
    if (kind == column_kind::numeric) {
      if (!add(name)) return;
    } else if (kind == column_kind::factor) {
      for (const std::string& level : data_->labels(name))
        if (!add(name + "[" + level + "]")) return;
    } else {
      const std::vector<std::string>& names = data_->matrix_column_names(name);
      if (!names.empty()) {
        for (const std::string& label : names)
          if (!add(label)) return;
      } else {
        const std::int64_t width = data_->width(name);
        for (std::int64_t j = 1; j <= width; ++j)
          if (!add(name + "[" + std::to_string(j) + "]")) return;
      }
    }
  }
}

std::vector<std::string> model_check::column_labels(const std::vector<std::string>& columns) const {
  std::vector<std::string> labels;
  for (const std::string& name : columns) {
    if (data_->kind(name) == column_kind::numeric) {
      labels.push_back(name);
    } else if (const std::vector<std::string>& names = data_->matrix_column_names(name); !names.empty()) {
      labels.insert(labels.end(), names.begin(), names.end());
    } else {
      for (std::int64_t j = 1; j <= data_->width(name); ++j) labels.push_back(name + "[" + std::to_string(j) + "]");
    }
  }
  return labels;
}

void model_check::check_known_precision(const std::string& matrix, const std::vector<std::string>& coordinates,
                                        const check_place& at) {
  attempt(at, [&] {
    const std::int64_t rows = data_->auxiliary_rows(matrix), size = static_cast<std::int64_t>(coordinates.size());
    if (rows != data_->auxiliary_columns(matrix))
      throw model_error(model_error_code::invalid_shape, {.column = matrix},
                        "the auxiliary matrix " + quoted(matrix) + " of `known_precision` must be square");
    if (rows != size)
      throw model_error(model_error_code::length_mismatch, {.column = matrix},
                        "the matrix " + quoted(matrix) + " has " + std::to_string(rows) + (rows == 1 ? " row for " : " rows for ") +
                            std::to_string(size) + (size == 1 ? " coefficient" : " coefficients"));
    if (!data_->auxiliary_labels(matrix).empty()) data_->match_auxiliary_labels(matrix, coordinates);
  });
}

void model_check::check(const linear_content& c, const model_term&, const check_place& at) {
  if (c.columns.empty()) refuse(model_error_code::missing_statement, at, "no column is given");
  for (const std::string& name : c.columns) {
    if (!use_column(name, {column_kind::numeric, column_kind::factor, column_kind::dense_matrix,
                           column_kind::sparse_matrix}, at))
      continue;
    if (data_ && data_->kind(name) == column_kind::factor && data_->labels(name).size() < 2 &&
        c.options.coding != factor_coding::full)
      refuse(model_error_code::not_identified, at, "the factor " + quoted(name) + " has fewer than two levels", {},
             {.column = name});
  }
  check_labels_differ(c.columns, at);
}

void model_check::check(const offset_content& c, const model_term&, const check_place& at) { use_numeric(c.column, at); }

void model_check::check_basis(const smooth_margin& s, const check_place& at, bool surface) {
  const std::size_t before = found_.size();
  check_basis_statements(s, at);
  if (found_.size() == before) attempt(at, [&] { detail_shared::choose_basis(s, surface); });
}

void model_check::check_basis_statements(const smooth_margin& s, const check_place& at) {
  const auto bad = [&](const std::string& what) { refuse(model_error_code::invalid_number, at, what); };
  const bool pieces = !s.basis || *s.basis == smooth_basis::bspline || *s.basis == smooth_basis::cyclic;
  if (s.dimension && *s.dimension < 1) bad("the dimension of a basis must be at least 1");
  if (s.degree && !pieces)
    refuse(model_error_code::not_applicable, at, "the basis is not made of pieces and takes no `degree`");
  else if (s.degree && *s.degree < 0)
    bad("the degree of a spline must not be negative");
  else if (s.degree && s.dimension && *s.dimension >= 1 && *s.dimension <= *s.degree)
    bad("splines of degree " + std::to_string(*s.degree) + " need a dimension above it, not " +
        std::to_string(*s.dimension));
  const bool periodic = s.basis == smooth_basis::cyclic || s.basis == smooth_basis::fourier;
  if (!periodic && (s.period || s.origin))
    refuse(model_error_code::not_applicable, at,
           std::string("the basis is not periodic and takes no ") + (s.period ? "`period`" : "`origin`"));
  else if (periodic && !s.period)
    refuse(model_error_code::missing_statement, at,
           "a periodic basis needs its period, which the range of the data does not give",
           "Give `period`: months 1 to 12 have period 12, not the range 11");
  else if (s.period && !(*s.period > 0.0 && std::isfinite(*s.period)))
    bad("the period of the basis must be positive");
  if (s.origin && !std::isfinite(*s.origin)) bad("the origin of the period is not a finite number");
  if (s.range) {
    if (periodic)
      refuse(model_error_code::not_applicable, at, "a periodic basis takes no `range`", "Give its `period` and `origin`");
    else
      check_ends(*s.range, "the `range` of the basis", at);
  }
  if (!s.penalty) return;
  const smooth_penalty& p = *s.penalty;
  if (p.kind == smooth_penalty_kind::derivative) {
    if (p.order < 1)
      bad("the order of the derivative in the penalty must be at least 1");
    else if (s.dimension && *s.dimension >= 1 && p.order >= *s.dimension)
      bad("a penalty on the derivative of order " + std::to_string(p.order) + " leaves nothing to penalize in dimension " +
          std::to_string(*s.dimension));
    else if (s.degree && pieces && *s.degree >= 0 && p.order > *s.degree)
      bad("the derivative of order " + std::to_string(p.order) + " of a spline of degree " + std::to_string(*s.degree) +
          " is zero");
  } else if (p.kind == smooth_penalty_kind::difference) {
    if (!pieces)
      refuse(model_error_code::not_applicable, at, "a penalty on differences needs a basis of B-splines",
             "Penalize a derivative instead");
    else if (p.order < 1 || p.order > 3)
      bad("the order of the differences in the penalty must be 1, 2 or 3");
    else if (s.dimension && *s.dimension >= 1 && p.order >= *s.dimension)
      bad("a penalty on the differences of order " + std::to_string(p.order) + " leaves nothing to penalize in dimension " +
          std::to_string(*s.dimension));
  } else {
    if (!(p.period > 0.0) || !std::isfinite(p.period)) bad("the period of the penalty must be positive");
    if (p.harmonics < 1) bad("the penalty needs at least one frequency");
  }
}

void model_check::check_by(const std::string& by, bool common_to_levels, const check_place& at) {
  if (!by.empty()) use_column(by, {column_kind::numeric, column_kind::factor}, at);
  if (common_to_levels && (by.empty() || (data_ && data_->has_column(by) && data_->kind(by) != column_kind::factor)))
    refuse(model_error_code::not_applicable, at,
           "`common_to_levels` is about the curves of the levels of a factor, and `by` is not one");
}

// Whether an interval has an end, and ends that are finite and in order.
static bool holds_values(const value_range& r) {
  return (r.from || r.to) && std::isfinite(r.from.value_or(0.0)) && std::isfinite(r.to.value_or(0.0)) &&
         !(r.from && r.to && !(*r.from < *r.to));
}

void model_check::check_ends(const value_range& r, const std::string& what, const check_place& at) {
  if (holds_values(r)) return;
  if (!r.from && !r.to)
    refuse(model_error_code::missing_statement, at, "`range` has no end", "Give one end or both, or leave `range` out");
  else if (!std::isfinite(r.from.value_or(0.0)) || !std::isfinite(r.to.value_or(0.0)))
    refuse(model_error_code::invalid_number, at, "the ends of `range` must be finite");
  else
    refuse(model_error_code::bounds_out_of_order, at, what + " goes from " + number_text(*r.from) + " to " + number_text(*r.to));
}

void model_check::check(const smooth_content& c, const model_term& t, const check_place& at) {
  if (!c.options.shared_curve.empty()) check_shared_curve(c, t, at);
  if (use_numeric(c.column, at) && data_) {
    on_rows_.push_back([this, column = c.column, at] { check_varies(column, at, "it has no curve"); });
    if (c.options.range && holds_values(*c.options.range))
      on_rows_.push_back([this, column = c.column, range = *c.options.range, at] { check_in_range(column, range, at); });
  }
  check_by(c.options.by, c.options.common_to_levels, at);
  check_basis({c.options.basis, c.options.dimension, c.options.degree, c.options.penalty, c.options.period, c.options.origin,
               c.options.range},
              at);
  check_settings(c.options.hyper, at);
}

void model_check::check(const tensor_smooth_content& c, const model_term&, const check_place& at) {
  if (c.columns.size() < 2)
    refuse(model_error_code::missing_statement, at, "a surface needs at least two columns", "Use a smooth for one");
  std::set<std::string> seen;
  for (std::size_t k = 0; k < c.columns.size(); ++k) {
    const std::string& name = c.columns[k];
    if (!seen.insert(name).second) {
      refuse(model_error_code::duplicate_name, at, "the column " + quoted(name) + " is given twice", {}, {.column = name});
    } else if (use_numeric(name, at) && data_) {
      on_rows_.push_back([this, name, at] { check_varies(name, at, "it has no curve"); });
      if (c.options.margins.size() == c.columns.size())
        if (const auto& range = c.options.margins[k].range;
            range && holds_values(*range)) {
          const check_place margin_at = inside(at, "margin " + std::to_string(k + 1));
          on_rows_.push_back([this, name, range = *range, margin_at] { check_in_range(name, range, margin_at); });
        }
    }
  }
  check_by(c.options.by, c.options.common_to_levels, at);
  if (!c.options.margins.empty() && c.options.margins.size() != c.columns.size())
    refuse(model_error_code::length_mismatch, at,
           std::to_string(c.options.margins.size()) + " margins are given for " + std::to_string(c.columns.size()) +
               " columns");
  for (std::size_t k = 0; k < c.options.margins.size(); ++k)
    check_basis(c.options.margins[k], inside(at, "margin " + std::to_string(k + 1)), true);
  check_settings(c.options.hyper, at);
}

void model_check::check(const random_content& c, const model_term&, const check_place& at) {
  if (use_factor(c.grouping, at)) groupings_.insert(c.grouping);
  if (c.columns.empty()) refuse(model_error_code::missing_statement, at, "the effects multiply nothing", "Give `\"1\"` for the constant");
  std::set<std::string> seen;
  for (const std::string& name : c.columns) {
    if (!seen.insert(name).second)
      refuse(model_error_code::duplicate_name, at, "the column " + quoted(name) + " is given twice", {}, {.column = name});
    else if (name != "1")
      use_numeric(name, at);
  }
  check_settings(c.options.hyper, at);
  if (c.options.structure && c.options.law)
    refuse(model_error_code::contradictory_statement, at,
           "it is given a structure, which is that of a Gaussian law, and a law",
           "State the structure in the law");
  if (c.options.structure && !c.columns.empty() && seen.size() == c.columns.size())
    check_structure(*c.options.structure, c.columns, at);
  if (!c.options.law) return;
  check_block_law(*c.options.law, at);
  if (!detail_shared::known_precision_matrix(*c.options.law).empty()) check_structure(*c.options.law->structure, c.columns, at);
  for (const auto& [name, setting] : c.options.hyper) check_two_settings(c.options.law->parameters, name, setting, at);
}

void model_check::check(const penalized_content& c, const model_term&, const check_place& at) {
  if (c.columns.empty()) refuse(model_error_code::missing_statement, at, "no column is given");
  std::set<std::string> seen;
  for (const std::string& name : c.columns) {
    if (!seen.insert(name).second)
      refuse(model_error_code::duplicate_name, at, "the column " + quoted(name) + " is given twice", {}, {.column = name});
    else
      use_column(name, {column_kind::numeric, column_kind::dense_matrix, column_kind::sparse_matrix}, at);
  }
  check_labels_differ(c.columns, at);
  check_block_law(c.law, at);

  const penalized_term_options& o = c.options;
  const std::optional<std::int64_t> width = width_of(c.columns);
  const auto one_each = [&](std::size_t given, const std::string& what) {
    if (given > 0 && width && static_cast<std::int64_t>(given) != *width)
      refuse(model_error_code::length_mismatch, at,
             std::to_string(given) + " " + what + " are given for " + std::to_string(*width) + " columns");
  };
  one_each(o.groups.size(), "groups");
  one_each(o.weights.size(), "weights");
  if (!o.groups.empty()) {
    const std::set<int> groups(o.groups.begin(), o.groups.end());
    if (*groups.begin() != 1 || *groups.rbegin() != static_cast<int>(groups.size()))
      refuse(model_error_code::invalid_number, at, "the groups must be numbered from one, without gaps");
  }
  if (std::ranges::any_of(o.weights, [](double w) { return !(w >= 0.0) || !std::isfinite(w); }))
    refuse(model_error_code::invalid_number, at, "the weights of the penalty must be finite and not negative");
  if (o.difference_order && *o.difference_order < 1)
    refuse(model_error_code::invalid_number, at, "the order of the differences must be at least 1");
  else if (o.difference_order && width && *o.difference_order >= *width)
    refuse(model_error_code::invalid_number, at,
           std::to_string(*width) + (*width == 1 ? " coefficient has" : " coefficients have") + " no differences of order " +
               std::to_string(*o.difference_order));
  if (o.centered && o.difference_order && *o.difference_order != 0)
    refuse(model_error_code::unsupported_combination, at,
           "its columns cannot be centered when the law is that of the differences between coefficients",
           "Leave out the centering or the differences");
  if (o.centered && detail_shared::is_positive_law(c.law))
    refuse(model_error_code::unsupported_combination, at,
           "its columns cannot be centered when its effects are positive",
           "Leave out the centering");
  if (c.law.name == "quadratic" && data_ && width && data_->has_auxiliary_matrix(c.law.matrix) &&
      data_->auxiliary_rows(c.law.matrix) == data_->auxiliary_columns(c.law.matrix) &&
      data_->auxiliary_rows(c.law.matrix) != *width)
    refuse(model_error_code::length_mismatch, at,
           "the matrix " + quoted(c.law.matrix) + " has " + std::to_string(data_->auxiliary_rows(c.law.matrix)) +
               (data_->auxiliary_rows(c.law.matrix) == 1 ? " row for " : " rows for ") + std::to_string(*width) +
               (*width == 1 ? " coefficient" : " coefficients"),
           {}, {.column = c.law.matrix});

  if (const std::string known = detail_shared::known_precision_matrix(c.law);
      !known.empty() && data_ && width && c.joined_name.empty()) {
    if (o.groups.empty()) {
      check_known_precision(known, column_labels(c.columns), at);
    } else if (data_->has_auxiliary_matrix(known) && !data_->auxiliary_labels(known).empty()) {
      refuse(model_error_code::unknown_label, at,
             "its columns are in groups, and the matrix " + quoted(known) + " has labels, which cannot name the columns of every group",
             "Give the matrix without labels, with its rows in the order of the columns of a group", {.column = known});
    } else if (const std::set<int> groups(o.groups.begin(), o.groups.end());
               o.groups.size() % groups.size() == 0) {  // groups of different sizes are refused with the other laws
      check_known_precision(known, std::vector<std::string>(o.groups.size() / groups.size()), at);
    }
  }

  if (c.joined_name.empty()) return;
  const auto [first, added] = joined_.try_emplace(c.joined_name, &c, 0);
  ++first->second.second;
  if (!added && *first->second.first != c)
    refuse(model_error_code::contradictory_statement, at,
           "the terms joined as " + quoted(c.joined_name) + " must have the same columns, law and options");
}

std::vector<std::string> model_check::joined_equations(const std::string& name) const {
  std::vector<std::string> equations;
  for (const described_parameter& of_law : table_) {
    const auto found = m_.parameters.find(of_law.name);
    if (found == m_.parameters.end() || found->second.per_component || !found->second.equation.terms) continue;
    for (const model_term& t : found->second.equation.terms->terms)
      if (const auto* p = std::get_if<penalized_content>(&t.content); p && p->joined_name == name)
        equations.push_back(of_law.name);
  }
  const auto joined = joined_.find(name);
  if (joined == joined_.end() || static_cast<int>(equations.size()) != joined->second.second) equations.clear();
  return equations;
}

void model_check::check_joined_terms() {
  for (const auto& [name, found] : joined_) {
    if (found.second < 2)
      refuse(model_error_code::missing_statement, {},
             "only one penalized term is joined as " + quoted(name) + ", and a joint law needs at least two");
    const std::string known = detail_shared::known_precision_matrix(found.first->law);
    if (known.empty() || !data_ || found.second < 2) continue;
    const std::vector<std::string> equations = joined_equations(name);
    const check_place at{"terms joined as " + quoted(name), {}, name};
    if (data_->has_auxiliary_matrix(known) && data_->auxiliary_labels(known).empty())
      refuse(model_error_code::missing_statement, at,
             "the auxiliary matrix " + quoted(known) + " has no labels to match with the equations of the terms", {},
             {.column = known});
    else if (!equations.empty())  // the lowering matches those of other sums
      check_known_precision(known, equations, at);
  }
}

void model_check::check_nonlinear_parameters(const std::vector<nonlinear_parameter>& parameters, const check_place& at) {
  std::set<std::string> seen;
  for (const nonlinear_parameter& p : parameters) {
    const check_place one = inside(at, quoted(p.name));
    if (!seen.insert(p.name).second) refuse(model_error_code::duplicate_name, one, "it is given twice");
    if (p.link) check_map(*p.link, one);
    if (p.start && !std::isfinite(*p.start))
      refuse(model_error_code::invalid_number, one, "its starting value is not a finite number");
    if (p.equation.terms.empty())
      refuse(model_error_code::missing_statement, one, "its equation has no terms", "Give it a constant at least");
    check_sum(p.equation, one);
  }
}

void model_check::check(const formula_content& c, const model_term&, const check_place& at) {
  const std::vector<std::string> names = formula_names(c.text);
  if (c.text.find_first_not_of(" \t\r\n") == std::string::npos)
    refuse(model_error_code::missing_statement, at, "the formula is empty");
  for (const nonlinear_parameter& p : c.parameters)
    if (std::ranges::find(names, p.name) == names.end())
      refuse(model_error_code::unknown_name, at, "the formula does not read its parameter " + quoted(p.name));
  for (const std::string& name : names) {
    if (name == "pi" || std::ranges::any_of(c.parameters, [&](const auto& p) { return p.name == name; })) continue;
    if (data_ && !data_->has_column(name)) {
      std::vector<std::string> known = data_->column_names();
      for (const nonlinear_parameter& p : c.parameters) known.push_back(p.name);
      refuse(model_error_code::unknown_name, at,
             quoted(name) + " is neither a parameter of the formula nor a column of the data; the names are " +
                 listed_names(known, name),
             {}, {.column = name});
    } else {
      use_numeric(name, at);
    }
  }
  check_nonlinear_parameters(c.parameters, at);
}

void model_check::check(const curve_content& c, const model_term&, const check_place& at) {
  const auto& table = detail_curves::curve_table();
  const auto curve = table.find(c.name);
  bool usable = !c.columns.empty();
  for (const std::string& column : c.columns) usable = use_numeric(column, at) && usable;
  if (curve == table.end()) {
    refuse(model_error_code::unknown_name, at,
           "there is no curve " + quoted(c.name) + "; the curves are " + listed_names(keys(table), c.name));
  } else {
    const std::vector<std::string>& data = curve->second.data;
    if (c.columns.size() != data.size())
      refuse(model_error_code::contradictory_statement, at,
             "the curve " + quoted(c.name) + " is a function of " +
                 (data.size() == 1 ? "one column" : std::to_string(data.size()) + " columns, " + listed_names(data, "")) +
                 ", and " + std::to_string(c.columns.size()) + (c.columns.size() == 1 ? " is" : " are") + " given");
    for (const nonlinear_parameter& p : c.parameters)
      if (std::ranges::find(curve->second.parameters, p.name) == curve->second.parameters.end())
        refuse(model_error_code::unknown_name, at,
               "the curve " + quoted(c.name) + " has no parameter " + quoted(p.name) + "; its parameters are " +
                   listed_names(curve->second.parameters, p.name));
    if (curve->second.from_zero && usable && data_)
      on_rows_.push_back([this, name = c.name, column = c.columns.back(), at] {
        const std::vector<double>& v = numbers(column);
        for (const std::int64_t i : kept_)
          if (v[static_cast<std::size_t>(i)] < 0.0)
            return refuse(model_error_code::invalid_number, at,
                          "the curve " + quoted(name) + " needs a column that is not negative, and " + quoted(column) +
                              " is " + number_text(v[static_cast<std::size_t>(i)]) + " at row " + std::to_string(i + 1),
                          {}, {.column = column, .row = i + 1});
      });
  }
  check_nonlinear_parameters(c.parameters, at);
}

void model_check::check(const value_content& c, const model_term&, const check_place& at) {
  if (m_.values.contains(c.value))
    values_read_.insert(c.value);
  else
    refuse(model_error_code::unknown_name, at, no_such("value", c.value, keys(m_.values)));
}

void model_check::check(const parameter_value_content& c, const model_term&, const check_place& at) {
  const int count = component_count();
  if (c.component > 0 && m_.distrib && c.component > count)
    refuse(model_error_code::invalid_number, at,
           count ? "the law has " + std::to_string(count) + " components" : "the law has no components");
  const std::vector<std::string> names = parameter_names();
  if (!has_parameter_table()) return;
  const std::size_t rows = rows_of(c.parameter).size();
  if (std::ranges::find(names, c.parameter) == names.end())
    refuse(model_error_code::unknown_name, at,
           quoted(entry_->name) + " has no parameter " + quoted(c.parameter) + "; its parameters are " +
               listed_names(names, c.parameter));
  else if (rows > 1)
    refuse(model_error_code::not_applicable, at,
           quoted(c.parameter) + " stands for " + std::to_string(rows) + " parameters, and one value is read here",
           "Name one of them, such as " + quoted(rows_of(c.parameter).front()->name));
}

void model_check::check(const block_coordinate_content& c, const model_term&, const check_place& at) {
  for (const std::string& name : c.multipliers) use_numeric(name, at);
  const auto found = m_.blocks.find(c.block);
  if (found == m_.blocks.end()) {
    refuse(model_error_code::unknown_name, at, no_such("block", c.block, keys(m_.blocks)));
    return;
  }
  const coefficient_block& b = found->second;
  const std::vector<std::string> names = coordinate_names(b);
  if (std::ranges::find(names, c.coordinate) == names.end() && !names.empty())
    refuse(model_error_code::unknown_name, at,
           "the block " + quoted(c.block) + " has no coordinate " + quoted(c.coordinate) + "; its coordinates are " +
               listed_names(names, c.coordinate));
  coordinates_placed_.insert(c.block + "[" + c.coordinate + "]");
  if (b.by.empty()) {
    if (!c.index_column.empty())
      refuse(model_error_code::not_applicable, at,
             "the block " + quoted(c.block) + " has no grouping, and a level of one is named");
    if (c.copy == 0 && b.copies > 1)
      refuse(model_error_code::missing_statement, at,
             "the block " + quoted(c.block) + " has " + std::to_string(b.copies) + " copies, and none is named",
             "Say which copy the coordinate is of");
    if (c.copy > b.copies)
      refuse(model_error_code::invalid_number, at,
             "the block " + quoted(c.block) + " has no copy " + std::to_string(c.copy));
    return;
  }
  if (c.copy != 0) refuse(model_error_code::not_applicable, at, "the block " + quoted(c.block) + " has levels, not copies");
  if (c.index_column.empty()) {
    groupings_.insert(b.by);
    return;
  }
  if (!use_factor(c.index_column, at)) return;
  groupings_.insert(c.index_column);
  read_through_[b.by].insert(c.index_column);
  if (!data_ || !data_->has_column(b.by) || data_->kind(b.by) != column_kind::factor) return;
  const std::vector<std::string>& levels = data_->labels(b.by);
  for (const std::string& label : data_->labels(c.index_column))
    if (std::ranges::find(levels, label) == levels.end())
      return refuse(model_error_code::unknown_label, at,
                    "the level " + quoted(label) + " of " + quoted(c.index_column) + " is not a level of " + quoted(b.by) +
                        ", the grouping of the block " + quoted(c.block),
                    {}, {.column = c.index_column, .level = label});
}

void model_check::check(const recursion_level_content& c, const model_term&, const check_place& at) {
  const auto found = m_.recursions.find(c.recursion);
  if (found == m_.recursions.end()) {
    refuse(model_error_code::unknown_name, at, no_such("recursion", c.recursion, keys(m_.recursions)));
    return;
  }
  levels_placed_.insert(c.recursion + "[" + c.level + "]");
  if (!found->second.levels.contains(c.level)) {
    const std::vector<std::string> levels = keys(found->second.levels);
    if (!levels.empty())  // without any level the recursion itself is refused
      refuse(model_error_code::unknown_name, at,
             "the recursion " + quoted(c.recursion) + " has no level for " + quoted(c.level) + "; its levels are " +
                 listed_names(levels, c.level),
             "Declare this level in the recursion");
  } else if (at.parameter != c.level || !at.of_parameter) {
    refuse(model_error_code::not_applicable, at,
           "it is the level of " + quoted(c.level) + ", which is moved by the score of that parameter",
           "Add it to the equation of " + quoted(c.level));
  }
}

void model_check::check(const smooth_of_content& c, const model_term&, const check_place& at) {
  with_smooth_of_ = true;
  if (c.argument.terms.empty()) refuse(model_error_code::missing_statement, at, "the curve has no argument");
  // the period of a smooth of a value is the length of its interval
  const bool periodic = c.options.basis == smooth_basis::cyclic || c.options.basis == smooth_basis::fourier;
  if (periodic && !(c.options.range && c.options.range->from && c.options.range->to))
    refuse(model_error_code::missing_statement, at, "a periodic basis needs its period, which is the length of `range`",
           "Give `range`");
  check_basis({c.options.basis, c.options.dimension, c.options.degree, c.options.penalty,
               periodic ? std::optional(1.0) : std::nullopt},
              at);
  if (c.options.range) check_ends(*c.options.range, "the interval of the argument", at);
  if (const std::string& by = c.options.by; !by.empty()) {
    if (data_ && data_->has_column(by) && data_->kind(by) == column_kind::factor)
      refuse(model_error_code::unsupported_combination, at,
             "a curve of a value for each level of " + quoted(by) + " is not available in this version: `by` is a numeric column",
             "Multiply a curve by the 0/1 column of each level", {.column = by});
    else
      use_numeric(by, at);
    if (by == "argument")
      refuse(model_error_code::duplicate_name, at, "the table of the curve has a column `argument` of its own",
             "Rename the column", {.column = by});
  }
  check_settings(c.options.hyper, at);
  check_sum(c.argument, inside(at, "argument"), false);  // the curve can take up a shift of its argument
}

void model_check::check_recursion_start(const recursion_start& s, const check_place& at) {
  const check_place start = inside(at, "start");
  if (s.kind == recursion_start_kind::given) use_numeric(s.column, start);
  if (s.kind != recursion_start_kind::free) return;
  if (s.equation.terms.empty())
    refuse(model_error_code::missing_statement, start, "a free start needs an equation", "Give it a constant for one value");
  check_sum(s.equation, start);
  refuse_shared(s.equation, start);
}

void model_check::check(const score_driven_content& c, const model_term&, const check_place& at) {
  with_recursion_ = true;
  if (!at.of_parameter)
    refuse(model_error_code::not_applicable, at,
           "it is moved by the score of the parameter in whose equation it is, and this is not the equation of a parameter");
  const score_driven_options& o = c.options;
  check_order(o.order, o.series, at);
  const int score = o.score_lags.value_or(1), state = o.state_lags.value_or(1);
  for (const auto& [lags, what] : {std::pair(score, "score"), std::pair(state, "state")}) {
    if (lags < 1) refuse(model_error_code::invalid_number, at, std::string("the lags of the ") + what + " must be at least 1");
    if (lags > term_lag_limit)
      refuse(model_error_code::capacity_exceeded, at,
             "it has " + std::to_string(lags) + " lags of the " + what + " and the engine holds " +
                 std::to_string(term_lag_limit),
             {}, {.capacity = exceeded_capacity("recursion_lags", lags, term_lag_limit)});
  }
  if (o.scaling && !std::isfinite(*o.scaling))
    refuse(model_error_code::invalid_number, at, "the power of the scaling is not a finite number");
  if (o.start) check_recursion_start(*o.start, at);
  std::vector<std::string> names;
  for (int l = 1; l <= std::min(score, term_lag_limit); ++l) names.push_back("kappa[" + std::to_string(l) + "]");
  for (int l = 1; l <= std::min(state, term_lag_limit); ++l) names.push_back("xi[" + std::to_string(l) + "]");
  for (const auto& [name, equation] : c.coefficients) {
    if (std::ranges::find(names, name) == names.end())
      refuse(model_error_code::unknown_name, at,
             "the recursion has no coefficient " + quoted(name) + "; its coefficients are " + listed_names(names, name));
    check_sum(equation, inside(at, "coefficient " + quoted(name)));
    refuse_shared(equation, inside(at, "coefficient " + quoted(name)));
  }
}

void model_check::check(const break_point_content& c, const model_term&, const check_place& at) {
  with_break_point_ = true;
  if (use_numeric(c.column, at) && data_)
    on_rows_.push_back([this, column = c.column, at] { check_varies(column, at, "nothing can change along it"); });
  if (c.options.count < 1) refuse(model_error_code::invalid_number, at, "the number of break-points must be at least 1");
  for (const auto& [part, name] : {std::pair(&c.positions, "position"), std::pair(&c.changes, "change"),
                                  std::pair(&c.jumps, "jump")})
    for (const auto& [k, equation] : *part) {
      const check_place one = inside(at, k ? name + (" " + std::to_string(k)) : std::string(name));
      if (k > c.options.count) refuse(model_error_code::invalid_number, one, "there is no such break-point");
      if (equation.terms.empty())
        refuse(model_error_code::missing_statement, one, "its equation has no terms", "Give it a constant at least");
      check_sum(equation, one);
    }
  // with effects in the positions the equations are those of a subject, not of a row
  std::string subject;
  for (const auto& [k, equation] : c.positions)
    for (const model_term* t : expanded(equation)) {
      if (const auto* r = std::get_if<random_content>(&t->content); r && subject.empty()) subject = r->grouping;
      if (const auto* u = std::get_if<block_coordinate_content>(&t->content); u && subject.empty())
        if (const auto b = m_.blocks.find(u->block); b != m_.blocks.end()) subject = b->second.by;
    }
  if (data_ && data_->has_column(subject))
    for (const auto& [part, name] : {std::pair(&c.positions, "position"), std::pair(&c.changes, "change"), std::pair(&c.jumps, "jump")})
      for (const auto& [k, equation] : *part)
        for (const model_term* t : expanded(equation))
          if (const auto* l = std::get_if<linear_content>(&t->content))
            for (const std::string& column : l->columns)
              if (data_->has_column(column))
                on_rows_.push_back([=, this, one = inside(at, k ? name + (" " + std::to_string(k)) : std::string(name))] {
                  check_constant_within(column, subject, one);
                });
  if (!c.jumps.empty() && c.options.kind != break_point_change::slope_and_jump)
    refuse(model_error_code::not_applicable, at, "jumps beside the changes are for the kind `slope_and_jump`");
}

// ---------------------------------------------------------------- values, blocks, recursions

void model_check::check_definitions() {
  std::map<std::string, std::string> kinds;
  const auto declare = [&](const std::string& name, const std::string& kind) {
    if (name.empty()) refuse(model_error_code::empty_name, {}, "a " + kind + " has the empty name");
    const auto [other, added] = kinds.try_emplace(name, kind);
    if (!added)
      refuse(model_error_code::duplicate_name, {}, "a " + other->second + " and a " + kind + " are both named " + quoted(name));
  };
  for (const auto& [name, terms] : m_.values) {
    declare(name, "value");
    const check_place at{"value " + quoted(name)};
    if (terms.terms.empty()) refuse(model_error_code::missing_statement, at, "it has no terms");
    for (const model_term& t : terms.terms) check_term(t, at);  // the sums that read it check the constants
  }
  for (const auto& [name, block] : m_.blocks) declare(name, "block"), check_block(name, block);
  for (const auto& [name, r] : m_.recursions) declare(name, "recursion"), check_recursion(name, r);
  check_flat_blocks();
  for (const std::function<void()>& check : when_all_are_known_) check();
}

void model_check::check_block(const std::string& name, const coefficient_block& b) {
  const check_place at{"block " + quoted(name)};
  const bool grouped = !b.by.empty() && use_factor(b.by, at);
  const bool flat = detail_shared::is_flat(b);
  const std::vector<std::string> names = coordinate_names(b);
  if (names.empty())
    refuse(model_error_code::missing_statement, at, "it has no coordinates", "Give its size, or add coordinates by name");
  if (std::ranges::find(names, "") != names.end())
    refuse(model_error_code::empty_name, at, "a coordinate has the empty name");
  if (!flat && b.assigned_role == on_criterion)
    refuse(model_error_code::not_applicable, at,
           "its coefficients have a law and are always integrated: they cannot be on the criterion");

  const auto with_law = std::ranges::count_if(b.coordinates, [](const block_coordinate& c) { return c.law.has_value(); });
  if (b.law && (with_law > 0 || b.coupling))
    refuse(model_error_code::contradictory_statement, at, "it has a joint law, and laws or a coupling for its coordinates");
  if (!b.law && (with_law > 0 || b.coupling))
    for (const std::string& coordinate : names) {
      const auto own = std::ranges::find(b.coordinates, coordinate, &block_coordinate::name);
      if (own == b.coordinates.end() || !own->law)
        refuse(model_error_code::missing_statement, at,
               "its coordinate " + quoted(coordinate) + " has no law, and " +
                   (b.coupling ? "a coupling joins laws of the coordinates" : "other coordinates have one"));
    }
  if (flat) {
    if (!b.by.empty())
      refuse(model_error_code::not_applicable, at,
             "its law is flat, and the effects of the levels of a grouping need a law",
             "Give it another law, or put the factor in a linear term");
    if (!b.hyper.empty() || !b.law->parameters.empty() || b.law->structure)
      refuse(model_error_code::not_applicable, at, "its law is flat and has no hyperparameters");
  } else if (b.law) {
    check_block_law(*b.law, at);
    if (b.law->structure && !names.empty()) check_structure(*b.law->structure, names, at);
  }
  if (!b.held_coefficients.empty() && !flat) {
    refuse(model_error_code::not_applicable, at, "its coefficients have a law and take no held value");
  } else if (flat && !b.held_coefficients.empty()) {
    const std::vector<std::string> labels = detail_shared::coefficient_labels(b);
    for (const auto& [label, value] : b.held_coefficients) {
      if (std::ranges::find(labels, label) == labels.end())
        refuse(model_error_code::unknown_name, at,
               "it has no coefficient " + quoted(label) + "; its coefficients are " + listed_names(labels, label));
      if (!std::isfinite(value)) refuse(model_error_code::invalid_number, at, "a held value is not a finite number");
    }
  }
  for (const block_coordinate& c : b.coordinates)
    if (c.law) check_block_law(*c.law, inside(at, "coordinate " + quoted(c.name)));
  if (b.coupling) {
    if (b.coupling->name != "gaussian" && b.coupling->name != "student")
      refuse(model_error_code::unknown_name, at,
             "there is no copula " + quoted(b.coupling->name) + "; the copulas are `gaussian` and `student`");
    if (names.size() < 2) refuse(model_error_code::length_mismatch, at, "a coupling joins at least two coordinates");
    if (!names.empty()) check_structure(b.coupling->correlation, names, at);
  }

  if (b.across_levels) {
    const across_levels_description& a = *b.across_levels;
    const std::string& s = a.structure.name;
    const check_place levels = inside(at, "structure across the levels");
    if (b.by.empty()) refuse(model_error_code::not_applicable, levels, "the block has no grouping");
    if (s != "random_walk" && s != "ar1_correlation" && s != "known_precision") {
      refuse(model_error_code::not_applicable, levels,
             quoted(s) + " is not a structure of the levels of a grouping; those are " +
                 listed_names({"ar1_correlation", "known_precision", "random_walk"}, s));
    } else if (s == "known_precision") {
      if (!a.order.empty())
        refuse(model_error_code::contradictory_statement, levels, "a known precision matches the levels by label and takes no order");
      if (data_) {
        attempt(levels, [&] {
          const std::string& matrix = a.structure.matrix;
          if (data_->auxiliary_labels(matrix).empty())
            throw model_error(model_error_code::missing_statement, {.column = matrix},
                              "the auxiliary matrix " + quoted(matrix) + " has no labels to match with the levels of " + quoted(b.by));
          if (!grouped) return;
          const std::vector<std::string>& known = data_->labels(b.by);
          data_->match_auxiliary_labels(matrix, known);
          for (const std::string& label : data_->auxiliary_labels(matrix))
            if (std::ranges::find(known, label) == known.end())
              throw model_error(model_error_code::unknown_label, {.column = matrix, .level = label},
                                "the matrix " + quoted(matrix) + " has the row " + quoted(label) + ", which is not a level of " +
                                    quoted(b.by) + ": leaving it out would take its effect as zero",
                                "Add the level to the factor; a level may have no rows");
        });
      }
    } else if (a.order.empty()) {
      refuse(model_error_code::missing_statement, levels, "the column `order`, which orders the levels, is missing");
    } else if (use_column(a.order, {column_kind::numeric, column_kind::factor}, levels) && grouped && data_) {
      const auto n = static_cast<int>(data_->labels(b.by).size());
      if (s == "random_walk" && a.structure.order >= n)
        refuse(model_error_code::invalid_number, levels,
               "a random walk of order " + std::to_string(a.structure.order) + " needs more than " + std::to_string(n) +
                   (n == 1 ? " level" : " levels"));
      if (a.order != b.by)
        on_rows_.push_back([this, order = a.order, by = b.by, levels] {
          const std::size_t before = found_.size();
          check_constant_within(order, by, levels);
          if (found_.size() > before) return;
          std::map<double, double> level_at;  // position, level
          const std::vector<double>&position = numbers(order), &level = numbers(by);
          std::set<double> with_position;
          for (std::size_t i = 0; i < level.size(); ++i)
            if (!std::isnan(position[i])) with_position.insert(level[i]);
          const std::vector<std::string>& names = data_->labels(by);
          for (std::size_t g = 0; g < names.size(); ++g)
            if (!with_position.contains(static_cast<double>(g)))
              return refuse(model_error_code::missing_value, levels,
                            "the level " + quoted(names[g]) + " of " + quoted(by) + " has no value of " + quoted(order) +
                                ", so it has no place among the others",
                            "Take the level out of the factor, or order the levels by the factor itself",
                            {.column = order, .level = names[g]});
          for (const std::int64_t row : kept_) {
            const auto i = static_cast<std::size_t>(row);
            const auto [other, added] = level_at.try_emplace(position[i], level[i]);
            if (added || other->second == level[i]) continue;
            const auto label = [&](double code) { return quoted(data_->labels(by)[static_cast<std::size_t>(code)]); };
            return refuse(model_error_code::repeated_position, levels,
                          "the levels " + label(other->second) + " and " + label(level[i]) + " of " + quoted(by) +
                              " have the same position in " + quoted(order),
                          {}, {.column = order, .row = row + 1});
          }
        });
    }
  }
  if (!flat)
    for (const auto& [parameter, said] : b.hyper) check_block_hyper(b, parameter, said, at);
}

void model_check::check_block_hyper(const coefficient_block& b, const std::string& name, const block_hyper& said,
                                    const check_place& at) {
  if (const auto* setting = std::get_if<hyper_setting>(&said)) {
    check_setting(name, *setting, at);
    if (b.law) check_two_settings(b.law->parameters, name, *setting, at);
    return;
  }
  const term_sum& equation = std::get<term_sum>(said);
  const check_place one = inside(at, "hyperparameter " + quoted(name));
  if (b.law && b.law->parameters.contains(name))
    refuse(model_error_code::contradictory_statement, one, "it has a setting in the law and an equation");
  if (b.by.empty()) refuse(model_error_code::not_applicable, one, "an equation reads columns of the grouping, and the block has none");
  if (equation.terms.empty())
    refuse(model_error_code::missing_statement, one, "its equation has no terms", "Give it a constant at least");
  check_sum(equation, one);
  refuse_shared(equation, one);
  for (const model_term* t : expanded(equation))
    if (!is<intercept_content>(*t) && !is<linear_content>(*t) && !is<offset_content>(*t) && !is<value_content>(*t))
      refuse(model_error_code::unsupported_combination, one,
             quoted(term_identifier(*t)) + " cannot enter it: the equation of a hyperparameter takes a constant, linear "
                                           "terms and offsets in this version");
  if (!data_ || b.by.empty() || !data_->has_column(b.by)) return;
  for (const std::string& column : columns_read(equation))
    if (data_->has_column(column) && column != b.by)
      on_rows_.push_back([this, column, by = b.by, one] { check_constant_within(column, by, one); });
  if (data_->kind(b.by) != column_kind::factor) return;
  on_rows_.push_back([this, by = b.by, one] {  // a level that rows read through another column alone has no value there
    std::set<double> own;
    for (const std::int64_t row : kept_) own.insert(numbers(by)[static_cast<std::size_t>(row)]);
    const std::vector<std::string>& names = data_->labels(by);
    for (const std::string& column : read_through_[by]) {
      if (!data_->has_column(column) || data_->kind(column) != column_kind::factor) continue;
      for (const std::int64_t row : kept_) {
        const double code = numbers(column)[static_cast<std::size_t>(row)];
        if (std::isnan(code)) continue;
        const std::string& label = data_->labels(column)[static_cast<std::size_t>(code)];
        const auto g = std::ranges::find(names, label) - names.begin();
        if (own.contains(static_cast<double>(g))) continue;
        return refuse(model_error_code::missing_value, one,
                      "the level " + quoted(label) + " of " + quoted(by) + " has effects in the model and no row of its own, "
                      "so its equation has no value there", {}, {.column = by, .level = label});
      }
    }
  });
}

void model_check::check_recursion(const std::string& name, const score_driven_recursion& r) {
  with_recursion_ = true;
  const check_place at{"recursion " + quoted(name)};
  check_order(r.order, r.series, at);
  if (r.scaling && !std::isfinite(*r.scaling))
    refuse(model_error_code::invalid_number, at, "the power of the scaling is not a finite number");
  if (r.start) check_recursion_start(*r.start, at);
  if (r.levels.empty())
    refuse(model_error_code::missing_statement, at, "it has no level", "Declare one, for the parameter that it moves");
  if (static_cast<int>(r.levels.size()) > recursion_level_limit)
    refuse(model_error_code::capacity_exceeded, at,
           "it has " + std::to_string(r.levels.size()) + " levels and the engine holds " +
               std::to_string(recursion_level_limit),
           {}, {.capacity = exceeded_capacity("recursion_levels", r.levels.size(), recursion_level_limit)});
  const std::vector<std::string> names = parameter_names();
  const auto check_name = [&](const std::string& parameter, const check_place& where) {
    if (!has_parameter_table()) return;
    if (std::ranges::find(names, parameter) == names.end())
      refuse(model_error_code::unknown_name, where,
             quoted(entry_->name) + " has no parameter " + quoted(parameter) + "; its parameters are " +
                 listed_names(names, parameter));
    else if (std::ranges::none_of(free_, [&](const described_parameter& p) {
               return p.name == parameter || p.bare_name == parameter;
             }) && !rows_of(parameter).empty())
      refuse(model_error_code::contradictory_statement, where, quoted(parameter) + " is held at a value and has no score");
  };
  for (const auto& [parameter, level] : r.levels) {
    check_place one = inside(at, "level of " + quoted(parameter));
    one.parameter = parameter;
    check_name(parameter, one);
    for (const auto& [from, lags] : level.score_of)
      if (from != parameter) check_name(from, one);
    for (const auto& [from, lags] : level.level_of)
      if (!r.levels.contains(from))
        refuse(model_error_code::unknown_name, one,
               "it is moved by the level of " + quoted(from) + ", which the recursion does not have; its levels are " +
                   listed_names(keys(r.levels), from));
    for (const auto* drivers : {&level.score_of, &level.level_of})
      for (const auto& [from, lags] : *drivers) {
        const std::set<int> distinct(lags.begin(), lags.end());
        if (distinct.size() != lags.size())
          refuse(model_error_code::contradictory_statement, one, "a lag of " + quoted(from) + " is given twice");
        if (!lags.empty() && *distinct.begin() < 1)
          refuse(model_error_code::invalid_number, one, "a lag of " + quoted(from) + " is below 1");
        if (!lags.empty() && *distinct.rbegin() > recursion_lag_limit)
          refuse(model_error_code::capacity_exceeded, one,
                 "it reads " + quoted(from) + " at lag " + std::to_string(*distinct.rbegin()) + " and the engine holds " +
                     std::to_string(recursion_lag_limit) + " lags",
                 {}, {.capacity = exceeded_capacity("recursion_lags", *distinct.rbegin(), recursion_lag_limit)});
      }
    const check_place step = inside(one, "terms inside the step");
    check_sum(level.inside, step);
    refuse_shared(level.inside, step);
    for (const model_term* t : expanded(level.inside))
      if (is<intercept_content>(*t))
        refuse(model_error_code::not_identified, step,
               "the constant of a recursion is that of the equation of " + quoted(parameter) + ", and a second one is given",
               "Remove the constant here");
    for (const auto& [coefficient, equation] : level.coefficients) {
      const check_place c = inside(one, "coefficient " + quoted(coefficient));
      if (equation.terms.empty()) refuse(model_error_code::missing_statement, c, "its equation has no terms");
      check_sum(equation, c);
      refuse_shared(equation, c);
    }
    if (level.start) check_recursion_start(*level.start, one);
  }
}

// ---------------------------------------------------------------- the model as a whole

// Values, parameters and levels that read each other in a circle.
void model_check::check_cycles() {
  using node = std::tuple<char, std::string, int>;  // v a value, p a parameter, r a level; name; component
  const int count = component_count();
  std::map<node, bool> done;
  std::vector<node> path;
  std::set<std::string> reported;
  const std::function<void(const node&)> visit = [&](const node& n) {
    const auto [state, fresh] = done.try_emplace(n, false);
    if (!fresh && state->second) return;
    if (!fresh) {
      std::string text;
      for (auto at = std::ranges::find(path, n); at != path.end(); ++at) text += std::get<1>(*at) + " reads ";
      text += std::get<1>(n);
      if (reported.insert(text).second)
        refuse(model_error_code::cyclic_definition, {}, "parts of the model read each other in a circle: " + text);
      return;
    }
    path.push_back(n);
    const auto& [kind, name, component] = n;
    const std::string bare = name.substr(name.find('`') + 1, name.rfind('`') - name.find('`') - 1);
    const std::function<void(const term_sum&)> read = [&, component = component](const term_sum& sum) {
      for (const model_term& t : sum.terms) {
        if (const auto* v = std::get_if<value_content>(&t.content)) visit({'v', "value " + quoted(v->value), component});
        if (const auto* p = std::get_if<parameter_value_content>(&t.content)) {
          const int k = p->component ? p->component : component;
          const std::string parameter = "parameter " + quoted(p->parameter);
          if (k > 0 || count == 0)
            visit({'p', parameter, k});
          else
            for (int j = 1; j <= count; ++j) visit({'p', parameter, j});
        }
        if (const auto* r = std::get_if<recursion_level_content>(&t.content))
          visit({'r', "level " + quoted(r->recursion + "[" + r->level + "]"), component});
        for_each_inner_sum(t, read);
      }
    };
    if (kind == 'v') {
      if (const auto at = m_.values.find(bare); at != m_.values.end()) read(at->second);
    } else if (kind == 'p') {
      auto at = m_.parameters.find(bare);
      const auto rows = rows_of(bare);
      if (at == m_.parameters.end() && !rows.empty()) at = m_.parameters.find(rows.front()->bare_name);
      if (at != m_.parameters.end()) {
        const auto own = at->second.components.find(component);
        const parameter_equation& e = own != at->second.components.end() ? own->second : at->second.equation;
        if (e.terms) read(*e.terms);
      }
    } else {
      for (const auto& [recursion, r] : m_.recursions)
        for (const auto& [parameter, level] : r.levels) {
          if (recursion + "[" + parameter + "]" != bare) continue;
          read(level.inside);
          for (const auto& [coefficient, equation] : level.coefficients) read(equation);
          const std::optional<recursion_start>& start = level.start ? level.start : r.start;
          if (start) read(start->equation);
        }
    }
    path.pop_back();
    done[n] = true;
  };
  for (int k = count > 0 ? 1 : 0; k <= count; ++k) {
    for (const auto& [name, terms] : m_.values) visit({'v', "value " + quoted(name), k});
    for (const auto& [name, p] : m_.parameters) visit({'p', "parameter " + quoted(name), k});
    for (const auto& [name, r] : m_.recursions)
      for (const auto& [parameter, level] : r.levels) visit({'r', "level " + quoted(name + "[" + parameter + "]"), k});
  }
}

// What is declared and stands in no equation would be left out of the model without a word.
void model_check::check_unused() {
  const auto unused = [&](const std::string& what) {
    refuse(model_error_code::missing_statement, {}, what + " is declared, and no equation contains it");
  };
  for (const auto& [name, terms] : m_.values)
    if (!values_read_.contains(name)) unused("the value " + quoted(name));
  for (const auto& [name, b] : m_.blocks)
    for (const std::string& coordinate : coordinate_names(b)) {
      const std::string id = name + "[" + coordinate + "]";
      if (!coordinates_placed_.contains(id)) unused("the coordinate " + quoted(id));
    }
  for (const auto& [name, r] : m_.recursions)
    for (const auto& [parameter, level] : r.levels) {
      const std::string id = name + "[" + parameter + "]";
      if (!levels_placed_.contains(id)) unused("the level " + quoted(id));
    }
}

// The parts of a model that the engine refuses together, whatever the law.
void model_check::check_combinations() {
  const auto components = [&](component_kind kind) {
    return m_.distrib && m_.distrib->components && m_.distrib->components->kind == kind;
  };
  const response_kind kind = m_.response ? m_.response->kind : response_kind::columns;
  const bool recursion = with_recursion_, chain = components(component_kind::hidden_states);
  const bool classes = components(component_kind::latent_classes), vector = entry_ && entry_->vector;
  const char* const transform_kind = detail_shared::transform_name(kind);
  const bool transformed = transform_kind != nullptr, weights = !m_.weights.empty();
  const bool coupled = std::ranges::any_of(m_.blocks, [](const auto& b) { return b.second.coupling.has_value(); });
  struct pair {
    bool together;
    const char *first, *second;
  };
  const char* const levels = "a score-driven recursion";
  const char* const states = "hidden states";
  const char* const latent = "latent classes";
  const std::string transform_text = transformed ? std::string("a ") + transform_kind + " response" : std::string();
  const char* const transform = transform_text.c_str();
  const char* const curve = "a smooth of a value of the model";
  const char* const breaks = "a break-point term";
  for (const pair& p : {pair{recursion && chain, levels, states}, pair{recursion && classes, levels, latent},
                        pair{recursion && vector, levels, "the law of a vector"}, pair{recursion && transformed, levels, transform},
                        pair{recursion && with_smooth_of_, levels, curve}, pair{recursion && weights, levels, "weights of the rows"},
                        pair{chain && transformed, states, transform}, pair{chain && with_smooth_of_, states, curve},
                        pair{chain && weights, states, "weights of the rows"}, pair{classes && transformed, latent, transform},
                        pair{classes && with_smooth_of_, latent, curve}, pair{transformed && with_smooth_of_, transform, curve},
                        pair{with_break_point_ && recursion, breaks, levels}, pair{with_break_point_ && chain, breaks, states},
                        pair{with_break_point_ && classes, breaks, latent},
                        pair{with_break_point_ && vector, breaks, "the law of a vector"},
                        pair{with_break_point_ && transformed, breaks, transform},
                        pair{coupled && with_kinks_, "effects joined by a coupling", "a penalty with kinks"}})
    if (p.together)
      refuse(model_error_code::unsupported_combination, {},
             std::string(p.first) + " and " + p.second + " cannot be in one model in this version");
  if (classes) {
    std::vector<std::string> crossed;
    for (const std::string& g : groupings_)
      if (g != m_.distrib->components->by) crossed.push_back(g);
    if (!crossed.empty())
      refuse(model_error_code::unsupported_combination, {},
             "latent classes take the effects of their own grouping only, " + quoted(m_.distrib->components->by) +
                 ", and the model has effects of " + all_quoted(crossed));
  }
}

// The counts of parameters, linear predictors, nodes, groupings and inputs of a formula. Those of predictors and nodes are
// lower bounds: a model that is refused has no smaller form, and one that passes here may still need more.
void model_check::check_counts() {
  const auto beyond = [&](const char* counted, const std::string& what, int count, int limit,
                          const std::string& detail = {}, std::string remedy = {}) {
    if (count > limit)
      refuse(model_error_code::capacity_exceeded, {},
             "the model needs " + std::to_string(count) + " " + what + " and the engine holds " + std::to_string(limit) +
                 detail,
             std::move(remedy), {.capacity = exceeded_capacity(counted, count, limit)});
    return count > limit;
  };
  beyond("groupings", "groupings", static_cast<int>(groupings_.size()), grouping_limit,
         ": " + all_quoted({groupings_.begin(), groupings_.end()}));

  const bool vector = entry_ && entry_->vector;
  const auto of_the_law = [](const described_parameter& p) {
    return p.role != described_parameter_role::transition && p.role != described_parameter_role::initial_state;
  };
  const bool too_many = beyond("law_parameters", "parameters of the law of the response",
                               static_cast<int>(std::ranges::count_if(free_, of_the_law)),
                               vector ? vector_predictor_limit : law_parameter_limit, {},
                               entry_ && entry_->takes_structure
                                   ? "Use a structure with fewer parameters, such as `factor` with one factor or "
                                     "`ar1_correlation` with its scales, or fewer responses"
                                   : "");

  int predictors = 0, formulas = 0, smooths = 0;
  std::vector<std::string> links;
  const std::function<void(const term_sum&)> count_sum = [&](const term_sum& sum) {
    if (std::ranges::any_of(sum.terms, [](const model_term& t) { return !reads_only(t); })) ++predictors;
    for (const model_term& t : sum.terms) {
      if (is_formula(t)) {
        ++formulas;
        int inputs = 0;  // a formula that it reads is one input, and a node with inputs of its own
        for_each_inner_sum(t, [&](const term_sum&) { ++inputs; });
        if (inputs > formula_input_limit)
          refuse(model_error_code::capacity_exceeded, {},
                 quoted(term_identifier(t)) + " has " + std::to_string(inputs) + " parameters and the engine holds " +
                     std::to_string(formula_input_limit) + " in a formula",
                 {}, {.term = term_identifier(t), .capacity = exceeded_capacity("formula_inputs", inputs, formula_input_limit)});
        for_each_inner_sum(t, count_sum);
      } else if (is<smooth_of_content>(t)) {
        ++smooths;
        formulas += !std::get<smooth_of_content>(t.content).options.by.empty();
        for_each_inner_sum(t, count_sum);
      }
    }
  };
  std::set<std::pair<std::string, int>> counted;  // an equation shared by the components counts once
  for (const described_parameter& p : free_) {
    if (p.role != described_parameter_role::law && p.role != described_parameter_role::atom_mass) continue;
    auto said = m_.parameters.find(p.name);
    if (said == m_.parameters.end() && !p.bare_name.empty()) said = m_.parameters.find(p.bare_name);
    const parameter_equation* e = nullptr;
    int component = 0;
    if (said != m_.parameters.end()) {
      const auto own = said->second.components.find(p.component);
      e = own != said->second.components.end() ? &own->second : &said->second.equation;
      if (own != said->second.components.end() || said->second.per_component) component = p.component;
    }
    if (!counted.emplace(p.name, component).second) continue;
    // the matrix of a vector law is written on its free coordinates, which take no node
    const std::string& link = e && e->link ? e->link->name : p.default_link.name;
    if ((p.role == described_parameter_role::law && !p.of_matrix && link != "identity" && link != "alr") ||
        (p.role == described_parameter_role::atom_mass && p.default_link.name != "alr" && link != p.default_link.name))
      links.push_back(p.name + (component ? " of component " + std::to_string(component) : ""));
    if (e && e->terms)
      count_sum(*e->terms);
    else
      ++predictors;
  }
  for (const auto& [name, terms] : m_.values)
    if (values_read_.contains(name))
      for (const model_term& t : terms.terms)
        if (is_formula(t) || is<smooth_of_content>(t)) count_sum(term_sum(t));
  if (!too_many) beyond("linear_predictors", "linear predictors", predictors, vector ? vector_predictor_limit : predictor_limit);
  if (vector) return;
  std::string detail;
  if (!links.empty()) detail += ": " + std::to_string(links.size()) + " for the links of " + all_quoted(links);
  for (const auto& [n, what] : {std::pair(formulas, "formulas and curves"), std::pair(smooths, "smooths of a value")})
    if (n > 0) detail += (detail.empty() ? ": " : ", ") + std::to_string(n) + " for " + what;
  beyond("nodes", "nodes", static_cast<int>(links.size()) + formulas + smooths, node_limit, detail,
         "Hold a parameter, or give one the link `identity`, which needs no node");
}

}  // namespace laplace::model::detail_validate
