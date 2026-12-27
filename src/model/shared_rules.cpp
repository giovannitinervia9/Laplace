// The rules of shared_rules.hpp.
#include "name_list.hpp"
#include "shared_rules.hpp"
#include "validate_checks.hpp"

#include <algorithm>
#include <cstddef>
#include <iterator>
#include <list>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <variant>

namespace laplace::model::detail_shared {

chosen_basis choose_basis(const smooth_margin& said, bool surface) {
  const auto bad = [](const std::string& what, const char* remedy = "") {
    throw model_error(model_error_code::invalid_number, {}, what, remedy);
  };
  chosen_basis m{.basis = said.basis.value_or(smooth_basis::bspline)};
  if (said.dimension && *said.dimension < 2)
    bad("a basis of one function has no curve", "Give a dimension of at least 2");
  // of the differential operator whose square is penalized
  const int order = !said.penalty                                              ? 0
                    : said.penalty->kind == smooth_penalty_kind::difference    ? 0
                    : said.penalty->kind == smooth_penalty_kind::derivative    ? said.penalty->order
                    : said.penalty->kind == smooth_penalty_kind::oscillator    ? 2 * said.penalty->harmonics
                                                                               : 2 * said.penalty->harmonics + 1;
  if (order > detail_validate::operator_order_limit)
    bad("its penalty is on an operator of order " + std::to_string(order) + ", and those of the library have order " +
        std::to_string(detail_validate::operator_order_limit) + " at most");
  const int usual = surface ? 5 : 10;
  if (m.basis == smooth_basis::fourier) {
    m.dimension = said.dimension.value_or(std::max(surface ? 5 : 11, 2 * ((order + 1) / 2) + 1));
    if (m.dimension % 2 == 0)
      bad("a Fourier basis has the constant and pairs of a sine and a cosine, so its dimension is odd, not " +
          std::to_string(m.dimension));
  } else if (m.basis == smooth_basis::legendre) {
    m.dimension = said.dimension.value_or(std::max(usual, order + 1));
    m.degree = m.dimension - 1;
  } else {
    const int degree = std::max(3, order);
    m.degree = said.degree.value_or(said.dimension ? std::min(degree, *said.dimension - 1) : degree);
    m.dimension = said.dimension.value_or(std::max(usual, m.degree + 2));
    if (m.degree > detail_validate::spline_degree_limit)
      bad("its pieces have degree " + std::to_string(m.degree) + ", and the splines of the library have degree " +
          std::to_string(detail_validate::spline_degree_limit) + " at most");
  }
  if (!said.penalty && m.basis != smooth_basis::fourier && m.degree < 1)
    bad("pieces of degree 0 have no derivative to penalize", "Give a degree of at least 1");
  m.penalty = said.penalty.value_or(derivative_penalty(m.basis == smooth_basis::fourier ? 2 : std::min(2, m.degree)));
  return m;
}

chosen_basis choose_value_basis(const smooth_of_term_options& said) {
  const smooth_basis kind = said.basis.value_or(smooth_basis::bspline);
  if (kind != smooth_basis::bspline && kind != smooth_basis::legendre)
    throw model_error(model_error_code::unsupported_combination, {},
                      "a smooth of a value of the model has a B-spline or a Legendre basis, not a periodic one, in this version");
  const chosen_basis m = choose_basis({said.basis, said.dimension, said.degree, said.penalty}, false);
  if (m.degree >= detail_validate::active_function_limit)
    throw model_error(model_error_code::capacity_exceeded, {},
                      "the basis has " + std::to_string(m.degree + 1) + " functions that are not zero at a point, and the engine holds " +
                          std::to_string(detail_validate::active_function_limit),
                      "Use a B-spline, or a smaller dimension");
  return m;
}

hyper_settings curve_settings(hyper_settings said, const std::vector<std::string>& variables,
                              const std::vector<std::string>& levels, const std::string& level) {
  // moves the settings of the levels, written `lambda[<before><level>]`, to `name`
  const auto take_levels = [&](const std::string& before, const std::string& name) {
    std::optional<hyper_setting> own;
    for (const std::string& l : levels)
      if (const auto node = said.extract("lambda[" + before + l + "]"); !node.empty() && l == level) own = node.mapped();
    if (own) said.insert_or_assign(name, *own);
  };
  if (variables.empty()) {
    take_levels("", "lambda");
    return said;
  }
  std::vector<std::string> numbered;
  for (std::size_t k = 1; k <= variables.size(); ++k) numbered.push_back("lambda[" + std::to_string(k) + "]");
  for (std::size_t k = 0; k < variables.size(); ++k) {
    const std::string named = "lambda[" + variables[k] + "]";
    // a column called `2` does not take the name of the second margin
    if (std::ranges::find(numbered, named) == numbered.end())
      if (auto node = said.extract(named); !node.empty()) {
        if (said.contains(numbered[k]))
          throw model_error(model_error_code::contradictory_statement, {.parameter = named},
                            "`" + named + "` and `" + numbered[k] + "` are the same smoothing parameter",
                            "State the hyperparameter once");
        said.emplace(numbered[k], node.mapped());
      }
    take_levels(variables[k] + ", ", numbered[k]);
  }
  return said;
}

void check_box_cox(const response_description& r, const distrib_description& law) {
  const auto refuse = [](const std::string& what) {
    throw model_error(model_error_code::unsupported_combination, {},
                      "a Box-Cox response with " + what + ": the law is that of the transform, whose scale moves with "
                      "`exponent`",
                      "Transform the column before the model, or leave the transform out");
  };
  if (!r.entry_column.empty() || !r.exit_column.empty()) refuse("a limit of the observed values by row");
  if (law.truncation) refuse("a truncated law");
  if (!law.atoms.empty()) refuse("a point of mass");
}

std::vector<placed_term> placed_terms(const model_content& m, const term_sum& sum, const std::string& equation) {
  std::vector<placed_term> list;
  for (const model_term& t : sum.terms)
    if (const auto* v = std::get_if<value_content>(&t.content))
      std::ranges::move(placed_terms(m, m.values.at(v->value), v->value), std::back_inserter(list));
    else
      list.push_back({&t, equation});
  return list;
}

constant_use find_constants(const std::vector<read_equation>& equations, const data_table& data) {
  using equation_row = std::map<std::size_t, double>;  // 1 in the equations that contain a coefficient
  constant_use use;
  // by the numeric column that a coefficient multiplies, "" for the constant: the coefficients of the terms, by the name
  // that they share or by their place, and then those of the smooths that keep theirs
  std::map<std::string, std::map<std::string, equation_row>> of_terms;
  std::map<std::string, std::vector<equation_row>> kept;
  struct placed_smooth {
    placed_term place;
    const std::string* by;
    equation_row row;
  };
  std::vector<placed_smooth> smooths, of_values;

  for (std::size_t e = 0; e < equations.size(); ++e) {
    std::set<std::string> with_effect;
    for (const placed_term& t : equations[e].terms) {
      const auto spans = [&](const std::string& column, const auto& matches) {  // a held coefficient spans nothing
        const auto of_these = [&](const auto& one) { return matches(one.first); };
        if (!t.term->held_values.empty() || std::ranges::any_of(t.term->held_coefficients, of_these)) return;
        const auto shared = std::ranges::find_if(t.term->shared_coefficients, of_these);
        const std::string place = t.equation + "|" + std::to_string(reinterpret_cast<std::uintptr_t>(t.term));
        of_terms[column][shared == t.term->shared_coefficients.end() ? place : "shared " + shared->second][e] = 1.0;
      };
      if (std::holds_alternative<intercept_content>(t.term->content)) spans("", [](const std::string&) { return true; });
      const auto* linear = std::get_if<linear_content>(&t.term->content);
      if (!linear) continue;
      for (const std::string& name : linear->columns) {
        with_effect.insert(name);
        if (data.kind(name) == column_kind::numeric)
          spans(name, [&](const std::string& label) { return label == name; });
        else if (data.kind(name) == column_kind::factor && linear->options.coding == factor_coding::full)
          spans("", [&](const std::string& label) { return label.starts_with(name + "["); });
      }
    }
    for (const placed_term& t : equations[e].terms) {
      const std::string* by = nullptr;
      const bool of_value = std::holds_alternative<smooth_of_content>(t.term->content);
      if (const auto* s = std::get_if<smooth_content>(&t.term->content)) by = &s->options.by;
      if (const auto* s = std::get_if<tensor_smooth_content>(&t.term->content)) by = &s->options.by;
      if (const auto* s = std::get_if<smooth_of_content>(&t.term->content)) by = &s->options.by;
      if (!by || (of_value && (!t.term->held_values.empty() || !t.term->held_coefficients.empty()))) continue;
      std::vector<placed_smooth>& all = of_value ? of_values : smooths;
      auto at = std::ranges::find(all, t, &placed_smooth::place);
      if (at == all.end()) at = all.insert(all.end(), {t, by, {}});
      at->row[e] = 1.0;
      if (!by->empty() && data.kind(*by) == column_kind::factor && !with_effect.contains(*by)) use.without_effect.push_back(t);
    }
  }
  for (const auto& [column, coefficients] : of_terms)
    for (const auto& [name, row] : coefficients) kept[column].push_back(row);

  const auto is_argument = [&](const auto& one) { return equations[one.first].argument; };
  for (std::vector<placed_smooth>* all : {&smooths, &of_values})
    for (const placed_smooth& s : *all) {
      std::vector<equation_row>& others = kept[*s.by];
      std::vector<equation_row> rows = others;
      rows.push_back(s.row);
      if (!std::ranges::all_of(s.row, is_argument))
        for (equation_row& row : rows) std::erase_if(row, is_argument);
      const int with = rank_of(rows);
      rows.pop_back();
      if ((!s.by->empty() && data.kind(*s.by) == column_kind::factor) || with == rank_of(rows))
        use.without_constant.push_back(s.place);
      else
        others.push_back(s.row);
    }
  return use;
}

// ---------------------------------------------------------------- break-points

std::vector<break_point_part> break_point_parts(const break_point_content& c) {
  static const term_sum constant{intercept_term()};
  std::vector<break_point_part> parts;
  const auto add = [&](const std::map<int, term_sum>& said, const char* name, int k, bool is_position) {
    auto at = said.find(k);
    const bool for_every = at == said.end() && c.options.count > 1 && said.contains(0);
    if (at == said.end()) at = said.find(0);
    parts.push_back({name + ("[" + std::to_string(k) + "]"), at == said.end() ? &constant : &at->second, is_position, for_every});
  };
  for (int k = 1; k <= c.options.count; ++k) {
    add(c.changes, "change", k, false);
    if (c.options.kind == break_point_change::slope_and_jump) add(c.jumps, "jump", k, false);
    add(c.positions, "position", k, true);
  }
  return parts;
}

namespace {

using detail_names::quoted;

class break_point_rules {
 public:
  break_point_rules(const model_content& m, const data_table& data, const std::vector<std::int64_t>& rows,
                    const std::function<void(const model_error&)>& report)
      : m_(m), data_(data), rows_(rows), report_(report) {}

  void run() {
    bool any = false;
    const std::function<void(const term_sum&)> find = [&](const term_sum& sum) {
      for (const placed_term& t : placed_terms(m_, sum, {})) {
        any = any || std::holds_alternative<break_point_content>(t.term->content);
        detail_validate::for_each_inner_sum(*t.term, find);
      }
    };
    for (const auto& [name, p] : m_.parameters)
      if (p.equation.terms) find(*p.equation.terms);
    if (!any) return;
    if (m_.distrib->components) return refuse_model("a break-point term and a law with components in one model: not verified in this version");
    for (const auto& [name, p] : m_.parameters)
      if (p.equation.terms) walk(*p.equation.terms, name);
    check_grouping();
  }

 private:
  // an effect that each level of a grouping has: the equation of its term, the term, the block and the coordinate
  using effect = std::tuple<std::string, const model_term*, std::string, std::string>;
  struct place {
    int sum;  // where it enters, by number
    const break_point_part* part;  // of a break-point term; null: the rows read it
  };

  void refuse_model(const std::string& what) const {
    report_(model_error(model_error_code::unsupported_combination, {}, what));
  }
  void refuse(const placed_term& t, const std::string& what, std::string remedy = {}) const {
    const std::string term = term_identifier(*t.term);
    report_(model_error(model_error_code::unsupported_combination, {.parameter = t.equation, .term = term},
                        "equation of " + quoted(t.equation) + ", term " + quoted(term) + ": " + what, std::move(remedy)));
  }

  // the terms of a linear predictor, and of those that its nodes read
  void walk(const term_sum& sum, const std::string& equation) {
    const place here{++sums_, nullptr};
    for (const placed_term& t : placed_terms(m_, sum, equation)) {
      const term_content& c = t.term->content;
      check_held(t);
      if (std::holds_alternative<smooth_content>(c) || std::holds_alternative<tensor_smooth_content>(c) ||
          std::holds_alternative<penalized_content>(c) || std::holds_alternative<smooth_of_content>(c))
        refuse(t, "a model with a break-point term takes no smooth and no penalized term in this version");
      else if (std::holds_alternative<break_point_content>(c))
        check_term(t);
      else if (std::holds_alternative<random_content>(c) || std::holds_alternative<block_coordinate_content>(c))
        place_effect(t, here);
      else if (std::holds_alternative<formula_content>(c) || std::holds_alternative<curve_content>(c))
        detail_validate::for_each_inner_sum(*t.term, [&](const term_sum& inner) { walk(inner, t.equation); });
    }
  }

  void check_held(const placed_term& t) const {
    if ((std::holds_alternative<random_content>(t.term->content) ||
         std::holds_alternative<block_coordinate_content>(t.term->content)) &&
        (!t.term->held_values.empty() || !t.term->held_coefficients.empty()))
      refuse(t, "the effects of the subjects cannot be held at a value with a break-point term", "Leave the term out");
  }

  void check_term(const placed_term& t) {
    if (!terms_.emplace(t.equation, t.term).second)
      return refuse(t, "a break-point term enters one linear predictor, and two equations read this one",
                    "Write a term in each equation");
    const auto& parts = parts_.emplace_back(break_point_parts(std::get<break_point_content>(t.term->content)));
    for (const break_point_part& part : parts) {
      const place here{++sums_, &part};
      const std::string of = "the equation of " + quoted(part.name) + " ";
      int effects = 0;
      for (const placed_term& one : placed_terms(m_, *part.equation, t.equation + "." + part.name)) {
        const model_term& inner = *one.term;
        check_held(one);
        if (std::holds_alternative<intercept_content>(inner.content) || std::holds_alternative<linear_content>(inner.content)) continue;
        const auto* random = std::get_if<random_content>(&inner.content);
        const auto* u = std::get_if<block_coordinate_content>(&inner.content);
        if (!random && !u) {
          refuse(t, of + "takes a constant, linear terms and one effect of the subject, and " + quoted(term_identifier(inner)) +
                        " is none of these");
        } else if ((random && random->columns != std::vector<std::string>{"1"}) || (u && (!u->multipliers.empty() || u->subtracted))) {
          refuse(t, of + "takes the effect of the subject as it is, and " + quoted(term_identifier(inner)) + " multiplies it");
        } else {
          place_effect(one, here);
          if (++effects == 2) refuse(t, of + "has two effects of the subject, and the engine holds one", "Keep one of them");
        }
      }
      if (part.is_position && effects == 0)
        refuse(t, of + "has no effect of a grouping, and a break-point at the same place in every subject is not in this version",
               "Add a random effect of the grouping of the subjects to it");
    }
  }

  void place_effect(const placed_term& t, const place& here) {
    effect e{t.equation, t.term, {}, {}};
    if (const auto* u = std::get_if<block_coordinate_content>(&t.term->content)) {
      const coefficient_block& block = m_.blocks.at(u->block);
      const std::string& by = block.by;
      if (by.empty()) {
        if (refused_.insert({{}, nullptr, u->block, {}}).second)  // once for the block
          refuse(t, "a model with a break-point term takes no block without a grouping in this version",
                 is_flat(block) ? "" : "Give it one with `by`");  // a flat block takes no grouping
        return;
      }
      e = {{}, nullptr, u->block, u->coordinate};
      groupings_.emplace(by, u->index_column.empty() ? by : u->index_column);
    } else {
      const std::string& by = std::get<random_content>(t.term->content).grouping;
      groupings_.emplace(by, by);
    }
    const auto [at, added] = effects_.try_emplace(e, here);
    if (added || (at->second.sum == here.sum && !here.part) || !refused_.insert(e).second) return;
    const bool every = here.part && here.part->for_every && at->second.part && at->second.part->for_every;
    refuse(t, std::string("it is one effect of a level and it enters ") +
                  (here.part && at->second.part ? "two effects of break-points" : here.part || at->second.part ? "the rows and a break-point" : "two linear predictors") +
                  ", and with a break-point term each effect has one place",
           every ? "The equation is that of every break-point: write one for each, with a coordinate of its own"
                 : "Declare the block with one more effect");
  }

  void check_grouping() const {
    if (groupings_.empty()) return;  // a position without an effect is refused
    const auto& [factor, column] = *groupings_.begin();
    if (groupings_.size() > 1 || factor != column) {
      std::set<std::string> names;
      for (const auto& [by, read] : groupings_) names.insert(quoted(by)), names.insert(quoted(read));
      std::string list;
      for (const std::string& name : names) list += (list.empty() ? "" : ", ") + name;
      return refuse_model("a model with a break-point term has one grouping, that of the subjects, and here the effects are by " + list);
    }
  }

  const model_content& m_;
  const data_table& data_;
  const std::vector<std::int64_t>& rows_;
  const std::function<void(const model_error&)>& report_;
  int sums_ = 0;
  std::set<std::pair<std::string, const model_term*>> terms_;
  std::list<std::vector<break_point_part>> parts_;  // that `place` points at
  std::map<effect, place> effects_;
  std::set<effect> refused_;
  std::set<std::pair<std::string, std::string>> groupings_;  // the factor and the column that names its levels
};

}  // namespace

void check_break_points(const model_content& m, const data_table& data, const std::vector<std::int64_t>& rows,
                        const std::function<void(const model_error&)>& report) {
  break_point_rules(m, data, rows, report).run();
}

}  // namespace laplace::model::detail_shared
