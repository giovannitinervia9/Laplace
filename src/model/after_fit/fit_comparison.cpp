// The information criteria of several fits side by side, and the likelihood ratio test of two nested fits.
//
// A fit keeps no response, only a number made from the bytes of the responses and of the weights of the rows used. The
// larger model contains the smaller one when every coefficient and every law of effects of the smaller one is in it. The
// coefficients of linear terms are compared by the names of the columns, however the columns are divided into terms; every
// other term must be written in the same way in both, or be in the larger model only.
#include <laplace/model/fit_comparison.hpp>

#include "../break_point_values.hpp"
#include "../fitted_model_data.hpp"
#include "../fit_setup.hpp"
#include "../lower_smooth.hpp"
#include "../name_list.hpp"

#include <laplace/math/incomplete_gamma.hpp>

#include <algorithm>
#include <cmath>
#include <iterator>
#include <map>
#include <set>
#include <string_view>
#include <utility>
#include <variant>

namespace laplace::model {

namespace {

using detail_fit::nan;
using detail_names::quoted;
using numbers = std::vector<double>;
using texts = std::vector<std::string>;

model_error not_comparable(const std::string& sentence, const std::string& remedy = {}) {
  return {model_error_code::not_applicable, {}, sentence, remedy};
}

void need_same_rows(const fitted_model_data& a, const fitted_model_data& b, const std::string& names) {
  if (a.data_rows != b.data_rows || a.plan.rows != b.plan.rows)
    throw not_comparable(names + " are fitted to different rows", "Fit them to the rows without missing values in either model");
  if (a.response_mark != b.response_mark || a.response_dimension != b.response_dimension)
    throw not_comparable(names + " have different responses or different weights of the rows",
                         "Fit them to the same column: a transformed response goes in the model, as with box_cox_response");
}

// A coefficient that no law of a block governs. Where it is a number of the data, its name is that of the column.
struct free_coefficient {
  std::string text;                     // as a message says it
  std::optional<coordinate_role> role;  // none: held
  double value = 0.0;
};
using coefficient_map = std::map<std::vector<std::string>, free_coefficient>;

// A penalized likelihood without penalties is the marginal criterion that integrates nothing: the same number.
bool has_no_integral(const fitted_model_data& d) {
  return d.criterion.kind == criterion_kind::penalized_likelihood && d.penalties.blocks.empty();
}

struct effects_term {
  const lowered_term* term = nullptr;
  const random_content* content = nullptr;
  int estimated = 0;  // the hyperparameters of its law that the fit estimated
};

struct model_parts {
  coefficient_map coefficients;
  std::vector<effects_term> effects;
  std::vector<const lowered_term*> others;  // written in the same way, or not comparable
};

bool is_linear(const lowered_term& t) {
  return t.source && (std::holds_alternative<intercept_content>(t.source->content) ||
                      std::holds_alternative<linear_content>(t.source->content));
}

model_parts parts_of(const fitted_model_data& d) {
  model_parts out;
  const auto& all = d.lowered.coordinates;
  std::vector<char> has_law(all.size(), 0);
  for (const penalized_block& b : d.penalties.blocks)
    for (const std::vector<int>& copy : b.replicates)
      for (const int j : copy) has_law[static_cast<std::size_t>(j)] = 1;
  std::map<std::pair<std::string, std::string>, std::string> coding;  // of the linear terms: the factors by their coding
  for (const lowered_term& t : d.lowered.terms) {
    if (is_linear(t)) {
      const auto* c = std::get_if<linear_content>(&t.source->content);
      coding[{t.equation, t.term}] = c && c->options.coding ? std::to_string(static_cast<int>(*c->options.coding)) : "";
      continue;
    }
    if (t.source)
      if (const auto* r = std::get_if<random_content>(&t.source->content)) {
        std::set<int> estimated;
        for (const penalized_block& b : d.penalties.blocks)
          if (b.owner == block_owner_kind::term && b.equation == t.equation && b.term == t.term)
            for (const hyperparameter_source& s : b.sources)
              if (s.coordinate >= 0) estimated.insert(s.coordinate);
        out.effects.push_back({&t, r, static_cast<int>(estimated.size())});
        continue;
      }
    out.others.push_back(&t);
  }
  // the places of break-points common to all the rows are compared by added_places()
  for (const lowered_break_point& b : d.lowered.break_points)
    for (int k = 0; b.common && k < b.count; ++k)
      if (const int j = detail_fit::working_coordinate(b, k); j >= 0) has_law[static_cast<std::size_t>(j)] = 1;
  for (std::size_t j = 0; j < all.size(); ++j) {
    if (has_law[j]) continue;
    const lowered_coordinate& c = all[j];
    const auto linear = coding.find({c.equation, c.term});
    texts key = linear != coding.end() ? texts{c.equation, "", linear->second, c.label} : texts{c.equation, c.term, "", c.label};
    out.coefficients[std::move(key)] = {
        quoted(c.label) + (c.equation.empty() ? " of " + quoted(c.term) : " in the equation of " + quoted(c.equation)),
        d.roles[j] && has_no_integral(d) ? on_criterion : d.roles[j], d.x[j]};
  }
  return out;
}

std::string listed(const texts& names) {
  std::string out;
  for (std::size_t i = 0; i < names.size(); ++i) out += (i == 0 ? "" : ", ") + names[i];
  return out;
}

// the integrated coefficients without a law that only one of the two fits has; empty: they are the same
texts different_integrated(const coefficient_map& a, const coefficient_map& b) {
  texts out;
  const auto only_first = [&](const coefficient_map& first, const coefficient_map& second) {
    for (const auto& [key, c] : first) {
      if (c.role != integrated) continue;
      const auto at = second.find(key);
      if (at == second.end() || at->second.role != integrated) out.push_back(c.text);
    }
  };
  only_first(a, b), only_first(b, a);
  return out;
}

// the smooths whose part without a penalty is integrated: no law governs it, as with a linear term
std::set<std::string> integrated_free_parts(const fitted_model_data& d) {
  std::set<std::string> out;
  if (has_no_integral(d)) return out;
  for (const lowered_smooth& s : d.lowered.smooths) {
    const auto first = d.roles.begin() + s.first;
    if (s.free_columns < 0 && std::count(first, first + s.columns * s.curves, integrated) > 0 && detail_lowering::free_function_count(s) > 0)
      out.insert("the part without a penalty of " + quoted(s.term) + (s.equation.empty() ? "" : " in the equation of " + quoted(s.equation)));
  }
  return out;
}

// the smooths of which only one of the two fits integrates the part without a penalty; empty: none
texts different_free_parts(const fitted_model_data& a, const fitted_model_data& b) {
  texts out;
  std::ranges::set_symmetric_difference(integrated_free_parts(a), integrated_free_parts(b), std::back_inserter(out));
  return out;
}

bool leaves_directions_out(const fitted_model_data& d) {
  return std::ranges::find(d.certificate.events, detail_fit::left_out_directions, &certificate_event::name) != d.certificate.events.end();
}

// why the values of the two criteria cannot be compared; empty: they can
std::string different_criteria(const fitted_model_data& a, const fitted_model_data& b) {
  const auto kind = [](const fitted_model_data& d) { return has_no_integral(d) ? criterion_kind::laplace_marginal : d.criterion.kind; };
  if (kind(a) != kind(b)) return "the fits do not minimize the same kind of criterion";
  if (leaves_directions_out(a) || leaves_directions_out(b))
    return "the criterion of a fit leaves out directions that the data and the penalties do not determine";
  for (const fitted_model_data* d : {&a, &b})
    if (const auto& i = d->certificate.integral; i && !(std::abs(i->change) <= 0.1))
      return "the " + std::to_string(i->points) + " points of a fit are too few for its likelihood: fit it again with more points";
  if (has_no_integral(a) || has_no_integral(b)) return {};  // the options are of the integral
  if ((a.criterion.options.integral_points > 0) != (b.criterion.options.integral_points > 0))
    return "one fit integrates the effects by points and the other by the Laplace approximation: fit both with `adaptive_quadrature`";
  const planned_options &p = a.criterion.options, &q = b.criterion.options;
  if (p.determinant_information != q.determinant_information || p.kink_correction != q.kink_correction ||
      p.kink_integral != q.kink_integral)
    return "the fits have other options of the criterion";
  return {};
}

// P(X >= v), X chi-squared with k degrees of freedom; with k = 0 it is the number zero
double chi_squared_tail(int k, double v) {
  if (v <= 0.0) return 1.0;
  return k == 0 ? 0.0 : math::gamma_q(0.5 * k, 0.5 * v);
}

std::string chi_squared_name(int k) { return "chi-squared(" + std::to_string(k) + ")"; }

std::string term_text(const lowered_term& t) {
  return quoted(t.term) + (t.equation.empty() ? "" : " in the equation of " + quoted(t.equation));
}

bool same_term(const lowered_term& a, const lowered_term& b) {
  return a.equation == b.equation && a.term == b.term && a.source == b.source;
}

// The terms without coefficients of their own, by equation: offsets, formulas, curves, values and what is placed. A formula or a
// curve goes without the equations of its parameters, whose terms have the equation `mu.a`.
using term_list = std::vector<std::pair<std::string, model_term>>;

void add_terms_without_coefficients(const std::string& equation, const term_sum& sum, term_list& out) {
  const auto own_equations = [&](std::vector<nonlinear_parameter>& parameters) {
    for (nonlinear_parameter& p : parameters) {
      add_terms_without_coefficients(equation + "." + p.name, p.equation, out);
      p.equation = {}, p.start.reset();
    }
  };
  for (model_term t : sum.terms) {
    if (const auto* r = std::get_if<score_driven_content>(&t.content)) {
      for (const auto& [name, e] : r->coefficients) add_terms_without_coefficients(equation + "." + name, e, out);
      if (r->options.start) add_terms_without_coefficients(equation + ".start", r->options.start->equation, out);
      continue;
    }
    if (auto* f = std::get_if<formula_content>(&t.content)) {
      own_equations(f->parameters);
    } else if (auto* c = std::get_if<curve_content>(&t.content)) {
      own_equations(c->parameters);
      std::erase_if(c->parameters, [](const nonlinear_parameter& p) { return !p.link; });  // as one that is not named
    } else if (!std::holds_alternative<offset_content>(t.content) && !std::holds_alternative<value_content>(t.content) &&
               !std::holds_alternative<parameter_value_content>(t.content) &&
               !std::holds_alternative<block_coordinate_content>(t.content) &&
               !std::holds_alternative<recursion_level_content>(t.content)) {
      continue;
    }
    out.emplace_back(equation, std::move(t));
  }
}

term_list terms_without_coefficients(const model_content& m) {
  term_list out;
  const auto add = [&](const std::string& name, const parameter_description& p) {
    add_terms_without_coefficients(name, p.equation.terms.value_or(term_sum{}), out);
    for (const auto& [k, e] : p.components) add_terms_without_coefficients(name + "[" + std::to_string(k) + "]", e.terms.value_or(term_sum{}), out);
  };
  for (const auto& [name, p] : m.parameters) add(name, p);
  add("component_weight", m.component_weight);
  for (const auto& [move, sum] : m.transitions)
    add_terms_without_coefficients("transition[" + std::to_string(move.first) + ", " + std::to_string(move.second) + "]", sum, out);
  for (const auto& [name, r] : m.recursions)
    for (const auto& [parameter, level] : r.levels)
      for (const auto& [c, e] : level.coefficients) add_terms_without_coefficients(parameter + "." + c, e, out);
  return out;
}

// The recursions without the equations of the coefficients of their steps, whose terms are compared as those of the parameters.
std::map<std::string, score_driven_recursion> without_coefficients(std::map<std::string, score_driven_recursion> recursions) {
  for (auto& [name, r] : recursions)
    for (auto& [parameter, level] : r.levels) level.coefficients.clear();
  return recursions;
}

// The recursions written as terms, by equation, without what is counted as coefficients: the lags and the terms of the start.
std::map<std::string, score_driven_options> recursion_terms(const model_content& m) {
  std::map<std::string, score_driven_options> out;
  for (const auto& [name, p] : m.parameters)
    for (const model_term& t : p.equation.terms.value_or(term_sum{}).terms)
      if (const auto* r = std::get_if<score_driven_content>(&t.content)) {
        score_driven_options o = r->options;
        o.score_lags.reset(), o.state_lags.reset();
        o.scaling = o.scaling.value_or(0.0);
        if (!o.start) o.start = recursion_start{};
        o.start->equation = {};
        out.emplace(name, std::move(o));
      }
  return out;
}

// Refuses recursions of one parameter that are not the same but for their coefficients. Returns why the statistic has no known
// law, when only the larger model has a recursion.
std::string compare_recursion_terms(const model_content& smaller, const model_content& larger) {
  const std::map<std::string, score_driven_options> s = recursion_terms(smaller), l = recursion_terms(larger);
  for (const auto& [name, a] : s) {
    const auto at = l.find(name);
    if (at == l.end())
      throw not_comparable("the smaller model has a recursion of " + quoted(name) + ", which the larger one does not have");
    const score_driven_options& b = at->second;
    texts differences;
    if (a.order != b.order || a.series != b.series) differences.push_back("the columns of the order and of the series");
    if (a.scaling != b.scaling) differences.push_back("the scaling of the score");
    if (a.start != b.start) differences.push_back("the start");
    if (a.zero_score_if_missing != b.zero_score_if_missing) differences.push_back("the use of the rows without a response");
    if (!differences.empty())
      throw not_comparable("the recursions of " + quoted(name) + " in the two models differ in " + listed(differences) +
                               ", so the larger model does not contain the smaller one",
                           "Give the two recursions the same options");
  }
  for (const auto& [name, b] : l)
    if (!s.contains(name))
      return "the statistic has no chi-squared law for the recursion of " + quoted(name) +
             ", which only the larger model has: without an effect of the score its persistence has no value";
  return {};
}

// The number of places of break-points, common to all the rows, that only the larger model has, or the reason why the smaller one
// is not in it. Without its changes the smaller model does not have the place, so the law of the statistic is not chi-squared.
struct added_places {
  int count = 0;
  std::string unknown;
};

added_places compare_places(const std::vector<lowered_break_point>& smaller, const std::vector<lowered_break_point>& larger) {
  const auto text = [](const lowered_break_point& b) { return quoted(b.term) + " in the equation of " + quoted(b.equation); };
  const auto partner = [](const std::vector<lowered_break_point>& of, const lowered_break_point& b) {
    return std::ranges::find_if(of, [&](const lowered_break_point& o) { return o.equation == b.equation && o.term == b.term; });
  };
  for (const lowered_break_point& b : smaller) {
    const auto at = partner(larger, b);
    if (at == larger.end() || at->count < b.count || (at->kind != b.kind && at->kind != break_point_change::slope_and_jump))
      throw not_comparable("the smaller model has the break-points of " + text(b) + ", which the larger one does not have");
  }
  added_places out;
  for (const lowered_break_point& b : larger) {
    const auto at = partner(smaller, b);
    const int more = b.count - (at == smaller.end() ? 0 : at->count);
    if (b.common) out.count += more;  // those of each subject have coefficients
    if (more > 0) out.unknown = "the law of the statistic is not known for a break-point that only the larger model has, of " + text(b);
    else if (at->kind != b.kind) out.unknown = "the law of the statistic is not known for another kind of change at the break-points of " + text(b);
  }
  return out;
}

// The effects that only the larger model has, as one variance with its covariances or as a reason not to know the law.
struct added_effects {
  int variances = 0, covariances = 0;
  std::string unknown;
};

bool contains(const random_content& larger, const random_content& smaller) {
  return larger.grouping == smaller.grouping && larger.options == smaller.options &&
         std::ranges::all_of(smaller.columns, [&](const std::string& c) { return std::ranges::count(larger.columns, c) != 0; });
}

// `out` has what the larger model adds in the effects compared by their structure.
added_effects compare_effects(const std::vector<effects_term>& smaller, std::vector<effects_term> larger, added_effects out) {
  const auto add = [&](const effects_term& t, std::size_t columns, int estimated, bool joined) {
    if (columns == 0) return;
    ++out.variances, out.covariances += estimated - 1;
    if (columns > 1) out.unknown = "the effects " + term_text(*t.term) + " add more than one variance";
    const random_term_options& o = t.content->options;
    if (o.law || !o.hyper.empty() || estimated < 1 ||
        (joined && o.structure && *o.structure != unstructured_structure() && *o.structure != diagonal_structure()))
      out.unknown = "the law of the statistic is known here for Gaussian effects with free variances, and the effects " +
                    term_text(*t.term) + " are not of this kind";
  };
  std::vector<const effects_term*> left;
  const auto take = [&](const effects_term& s, bool exact) {
    const auto at = std::ranges::find_if(larger, [&](const effects_term& l) {
      return l.term->equation == s.term->equation && contains(*l.content, *s.content) &&
             (!exact || l.content->columns.size() == s.content->columns.size());
    });
    if (at == larger.end()) return false;
    add(*at, at->content->columns.size() - s.content->columns.size(), at->estimated - s.estimated, true);
    larger.erase(at);
    return true;
  };
  for (const effects_term& s : smaller)
    if (!take(s, true)) left.push_back(&s);
  for (const effects_term* s : left)
    if (!take(*s, false))
      throw not_comparable("the smaller model has the effects " + term_text(*s->term) + ", which the larger one does not have");
  for (const effects_term& l : larger) add(l, l.content->columns.size(), l.estimated, false);
  if (out.variances > 1 && out.unknown.empty()) out.unknown = "the larger model has more than one variance that the smaller one has not";
  return out;
}

struct law_of_effects {  // Gaussian or not, of the levels of one grouping
  std::string factor;
  // by coordinate of a level: the equation that reads it and the columns that multiply it, sorted
  std::vector<std::pair<std::string, std::vector<std::string>>> read;
  const penalized_block* block = nullptr;
  const lowered_term* term = nullptr;  // of a random term; null for a declared block
  std::string name;                    // of a declared block
};

bool contains_block_in_term_sum(const term_sum& sum, const std::string& block);

bool contains_block_in_nested(const model_term& mt, const std::string& block) {
  if (const auto* f = std::get_if<formula_content>(&mt.content)) {
    for (const nonlinear_parameter& p : f->parameters)
      if (contains_block_in_term_sum(p.equation, block)) return true;
  } else if (const auto* c = std::get_if<curve_content>(&mt.content)) {
    for (const nonlinear_parameter& p : c->parameters)
      if (contains_block_in_term_sum(p.equation, block)) return true;
  } else if (const auto* s = std::get_if<smooth_of_content>(&mt.content)) {
    return contains_block_in_term_sum(s->argument, block);
  } else if (const auto* sd = std::get_if<score_driven_content>(&mt.content)) {
    if (sd->options.start && sd->options.start->kind == recursion_start_kind::free &&
        contains_block_in_term_sum(sd->options.start->equation, block))
      return true;
    for (const auto& [_, eq] : sd->coefficients)
      if (contains_block_in_term_sum(eq, block)) return true;
  } else if (const auto* bp = std::get_if<break_point_content>(&mt.content)) {
    for (const auto* map : {&bp->positions, &bp->changes, &bp->jumps})
      for (const auto& [_, eq] : *map)
        if (contains_block_in_term_sum(eq, block)) return true;
  }
  return false;
}

bool contains_block_in_term_sum(const term_sum& sum, const std::string& block) {
  for (const model_term& mt : sum.terms) {
    if (const auto* bc = std::get_if<block_coordinate_content>(&mt.content)) {
      if (bc->block == block) return true;
    } else if (contains_block_in_nested(mt, block)) {
      return true;
    }
  }
  return false;
}

std::vector<law_of_effects> effects_laws_of(const fitted_model_data& d) {
  std::vector<law_of_effects> out;
  for (const lowered_term& t : d.lowered.terms) {
    if (!t.source) continue;
    const auto* r = std::get_if<random_content>(&t.source->content);
    if (!r || t.grouping < 0 || static_cast<std::size_t>(t.grouping) >= d.lowered.groupings.size()) continue;
    const lowered_grouping& g = d.lowered.groupings[static_cast<std::size_t>(t.grouping)];
    if (g.factor != r->grouping || g.column != g.factor || g.read_from >= 0) continue;
    const penalized_block* blk = nullptr;
    int count = 0;
    for (const penalized_block& b : d.penalties.blocks)
      if (b.owner == block_owner_kind::term && b.equation == t.equation && b.term == t.term && b.part.empty()) {
        blk = &b;
        ++count;
      }
    if (count != 1) continue;
    std::vector<std::pair<std::string, texts>> read;
    read.reserve(r->columns.size());
    for (const std::string& col : r->columns) {
      texts mult;
      if (col != "1") mult.push_back(col);
      read.emplace_back(t.equation, std::move(mult));
    }
    out.push_back({r->grouping, std::move(read), blk, &t, {}});
  }
  const model_content& m = d.description.content();
  for (const auto& [name, cb] : m.blocks) {
    if (cb.by.empty()) continue;
    const penalized_block* blk = nullptr;
    int count = 0;
    for (const penalized_block& b : d.penalties.blocks)
      if (b.owner == block_owner_kind::block && b.term == name && b.part.empty()) {
        blk = &b;
        ++count;
      }
    if (count != 1 || blk->table.coordinates.empty()) continue;
    bool ok = true;
    for (const auto& [_, sum] : m.values) ok = ok && !contains_block_in_term_sum(sum, name);
    if (m.component_weight.equation.terms) ok = ok && !contains_block_in_term_sum(*m.component_weight.equation.terms, name);
    for (const auto& [_, ceq] : m.component_weight.components)
      if (ceq.terms) ok = ok && !contains_block_in_term_sum(*ceq.terms, name);
    for (const auto& [_, sum] : m.transitions) ok = ok && !contains_block_in_term_sum(sum, name);
    for (const auto& [_, rec] : m.recursions) {
      if (rec.start && rec.start->kind == recursion_start_kind::free)
        ok = ok && !contains_block_in_term_sum(rec.start->equation, name);
      for (const auto& [_, lv] : rec.levels) {
        ok = ok && !contains_block_in_term_sum(lv.inside, name);
        for (const auto& [_, eq] : lv.coefficients) ok = ok && !contains_block_in_term_sum(eq, name);
        if (lv.start && lv.start->kind == recursion_start_kind::free)
          ok = ok && !contains_block_in_term_sum(lv.start->equation, name);
      }
    }
    const std::size_t ncoord = blk->table.coordinates.size();
    std::vector<char> seen(ncoord, 0);
    std::vector<std::pair<std::string, texts>> read(ncoord);
    for (const auto& [param_name, p] : m.parameters) {
      if (!ok) break;
      for (const auto& [_, ceq] : p.components)
        if (ceq.terms && contains_block_in_term_sum(*ceq.terms, name)) ok = false;
      if (p.per_component) {
        if (p.equation.terms && contains_block_in_term_sum(*p.equation.terms, name)) ok = false;
        continue;
      }
      if (!p.equation.terms) continue;
      for (const model_term& mt : p.equation.terms->terms) {
        if (const auto* bc = std::get_if<block_coordinate_content>(&mt.content)) {
          if (bc->block != name) continue;
          if (bc->subtracted || !bc->index_column.empty() || bc->copy != 0) {
            ok = false;
            break;
          }
          const auto at = std::ranges::find(blk->table.coordinates, bc->coordinate);
          if (at == blk->table.coordinates.end()) {
            ok = false;
            break;
          }
          const auto k = static_cast<std::size_t>(at - blk->table.coordinates.begin());
          if (seen[k]) {
            ok = false;
            break;
          }
          seen[k] = 1;
          texts mult = bc->multipliers;
          std::ranges::sort(mult);
          read[k] = {param_name, std::move(mult)};
        } else if (contains_block_in_nested(mt, name)) {
          ok = false;
          break;
        }
      }
    }
    if (ok && std::ranges::all_of(seen, [](char v) { return v != 0; }))
      out.push_back({cb.by, std::move(read), blk, nullptr, name});
  }
  return out;
}

bool has_hyper_equation(const penalized_block& b) {
  return std::ranges::any_of(b.sources, [](const hyperparameter_source& s) { return !s.equation.empty(); });
}

bool same_table_laws(const penalized_block& a, const penalized_block& b) {
  if (a.table.laws != b.table.laws || a.table.difference_order != b.table.difference_order ||
      a.table.weights != b.table.weights || a.table.matrices != b.table.matrices)
    return false;
  if (a.matrices.size() != b.matrices.size()) return false;
  for (std::size_t i = 0; i < a.matrices.size(); ++i)
    if (a.matrices[i].size != b.matrices[i].size || a.matrices[i].entries != b.matrices[i].entries) return false;
  const auto& ha = a.table.hyperparameters;
  const auto& hb = b.table.hyperparameters;
  if (ha.size() != hb.size()) return false;
  const auto base_name = [](const std::string& s) -> std::string_view {
    const auto pos = s.find('[');
    return pos == std::string::npos ? std::string_view(s) : std::string_view(s).substr(0, pos);
  };
  for (std::size_t k = 0; k < ha.size(); ++k)
    if (base_name(ha[k].name) != base_name(hb[k].name) || ha[k].default_link != hb[k].default_link) return false;
  return true;
}

double dot_product(const numbers& a, const numbers& b) {
  double sum = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) sum += a[i] * b[i];
  return sum;
}

double vector_norm(const numbers& v) { return std::sqrt(dot_product(v, v)); }

void orthogonalize_twice(numbers& v, const std::vector<numbers>& basis) {
  for (int pass = 0; pass < 2; ++pass) {
    for (const numbers& q : basis) {
      const double proj = dot_product(q, v);
      for (std::size_t i = 0; i < v.size(); ++i) v[i] -= proj * q[i];
    }
  }
}

std::vector<numbers> orthonormal_basis(const std::vector<numbers>& columns) {
  std::vector<numbers> basis;
  for (numbers v : columns) {
    const double len = vector_norm(v);
    if (len == 0.0) continue;
    for (double& x : v) x /= len;
    orthogonalize_twice(v, basis);
    const double rest = vector_norm(v);
    if (rest < 1e-10) continue;
    for (double& x : v) x /= rest;
    basis.push_back(std::move(v));
  }
  return basis;
}

std::vector<int> coordinate_reader_counts(const fitted_model_data& d) {
  std::vector<int> counts(d.penalties.coordinates.size(), 0);
  for (const penalized_block& b : d.penalties.blocks) {
    for (const hyperparameter_source& src : b.sources) {
      std::set<int> read;
      if (src.equation.empty()) {
        if (src.coordinate >= 0) read.insert(src.coordinate);
      } else {
        for (const equation_column& col : src.equation)
          if (col.coordinate >= 0) read.insert(col.coordinate);
      }
      for (const int c : read)
        if (static_cast<std::size_t>(c) < counts.size()) ++counts[static_cast<std::size_t>(c)];
    }
  }
  return counts;
}

bool reads_shared_coordinate(const penalized_block& b, const std::vector<int>& counts) {
  for (const hyperparameter_source& src : b.sources) {
    if (src.equation.empty()) {
      if (src.coordinate >= 0 && static_cast<std::size_t>(src.coordinate) < counts.size() &&
          counts[static_cast<std::size_t>(src.coordinate)] >= 2)
        return true;
    } else {
      for (const equation_column& col : src.equation)
        if (col.coordinate >= 0 && static_cast<std::size_t>(col.coordinate) < counts.size() &&
            counts[static_cast<std::size_t>(col.coordinate)] >= 2)
          return true;
    }
  }
  return false;
}

bool at_domain_end(const fitted_model_data& d, const penalized_block& b) {
  const std::size_t m = d.u.size();
  const bool has_cov = d.criterion_covariance.size() == m * m;
  const auto check_coord = [&](int c) {
    if (c < 0 || static_cast<std::size_t>(c) >= m) return false;
    const auto u = static_cast<std::size_t>(c);
    for (const numbers& dir : d.equation_ends)
      if (u < dir.size() && std::fabs(dir[u]) > 1e-12) return true;
    if (has_cov && d.criterion_covariance[u * m + u] == 0.0) return true;
    return false;
  };
  for (const hyperparameter_source& src : b.sources) {
    if (src.equation.empty()) {
      if (check_coord(src.coordinate)) return true;
    } else {
      for (const equation_column& col : src.equation)
        if (check_coord(col.coordinate)) return true;
    }
  }
  return false;
}

struct hyper_design {
  std::vector<numbers> columns;
  numbers offset;
};

hyper_design design_of_hyperparameter(const penalized_block& b, std::size_t k, const std::vector<std::size_t>& level_indices) {
  const std::size_t n = level_indices.size();
  hyper_design out{{}, numbers(n, 0.0)};
  const hyperparameter_source& src = b.sources[k];
  const block_hyperparameter& hp = b.table.hyperparameters[k];
  if (src.equation.empty()) {
    if (src.coordinate >= 0) {
      out.columns.emplace_back(n, 1.0);
    } else {
      if (!src.value)
        throw not_comparable("the hyperparameter " + quoted(hp.name) + " of " + quoted(b.term) + " has no value");
      std::ranges::fill(out.offset, hyperparameter_free_value(hp, *src.value));
    }
    return out;
  }
  std::map<int, std::size_t> col_at;
  for (const equation_column& col : src.equation) {
    if (col.coordinate >= 0) {
      auto [it, inserted] = col_at.emplace(col.coordinate, out.columns.size());
      if (inserted) out.columns.emplace_back(n, 0.0);
      numbers& dest = out.columns[it->second];
      for (std::size_t i = 0; i < n; ++i) dest[i] += col.weights[level_indices[i]];
    } else {
      for (std::size_t i = 0; i < n; ++i) out.offset[i] += col.value * col.weights[level_indices[i]];
    }
  }
  return out;
}

struct pair_comparison {
  int degrees = 0;
  std::string unknown;
};

pair_comparison compare_law_pair(const fitted_model_data& s, const fitted_model_data& l, const law_of_effects& sl,
                                 const law_of_effects& ll, const std::vector<int>& s_counts,
                                 const std::vector<int>& l_counts) {
  const penalized_block &sb = *sl.block, &lb = *ll.block;
  if (sb.replicate_labels.size() != sb.replicates.size() || lb.replicate_labels.size() != lb.replicates.size())
    throw not_comparable("the effects of " + quoted(sb.term) + " have no labels for their levels");
  std::map<std::string, std::size_t> s_levels, l_levels;
  for (std::size_t i = 0; i < sb.replicate_labels.size(); ++i) s_levels.emplace(sb.replicate_labels[i], i);
  for (std::size_t i = 0; i < lb.replicate_labels.size(); ++i) l_levels.emplace(lb.replicate_labels[i], i);
  std::vector<std::size_t> s_idx, l_idx;
  // a law without equations has the levels without rows too, which say nothing of it
  for (std::size_t i = 0; i < sb.replicate_labels.size(); ++i) {
    const std::string& label = sb.replicate_labels[i];
    const auto at = l_levels.find(label);
    if (at == l_levels.end()) {
      if (has_hyper_equation(sb))
        throw not_comparable("the block " + quoted(sl.name) + " has the level " + quoted(label) +
                             ", which the larger model does not have");
      continue;
    }
    s_idx.push_back(i);
    l_idx.push_back(at->second);
  }
  for (const std::string& label : lb.replicate_labels) {
    if (!s_levels.contains(label) && has_hyper_equation(lb))
      throw not_comparable("the block " + quoted(ll.name) + " has the level " + quoted(label) +
                           ", which the smaller model does not have");
  }
  if (s_idx.empty())
    throw not_comparable("the effects of " + quoted(sb.term) + " have no levels in common between the two models");

  pair_comparison out;
  for (std::size_t k = 0; k < sb.table.hyperparameters.size(); ++k) {
    const hyper_design ds = design_of_hyperparameter(sb, k, s_idx);
    const hyper_design dl = design_of_hyperparameter(lb, k, l_idx);
    const std::vector<numbers> basis_l = orthonormal_basis(dl.columns);
    const std::vector<numbers> basis_s = orthonormal_basis(ds.columns);
    const auto not_nested = [&] {
      return not_comparable("the equation of " + quoted(sb.table.hyperparameters[k].name) + " of " + quoted(sb.term) +
                            " in the smaller model is not a special case of that in the larger one");
    };
    for (numbers v : ds.columns) {
      const double len = vector_norm(v);
      if (len == 0.0) continue;
      for (double& x : v) x /= len;
      orthogonalize_twice(v, basis_l);
      if (!(vector_norm(v) <= 1e-8)) throw not_nested();
    }
    numbers diff(s_idx.size());
    for (std::size_t i = 0; i < s_idx.size(); ++i) diff[i] = ds.offset[i] - dl.offset[i];
    const double diff_len = vector_norm(diff);
    orthogonalize_twice(diff, basis_l);
    if (!(vector_norm(diff) <= 1e-8 * (1.0 + diff_len))) throw not_nested();
    out.degrees += static_cast<int>(basis_l.size()) - static_cast<int>(basis_s.size());
  }
  if (reads_shared_coordinate(sb, s_counts) || reads_shared_coordinate(lb, l_counts))
    out.unknown = "the law of the statistic is not known for equations of hyperparameters that share a coefficient";
  if (out.unknown.empty() && out.degrees > 0 && at_domain_end(s, sb))
    out.unknown = "the effects of " + quoted(sb.term) +
                  " of the smaller model are at the end of their domain, where the statistic has no chi-squared law";
  return out;
}

// What the covariance matrix of the effects of a level can be, when all its parameters are estimated.
enum class covariance_kind_of_effects { diagonal, common_scale, unstructured };

// None: the law is not Gaussian around zero, or has another structure, an equation, or a number that is held, chosen or shared.
// The matrix of one effect is unstructured.
std::optional<covariance_kind_of_effects> covariance_of(const penalized_block& b, const std::vector<int>& counts) {
  using enum covariance_kind_of_effects;
  const block_law_table& t = b.table;
  const std::size_t p = t.coordinates.size();
  if (t.difference_order != 0 || !t.weights.empty() || t.matrices != 0 || b.replicate_labels.empty() || has_student_coupling(t) ||
      reads_shared_coordinate(b, counts) ||
      std::ranges::any_of(b.sources, [](const hyperparameter_source& s) { return !s.equation.empty() || s.coordinate < 0; }) ||
      std::ranges::any_of(t.laws, [](const block_law_entry& e) { return std::ranges::any_of(e.location, [](double v) { return v != 0.0; }); }))
    return {};
  // with two effects every structure of one free correlation is this one
  const auto full = [&](const structure_description& correlation) {
    return correlation.name != "factor" && t.hyperparameters.size() == p * (p + 1) / 2;
  };
  const block_law_entry& first = t.laws.front();
  if (t.laws.size() == 1 && first.form == block_law_form::elliptical && first.law.starts_with("mvgaussian")) {
    const structure_description& s = first.structure;
    if (p == 1) return t.hyperparameters.size() == 1 ? std::optional(unstructured) : std::nullopt;
    if (s.name == "diagonal") return diagonal;
    if (s.name == "scaled_identity") return common_scale;
    if (s.name == "unstructured" || (s.name == "scaled" && full(s.correlation.front()))) return unstructured;
    return {};
  }
  if (!std::ranges::all_of(t.laws, [](const block_law_entry& e) { return e.law == "gaussian1" || e.law == "gaussian2" || e.law == "gaussian3"; }))
    return {};
  if (p == 1) return unstructured;
  if (t.laws.size() == 1) return common_scale;
  if (!t.score_correlation) return diagonal;
  return full(*t.score_correlation) ? std::optional(unstructured) : std::nullopt;
}

std::string law_text(const law_of_effects& e) { return e.term ? term_text(*e.term) : "of the block " + quoted(e.name); }

struct structure_comparison {
  added_effects added;
  std::vector<const law_of_effects*> smaller, larger;  // compared here
};

// Gaussian effects of one grouping whose covariance matrix in the smaller model is a special case of that in the larger one, where
// the effects that the smaller model does not have are zero. Effects of several laws of the smaller model that are in one law of the
// larger one are independent, and so are those of a diagonal matrix of the smaller model that are in several laws of the larger
// one. Whatever is written in the same way in both models is left to the comparison of terms and of blocks.
structure_comparison compare_structures(const fitted_model_data& s, const fitted_model_data& l, std::vector<const law_of_effects*> smaller,
                                        std::vector<const law_of_effects*> larger, const std::vector<int>& s_counts,
                                        const std::vector<int>& l_counts) {
  using enum covariance_kind_of_effects;
  const auto as_written = [&](const law_of_effects& a, const law_of_effects& b) {
    if (a.factor != b.factor || (a.term == nullptr) != (b.term == nullptr)) return false;
    if (!a.term) return a.name == b.name && s.description.content().blocks.at(a.name) == l.description.content().blocks.at(b.name);
    if (a.term->equation != b.term->equation) return false;
    const auto &x = std::get<random_content>(a.term->source->content), &y = std::get<random_content>(b.term->source->content);
    return x.columns.size() == y.columns.size() && contains(y, x);
  };
  for (auto a = smaller.begin(); a != smaller.end();) {
    const auto b = std::ranges::find_if(larger, [&](const law_of_effects* e) { return as_written(**a, *e); });
    if (b == larger.end()) {
      ++a;
      continue;
    }
    larger.erase(b), a = smaller.erase(a);
  }

  const auto is_in = [](const law_of_effects& a, const law_of_effects& b) {
    return a.factor == b.factor && std::ranges::all_of(a.read, [&](const auto& c) { return std::ranges::find(b.read, c) != b.read.end(); });
  };
  // what is looked for in the laws of the larger model, with the law that it is a part of
  std::vector<std::pair<law_of_effects, const law_of_effects*>> parts;
  for (const law_of_effects* a : smaller) {
    const bool split = a->read.size() > 1 && covariance_of(*a->block, s_counts) == diagonal &&
                       std::ranges::none_of(larger, [&](const law_of_effects* e) { return is_in(*a, *e); });
    if (!split) parts.emplace_back(*a, a);
    else
      for (const auto& effect : a->read) parts.emplace_back(*a, a), parts.back().first.read = {effect};
  }

  structure_comparison out;
  std::set<const law_of_effects*> found;
  for (const law_of_effects* e : larger) {
    std::vector<const law_of_effects*> inside;
    for (const auto& [part, whole] : parts)
      if (!found.contains(&part) && is_in(part, *e)) inside.push_back(&part);
    if (inside.empty()) continue;
    const auto kind = covariance_of(*e->block, l_counts);
    const auto parameters = [](covariance_kind_of_effects k, std::size_t p) {
      return static_cast<int>(k == diagonal ? p : k == common_scale ? 1 : p * (p + 1) / 2);
    };
    const std::size_t size = e->read.size();
    std::size_t columns = 0;
    int estimated = 0;
    bool unread = false, at_end = false;
    for (const law_of_effects* a : inside) {
      const auto own = covariance_of(*a->block, s_counts);
      if (!kind || !own) {
        // the same options with more columns: the comparison of terms says why there is no p-value
        if (a->term && e->term && contains(std::get<random_content>(e->term->source->content), std::get<random_content>(a->term->source->content))) {
          unread = true;
          continue;
        }
        throw not_comparable("the effects " + law_text(*a) + " of the smaller model and " + law_text(*e) +
                                 " of the larger one have laws that are not written in the same way, and these are compared only for Gaussian "
                                 "effects whose numbers are all estimated, with the structure `diagonal`, `scaled_identity` or `unstructured`");
      }
      const std::size_t p = a->read.size();
      const bool nested = *kind == unstructured || (p == 1 && *kind == diagonal) || (*kind == diagonal && *own != unstructured) ||
                          (*kind == common_scale && *own == common_scale && p == size);
      if (!nested)
        throw not_comparable("the effects " + law_text(*a) + " of the smaller model are not a special case of " + law_text(*e) +
                             " of the larger one, whose effects have " +
                             (*kind == diagonal ? "no covariances" : "one variance in common"));
      columns += p, estimated += parameters(*own, p);
      at_end = at_end || at_domain_end(s, *a->block);
    }
    if (unread) continue;
    const int variances = static_cast<int>(size - columns), more = parameters(*kind, size) - estimated;
    out.added.variances += variances, out.added.covariances += more - variances;
    if (variances > 1) out.added.unknown = "the effects " + law_text(*e) + " add more than one variance";
    else if (more > 0 && at_end)
      out.added.unknown = "the effects " + law_text(*e) + " of the smaller model have a variance at zero or a correlation at an end of its "
                          "domain, where the statistic has no known law";
    out.larger.push_back(e);
    found.insert(inside.begin(), inside.end());
  }
  for (const law_of_effects* a : smaller)  // of one that is found in part the comparison of terms or of blocks says that it is not there
    if (std::ranges::all_of(parts, [&](const auto& p) { return p.second != a || found.contains(&p.first); })) out.smaller.push_back(a);
  return out;
}

std::map<std::string, coefficient_block> blocks_without(const std::map<std::string, coefficient_block>& blocks,
                                                        const std::set<std::string>& skip) {
  std::map<std::string, coefficient_block> out;
  for (const auto& [name, blk] : blocks)
    if (!skip.contains(name)) out.emplace(name, blk);
  return out;
}

}  // namespace

result_table information_criterion_comparison(const std::vector<named_fitted_model>& fits, std::optional<double> observations) {
  if (fits.empty()) throw model_error(model_error_code::missing_statement, {}, "there are no fits to compare");
  const texts criteria{"conditional_aic", "conditional_aic_corrected", "conditional_bic", "marginal_aic", "marginal_bic"};
  texts names, reasons;
  std::vector<numbers> values(criteria.size());
  const fitted_model_data& first = fits[0].fit.data();
  const model_parts of_first = parts_of(first);
  const fitted_model_data* with_options = &first;  // the first fit with an integral, among those that can be compared
  for (const auto& [name, fit] : fits) {
    const fitted_model_data& d = fit.data();
    need_same_rows(first, d, "the fits " + quoted(fits[0].name) + " and " + quoted(name));
    const bool plain = has_no_integral(d);
    std::string reason = different_criteria(*with_options, d);
    if (reason.empty() && (plain || d.criterion.kind != criterion_kind::penalized_likelihood)) {
      texts other = different_integrated(of_first.coefficients, parts_of(d).coefficients);
      for (std::string& part : different_free_parts(first, d)) other.push_back(std::move(part));
      if (!other.empty()) reason = "only one of the two fits integrates " + listed(other);
    }
    if (reason.empty() && has_no_integral(*with_options)) with_options = &d;
    const result_table t = fit.information_criterion_table(observations);
    // of a fit without an integral, whose own table has no marginal rows
    const double count = !plain || d.certificate.state == certificate_state::not_converged
                             ? nan
                             : detail_fit::places_without_coefficient(d) +
                                   static_cast<double>(std::ranges::count_if(d.roles, [](const auto& r) { return r.has_value(); }));
    const double price[] = {2.0, std::log(observations.value_or(d.observation_count))};
    for (std::size_t c = 0; c < criteria.size(); ++c) {
      const auto at = std::ranges::find(t.text("criterion"), criteria[c]) - t.text("criterion").begin();
      const bool known = at < std::ssize(t.text("criterion")) && (c < 3 || reason.empty());
      values[c].push_back(known ? t.numbers("value")[static_cast<std::size_t>(at)]
                          : plain && c >= 3 && reason.empty() ? 2.0 * d.criterion.value + price[c - 3] * count : nan);
    }
    names.push_back(name), reasons.push_back(std::move(reason));
  }
  std::vector<result_column> columns{{"fit", names}};
  for (std::size_t c = 0; c < criteria.size(); ++c) columns.push_back({criteria[c], std::move(values[c])});
  columns.push_back({"no_marginal_because", reasons});
  return result_table(std::move(columns));
}

result_table likelihood_ratio_test(const fitted_model& smaller, const fitted_model& larger) {
  const fitted_model_data &s = smaller.data(), &l = larger.data();
  for (const fitted_model_data* d : {&s, &l}) {
    if (d->certificate.state == certificate_state::not_converged)
      throw not_comparable(std::string("the fit of the ") + (d == &s ? "smaller" : "larger") + " model has not converged");
    if (d->criterion.kind == criterion_kind::restricted_likelihood) {
      const break_point_integration& by = *d->certificate.break_points;
      if (!(std::fabs(by.laplace_error) <= 0.1 && by.laplace_effective_share >= 0.1))
        throw not_comparable(std::string("the restricted likelihood of the ") + (d == &s ? "smaller" : "larger") +
                                 " model is known only within " + detail_names::number_text(std::fabs(by.laplace_error)),
                             "Fit both models by maximum likelihood");
    }
  }
  need_same_rows(s, l, "the two models");
  const model_content &a = s.description.content(), &b = l.description.content();
  if (a.distrib != b.distrib || a.response != b.response) throw not_comparable("the two models have different laws of the response");
  if (s.lowered.parameters != l.lowered.parameters)
    throw not_comparable("the two models have different links or parameters of the law of the response");
  const std::vector<law_of_effects> s_laws = effects_laws_of(s), l_laws = effects_laws_of(l);
  std::vector<std::pair<const law_of_effects*, const law_of_effects*>> pairs;
  std::vector<char> l_taken(l_laws.size(), 0);
  std::set<std::string> paired_s_blocks, paired_l_blocks;
  std::set<const lowered_term*> paired_s_terms, paired_l_terms;
  for (const law_of_effects& sl : s_laws) {
    for (std::size_t j = 0; j < l_laws.size(); ++j) {
      if (l_taken[j]) continue;
      const law_of_effects& ll = l_laws[j];
      if (sl.factor != ll.factor || sl.read != ll.read || !same_table_laws(*sl.block, *ll.block)) continue;
      const bool same_block = sl.term == nullptr && ll.term == nullptr && sl.name == ll.name &&
                              a.blocks.at(sl.name) == b.blocks.at(ll.name);
      if (same_block) continue;
      if (!has_hyper_equation(*sl.block) && !has_hyper_equation(*ll.block) &&
          (sl.term != nullptr) == (ll.term != nullptr))
        continue;
      l_taken[j] = 1;
      pairs.emplace_back(&sl, &ll);
      if (sl.term != nullptr) paired_s_terms.insert(sl.term);
      else paired_s_blocks.insert(sl.name);
      if (ll.term != nullptr) paired_l_terms.insert(ll.term);
      else paired_l_blocks.insert(ll.name);
      break;
    }
  }
  const std::vector<int> s_counts = coordinate_reader_counts(s), l_counts = coordinate_reader_counts(l);
  std::vector<const law_of_effects*> s_rest, l_rest;
  for (const law_of_effects& e : s_laws)
    if (std::ranges::none_of(pairs, [&](const auto& pair) { return pair.first == &e; })) s_rest.push_back(&e);
  for (const law_of_effects& e : l_laws)
    if (std::ranges::none_of(pairs, [&](const auto& pair) { return pair.second == &e; })) l_rest.push_back(&e);
  const structure_comparison structures = compare_structures(s, l, std::move(s_rest), std::move(l_rest), s_counts, l_counts);
  for (const law_of_effects* e : structures.smaller)
    if (e->term) paired_s_terms.insert(e->term);
    else paired_s_blocks.insert(e->name);
  for (const law_of_effects* e : structures.larger)
    if (e->term) paired_l_terms.insert(e->term);
    else paired_l_blocks.insert(e->name);
  if (blocks_without(a.blocks, paired_s_blocks) != blocks_without(b.blocks, paired_l_blocks) ||
      a.values != b.values || without_coefficients(a.recursions) != without_coefficients(b.recursions))
    throw not_comparable("the two models have different declared values, blocks of coefficients or recursions",
                         "Write the effects as terms of the equations, as with random_term");
  if ((s.plan.route == fit_route::break_points) != (l.plan.route == fit_route::break_points))
    throw not_comparable("only one of the two models has break-points of each subject: the two likelihoods are not computed in the same way, "
                         "and the law of the statistic is not known");
  for (const fitted_model_data* d : {&s, &l})
    if (d->criterion.kind == criterion_kind::penalized_likelihood && !has_no_integral(*d))
      throw not_comparable("a penalized likelihood has no likelihood ratio test", "Fit both models with the marginal criterion");
  if (const std::string reason = different_criteria(s, l); !reason.empty())
    throw not_comparable(reason, leaves_directions_out(s) || leaves_directions_out(l)
                                     ? "Leave out the coefficients that its certificate names, or give them a law"
                                     : "Use the same options in both");

  const model_parts of_s = parts_of(s), of_l = parts_of(l);
  const auto filter_others = [](const std::vector<const lowered_term*>& others, const std::set<std::string>& skip_blocks) {
    std::vector<const lowered_term*> out;
    for (const lowered_term* t : others)
      if (!(!t->source && t->equation.empty() && skip_blocks.contains(t->term))) out.push_back(t);
    return out;
  };
  const std::vector<const lowered_term*> s_others = filter_others(of_s.others, paired_s_blocks);
  const std::vector<const lowered_term*> l_others = filter_others(of_l.others, paired_l_blocks);
  std::string unknown = compare_recursion_terms(a, b);
  for (const lowered_term* t : s_others)
    if (std::ranges::none_of(l_others, [&](const lowered_term* o) { return same_term(*t, *o); }))
      throw not_comparable("the smaller model has " + term_text(*t) + ", which the larger one does not have in the same form");
  for (const lowered_term* t : l_others)
    if (std::ranges::none_of(s_others, [&](const lowered_term* o) { return same_term(*t, *o); })) {
      unknown = "the law of the statistic is not known for " + term_text(*t) + ", which only the larger model has";
    }
  const auto strip_paired_block_terms = [](term_list list, const std::set<std::string>& skip_blocks) {
    std::erase_if(list, [&](const auto& entry) {
      const auto* bc = std::get_if<block_coordinate_content>(&entry.second.content);
      return bc != nullptr && skip_blocks.contains(bc->block);
    });
    return list;
  };
  const term_list placed_in_s = strip_paired_block_terms(terms_without_coefficients(a), paired_s_blocks);
  term_list added_terms = strip_paired_block_terms(terms_without_coefficients(b), paired_l_blocks);
  for (const auto& t : placed_in_s) {
    const auto at = std::ranges::find(added_terms, t);
    if (at == added_terms.end())
      throw not_comparable("the smaller model has " + quoted(term_identifier(t.second)) + " in the equation of " + quoted(t.first) +
                           ", which the larger one does not have in the same form");
    added_terms.erase(at);
  }
  for (const auto& [equation, t] : added_terms) {
    const std::string text = quoted(term_identifier(t)) + " in the equation of " + quoted(equation) + ", which only the larger model has";
    if (std::holds_alternative<offset_content>(t.content)) throw not_comparable("the models differ by the offset " + text);
    unknown = "the law of the statistic is not known for " + text;
  }
  texts other = different_integrated(of_s.coefficients, of_l.coefficients);
  for (std::string& part : different_free_parts(s, l)) other.push_back(std::move(part));
  if (!other.empty())
    throw not_comparable("the fits are by restricted likelihood, which compares only models with the same integrated coefficients without a law, "
                         "and only one of the two integrates " + listed(other),
                         "Compare them by maximum likelihood: give every coefficient without a law, and every smooth, the role `on_criterion` in both "
                         "models");

  const added_places places = compare_places(s.lowered.break_points, l.lowered.break_points);
  if (unknown.empty()) unknown = places.unknown;
  int added = places.count;
  for (const auto& [key, c] : of_l.coefficients) {
    const auto at = of_s.coefficients.find(key);
    const bool in_smaller = at != of_s.coefficients.end() && at->second.role;
    if (c.role) {
      added += !in_smaller;
    } else if (in_smaller || c.value != (at != of_s.coefficients.end() ? at->second.value : 0.0)) {
      throw not_comparable("the larger model holds the coefficient " + c.text + " at a value that the smaller one does not have");
    }
  }
  for (const auto& [key, c] : of_s.coefficients)
    if (!of_l.coefficients.contains(key) && (c.role || c.value != 0.0))
      throw not_comparable("the smaller model has the coefficient " + c.text + ", which the larger one does not have");
  const auto filter_effects = [](const std::vector<effects_term>& eff, const std::set<const lowered_term*>& skip) {
    std::vector<effects_term> out;
    for (const effects_term& e : eff)
      if (!skip.contains(e.term)) out.push_back(e);
    return out;
  };
  const added_effects effects = compare_effects(filter_effects(of_s.effects, paired_s_terms),
                                                filter_effects(of_l.effects, paired_l_terms), structures.added);
  if (unknown.empty()) unknown = effects.unknown;
  int pair_degrees = 0;
  for (const auto& [sl, ll] : pairs) {
    const pair_comparison cmp = compare_law_pair(s, l, *sl, *ll, s_counts, l_counts);
    pair_degrees += cmp.degrees;
    if (unknown.empty()) unknown = cmp.unknown;
  }
  if (s.selection || l.selection) unknown = "a value of a model was chosen among candidates";

  // a search ends within its tolerance of the minimum, and a variance that goes to zero gets there only in the limit
  const double statistic = 2.0 * ((s.criterion.value - s.criterion.free_part_constant) -
                                  (l.criterion.value - l.criterion.free_part_constant));
  const double rounding = 1e-4 * std::max(1.0, 1e-3 * std::fabs(l.criterion.value));
  // by weighted points each log-likelihood has a numerical error, of which three standard errors are allowed
  const auto error_of = [](const fitted_model_data& d) {
    const double e = d.certificate.break_points ? d.certificate.break_points->log_likelihood_error : 0.0;
    return std::isfinite(e) ? e : 0.0;
  };
  if (statistic < -rounding - 6.0 * std::hypot(error_of(s), error_of(l)))
    throw not_comparable("the larger model has a worse criterion than the smaller one, by " +
                             detail_names::number_text(-0.5 * statistic) + ": the search of one of them has missed its minimum, or they are not nested",
                         "Fit the larger model again from other starting values");
  const int degrees = added + pair_degrees + effects.covariances;
  if (unknown.empty() && degrees + effects.variances == 0) unknown = "the two models estimate the same numbers";
  std::string reference;
  double p = nan;
  if (unknown.empty()) {
    const double v = statistic <= rounding ? 0.0 : statistic;
    if (effects.variances == 0) {
      reference = chi_squared_name(degrees), p = chi_squared_tail(degrees, v);
    } else {
      reference = "0.5 " + chi_squared_name(degrees) + " + 0.5 " + chi_squared_name(degrees + 1);
      p = 0.5 * (chi_squared_tail(degrees, v) + chi_squared_tail(degrees + 1, v));
    }
  }
  const bool restricted = std::ranges::any_of(of_l.coefficients, [&](const auto& c) {
    return (l.criterion.kind == criterion_kind::laplace_marginal || l.criterion.kind == criterion_kind::restricted_likelihood) &&
           c.second.role == integrated;
  });
  const auto hyperparameters = static_cast<double>(l.penalties.coordinates.size()) - static_cast<double>(s.penalties.coordinates.size());
  return result_table({{"estimation", texts{restricted ? "reml" : "ml"}},
                       {"statistic", numbers{statistic}},
                       {"added_coefficients", numbers{static_cast<double>(added)}},
                       {"added_hyperparameters", numbers{hyperparameters}},
                       {"reference", texts{reference}},
                       {"p_value", numbers{p}},
                       {"no_p_value_because", texts{unknown}}});
}

}  // namespace laplace::model
