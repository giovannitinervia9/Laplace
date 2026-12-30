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
  if (has_no_integral(a) || has_no_integral(b)) return {};  // the options are of the integral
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
  return out;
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

added_effects compare_effects(const std::vector<effects_term>& smaller, std::vector<effects_term> larger) {
  added_effects out;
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
  if (a.blocks != b.blocks || a.values != b.values || a.recursions != b.recursions)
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
  std::string unknown;
  for (const lowered_term* t : of_s.others)
    if (std::ranges::none_of(of_l.others, [&](const lowered_term* o) { return same_term(*t, *o); }))
      throw not_comparable("the smaller model has " + term_text(*t) + ", which the larger one does not have in the same form");
  for (const lowered_term* t : of_l.others)
    if (std::ranges::none_of(of_s.others, [&](const lowered_term* o) { return same_term(*t, *o); })) {
      unknown = "the law of the statistic is not known for " + term_text(*t) + ", which only the larger model has";
    }
  const term_list placed_in_s = terms_without_coefficients(a);
  term_list added_terms = terms_without_coefficients(b);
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
  const added_effects effects = compare_effects(of_s.effects, of_l.effects);
  if (unknown.empty()) unknown = effects.unknown;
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
  const int degrees = added + effects.covariances;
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
