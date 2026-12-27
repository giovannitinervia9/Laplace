// check(), the choice among candidate values: whether the rule that the options name can judge the fits of the model.
#include "name_list.hpp"
#include "plan_checks.hpp"

#include <algorithm>

namespace laplace::model::detail_plan {

using detail_names::listed_names;
using detail_names::quoted;
using code = model_error_code;

namespace {

std::string rule_text(const selection_rule& r) {
  return r.kind == selection_kind::marginal_criterion ? "`marginal_criterion_rule()`"
         : r.kind == selection_kind::cross_validation ? "`cross_validation()` in " + std::to_string(r.folds) + " parts"
                                                      : "`information_criterion(\"" + r.criterion + "\")`";
}

}  // namespace

// The rule when the options name none: BIC for a law with kinks, the marginal criterion for the others, and cross-validation
// where the model has a law whose degrees of freedom are not computed.
selection_rule plan_check::default_rule(const std::vector<const planned_hyperparameter*>& chosen) const {
  bool kinks = false;
  for (const kinked& k : kinks_) {
    if (k.kind == kink_kind::radial || k.kind == kink_kind::cusp)
      return cross_validation({.folds = static_cast<int>(std::min<std::size_t>(10, plan_.rows.size()))});
    kinks = kinks || std::ranges::any_of(chosen, [&](const planned_hyperparameter* h) {
      return h->equation == k.at.parameter && h->term == k.at.term;
    });
  }
  return kinks ? information_criterion("conditional_bic") : marginal_criterion_rule();
}

std::vector<const planned_hyperparameter*> plan_check::with_candidates() const {
  std::vector<const planned_hyperparameter*> chosen;
  for (const planned_hyperparameter& h : plan_.hyperparameters)
    if (h.state == hyper_state::candidates &&
        std::ranges::none_of(chosen, [&](const auto* c) { return !h.shared_name.empty() && c->shared_name == h.shared_name; }))
      chosen.push_back(&h);
  return chosen;
}

bool plan_check::compares_by_criterion() const {
  const std::vector<const planned_hyperparameter*> chosen = with_candidates();
  return !chosen.empty() && options_.selection.value_or(default_rule(chosen)).kind == selection_kind::marginal_criterion;
}

void plan_check::check_selection() {
  const check_place at{"option `selection`"};
  const std::vector<const planned_hyperparameter*> chosen = with_candidates();
  if (chosen.empty()) {
    if (options_.selection) refuse(code::not_applicable, at, "no hyperparameter has candidate values", "Leave it out");
    return;
  }
  if (plan_.route == fit_route::break_points)
    return refuse(code::unsupported_combination, {}, "a hyperparameter has candidate values, and with a break-point term no "
                  "choice among them is made in this version", "Give it one value, or let the fit estimate it");
  const selection_rule rule = options_.selection.value_or(default_rule(chosen));
  plan_.options.selection = rule;
  if (!options_.selection)
    plan_.remarks.push_back("The options name no rule for the candidate values, and the default is " + rule_text(rule) + ".");
  const std::size_t before = found_.size();
  const bool marginal = plan_.route == fit_route::marginal_criterion;
  if (rule.kind == selection_kind::marginal_criterion) {
    // on the marginal route check_kinks() has refused these laws
    bool off = false;
    for (const kinked& k : kinks_)
      if (const std::string why = off_criterion(k.kind); !why.empty()) {
        off = true;
        if (!marginal)
          refuse(code::unsupported_combination, at,
                 "the law " + quoted(k.law) + " of " + quoted(k.at.term) + " is not on the marginal criterion: " + why,
                 "Use `cross_validation()`");
      }
    if (off) return;
    if (!marginal)
      refuse(code::unsupported_combination, at, "the options ask for the penalized likelihood, which has no marginal criterion",
             "Use `cross_validation()` or `information_criterion()`");
  } else if (rule.kind == selection_kind::information_criterion) {
    static const std::vector<std::string> names = {"conditional_aic", "conditional_bic"};
    if (rule.criterion == "marginal_aic" || rule.criterion == "marginal_bic")
      refuse(code::not_applicable, at,
             quoted(rule.criterion) + " counts the same parameters for every candidate, and orders them as the marginal "
                                      "criterion does",
             "Use `marginal_criterion_rule()`");
    else if (std::ranges::find(names, rule.criterion) == names.end())
      refuse(code::unknown_name, at,
             "there is no information criterion " + quoted(rule.criterion) + "; the criteria are " +
                 listed_names(names, rule.criterion));
    for (const kinked& k : kinks_)
      if (k.kind == kink_kind::radial || k.kind == kink_kind::cusp)
        refuse(code::unsupported_combination, at,
               "the degrees of freedom of the law " + quoted(k.law) + " of " + quoted(k.at.term) +
                   " are not computed in this version: " + off_criterion(k.kind),
               "Use `cross_validation()`");
  } else {
    // the fit without a part gives its rows the weight 0
    const std::string with = recursion_ ? "a score-driven recursion" : chain_ ? "hidden states" : classes_ ? "latent classes"
                             : box_cox_ ? "a Box-Cox response" : "";
    if (!with.empty())
      refuse(code::unsupported_combination, at,
             "cross-validation leaves rows out by their weights, which this version does not take with " + with);
    const bool levels = !rule.by.empty();
    const std::int64_t units = levels ? levels_used(rule.by) : static_cast<std::int64_t>(plan_.rows.size());
    if (rule.folds < 2)
      refuse(code::invalid_number, at, "cross-validation needs at least 2 parts of the data");
    else if (rule.folds > units)
      refuse(code::invalid_number, at,
             "cross-validation in " + std::to_string(rule.folds) + " parts needs as many " +
                 (levels ? "levels of " + quoted(rule.by) : "rows") + ", and there " + (units == 1 ? "is " : "are ") +
                 std::to_string(units));
    if (rule.one_standard_error && chosen.size() > 1)
      refuse(code::not_applicable, at,
             "`one_standard_error` takes the strongest of the values close to the best, and with " +
                 std::to_string(chosen.size()) + " hyperparameters among candidates none is the strongest",
             "Leave it out, or give candidates to one hyperparameter");
  }
  if (rule.kind == selection_kind::information_criterion && found_.size() == before)
    refuse(code::unsupported_combination, at,
           (options_.selection ? "the choice by an information criterion"
                               : "the default rule, " + rule_text(rule) + ",") +
               " is not in this version",
           "Use `marginal_criterion_rule()` or `cross_validation()`");

  plan_.candidate_count = 1;
  for (const planned_hyperparameter* h : chosen)
    if ((plan_.candidate_count *= h->candidates) > 1'000'000)
      return refuse(code::capacity_exceeded, at,
                    "every combination of the candidates of " + std::to_string(chosen.size()) +
                        " hyperparameters is fitted, and there are more than a million",
                    "Give fewer candidates, or the same name to hyperparameters that can be one, with `shared()`");
  // at every candidate, without each part of the data, at the value chosen, and without the block of a grid from the data
  const bool parts = rule.kind == selection_kind::cross_validation;
  plan_.fit_count = plan_.candidate_count * (parts ? 1 + rule.folds : 1) + 1 + data_grid_;
  if (plan_.fit_count > 1000)
    plan_.remarks.push_back("The choice among " + std::to_string(plan_.candidate_count) + " candidates takes " +
                            std::to_string(plan_.fit_count) + " fits.");
  if (parts && rule.by.empty() && !in_level_.empty())
    plan_.remarks.push_back("The model has effects by group, and the parts of the cross-validation divide the rows of a group: "
                            "weak penalties look better than they are for a new group. The option `by` keeps a "
                            "group together.");
}

}  // namespace laplace::model::detail_plan
