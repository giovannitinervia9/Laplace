// check(), the choice among candidate values: whether the rule that the options name can judge the fits of the model.
#include "name_list.hpp"
#include "plan_checks.hpp"

#include <algorithm>

namespace laplace::model::detail_plan {

using detail_names::listed_names;
using detail_names::quoted;
using code = model_error_code;

void plan_check::check_selection() {
  const check_place at{"option `selection`"};
  std::vector<const planned_hyperparameter*> chosen;  // the shared ones once
  for (const planned_hyperparameter& h : plan_.hyperparameters)
    if (h.state == hyper_state::candidates &&
        std::ranges::none_of(chosen, [&](const auto* c) { return !h.shared_name.empty() && c->shared_name == h.shared_name; }))
      chosen.push_back(&h);
  if (!options_.selection) {
    if (!chosen.empty())
      refuse(code::missing_statement, at,
             quoted(chosen.front()->name) + " of " + quoted(chosen.front()->term) +
                 " has candidate values, and no rule chooses among them",
             "Set it to `marginal_criterion_rule()`, `cross_validation()` or `information_criterion()`");
    return;
  }
  if (chosen.empty()) return refuse(code::not_applicable, at, "no hyperparameter has candidate values", "Leave it out");

  const selection_rule& rule = *options_.selection;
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
      refuse(code::unsupported_combination, at,
             options_.method ? "the options ask for the penalized likelihood, which has no marginal criterion"
                             : "nothing else is on the marginal criterion, which is not computed for the candidates alone in "
                               "this version",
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
  if (found_.size() == before)
    refuse(code::unsupported_combination, at, "the choice among candidate values is not in this version",
           "Hold every hyperparameter at one value");
}

}  // namespace laplace::model::detail_plan
