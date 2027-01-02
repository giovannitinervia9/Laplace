// check(), first part: the order of the decisions, the compiled form of the law, and the parts of a model that nothing has
// shown to work together.
#include <laplace/model/break_point_laws.hpp>
#include <laplace/model/compiled_forms.hpp>
#include <laplace/model/model_plan.hpp>

#include "hyper_equation.hpp"
#include "name_list.hpp"
#include "plan_checks.hpp"
#include "shared_rules.hpp"

#include <algorithm>
#include <cmath>

namespace laplace::model {

namespace {

std::string break_point_unit(const std::string& law) { return law + "-breakpoint"; }

}  // namespace

model_plan check(const model_description& model, const data_table& data, const fit_options& options) {
  model_plan plan = detail_plan::plan_without_units(model, data, options);
  if (plan.route == fit_route::break_points && !find_break_point_solver(plan.law.law)) {
    std::string text = "no compiled unit fits break-points with the law `" + plan.law.law + "`";
    const std::vector<std::string> laws = break_point_laws();
    if (!laws.empty()) {
      text += "; the laws that have one are ";
      for (std::size_t i = 0; i < laws.size(); ++i) text += (i ? ", " : "") + detail_names::quoted(laws[i]);
    }
    throw model_validation_error({model_error(
        model_error_code::not_compiled,
        {.unit = break_point_unit(plan.law.law), .missing_parts = {"break_points"}}, std::move(text))});
  }
  return plan;
}

std::vector<std::string> units_to_compile(const model_description& model) {
  const fit_options options;
  return detail_plan::plan_check(model.content(), nullptr, options).units();
}

namespace detail_plan {

model_plan plan_without_units(const model_description& model, const data_table& data, const fit_options& options) {
  return plan_check(model.content(), &data, options).make();
}

using detail_names::number_text;
using detail_names::quoted;
using code = model_error_code;

model_plan plan_check::make() {
  if (options_.selection && !options_.selection->by.empty())
    use_factor(options_.selection->by, {"option `selection`"});  // read like a column of the model: missing values count
  plan_.rows = run();  // throws what validate() throws
  kept_ = plan_.rows;  // run() gave it away, and numbers of rows are read again below
  if (missing_ == missing_rule::keep_observed)
    if (const std::int64_t dropped = data_->rows() - static_cast<std::int64_t>(plan_.rows.size()); dropped > 0)
      remark("rows_dropped", std::to_string(dropped) +
                                 (dropped == 1 ? " row has no observed component and is dropped."
                                               : " rows have no observed component and are dropped."));
  if (goes_on_without_response())
    if (const auto without = std::ranges::count_if(plan_.rows, [&](std::int64_t row) { return lacks_response(row); });
        without > 0)
      remark("rows_without_response",
             std::to_string(without) +
                 (without == 1 ? " row has no response and is kept" : " rows have no response and are kept") +
                 (with_recursion_ ? ", with a score of 0: this is a convention, not the exact likelihood."
                                  : ": the likelihood is that of the responses observed."));
  find_parts();
  find_rows();
  choose_step();
  count();
  assign_roles();
  choose_likelihood();
  choose_route();
  check_kinks();
  refuse_combinations();
  check_memory();
  choose_options();
  choose_form();  // after the options, which say whether the cubic correction is wanted
  choose_starts();
  remark_unequal_steps();
  if (!found_.empty()) throw model_validation_error(std::move(found_));
  return std::move(plan_);
}

std::vector<std::string> plan_check::units() {
  run();  // throws what validate() throws without data
  find_parts();
  find_rows();
  choose_step();
  refuse_combinations();
  choose_form();
  std::vector<std::string> names;
  std::erase_if(found_, [&](const model_error& e) {
    if (!e.place().unit.empty()) names.push_back(e.place().unit);
    return !e.place().unit.empty();
  });
  if (!found_.empty()) throw model_validation_error(std::move(found_));
  if (by_subject_ && !find_break_point_solver(m_.distrib->name)) names.push_back(break_point_unit(m_.distrib->name));
  return names;
}

bool plan_check::has_component(component_kind kind) const {
  return m_.distrib->components && m_.distrib->components->kind == kind;
}

std::vector<plan_check::placed> plan_check::placed_terms(const term_sum& sum, const std::string& equation) const {
  return detail_shared::placed_terms(m_, sum, equation);
}

bool plan_check::is_constant(const term_sum& sum) const {
  const std::vector<const model_term*> terms = expanded(sum);
  return terms.size() == 1 && std::holds_alternative<intercept_content>(terms.front()->content);
}

std::map<std::string, recursion_level> plan_check::levels_of(const score_driven_content& c, const std::string& parameter) {
  recursion_level level;
  level.coefficients = c.coefficients;
  level.start = c.options.start;
  for (int l = 1; l <= c.options.score_lags.value_or(1); ++l) level.score_of[parameter].push_back(l);
  for (int l = 1; l <= c.options.state_lags.value_or(1); ++l) level.level_of[parameter].push_back(l);
  return {{parameter, std::move(level)}};
}

void plan_check::find_parts() {
  detail_validate::for_each_sum(m_, [&](const term_sum& sum) {
    for (const model_term& t : sum.terms) {
      formulas_ += std::holds_alternative<formula_content>(t.content) || std::holds_alternative<curve_content>(t.content);
      value_smooths_ += std::holds_alternative<smooth_of_content>(t.content);
    }
  });
  recursion_ = with_recursion_;
  by_subject_ = with_break_point_ && detail_shared::breaks_by_subject(m_);
  chain_ = has_component(component_kind::hidden_states);
  classes_ = has_component(component_kind::latent_classes);
  vector_ = entry_->vector;
  weights_ = !m_.weights.empty();
  const response_description& r = *m_.response;
  transform_ = detail_shared::transform_name(r.kind);
  windowed_ = r.kind == response_kind::interval || r.kind == response_kind::right_censored ||
              r.kind == response_kind::left_censored || !r.entry_column.empty() || !r.exit_column.empty();
}

// ---------------------------------------------------------------- the law

// Without data the penalties with kinks are not known, and nothing changes: the cubic correction that the user does not ask for
// gives way to what is compiled.
void plan_check::choose_form() {
  planned_law& law = plan_.law;
  law.law = m_.distrib->name;
  law.windowed = windowed_;
  law.needed = {.rows = true,
                .smooth_of_value = value_smooths_ > 0,
                .response_through_node = transform_ != nullptr,
                .score_recursion = recursion_,
                .hidden_states = chain_ ? component_count() : 0,
                .latent_classes = classes_ ? component_count() : 0,
                .vector_response = vector_,
                .third_cumulant = !kinks_.empty() && plan_.route == fit_route::marginal_criterion &&
                                  plan_.options.kink_correction != kink_correction_kind::none};
  attempt({"response"}, [&] {
    const auto find = [&] {
      return find_compiled_form(*m_.distrib, {.capabilities = law.needed, .windowed = law.windowed});
    };
    std::optional<compiled_form_choice> found;
    if (law.needed.third_cumulant && !options_.kink_correction) {
      try {
        found = find();
      } catch (const model_error& e) {
        if (e.code() != code::not_compiled) throw;
        law.needed.third_cumulant = false;  // the library's own choice gives way to what is compiled
      }
    }
    if (!found) {
      found = find();
      if (!kinks_.empty() && !law.needed.third_cumulant && !plan_.options.kink_correction) {
        plan_.options.kink_correction = kink_correction_kind::none;
        remark("no_cubic_correction", "The criterion has no cubic correction for the penalty with kinks: the law " +
                                          quoted(law.law) + " is not compiled for it.");
      }
    }
    const compiled_form_choice& choice = *found;
    law.form = form_text(choice.form.form);
    law.cost = choice.cost;
    law.held_by_offset = choice.held_by_offset;
    // a scalar law without an expected information of its own has it by sums or integrals; a vector law does not. The engine has
    // none for a response through a node; choose_options() refuses the options that ask for it
    law.expected_information = !transform_ && !choice.form.form.windowed && (!entry_->vector || entry_->has_expected_info);
    if (!law.expected_information && !transform_ &&
        (options_.determinant_information == information_kind::expected || options_.inner_curvature == curvature_kind::expected))
      refuse(code::unsupported_combination, {},
             "the expected information is asked for, and " + quoted(law.law) + " in the form " + quoted(law.form) + " has none",
             "Leave the option out");
    if (!form_serves(choice.form.form, described_form(*m_.distrib, windowed_)))
      remark("form_replaced", "The law " + quoted(law.law) + " is fitted in the form " + quoted(law.form) + ": " + law.cost +
                                  ".");
  });
}

// ---------------------------------------------------------------- what does not go together

void plan_check::refuse_combinations() {
  // without data nothing has read the laws of the coefficients
  const bool with_kinks = data_ ? !kinks_.empty() : with_kinks_;
  const bool with_equations = data_ ? equations_ : std::ranges::any_of(m_.blocks, [](const auto& b) {
    return std::ranges::any_of(b.second.hyper, [](const auto& h) { return detail_hyper::is_equation(h.second); });
  });
  if (transform_) attempt({}, [&] { detail_shared::check_transform(*m_.response, *m_.distrib); });
  detail_shared::check_break_points(m_, data_, kept_, least_values(), [&](const model_error& e) {
    refuse(e.code(), {}, e.sentence(), e.remedy(), e.place());
  });
  const auto not_verified = [&](bool together, const std::string& first, const std::string& second) {
    if (together)
      refuse(code::unsupported_combination, {}, first + " and " + second + " in one model: not verified in this version");
  };
  const std::string chain = "hidden states", classes = "latent classes",
                    transform = transform_ ? std::string("a ") + transform_ + " response" : std::string(),
                    formula = "a formula or curve", weights = "weights of the rows", kinks = "a penalty with kinks";
  not_verified(chain_ && formulas_ > 0, formula, chain);
  not_verified(classes_ && formulas_ > 0, formula, classes);
  not_verified(classes_ && weights_, weights, classes);
  not_verified(transform_ && weights_, weights, transform);
  not_verified(chain_ && with_kinks, kinks, chain);
  not_verified(classes_ && with_kinks, kinks, classes);
  not_verified(with_equations && (recursion_ || chain_ || classes_ || vector_), "an equation of a hyperparameter",
               recursion_ ? "a score-driven recursion" : chain_ ? chain : classes_ ? classes : "the law of a vector");
  not_verified(with_equations && with_break_point_, "an equation of a hyperparameter", "a break-point term");
  not_verified(recursion_ && windowed_, "a censored response, or one with limits by row,", "a score-driven recursion");

  // two groupings are crossed unless each level of one lies in one level of the other
  const auto inside = [&](const std::string& fine, const std::string& coarse) {
    std::map<double, double> level_of;
    const std::vector<double> &a = numbers(fine), &b = numbers(coarse);
    return std::ranges::all_of(kept_, [&](std::int64_t row) {
      const auto i = static_cast<std::size_t>(row);
      return level_of.try_emplace(a[i], b[i]).first->second == b[i];
    });
  };
  std::string crossed;
  if (chain_ || transform_)
    for (auto a = groupings_.begin(); a != groupings_.end(); ++a)
      for (auto b = std::next(a); b != groupings_.end(); ++b)
        if (crossed.empty() && !inside(*a, *b) && !inside(*b, *a))
          crossed = "effects of the crossed groupings " + quoted(*a) + " and " + quoted(*b);
  not_verified(!crossed.empty(), crossed, chain_ ? chain : transform);

  std::map<std::string, std::set<std::string>> equations;  // of each block without a grouping
  const std::function<void(const term_sum&, const std::string&)> walk = [&](const term_sum& sum, const std::string& where) {
    for (const placed& t : placed_terms(sum, where)) {
      if (const auto* c = std::get_if<block_coordinate_content>(&t.term->content); c && m_.blocks.at(c->block).by.empty())
        equations[c->block].insert(where);
      for_each_inner_sum(*t.term, [&](const term_sum& inner) { walk(inner, where); });
    }
  };
  for (const law_row& row : rows_)
    if (row.terms()) walk(*row.terms(), row.name);
  for (const auto& [name, b] : m_.blocks) {
    const check_place at{"block " + quoted(name)};
    const bool flat = detail_shared::is_flat(b);
    if (!flat && equations[name].size() > 1)
      refuse(code::unsupported_combination, at,
             "it has no grouping and is in the equations of " + std::to_string(equations[name].size()) +
                 " parameters: not verified in this version");
    if (flat && with_recursion_)
      refuse(code::unsupported_combination, at, "a flat law beside a score-driven recursion: not verified in this version");
    if (data_ && b.across_levels && plan_.route == fit_route::marginal_criterion)
      refuse(code::unsupported_combination, at,
             "effects that depend on each other across the levels are not verified on the marginal criterion in this version",
             "Hold every hyperparameter and use `method = penalized_likelihood`");
    if (b.across_levels && by_subject_)
      refuse(code::unsupported_combination, at, "its law ties the subjects, and with a break-point term they are independent in this version",
             "Give it a law whose levels are independent");
  }

  if (!vector_) return;
  if (value_smooths_ > 1)
    refuse(code::unsupported_combination, {},
           "the law of a vector takes one smooth of a value in this version, and the model has " +
               std::to_string(value_smooths_));
  if (!entry_->takes_missing_components || (m_.distrib->structure && m_.distrib->structure->name == "unstructured")) return;
  for (const std::int64_t row : kept_)
    for (const std::string& column : m_.response->columns)
      if (std::isnan(numbers(column)[static_cast<std::size_t>(row)]))
        return refuse(code::unsupported_combination, {"response"},
                      "row " + std::to_string(row + 1) + " has a missing value in " + quoted(column) + ", and " +
                          quoted(m_.distrib->name) + " takes one only with the structure `unstructured`",
                      "Use that structure, or drop the incomplete rows from the data", {.column = column, .row = row + 1});
}

// A recursion or a chain takes the rows of a series as neighbours. Rows left out before the call cannot be seen, but they
// leave unequal steps between whole times.
void plan_check::remark_unequal_steps() {
  for (const auto& [order, series] : orders_) {
    const std::vector<double>& time = numbers(order);
    std::map<double, std::vector<double>> times_of;  // by series
    for (const std::int64_t row : plan_.rows)
      times_of[series.empty() ? 0.0 : numbers(series)[static_cast<std::size_t>(row)]].push_back(
          time[static_cast<std::size_t>(row)]);
    int unequal = 0;
    bool whole = true;
    std::string first;
    for (auto& [code, t] : times_of) {
      whole = whole && std::ranges::all_of(t, [](double v) { return v == std::floor(v); });
      std::ranges::sort(t);
      std::vector<double> step;
      for (std::size_t k = 1; k < t.size(); ++k) step.push_back(t[k] - t[k - 1]);
      if (step.empty()) continue;
      const double least = std::ranges::min(step);
      const auto longer = std::ranges::find_if(step, [&](double v) { return v > least; });
      if (longer == step.end() || ++unequal > 1) continue;
      const auto k = static_cast<std::size_t>(longer - step.begin());
      first = (series.empty() ? "" : quoted(data_->labels(series)[static_cast<std::size_t>(code)]) + " ") + "from " +
              number_text(t[k]) + " to " + number_text(t[k + 1]);
    }
    if (!whole || unequal == 0) continue;
    remark("unequal_steps", (series.empty() ? "The steps of " + quoted(order) + " are unequal"
                                            : std::to_string(unequal) + " series ordered by " + quoted(order) +
                                                  (unequal == 1 ? " has" : " have") + " unequal steps") +
                                ", first " + first + ": rows are taken as neighbours in their order, whatever the time between them.");
  }
}

}  // namespace detail_plan
}  // namespace laplace::model
