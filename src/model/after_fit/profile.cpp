// profile(): the criterion of a fit minimized over its other numbers, along one of them. Without a marginal criterion the
// function is the penalized likelihood, and its numbers are the coefficients.
//
// With V_p(t) that minimum and V its value at the estimate, the signed root r(t) = +-sqrt(2 (V_p(t) - V)) is close to a
// straight line. The ends of the interval solve |r| = z by Newton's method, with dr/dt = V_p'(t) / r and V_p'(t) the
// derivative of the criterion in t at the minimum, inside a bracket.
#include "coefficient_restricted_fit.hpp"
#include "common_place_walk.hpp"
#include "common_places.hpp"
#include "criterion_profile.hpp"

#include "../lower_plain.hpp"
#include "../break_point_values.hpp"
#include "../name_list.hpp"

#include <laplace/model/link_value.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace laplace::model {

namespace {

void make_criterion(const fitted_model_data& d, detail_fit::opened_criterion& out) {
  if (d.criterion.kind != criterion_kind::laplace_marginal) return;
  optimizers::newton_optimizer<> inner;
  inner.stop_rule.tolerance = d.certificate.coefficient_search.tolerance;
  const int points = d.plan.options.integral_points;
  std::optional<lowered_point_integral> by_points;
  if (points > 0) by_points = lower_point_integral(out.setup.penalties);
  out.criterion = std::make_unique<engine::law_criterion>(
      out.setup.model, by_points ? by_points->terms : make_lowered_penalty_terms(out.setup.penalties, 0),
      by_points ? by_points->hyperparameters : lowered_outer_hyperparameters(out.setup.penalties), out.setup.on_criterion,
      out.setup.fixed, d.x, inner);
  detail_fit::set_criterion_options(*out.criterion, d.plan.options);
  if (!out.setup.counted.empty()) out.criterion->count_held_coordinates(out.setup.counted);
  if (by_points) out.criterion->integrate_by_points(by_points->effects, points);
}

}  // namespace

namespace detail_fit {

using code = model_error_code;
using detail_names::quoted;

int constant_coordinate(const fitted_model_data& d, const std::string& parameter) {
  for (const int j : d.on_criterion)
    if (d.lowered.coordinates[static_cast<std::size_t>(j)].equation == parameter) return j;
  int found = -1;
  for (std::size_t j = 0; j < d.x.size(); ++j) {
    if (d.lowered.coordinates[j].equation != parameter) continue;
    if (found >= 0) return -1;
    found = static_cast<int>(j);
  }
  return found;
}

moved_number find_number(const fitted_model_data& d, const fitted_quantity& p, bool integrated_too) {
  const model_error_place place{.parameter = p.equation, .term = p.term};
  const auto refuse = [&](const std::string& sentence, const std::string& remedy = {}) {
    throw model_error(code::not_applicable, place, sentence, remedy);
  };
  const std::size_t hypers = d.penalties.coordinates.size();
  const auto of_coefficient = [&](std::size_t j) {
    refuse_centered_penalized(d, j, place);
    if (std::ranges::any_of(d.centred, [&](const centred_intercept& c) { return c.coordinate == static_cast<int>(j); }))
      refuse((p.name.empty() || p.name == "intercept" ? "the constant" : "the coefficient " + quoted(p.name)) + " of " +
             quoted(p.equation) + " is shown with the means of the smooths beside it, and is no single number of the criterion");
    return hypers + static_cast<std::size_t>(std::ranges::find(d.on_criterion, static_cast<int>(j)) - d.on_criterion.begin());
  };

  if (p.term.empty() && p.name.empty()) {
    const auto& names = d.constants.text("parameter");
    const auto row = std::ranges::find(names, p.equation);
    if (row == names.end())
      throw model_error(code::unknown_name, place, "the fit has no constant parameter " + quoted(p.equation) + "; it has " +
                                                       detail_names::listed_names(names, p.equation));
    if (d.constants.text("state")[static_cast<std::size_t>(row - names.begin())] == "held")
      refuse("the parameter " + quoted(p.equation) + " is held at a value");
    int j = constant_coordinate(d, p.equation);
    // of two components or states the share without a coefficient is 1 less the other, whose name has the other last index
    const bool mirrored = j < 0 && d.lowered.law.components && d.lowered.law.components->count == 2 && p.equation.ends_with(']');
    if (mirrored) {
      std::string other = p.equation;
      char& last = other[other.size() - 2];
      last = last == '1' ? '2' : '1';
      j = constant_coordinate(d, other);
    }
    const auto several = [&] { refuse("the parameter " + quoted(p.equation) + " depends on several coefficients"); };
    if (j < 0) several();
    if (integrated_too || d.roles[static_cast<std::size_t>(j)] == on_criterion) {
      const lowered_coordinate& c = d.lowered.coordinates[static_cast<std::size_t>(j)];
      const lowered_parameter& of = d.lowered.parameters[static_cast<std::size_t>(c.parameters.front())];
      const bool share = of.link.name == "alr";
      if (mirrored && !share) several();
      // of two components or states one is a function of one coefficient
      if (share && (!d.lowered.law.components || d.lowered.law.components->count > 2 || of.name.starts_with("mass_at_")))
        refuse("the probability " + quoted(p.equation) + " depends on several coefficients",
               "Ask for its Wald interval, or for the interval of a coefficient");
      moved_number out{.natural = [link = of.link](double free) { return link_value(link, free).value; }};
      if (share) {
        out.negated = c.negated != mirrored;  // a move between states is stored as minus its coefficient
        out.natural = [sign = out.negated ? -1.0 : 1.0](double free) { return link_value(logit_map(), sign * free).value; };
      }
      if (d.roles[static_cast<std::size_t>(j)] == on_criterion) out.index = of_coefficient(static_cast<std::size_t>(j));
      else out.coordinate = j;
      return out;
    }
    refuse("the parameter " + quoted(p.equation) + " was integrated out, and is not on the criterion",
           "Fit again with the role `on_criterion` for its constant");
  }

  std::vector<std::string> names;
  for (const penalized_block& b : d.penalties.blocks) {
    if (b.equation != p.equation || b.term != p.term) continue;
    for (std::size_t k = 0; k < b.sources.size(); ++k) {
      const hyperparameter_source& src = b.sources[k];
      if (!src.equation.empty()) {
        for (const equation_column& col : src.equation) {
          if (col.label.empty()) continue;
          names.push_back(equation_label(b, k, col));
          if (names.back() != p.name) continue;
          if (col.coordinate < 0) refuse(quoted(p.name) + " is held at a value");
          return {static_cast<std::size_t>(col.coordinate), [](double free) { return free; }};
        }
        continue;
      }
      names.push_back(hyperparameter_label(b, k));
      if (names.back() != p.name) continue;
      if (src.coordinate < 0) refuse(quoted(p.name) + " is held at a value");
      return {static_cast<std::size_t>(src.coordinate),
              [h = b.table.hyperparameters[k]](double free) { return hyperparameter_natural_value(h, free); }};
    }
  }
  for (std::size_t j = 0; j < d.x.size(); ++j) {
    const lowered_coordinate& c = d.lowered.coordinates[j];
    if (c.equation != p.equation || c.term != p.term) continue;
    names.push_back(c.label);
    if (c.label != p.name) continue;
    if (!d.roles[j]) refuse(quoted(p.name) + " is held at a value");
    if (detail_lowering::is_log_of_effect(d.description.content(), d.lowered, static_cast<int>(j))) {
      if (integrated_too) return {0, [](double b) { return std::exp(b); }, false, static_cast<int>(j)};
    }
    const auto natural = [sign = c.negated ? -1.0 : 1.0, place = detail_fit::place_of_coordinate(d.lowered, static_cast<int>(j))](
                             double u) { return place + sign * u; };
    if (d.roles[j] == integrated && integrated_too) return {0, natural, c.negated, static_cast<int>(j)};
    if (d.roles[j] == integrated)
      refuse("the coefficient " + quoted(p.name) + " was integrated out, and is not on the criterion",
             "Fit again with the role `on_criterion` for it");
    return {of_coefficient(j), natural, c.negated};
  }
  throw model_error(code::unknown_name, place, "the fit has no number " + quoted(p.name) + " in " + owner_text(p.equation, p.term) +
                                                   "; it has " + detail_names::listed_names(names, p.name));
}

std::unique_ptr<opened_criterion> open_criterion(const fitted_model& fit, const data_table& data) {
  const fitted_model_data& d = fit.data();
  if (!Kokkos::is_initialized())
    throw model_error(code::missing_statement, {}, "the library is not started", "Start it before the first fit");
  const auto other_data = [] {
    return model_error(code::not_applicable, {}, "these are not the data of the fit",
                       "Give the data that the model was fitted to");
  };
  if (has_common_break_points(d.lowered)) {  // the places stay those of the fit
    const std::unique_ptr<opened_places> at = open_common_places(fit, data);
    const engine::common_break_point_problem& p = at->search.problem;
    auto out = std::make_unique<opened_criterion>(opened_criterion{.setup = std::move(at->setup), .criterion = nullptr});
    fit_setup& s = out->setup;
    try {
      s.model = p.build(engine::with_break_point_columns(p, at->found.place, at->found.share, at->found.x));
      s.on_criterion = d.on_criterion;
      s.fixed.clear();
      for (std::size_t j = 0; j < d.roles.size(); ++j)
        if (!d.roles[j]) s.fixed.push_back(static_cast<int>(j));
      make_criterion(d, *out);
      return out;
    } catch (const std::logic_error& e) {
      throw_engine_refusal(e.what(), &out->setup.lowered, d.plan.rows);
    }
  }
  if (data.rows() != d.data_rows) throw other_data();

  std::unique_ptr<opened_criterion> out;
  try {
    out = std::make_unique<opened_criterion>(opened_criterion{
        .setup = prepare_fit(d.description, data, d.plan, {.starts = start_from(fit)}), .criterion = nullptr});
    if (out->setup.lowered.coordinates != d.lowered.coordinates || out->setup.lowered.held != d.lowered.held ||
        out->setup.on_criterion != d.on_criterion)
      throw other_data();
    out->setup.penalties = d.penalties;  // with the values chosen among candidates
    const double again = conditional_log_likelihood(out->setup.model, d.x);
    if (!(std::abs(again - d.conditional_log_likelihood) <= 1e-8 * (1.0 + std::abs(again)))) throw other_data();
    make_criterion(d, *out);
    return out;
  } catch (const std::logic_error& e) {
    throw_engine_refusal(e.what(), out ? &out->setup.lowered : nullptr, d.plan.rows);
  }
}

}  // namespace detail_fit

namespace {

using namespace detail_fit;
using code = model_error_code;

// a coefficient of a fit by penalized likelihood
class coefficient_search final : public profile_walk {
 public:
  coefficient_search(const fitted_model_data& d, const fit_setup& setup, int coordinate, const profile_request& request,
                     const fit_progress_callback& progress)
      : profile_walk(d.certificate.coefficient_search.tolerance, request.level, infinite),
        fits_(d, setup, static_cast<std::size_t>(coordinate), request.iteration_budget, progress) {
    estimate_ = fits_.estimate(), scale_ = fits_.scale();
    lowest_ = compute(estimate_).value;
  }

 private:
  const profile_place& compute(double t) override {
    const restricted_place at = fits_.at(t);
    profile_place& p = places_[t];
    if (!at.available) return p;
    p.value = at.values.value, p.slope = at.values.slope;
    p.state = p.value < lowest_ - 10.0 * tolerance_ ? "below_the_fit" : "estimated";
    return p;
  }

  coefficient_restricted_fit fits_;
};

fitted_profile write_profile(const profile_walk& s, const moved_number& number, double estimate, interval_end lower,
                             interval_end upper) {
  numbers value, free, criterion, difference, root;
  std::vector<std::string> state;
  bool below = false;
  for (const auto& [t, p] : s.places()) {
    free.push_back(t), value.push_back(number.natural(t)), criterion.push_back(p.value);
    difference.push_back(p.value - s.lowest()), root.push_back(std::isnan(p.value) ? nan : s.signed_root(t));
    state.push_back(p.state);
    below = below || p.state == "below_the_fit";
  }
  if (number.negated) {  // in the sign and the order of the description
    for (numbers* v : {&free, &root})
      for (double& r : *v) r = 0.0 - r;
    for (numbers* v : {&value, &free, &criterion, &difference, &root}) std::ranges::reverse(*v);
    std::ranges::reverse(state);
  }
  if (below || lower.state == "below_the_fit" || upper.state == "below_the_fit")
    lower = upper = {nan, "below_the_fit"};
  const auto end = [&](const interval_end& e) { return std::isnan(e.free) ? nan : number.natural(e.free); };
  if (number.natural(estimate - 1e-3) > number.natural(estimate + 1e-3)) std::swap(lower, upper);  // a decreasing map
  return {result_table({{"value", value}, {"free_value", free}, {"criterion", criterion}, {"criterion_difference", difference},
                        {"signed_root", root}, {"state", state}}),
          result_table({{"estimate", numbers{number.natural(estimate)}}, {"lower", numbers{end(lower)}},
                        {"upper", numbers{end(upper)}}, {"lower_state", std::vector<std::string>{lower.state}},
                        {"upper_state", std::vector<std::string>{upper.state}}})};
}

}  // namespace

fitted_profile profile(const fitted_model& fit, const data_table& data, const fitted_quantity& coordinate,
                       const profile_request& request, const fit_progress_callback& progress) {
  const fitted_model_data& d = fit.data();
  refuse_break_points(d, "a profile", "The table of the break-points has the intervals of the average positions");
  if (!(request.level > 0.0 && request.level < 1.0))
    throw model_error(code::invalid_number, {}, "the level of an interval is between 0 and 1");
  if (request.points < 0 || request.iteration_budget < 1)
    throw model_error(code::invalid_number, {}, "a profile takes no negative number of points and at least one step per search");
  if (d.certificate.state != certificate_state::converged && d.certificate.state != certificate_state::boundary)
    throw model_error(code::not_applicable, {}, "the fit did not reach an estimate: " + d.certificate.reason);
  if (find_place(d, coordinate))
    throw model_error(code::not_applicable, {.parameter = coordinate.equation, .term = coordinate.term},
                      "the place of a break-point has no profile in this version",
                      "Ask for its confidence interval, which can have several pieces");
  const bool marginal = d.criterion.kind == criterion_kind::laplace_marginal;
  const moved_number number = find_number(d, coordinate, !marginal);
  if (has_common_break_points(d.lowered)) {
    const std::unique_ptr<opened_places> opened = open_common_places(fit, data);
    try {
      common_place_walk search(d, *opened, number, request.level, request.iteration_budget, progress);
      const interval_end lower = search.find_end(-1), upper = search.find_end(1);
      search.fill(request.points);
      return write_profile(search, number, search.estimate(), lower, upper);
    } catch (const std::logic_error& e) {
      throw_engine_refusal(e.what(), &opened->setup.lowered, d.plan.rows);
    }
  }
  const std::unique_ptr<opened_criterion> opened = open_criterion(fit, data);
  try {
    if (!marginal) {
      coefficient_search search(d, opened->setup, number.coordinate, request, progress);
      const interval_end lower = search.find_end(-1), upper = search.find_end(1);
      search.fill(request.points);
      return write_profile(search, number, search.estimate(), lower, upper);
    }
    engine::law_criterion& c = *opened->criterion;
    const bool recursion = c.n_recursion_starts() > 0;
    if (recursion) c.set_recursion_starts(false);  // along the path the start is the mode of the place before
    profile_search search(c, d, number.index, request, progress);
    interval_end lower = search.find_end(-1), upper = search.find_end(1);
    search.fill(request.points);
    for (interval_end* e : {&lower, &upper})
      if (recursion && e->state == "found" && search.another_start_is_lower(e->free)) *e = {nan, "below_the_fit"};
    return write_profile(search, number, d.u[number.index], lower, upper);
  } catch (const std::logic_error& e) {
    throw_engine_refusal(e.what(), &opened->setup.lowered, d.plan.rows);
  }
}

}  // namespace laplace::model
