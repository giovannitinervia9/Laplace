// The places of break-points common to all the rows: their columns in the design, their search before the last fit, and what
// the fit says of them.
#include "break_point_values.hpp"
#include "fit_setup.hpp"

#include "name_list.hpp"
#include "shared_rules.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace laplace::model::detail_fit {

namespace {

using texts = std::vector<std::string>;

// `counted`: the coordinates of the places of jumps that the determinant of the criterion counts
std::vector<engine::common_break_point_term> engine_terms(const lowered_model& low, const std::vector<int>& counted) {
  std::vector<engine::common_break_point_term> out;
  for (const lowered_break_point& b : low.break_points) {
    engine::common_break_point_term t;
    t.kind = b.kind == break_point_change::slope  ? engine::break_point_kind::slope
             : b.kind == break_point_change::jump ? engine::break_point_kind::jump
                                                  : engine::break_point_kind::slope_and_jump;
    t.z = b.z;
    for (int k = 0; k < b.count; ++k) {
      const lowered_break_point_change& c = b.changes[static_cast<std::size_t>(k)];
      const bool with_place = b.kind == break_point_change::slope || std::ranges::count(counted, working_coordinate(b, k)) > 0;
      t.change.push_back({c.slope_entries, c.jump_entries, with_place ? c.working_entry : -1});
    }
    t.same_equation = b.same_equation;
    out.push_back(std::move(t));
  }
  return out;
}

// places between values that cut the different values of the column into equal parts
numbers spread_places(numbers z, int count) {
  std::ranges::sort(z);
  z.erase(std::ranges::unique(z).begin(), z.end());
  numbers out;
  for (int k = 1; k <= count; ++k) {
    const std::size_t at = z.size() * static_cast<std::size_t>(k) / static_cast<std::size_t>(count + 1);
    out.push_back(0.5 * (z.at(at - 1) + z.at(at)));
  }
  return out;
}

const char* text_of(engine::common_break_point_status status) {
  using enum engine::common_break_point_status;
  switch (status) {
    case converged: return "converged";
    case not_settled: return "not_settled";
    case at_limit: return "at_limit";
    case not_located: return "not_located";
    case fit_failed: return "fit_failed";
    case stopped: return "stopped";
  }
  return "unknown";
}

std::string position_name(const lowered_break_point& b, int k) { return b.equation + ".position[" + std::to_string(k + 1) + "]"; }

}  // namespace

bool has_common_break_points(const lowered_model& low) { return !low.break_points.empty() && low.break_points.front().common; }

int working_coordinate(const lowered_break_point& b, int k) {
  if (!b.common) return -1;
  const int block = static_cast<int>(b.group_effect.size()) / b.count;
  const auto at = std::ranges::find(b.constants, block * (k + 1) - 1, &lowered_break_point_constant::effect);
  return at == b.constants.end() ? -1 : at->coordinate;
}

double place_of_coordinate(const lowered_model& low, int j) {
  for (const lowered_break_point& b : low.break_points)
    for (int k = 0; k < b.count; ++k)
      if (working_coordinate(b, k) == j) return b.places[static_cast<std::size_t>(k)];
  return 0.0;
}

void write_change_columns(lowered_model& low, const numbers& x, const std::vector<int>& counted) {
  engine::common_break_point_problem p;
  p.terms = engine_terms(low, counted);
  p.spec = std::move(low.spec);
  std::vector<numbers> place, share;
  for (const lowered_break_point& b : low.break_points) place.push_back(b.places), share.push_back(b.shares);
  low.spec = engine::with_break_point_columns(p, place, share, x);
}

void start_places(fit_setup& s, std::vector<start_value>& starts) {
  lowered_model& low = s.lowered;
  s.change_equations = low.spec.design;
  for (lowered_break_point& b : low.break_points) {
    b.shares.assign(static_cast<std::size_t>(b.count), 0.0);
    for (int k = 0; k < b.count; ++k) {
      // the equation of a second term with a break-point has its number, as in `mu.position[1] (2)`
      const int j = working_coordinate(b, k);
      const auto at = std::ranges::find(starts, j < 0 ? position_name(b, k) : low.coordinates[static_cast<std::size_t>(j)].equation,
                                        &start_value::parameter);
      if (at == starts.end()) continue;
      b.places.push_back(at->value);
      starts.erase(at);
    }
    s.user_places.push_back(!b.places.empty());
    if (b.places.empty()) b.places = spread_places(b.z, b.count);
  }
  write_change_columns(low, numbers(low.coordinates.size(), 0.0));
}

void set_roles_of_places(const lowered_model& low, std::vector<std::optional<coordinate_role>>& roles) {
  for (const lowered_break_point& b : low.break_points)
    for (int k = 0; k < b.count; ++k) {
      const int g = working_coordinate(b, k);
      if (g < 0) continue;
      const std::optional<coordinate_role> own = std::exchange(roles[static_cast<std::size_t>(g)], std::nullopt);  // that of a jump stays 0
      if (b.kind != break_point_change::slope) continue;
      // a change held at a value moves with its place; one held at 0 says nothing of it, and the place stays held
      if (std::ranges::any_of(b.constants, [&](const lowered_break_point_constant& c) {
            const auto at = std::ranges::find(low.held, c.coordinate, &held_coordinate::coordinate);
            return c.effect == 2 * k && at != low.held.end() && at->value != 0.0;
          }))
        roles[static_cast<std::size_t>(g)] = own;
      for (const lowered_break_point_constant& c : b.constants)
        if (c.effect == 2 * k && roles[static_cast<std::size_t>(c.coordinate)]) {
          roles[static_cast<std::size_t>(g)] = roles[static_cast<std::size_t>(c.coordinate)];
          break;
        }
    }
}

std::vector<int> counted_places(const lowered_model& low, const std::vector<std::optional<coordinate_role>>& roles) {
  // the coefficients of the rows, not the effects of a grouping, whose coordinate changes from row to row
  const auto integrates = [&](const std::vector<int>& entries) {
    return std::ranges::any_of(entries, [&](int e) {
      const engine::design_entries& d = low.spec.design[static_cast<std::size_t>(e)];
      const auto w = static_cast<std::size_t>(d.width);
      for (std::size_t c = 0; c < w; ++c) {
        const int j = d.coefficient[c];
        bool every_row = j >= 0 && roles[static_cast<std::size_t>(j)] == integrated;
        for (std::size_t i = c; every_row && i < d.coefficient.size(); i += w) every_row = d.coefficient[i] == j;
        if (every_row) return true;
      }
      return false;
    });
  };
  std::vector<int> out;
  for (const lowered_break_point& b : low.break_points) {
    if (b.kind == break_point_change::slope) continue;
    for (int k = 0; k < b.count; ++k) {
      const lowered_break_point_change& c = b.changes[static_cast<std::size_t>(k)];
      if (integrates(c.slope_entries) || integrates(c.jump_entries)) out.push_back(working_coordinate(b, k));
    }
  }
  return out;
}

common_place_problem common_place_problem_of(fit_setup& s, const model_plan& plan, const fit_options& options,
                                             common_place_trace trace) {
  using list = engine::law_table;
  lowered_model& low = s.lowered;
  const compiled_form_choice form = find_compiled_form(low.law, s.form_request);
  const int parameters = form.form.write_instance(low.law, low.spec.response_dimension, low.spec);

  engine::common_break_point_problem p;
  p.spec = low.spec;
  if (!low.break_points.empty()) p.spec.design = std::move(s.change_equations);  // without them start_places() has not run
  p.build = [parameters, operations = form.form.operations](const engine::row_model_spec& spec) {
    engine::row_model m = engine::build_row_model(spec, parameters);
    engine::attach_law(m, *operations);
    return m;
  };
  p.terms = engine_terms(low, s.counted);
  for (std::size_t t = 0; t < p.terms.size(); ++t)
    if (s.user_places[t]) p.terms[t].start = low.break_points[t].places;
  p.penalties = make_lowered_penalty_terms(s.penalties, 0);
  p.hyperparameters = lowered_outer_hyperparameters(s.penalties);
  p.hyperparameter_start = s.hyper_start;
  p.on_criterion = s.on_criterion, p.fixed = s.fixed;
  p.start = s.starts.front();
  p.marginal = plan.route == fit_route::marginal_criterion;

  engine::common_break_point_options<list> o;
  o.places.least_values = plan.options.least_distinct_values_per_segment;
  o.scan_information =
      plan.law.expected_information ? engine::row_quantity::expected_information : engine::row_quantity::observed_information;
  o.inner_curvature = engine_curvature(plan.options.inner_curvature);
  const fit_outcome tolerances;
  const double inner_tolerance = inner_tolerance_of(options, tolerances.inner_tolerance);
  o.inner_optimizer = inner_optimizer_of(options, tolerances.inner_tolerance);
  if (const auto* newton = o.inner_optimizer ? std::get_if<optimizers::newton_settings>(&o.inner_optimizer->choice) : nullptr)
    o.inner = optimizers::make_optimizer(*newton, o.inner_optimizer->limits);
  const optimizers::chosen_optimizer outer = outer_optimizer_of(options, tolerances.outer_tolerance);
  if (options.outer_optimizer) o.outer_optimizer = outer.choice;
  o.inner.stop_rule.tolerance = inner_tolerance;
  o.outer.stop_rule.tolerance = outer.limits.tolerance;
  if (options.iteration_budget) o.inner.max_iterations = o.round_limit = *options.iteration_budget;
  if (outer.limits.max_iterations) o.outer.max_iterations = *outer.limits.max_iterations;
  o.configure = [options, inner_tolerance, planned = plan.options](engine::laplace_marginal_criterion<engine::law_table>& c) {
    set_inner_search(c, planned, options, inner_tolerance);
    set_criterion_options(c, planned);
  };
  o.trace = std::move(trace);
  return {std::move(p), std::move(o)};
}

void place_common_break_points(fit_setup& s, const model_plan& plan, const fit_options& options, common_place_trace trace) {
  auto [p, o] = common_place_problem_of(s, plan, options, std::move(trace));
  lowered_model& low = s.lowered;
  engine::common_break_points r = engine::find_common_break_points<engine::law_table>(p, o);

  common_place_search found;
  found.summary = {.status = text_of(r.status), .rounds = r.rounds, .fits = r.fits, .criterion_fits = r.criterion_fits,
                   .scans = r.scans, .places_tried = std::move(r.places_tried), .places_possible = std::move(r.places_possible),
                   .by_scores = r.trial_by_scan};
  if (r.status == engine::common_break_point_status::fit_failed) found.failure = status_text(r.failure);
  for (std::size_t t = 0; t < low.break_points.size(); ++t) {
    lowered_break_point& b = low.break_points[t];
    const bool chosen = std::ranges::all_of(r.place[t], [](double v) { return std::isfinite(v); });
    if (chosen) b.places = r.place[t], b.shares = r.share[t];  // otherwise the search ended first: those of the start
    for (int k = 0; k < b.count; ++k) {
      const auto i = static_cast<std::size_t>(k);
      common_place_search::place one{.name = position_name(b, k), .value = b.places[i], .coordinate = working_coordinate(b, k),
                                      .jump = b.kind != break_point_change::slope};
      one.at_limit = r.at_limit[t][i], one.located = r.located[t][i];
      if (one.jump && chosen) one.lower = r.lower[t][i], one.upper = r.upper[t][i];
      if (!one.jump && (one.at_limit || !one.located)) {  // it stays where it is, and the last fit has no step for it
        s.roles[static_cast<std::size_t>(one.coordinate)] = std::nullopt;
        std::erase(s.on_criterion, one.coordinate);
        s.fixed.push_back(one.coordinate);
      }
      found.places.push_back(std::move(one));
    }
  }
  std::ranges::sort(s.fixed);
  low.spec.design = std::move(p.spec.design);
  write_change_columns(low, r.x, s.counted);
  s.model = p.build(low.spec);
  s.starts = {std::move(r.x)};
  s.hyper_start = std::move(r.hyperparameter);
  s.common_places = std::move(found);
}

void certify_common_places(const fit_setup& s, const fit_outcome& o, const criterion_covariance& w, fit_certificate& c) {
  using enum certificate_state;
  const common_place_search& found = *s.common_places;
  c.common_break_points = found.summary;
  const std::string& status = found.summary.status;
  const auto listed = [&](auto&& chosen) {
    std::string text;
    for (const common_place_search::place& p : found.places)
      if (chosen(p)) text += (text.empty() ? "" : ", ") + detail_names::quoted(p.name);
    return text;
  };
  const auto say = [&](const std::string& text) { c.reason += " " + text; };

  for (const common_place_search::place& p : found.places)
    if (p.at_limit) c.boundary.push_back({.owner = detail_names::quoted(p.name), .name = "position", .value = p.value});
  if (status == "converged") {
    if (c.state == converged || c.state == boundary) say("The search found no better place among those that it fitted, for one or for two break-points at a time.");
  } else if (status == "at_limit") {
    say("The search for the places ended at the last one that it may reach for " + listed([](const auto& p) { return p.at_limit; }) +
        ": the data support fewer changes.");
    if (c.state == converged) c.state = boundary, c.reason_code = "place_at_limit";
  } else if (status == "not_located") {
    say("The data do not locate " + listed([](const auto& p) { return !p.located; }) + ".");
    if (c.state != not_converged) c.state = unknown, c.reason_code = "place_not_located";
  } else {
    if (c.state != not_converged || c.reason_code.empty()) c.reason_code = "place_search_not_converged";
    c.state = not_converged;
    say("The search for the places ended with the status " + detail_names::quoted(status) + " after " + std::to_string(found.summary.rounds) +
        (found.summary.rounds == 1 ? " round" : " rounds") +
        (found.failure.empty() ? "." : ": a fit at its places ended with the status " + detail_names::quoted(found.failure) + "."));
  }

  // the search and the last fit minimize one function, and the last fit has no step to make
  std::string moved;
  for (const common_place_search::place& p : found.places) {
    if (!s.roles[static_cast<std::size_t>(p.coordinate)]) continue;
    const auto j = static_cast<std::size_t>(p.coordinate);
    double variance = o.variance[j];
    if (s.roles[j] == on_criterion && !w.entries.empty()) {
      const auto k = static_cast<std::size_t>(std::ranges::find(s.on_criterion, p.coordinate) - s.on_criterion.begin());
      variance = w.entries[(s.penalties.coordinates.size() + k) * (o.u.size() + 1)];
    }
    if (variance > 0.0 && std::abs(o.x[j]) > 0.01 * std::sqrt(variance)) moved += (moved.empty() ? "" : ", ") + detail_names::quoted(p.name);
  }
  if (!moved.empty() && c.state != not_converged) {
    c.state = not_converged;
    c.reason_code = "place_moved";
    say("The last fit moves " + moved + " by more than a hundredth of its standard error: the search for the places ended too early.");
  }
}

void write_common_break_points(const fit_setup& s, fitted_model_data& d) {
  texts equation, term, state, note;
  numbers number, position, error, lower, upper;
  std::size_t at = 0;
  for (const lowered_break_point& b : s.lowered.break_points)
    for (int k = 0; k < b.count; ++k, ++at) {
      const common_place_search::place& p = s.common_places->places[at];
      equation.push_back(b.equation), term.push_back(b.term), number.push_back(k + 1);
      position.push_back(p.value), lower.push_back(p.lower), upper.push_back(p.upper);
      state.push_back("not_computed");
      error.push_back(p.jump ? nan : d.coefficients.numbers("standard_error")[static_cast<std::size_t>(p.coordinate)]);
      note.push_back(p.at_limit ? "The search ended at the last place that it may reach."
                     : !p.located ? "The data do not locate this place."
                     : p.jump ? "Every place between `between_lower` and `between_upper` is the same fit, and the likelihood jumps at "
                                          "both: the place has no standard error."
                                        : "");
    }
  const numbers none(position.size(), nan);
  d.break_points = result_table({{"equation", std::move(equation)}, {"term", std::move(term)}, {"break_point", std::move(number)},
                                 {"position", std::move(position)}, {"standard_error", std::move(error)}, {"lower", none}, {"upper", none},
                                 {"lower_state", state}, {"upper_state", state}, {"between_lower", std::move(lower)},
                                 {"between_upper", std::move(upper)}, {"note", std::move(note)}});
}

}  // namespace laplace::model::detail_fit
