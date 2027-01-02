// What a fit reached, from what the engine left.
#include "fit_setup.hpp"

#include "after_fit/correlations.hpp"

#include "name_list.hpp"

#include <laplace/dense/dense.hpp>

#include <algorithm>
#include <cmath>
#include <iterator>
#include <map>
#include <utility>

namespace laplace::model::detail_fit {

namespace {

using detail_names::number_text;
using detail_names::quoted;

// With fewer rows in a level the Laplace approximation can find the degrees of freedom of a Student t copula too large.
constexpr double rows_for_student_coupling = 40.0;

// The median number of rows over the levels that have rows; a row counts for a level when it reads one of its effects.
double median_rows(const lowered_model& low, const penalized_block& block) {
  std::map<int, std::size_t> level_of;
  for (std::size_t l = 0; l < block.replicates.size(); ++l)
    for (const int c : block.replicates[l]) level_of.emplace(c, l);
  std::vector<std::vector<std::size_t>> rows(block.replicates.size());
  for (const engine::design_entries& d : low.spec.design)
    for (std::size_t e = 0; e < d.coefficient.size(); ++e)
      if (const auto at = level_of.find(d.coefficient[e]); at != level_of.end())
        rows[at->second].push_back(e / static_cast<std::size_t>(d.width));
  numbers counts;
  for (std::vector<std::size_t>& r : rows) {
    std::ranges::sort(r);
    if (!r.empty()) counts.push_back(static_cast<double>(std::ranges::unique(r).begin() - r.begin()));
  }
  if (counts.empty()) return 0.0;
  std::ranges::sort(counts);
  return 0.5 * (counts[(counts.size() - 1) / 2] + counts[counts.size() / 2]);
}

curvature_summary summary_of(const engine::curvature_pivots& p) {
  return {.positive_definite = p.available, .smallest_pivot = p.smallest, .largest_pivot = p.largest};
}

std::vector<certificate_event> events_of(const fit_outcome& o) {
  using enum certificate_event_kind;
  const engine::marginal_criterion_counts& c = o.counts;
  const engine::row_kernel_counts& k = c.inner_kernels;
  std::vector<certificate_event> all = {
      {fallback, "shifted_curvature", c.inner_shifted_iterations,
       "Steps over the coefficients taken with a curvature made positive definite by a shift."},
      {fallback, "floored_curvature", c.inner_floored_iterations,
       "Steps over the coefficients taken with a small multiple of the identity added to the curvature."},
      {fallback, "decrement_from_floor", c.inner_floor_certified_iterations,
       "Decrements read from a curvature with a small multiple of the identity added."},
      {fallback, "kinks_left_out", c.inner_held_restricted_iterations,
       "Steps whose curvature had a factor only without the coefficients at a kink."},
      {fallback, "damped_updates", c.inner_damped_coordinates, "Updates of a coefficient that were damped."},
      {fallback, "decrement_from_proximal_step", c.inner_decrement_from_prox_mapping,
       "Searches over the coefficients whose decrement was read from a proximal gradient step."},
      {fallback, "last_step_not_taken", c.polishing_steps_across_kink,
       "Searches that ended without the last Newton step, because it carries a coefficient across its kink."},
      {fallback, "inner_optimizer_did_not_converge", c.first_searches_not_converged,
       "Searches over the coefficients that the optimizer chosen did not end, and Newton went on from there."},
      {fallback, "dense_inverse", c.dense_trace_fallbacks,
       "Second derivatives of the criterion computed with a dense inverse instead of a sparse one."},
      {fallback, "expected_information", k.expected_fallbacks,
       "Steps for which the expected information was computed because the observed one had no factor."},
      {inexact_integral, "expectation_propagation", c.kink_ep_calls,
       "The integral over the coefficients whose penalty has a kink was computed by Expectation Propagation, an "
       "approximation."},
      {inexact_integral, "expectation_propagation_damped", c.kink_ep_damped,
       "Runs of Expectation Propagation that converged only with damping."},
      {inexact_integral, "indefinite_curvature_at_kink", c.kink_indefinite_points,
       "Points where the curvature is positive definite only without a coefficient at its kink."},
      {inexact_integral, "singular_curvature", c.kink_shifted_points,
       "Points where the data do not determine all the coefficients, so the curvature is singular: the integral is finite through the penalty and was computed by Expectation Propagation."},
      {inexact_integral, "kinks_far_away", c.kink_coordinates_pruned,
       "Coefficients so far from their kink that the integral took their penalty as a straight line."},
      {failed_evaluation, "coefficient_search_failed", c.inner_failures,
       "Points of the criterion where the search over the coefficients did not converge."},
      {failed_evaluation, "curvature_not_positive_definite", c.not_positive_definite,
       "Points of the criterion where the curvature in the coefficients was not positive definite."},
      {failed_evaluation, "no_curvature_factor_at_kinks", c.kink_indefinite_refused,
       "Points of the criterion where the curvature in the coefficients had no factor, because it is singular or indefinite, and a "
       "coefficient was at its kink."},
      {failed_evaluation, "expected_information_not_positive_definite", c.expected_not_positive_definite,
       "Points of the criterion where the expected information was not positive definite."},
      {failed_evaluation, "too_many_kinks", c.kink_limit_exceeded,
       "Points of the criterion with more coefficients at a kink than the sum over orthants takes."},
      {failed_evaluation, "mode_not_resolved", c.kink_mode_not_resolved,
       "Points of the criterion where rounding left the coefficients too far from their optimum for the value to have correct digits."},
      {failed_evaluation, "expectation_propagation_failed", c.kink_ep_not_converged,
       "Points of the criterion where Expectation Propagation did not converge."}};
  std::erase_if(all, [](const certificate_event& e) { return e.count == 0; });
  return all;
}

std::string listed(const std::vector<std::string>& names) {
  std::string text;
  for (std::size_t i = 0; i < std::min<std::size_t>(names.size(), 5); ++i) text += (i ? "; " : "") + names[i];
  if (names.size() > 5) text += " and " + std::to_string(names.size() - 5) + " more";
  return text;
}

// What has closed, for the table and for the sentence.
boundary_coordinate table_entry(const closed_component& c, component_kind kind) {
  using enum closed_component::how;
  const std::string k = std::to_string(c.component);
  if (c.closed == move_at_zero)
    return {.owner = "transition[" + k + ", " + std::to_string(c.to) + "]", .name = "probability", .value = c.value, .direction = -1};
  const char* const word = kind == component_kind::hidden_states    ? "state "
                           : kind == component_kind::latent_classes ? "class "
                                                                    : "component ";
  return {.owner = word + k, .name = c.closed == empty ? "expected_units" : "spread", .value = c.value, .direction = -1};
}

std::string closed_text(const std::vector<closed_component>& closed, component_kind kind) {
  using enum closed_component::how;
  std::string text;
  for (const closed_component& c : closed) {
    const std::string owner = table_entry(c, kind).owner;
    text += ". ";
    if (c.closed == empty) text += "The " + owner + " is empty: " + number_text(c.value) + " units are expected in it";
    else if (c.closed == move_at_zero) text += "The move " + owner + " never happens: its probability is " + number_text(c.value);
    else
      text += "The " + owner + " has closed on one value of the response, or on rows that it fits exactly: the likelihood grows "
              "without end there, and has no maximum";
  }
  return text;
}

std::string ending_text(const search_summary& s, const char* over) {
  return "The search over " + std::string(over) + " ended with the status " + quoted(s.status) + " after " +
         std::to_string(s.iterations) + (s.iterations == 1 ? " step" : " steps") +
         (std::isfinite(s.decrement) ? ", with a decrement of " + number_text(s.decrement) : "");
}

// The sentences on a mode that is about to disappear: the level, of any grouping, with the largest part of the
// eigenvector, the two largest when none has half of it; a term for a coordinate outside the groupings.
std::string vanishing_text(const fit_setup& s, const vanishing_mode& v) {
  std::map<std::string, double> sums;
  std::map<std::string, std::string> factors;
  double total = 0.0;
  for (std::size_t j = 0; j < v.part.size(); ++j) {
    std::string owner, factor;
    for (const lowered_grouping& g : s.lowered.groupings) {
      if (g.read_from != -1 || g.width <= 0) continue;
      const auto first = static_cast<std::size_t>(g.first_coordinate);
      const auto width = static_cast<std::size_t>(g.width);
      if (j >= first && j < first + width * g.levels.size()) {
        const std::size_t level = (j - first) / width;
        owner = "the effects of the level " + quoted(g.levels[level]) + " of " + quoted(g.factor);
        factor = g.factor;
        break;
      }
    }
    if (owner.empty()) {
      const lowered_coordinate& at = s.lowered.coordinates[j];
      owner = "the " + owner_text(at.equation, at.term);
    }
    sums[owner] += v.part[j];
    if (!factor.empty()) factors[owner] = factor;
    total += v.part[j];
  }
  if (sums.empty()) return {};
  std::vector<std::pair<std::string, double>> ranked(sums.begin(), sums.end());
  std::ranges::stable_sort(ranked, [](const auto& a, const auto& b) { return a.second > b.second; });
  std::string names = ranked[0].first;
  if (ranked.size() > 1 && ranked[0].second < 0.5 * total) names += " and " + ranked[1].first;
  std::string text =
      ". At this point the curvature of the likelihood in " + names +
      " is almost singular: a little further their mode disappears, and there Laplace's approximation has no finite value. "
      "The criterion can go down without end towards such points, and then it has no minimum to find";
  if (v.expected_information) {
    text += ". With the option `determinant_information = expected` the criterion does not have this defect";
  } else {
    text += ". The expected information, which does not have this defect, is not available for this model";
    if (const auto it = factors.find(ranked[0].first); it != factors.end())
      text += ". A model with fewer effects for " + quoted(it->second) + " may not have such points";
  }
  return text;
}

// The sentence on the scales of joined effects that go to 0 in a search that did not end well.
std::string scale_to_zero_text(const fit_setup& s, const fit_outcome& o) {
  std::string text;
  for (const vanished_scale& v : vanished_scales(s, o.u)) {
    const penalized_block& block = s.penalties.blocks[static_cast<std::size_t>(v.block)];
    const auto k = static_cast<std::size_t>(s.penalties.coordinates[v.coordinate].hyperparameter);
    text += ". The effects whose law has the parameter " + quoted(hyperparameter_label(block, k)) + " of the " +
            owner_text(block.equation, block.term) + " go to 0 (it is " + number_text(v.value) +
            "), and then nothing determines their correlations with the others. Fit the model without these effects";
  }
  return text;
}

}  // namespace

std::vector<vanished_scale> vanished_scales(const fit_setup& s, const numbers& u) {
  constexpr double gone = 1e-2;  // of the start, which has the size of the data
  std::vector<vanished_scale> out;
  for (std::size_t a = 0; a < s.penalties.coordinates.size() && a < s.hyper_start.size() && a < u.size(); ++a) {
    const penalty_coordinate& c = s.penalties.coordinates[a];
    const penalized_block& block = s.penalties.blocks[static_cast<std::size_t>(c.block)];
    if (!block.table.score_correlation) continue;
    const auto k = static_cast<std::size_t>(c.hyperparameter);
    const std::vector<equation_column>& equation = block.sources[k].equation;
    std::vector<int> coordinates{static_cast<int>(a)};
    if (c.coefficient) {
      coordinates.clear();
      for (const equation_column& col : equation)
        if (col.coordinate >= 0) coordinates.push_back(col.coordinate);
      if (*std::ranges::min_element(coordinates) != static_cast<int>(a)) continue;  // once for each equation
    }
    const std::vector<block_hyperparameter>& all = block.table.hyperparameters;
    const int law = all[k].law;
    if (law < 0 || all[k].location || (k > 0 && all[k - 1].law == law && !all[k - 1].location)) continue;  // the scale is the first after the mean
    const std::string& name = block.table.laws[static_cast<std::size_t>(law)].law;
    // the scale of a positive effect is that of the effect over its mean, which can grow meanwhile
    const int effect = block.replicates.front()[block.table.laws.size() == 1 ? 0 : static_cast<std::size_t>(law)];
    if (s.log_of_effect[static_cast<std::size_t>(effect)] && k > 0 && !block.sources[k - 1].value) continue;
    const auto at_level = [&](const numbers& from, std::size_t g) {
      double free = 0.0;
      for (const equation_column& col : equation)
        free += col.weights[g] * (col.coordinate < 0 ? col.value : from[static_cast<std::size_t>(col.coordinate)]);
      return hyperparameter_natural_value(all[k], c.coefficient ? free : from[a]);
    };
    const std::size_t levels = c.coefficient ? equation.front().weights.size() : 1;
    double value = nan, largest = 0.0;
    bool all_gone = levels > 0;
    for (std::size_t g = 0; g < levels && all_gone; ++g) {
      const double here = at_level(u, g);
      double ratio = here / at_level(s.hyper_start, g);
      if (name == "gaussian2" || name == "log_gamma1") ratio = std::sqrt(ratio);  // a variance, or near 0 about one
      if (name == "gaussian3") ratio = 1.0 / std::sqrt(ratio);                    // a precision
      if (name == "log_weibull") ratio = 1.0 / ratio;                             // a shape
      all_gone = ratio < gone;
      if (g == 0 || ratio > largest) largest = ratio, value = here;
    }
    if (!all_gone) continue;
    vanished_scale v{.coordinate = a, .coordinates = std::move(coordinates), .block = c.block, .law = law, .value = value};
    for (const int q : correlations_of_effect(block.table, law)) {
      const hyperparameter_source& h = block.sources[static_cast<std::size_t>(q)];
      std::vector<int> own{h.coordinate};
      for (const equation_column& col : h.equation) own.push_back(col.coordinate);  // all its coefficients: a sum of zeros
      for (const int coordinate : own) {
        const auto readers = std::ranges::count_if(s.penalties.blocks, [&](const penalized_block& b) {
          return std::ranges::any_of(b.sources, [&](const hyperparameter_source& o) {
            return o.coordinate == coordinate || std::ranges::find(o.equation, coordinate, &equation_column::coordinate) != o.equation.end();
          });
        });
        if (coordinate >= 0 && readers == 1) v.correlations.push_back(coordinate);
      }
    }
    out.push_back(std::move(v));
  }
  return out;
}

criterion_covariance invert_criterion_hessian(const fit_outcome& o) {
  criterion_covariance w;
  const std::size_t n = o.u.size();
  if (o.criterion_hessian.size() != n * n) return w;
  std::vector<std::size_t> free;
  for (std::size_t a = 0; a < n; ++a)
    if (std::ranges::find(o.boundary_index, static_cast<int>(a)) == o.boundary_index.end()) free.push_back(a);
  w.entries.assign(n * n, 0.0);
  w.curvature.positive_definite = true;
  if (free.empty()) return w;
  using matrix = Kokkos::View<double**, Kokkos::LayoutLeft, Kokkos::HostSpace>;
  const std::size_t m = free.size();
  matrix h("laplace::model::criterion_hessian", m, m), l("laplace::model::criterion_factor", m, m), b("laplace::model::criterion_inverse", m, m);
  for (std::size_t i = 0; i < m; ++i) {
    b(i, i) = 1.0;
    for (std::size_t j = 0; j < m; ++j) h(i, j) = o.criterion_hessian[free[j] * n + free[i]];
  }
  if (!dense::cholesky_decomposition(h, l).success || !dense::cholesky_solve(l, b).success) {
    w.curvature.positive_definite = false;
    w.entries.clear();
    return w;
  }
  w.curvature.smallest_pivot = w.curvature.largest_pivot = l(0, 0) * l(0, 0);
  for (std::size_t i = 0; i < m; ++i) {
    w.curvature.smallest_pivot = std::min(w.curvature.smallest_pivot, l(i, i) * l(i, i));
    w.curvature.largest_pivot = std::max(w.curvature.largest_pivot, l(i, i) * l(i, i));
    for (std::size_t j = 0; j < m; ++j) w.entries[free[j] * n + free[i]] = b(i, j);
  }
  return w;
}

void describe_boundary(const fit_setup& s, fit_outcome& o) {
  const std::size_t hypers = s.penalties.coordinates.size();
  for (std::size_t k = 0; k < o.boundary.size(); ++k) {
    boundary_coordinate& b = o.boundary[k];
    const auto a = static_cast<std::size_t>(o.boundary_index[k]);
    if (a < hypers) {
      const penalty_coordinate& h = s.penalties.coordinates[a];
      if (h.coefficient) {
        const auto found = std::ranges::find(o.equation_ends, static_cast<int>(a), &equation_end::left_out);
        if (found == o.equation_ends.end()) {  // of a correlation held at 0
          const penalized_block& of = s.penalties.blocks[static_cast<std::size_t>(h.block)];
          b.owner = owner_text(of.equation, of.term);
          b.name = outer_label(s.penalties, a);
          b.value = o.u[a];
          continue;
        }
        const equation_end& e = *found;
        const penalized_block& block = s.penalties.blocks[static_cast<std::size_t>(e.block)];
        const auto hk = static_cast<std::size_t>(e.hyperparameter);
        b.owner = owner_text(block.equation, block.term);
        const std::vector<equation_column>& eq = block.sources[hk].equation;
        const std::size_t levels = eq.empty() ? 0 : eq.front().weights.size();
        std::vector<std::size_t> moved;
        for (std::size_t g = 0; g < levels; ++g) {
          bool moves = false;
          for (const equation_end& other : o.equation_ends) {
            if (other.block != e.block || other.hyperparameter != e.hyperparameter) continue;
            double wd = 0.0;
            for (const equation_column& col : eq)
              if (col.coordinate >= 0) wd += col.weights[g] * other.direction[static_cast<std::size_t>(col.coordinate)];
            if (std::abs(wd) > 1e-6) {
              moves = true;
              break;
            }
          }
          if (moves) moved.push_back(g);
        }
        b.name = hyperparameter_label(block, hk);
        if (moved.size() == levels && levels > 0) {
          b.name += " for every level";
        } else if (moved.size() == 1) {
          b.name += " for the level " + quoted(block.replicate_labels[moved.front()]);
        } else if (!moved.empty()) {
          b.name += " for the levels ";
          const std::size_t shown = std::min<std::size_t>(moved.size(), 3);
          for (std::size_t i = 0; i < shown; ++i)
            b.name += (i ? ", " : "") + quoted(block.replicate_labels[moved[i]]);
          if (moved.size() > 3) b.name += " and " + std::to_string(moved.size() - 3) + " others";
        }
        if (!moved.empty()) {
          const std::size_t g = moved.front();
          double eta = 0.0;
          for (const equation_column& col : eq)
            eta += (col.coordinate >= 0 ? o.u[static_cast<std::size_t>(col.coordinate)] : col.value) * col.weights[g];
          b.value = hyperparameter_natural_value(block.table.hyperparameters[hk], eta);
        }
        b.direction = e.sign;
        continue;
      }
      const penalized_block& block = s.penalties.blocks[static_cast<std::size_t>(h.block)];
      b.owner = owner_text(block.equation, block.term);
      b.name = hyperparameter_label(block, static_cast<std::size_t>(h.hyperparameter));
      b.value = hyperparameter_natural_value(block.table.hyperparameters[static_cast<std::size_t>(h.hyperparameter)], o.u[a]);
    } else {
      const lowered_coordinate& at = s.lowered.coordinates[static_cast<std::size_t>(s.on_criterion[a - hypers])];
      b.owner = owner_text(at.equation, at.term);
      b.name = at.label;
      b.value = at.negated ? -o.u[a] : o.u[a];
      if (at.negated) b.direction = -b.direction;
    }
  }
}

fit_certificate make_certificate(const fit_setup& s, fit_outcome& o, const criterion_covariance& w) {
  fit_certificate c;
  const bool marginal = o.criterion_search.has_value();
  c.route = marginal ? fit_route::marginal_criterion : fit_route::penalized_likelihood;
  c.coefficient_search = o.coefficient_search;
  c.first_coefficient_search = o.first_coefficient_search;
  c.coefficient_curvature = summary_of(o.coefficient_pivots);
  if (o.determinant_pivots) c.determinant_curvature = summary_of(*o.determinant_pivots);
  if (marginal) {
    const optimizers::optimizer_report& r = *o.criterion_search;
    c.criterion_search = {.status = status_text(r.status), .value = r.value, .decrement = r.decrement,
                          .tolerance = o.moved_search_tolerance.value_or(o.outer_tolerance), .iterations = r.iterations,
                          .value_evaluations = r.value_evaluations, .gradient_evaluations = r.gradient_evaluations,
                          .curvature_evaluations = r.curvature_evaluations};
    if (!o.criterion_hessian.empty()) c.criterion_curvature = w.curvature;
  }
  c.starts_tried = o.starts_tried;
  c.stopped_by_request = o.stopped;
  c.events = s.events;
  std::ranges::move(events_of(o), std::back_inserter(c.events));
  if (o.second_start)
    c.events.push_back({certificate_event_kind::fallback, "second_start", 1,
                        "The criterion had no value at the first start, and the search began from a second one."});
  if (o.moved_search_tolerance)
    c.events.push_back({certificate_event_kind::fallback, "search_moved_back", 1,
                        std::string("The search went so far along a direction where the criterion is flat that rounding hid its slope, and "
                                    "it ended from a point nearer to its start") +
                            (*o.moved_search_tolerance > o.outer_tolerance
                                 ? ", with ten times the tolerance, because the slope was rounding before the tolerance was reached."
                                 : ".")});
  c.integral = o.integral;
  if (o.integral && !(std::abs(o.integral->change) <= 0.1))  // 0.2 on the scale of AIC, whose unit is 2
    c.events.push_back({certificate_event_kind::inexact_integral, "too_few_points", 1,
                        "With " + std::to_string(o.integral->check_points) + " points for each effect the logarithm of the likelihood at the "
                            "estimates " +
                            (std::isfinite(o.integral->change) ? "changes by " + number_text(o.integral->change) : "has no value") + ": " +
                            std::to_string(o.integral->points) + " points are too few. Fit again with more points."});
  if (o.lower_modes > 0)
    c.events.push_back({certificate_event_kind::inexact_integral, "points_at_a_lower_mode", o.lower_modes,
                        "In " + std::to_string(o.lower_modes) + " of the levels the points stand around a value of the effects that is not "
                            "the most likely one, and the logarithm of the likelihood can be much too low. Fit again from other starts."});
  if (o.left_out > 0)
    c.events.push_back({certificate_event_kind::fallback, left_out_directions, o.left_out,
                        "Directions that neither the data nor the penalties determine, left out of the criterion."});
  for (const int a : o.flat_start) {
    const penalty_coordinate& h = s.penalties.coordinates[static_cast<std::size_t>(a)];
    const penalized_block& block = s.penalties.blocks[static_cast<std::size_t>(h.block)];
    c.events.push_back({certificate_event_kind::flat_start, "flat_start", 1,
                        "The start given to " + quoted(outer_label(s.penalties, static_cast<std::size_t>(a))) + " of the " +
                            owner_text(block.equation, block.term) + " is where the criterion is flat, and the search may have missed a "
                            "lower point elsewhere. Leave this start out and compare the values of the criterion."});
  }
  for (const positive_mean& m : o.no_finite_mean) {
    const penalty_coordinate& of = s.penalties.coordinates[static_cast<std::size_t>(m.mean)];
    const penalized_block& block = s.penalties.blocks[static_cast<std::size_t>(of.block)];
    const auto k = static_cast<std::size_t>(of.hyperparameter);
    const std::string mean = quoted(hyperparameter_label(block, k)), shape = quoted(hyperparameter_label(block, k + 1));
    const bool gaussian = m.scale_step < 0.0;
    c.events.push_back({certificate_event_kind::fallback, "mean_without_estimate", 1,
                        "In the " + owner_text(block.equation, block.term) + ", " + shape + (gaussian ? " goes to 0" : " grows without end") +
                            " and " + mean + " has no finite estimate: the data do not tell the law of the effects from " +
                            (gaussian ? "a Gaussian one. Use a Gaussian effect, or hold " : "its limit, a Gumbel law. Hold ") + mean + "."});
  }
  for (const penalized_block& block : s.penalties.blocks) {
    if (!has_student_coupling(block.table) || block.sources.back().value) continue;  // a value held
    if (o.integral) {  // by points: the few rows are no matter, but the estimate has a lower end
      const double nu = hyperparameter_natural_value(block.table.hyperparameters.back(),
                                                     o.u[static_cast<std::size_t>(block.sources.back().coordinate)]);
      if (nu < 1.001 * least_coupling_nu_with_points)
        c.events.push_back({certificate_event_kind::inexact_integral, "coupling_nu_at_its_least", 1,
                            "The degrees of freedom `nu` of the Student t copula of " + owner_text(block.equation, block.term) +
                                " are at " + number_text(least_coupling_nu_with_points) +
                                ", the least that a fit by points estimates: below it the sum over the points can be too large. The "
                                "likelihood may be higher at a smaller value."});
      continue;
    }
    if (const double rows = median_rows(s.lowered, block); rows > 0.0 && rows < rows_for_student_coupling)
      c.events.push_back({certificate_event_kind::inexact_integral, "few_rows_for_student_coupling", 1,
                          "The levels of " + owner_text(block.equation, block.term) + " have a median of " + number_text(rows) +
                              " rows. With fewer than " + number_text(rows_for_student_coupling) +
                              " the Laplace approximation can find the degrees of freedom `nu` of their Student t copula too large, "
                              "and AIC can choose the Gaussian copula where the effects have a Student t one. More levels do not "
                              "change this."});
  }

  describe_boundary(s, o);
  // A coefficient that goes to infinity is not at the end of its domain: the state is that of the other numbers, and the
  // tables name it. Keep `o.boundary` parallel to `o.boundary_index` in case `make_certificate` is called again on `o`.
  std::vector<boundary_coordinate> hyper_boundary;
  std::vector<std::string> ends;  // without the correlations of effects that have gone
  for (std::size_t k = 0; k < o.boundary.size(); ++k)
    if (static_cast<std::size_t>(o.boundary_index[k]) < s.penalties.coordinates.size()) {
      const boundary_coordinate& entry = o.boundary[k];
      if (std::ranges::none_of(hyper_boundary, [&](const boundary_coordinate& other) {
            return other.owner == entry.owner && other.name == entry.name;
          }))
        hyper_boundary.push_back(entry);
      else
        continue;
      if (std::ranges::find(o.without_effect, o.boundary_index[k]) == o.without_effect.end())
        ends.push_back(entry.owner + ", " + quoted(entry.name));
    }
  c.boundary = hyper_boundary;
  const component_kind kind = s.lowered.law.components ? s.lowered.law.components->kind : component_kind::mixture;
  for (const closed_component& e : o.closed) c.boundary.push_back(table_entry(e, kind));
  for (const std::vector<int>& k : o.kinks) {
    std::string text;
    for (const int j : k)
      text += (text.empty() ? "" : " with ") + coordinate_text(s.lowered.coordinates[static_cast<std::size_t>(j)]);
    c.coefficients_at_kink.push_back(text);
  }

  using enum certificate_state;
  const auto say = [&](certificate_state state, const char* code, std::string reason) {
    c.state = state;
    c.reason_code = code;
    c.reason = std::move(reason) + ".";
  };
  const bool search_ended_well =
      marginal ? optimizers::optimizer_succeeded(o.criterion_search->status) : o.coefficient_search_ended_well;
  if (o.stopped || !search_ended_well) {
    say(not_converged,
        o.stopped ? "stopped_by_request"
        : marginal ? "criterion_search_not_converged"
                   : "coefficient_search_not_converged",
        (o.stopped ? "The progress function asked to stop the fit. " : "") +
            (marginal ? ending_text(*c.criterion_search, "the criterion")
                      : ending_text(c.coefficient_search, "the coefficients")) +
            (o.vanishing && !o.stopped ? vanishing_text(s, *o.vanishing) : "") +
            (marginal && !o.stopped ? scale_to_zero_text(s, o) : ""));
  } else if (!std::isfinite(o.value) || !std::isfinite(c.coefficient_search.value)) {
    say(unknown, "value_not_finite",
        "The function minimized has no finite value when it is computed again at the estimate");
  } else if (std::isnan(c.coefficient_search.decrement) || (marginal && std::isnan(c.criterion_search->decrement))) {
    say(unknown, "decrement_not_computed", "A decrement could not be computed at the estimate");
  } else if (!c.coefficient_curvature.positive_definite && o.curvature_has_factor_by_design) {
    say(unknown, "coefficient_curvature_not_positive_definite",
        "The curvature in the coefficients is not positive definite at the estimate");
  } else if (!o.coefficient_search_ended_well) {
    say(not_converged, "coefficient_search_not_converged",
        ending_text(c.coefficient_search, "the coefficients at the estimate"));
  } else if (!o.undetermined.empty()) {
    std::vector<std::string> names;
    for (const int j : o.undetermined) names.push_back(coordinate_text(s.lowered.coordinates[static_cast<std::size_t>(j)]));
    say(unknown, "estimates_not_determined",
        "The data and the penalties do not determine these coefficients apart: " + listed(names) +
            (o.left_out > 0 ? ". The criterion leaves these directions out, and its value is not to be compared with that of another model"
                            : ""));
  } else if (marginal && !w.curvature.positive_definite) {
    say(unknown,
        o.criterion_hessian.empty() ? "criterion_curvature_not_computed" : "criterion_curvature_not_positive_definite",
        o.criterion_hessian.empty() ? std::string("The second derivative of the criterion was not computed at the estimate")
                                    : "The second derivative of the criterion is not positive definite at the estimate" +
                                          (o.vanishing ? vanishing_text(s, *o.vanishing) : ""));
  } else if (!hyper_boundary.empty()) {
    say(boundary, "at_boundary",
        "The criterion no longer changes along: " + listed(ends) +
            (o.without_effect.empty() ? "" : ". Some joined effects are 0: nothing determines their correlations, which are left at 0"));
  } else if (!o.curvature_has_factor_by_design) {
    say(converged, "converged_with_kinks",
        "The search over the coefficients converged. A penalty has kinks at which the curvature does not exist, "
        "so there are no standard errors");
  } else {
    say(converged, marginal && o.u.empty() ? "nothing_on_criterion" : "converged",
        marginal && o.u.empty() ? "The search over the coefficients converged, and the criterion has nothing else "
                                  "to search"
        : marginal              ? "The criterion has a minimum at the estimate"
                                : "The penalized likelihood has a maximum at the estimate");
  }
  if (c.state == converged && !o.infinite.empty()) {
    c.reason_code = "estimate_at_infinity";
    c.reason.clear();
  }
  if (!o.closed.empty()) {
    if (!c.reason.empty()) c.reason.pop_back();  // the full stop
    c.reason += closed_text(o.closed, kind) + ".";
    if (std::ranges::any_of(o.closed, &closed_component::unbounded)) {
      c.state = not_converged;
      c.reason_code = "component_unbounded";
    } else if (c.state == converged) {
      c.state = boundary;
      c.reason_code = "component_at_boundary";
    }
  }
  if (s.common_places) certify_common_places(s, o, w, c);
  return c;
}

}  // namespace laplace::model::detail_fit
