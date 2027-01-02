// The fits of a model with one integrated coefficient held, shared by profile() and confidence_intervals(). Private to
// src/model.
#pragma once

#include "criterion_profile.hpp"
#include "../name_list.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <map>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace laplace::model::detail_fit {

struct restricted_place {
  engine::restricted_fit_values values;
  bool available = false;
};

inline void refuse_centered_penalized(const fitted_model_data& d, std::size_t j, const model_error_place& place = {}) {
  const auto entry = std::ranges::find(d.centred, static_cast<int>(j), &centred_intercept::coordinate);
  if (entry == d.centred.end()) return;
  for (const lowered_centered_columns& r : d.lowered.centered) {
    const bool has = std::ranges::any_of(entry->means, [&](const auto& m) {
      return std::ranges::binary_search(r.coordinates, m.first);
    });
    if (!has) continue;
    const lowered_coordinate& coord = d.lowered.coordinates[j];
    const lowered_term& term = d.lowered.terms[static_cast<std::size_t>(r.term)];
    const bool is_constant = coord.label.empty() || coord.label == "intercept";
    const std::string subject = is_constant
                                    ? "the constant of " + detail_names::quoted(coord.equation)
                                    : "the coefficient " + detail_names::quoted(coord.label) + " of " +
                                          detail_names::quoted(coord.equation);
    const std::string computed = is_constant ? "computes the constant" : "computes it";
    throw model_error(model_error_code::not_applicable, place,
                      subject + " has no profile and no interval by refitting, because the fit subtracts the means of the columns of " +
                          detail_names::quoted(term.term) + " and " + computed + " from the other coefficients",
                      "Ask for its Wald interval, or write `standardize = FALSE` in that term");
  }
}

inline void refuse_restricted_coefficient(const fitted_model_data& d, std::size_t j,
                                          const std::vector<engine::penalty_term>& terms) {
  refuse_centered_penalized(d, j);
  if (std::ranges::any_of(d.centred, [&](const centred_intercept& c) { return c.coordinate == static_cast<int>(j); }))
    throw model_error(model_error_code::not_applicable, {},
                      "a coefficient shown with the means of the smooths beside it is a sum of coordinates, and has no single-coordinate "
                      "restricted fit");
  if (d.at_kink[j])
    throw model_error(model_error_code::not_applicable, {}, "a coefficient at the kink of its penalty has no restricted fit");
  if (d.closed[j])
    throw model_error(model_error_code::not_applicable, {}, "a coefficient of a component that has closed has no restricted fit");
  for (const engine::penalty_term& t : terms)
    if (t.penalty->kinks() != penalty::penalty_kink_geometry::none)
      throw model_error(model_error_code::not_applicable, {},
                        "a restricted fit for a coefficient under a kinked penalty is not computed in this version");
}

template <class Objective>
restricted_place restricted_place_at(Objective& whole, const optimizers::optimizer_point& point,
                                     const std::vector<int>& held, std::size_t j, numbers& y) {
  const std::size_t n = point.extent(0);
  const optimizers::optimizer_vector g("laplace::model::ci_gradient", n);
  const double val = whole.value_gradient(point, g);
  if (!std::isfinite(val)) return {};
  double variance = 0.0, slope = g(j);
  try {
    engine::factorized_inner_curvature<engine::law_table> k(whole, point, held);
    numbers e(n, 0.0);
    e[j] = 1.0;
    y = k.inverse_curvature_times(std::move(e));
    variance = y[j];
    double yg = 0.0;
    for (std::size_t i = 0; i < n; ++i) yg += y[i] * g(i);
    slope = yg / y[j];
  } catch (const std::invalid_argument&) {
    // curvature not positive definite: variance 0, slope g_j, y unchanged from start
  }
  return {{.value = val, .slope = slope, .variance = variance}, true};
}

// Restricted fits for one integrated coefficient j, with the numbers on the criterion held at their estimates.
class coefficient_restricted_fit {
 public:
  coefficient_restricted_fit(const fitted_model_data& d, const fit_setup& setup, std::size_t j, int budget,
                             const fit_progress_callback& progress)
      : j_(j), progress_(progress), tolerance_(d.certificate.coefficient_search.tolerance) {
    const std::vector<engine::penalty_term> terms = make_lowered_penalty_terms(setup.penalties, 0);
    refuse_restricted_coefficient(d, j, terms);
    const std::vector<engine::penalty_hyperparameter> hyper = lowered_outer_hyperparameters(setup.penalties);
    numbers nat(hyper.size());
    for (std::size_t a = 0; a < hyper.size(); ++a) nat[a] = hyper[a].map.inverse(d.u[a]);
    held_ = setup.fixed;
    held_.insert(held_.end(), setup.on_criterion.begin(), setup.on_criterion.end());
    for (std::size_t k = 0; k < d.closed.size(); ++k)  // held as in the fit: the likelihood is flat along them
      if (d.closed[k] && d.roles[k] == integrated) held_.push_back(static_cast<int>(k));
    std::vector<int> held_restricted = held_;
    held_restricted.push_back(static_cast<int>(j));
    restricted_.emplace(setup.model, terms, nat, engine::row_curvature::observed_else_expected, held_restricted);
    whole_.emplace(setup.model, terms, nat, engine::row_curvature::observed_else_expected, held_);
    newton_.stop_rule.tolerance = tolerance_;
    newton_.max_iterations = budget;

    estimate_ = d.x[j];
    const stored at = evaluate_at(d.x, {}, false);
    if (!at.place.available)
      throw model_error(model_error_code::not_applicable, {}, "the objective has no value at the estimate when it is computed again");
    places_[estimate_] = at;
    if (at.place.values.variance > 0.0) scale_ = std::sqrt(at.place.values.variance);
  }

  restricted_place at(double t) {
    if (const auto i = places_.find(t); i != places_.end()) return i->second.place;
    const auto above = places_.lower_bound(t);
    const stored* from = nullptr;
    double distance = infinite;
    for (auto i = above; i != places_.end(); ++i)
      if (i->second.place.available) {
        from = &i->second, distance = i->first - t;
        break;
      }
    for (auto i = above; i != places_.begin();)
      if ((--i)->second.place.available) {
        if (t - i->first < distance) from = &i->second;
        break;
      }
    numbers start = from->x;
    const double dt = t - start[j_];
    if (from->y.size() == start.size() && from->y[j_] != 0.0 && std::isfinite(from->y[j_]))
      for (std::size_t i = 0; i < start.size(); ++i) start[i] += dt * from->y[i] / from->y[j_];
    start[j_] = t;
    stored s = evaluate_at(start, from->y, true);
    places_[t] = s;
    return s.place;
  }

  double estimate() const { return estimate_; }
  double scale() const { return scale_; }
  double tolerance() const { return tolerance_; }

 private:
  struct stored {
    numbers x, y;
    restricted_place place;
  };

  stored evaluate_at(const numbers& start, const numbers& start_y, bool search) {
    stored out;
    optimizers::optimizer_point point(host_copy(start));
    if (search) {
      const engine::inner_fit_report r = engine::fit_inner(*restricted_, point, newton_);
      if (!optimizers::optimizer_succeeded(r.optimizer.status) || !std::isfinite(r.optimizer.value)) return out;
      point = r.optimizer.point;
    }
    out.y = start_y;
    out.place = restricted_place_at(*whole_, point, held_, j_, out.y);
    if (!out.place.available) return out;
    const std::size_t n = point.extent(0);
    out.x.assign(point.data(), point.data() + n);
    if (progress_ && progress_({.phase = fit_phase::coefficient_search,
                                .iteration = ++computed_,
                                .value = out.place.values.value,
                                .elapsed_seconds =
                                    std::chrono::duration<double>(std::chrono::steady_clock::now() - began_).count()}) ==
                         fit_request::stop)
      throw model_error(model_error_code::unsupported_combination, {}, "the search of an interval or of a profile cannot be stopped in this version",
                        "Throw an exception to abandon it");
    return out;
  }

  std::size_t j_;
  const fit_progress_callback& progress_;
  double tolerance_, estimate_ = nan, scale_ = 1.0;
  std::vector<int> held_;
  std::optional<engine::law_objective<optimizers::sparse_curvature_matrix>> restricted_, whole_;
  optimizers::newton_optimizer<> newton_;
  std::map<double, stored> places_;
  int computed_ = 0;
  std::chrono::steady_clock::time_point began_ = std::chrono::steady_clock::now();
};

}  // namespace laplace::model::detail_fit
