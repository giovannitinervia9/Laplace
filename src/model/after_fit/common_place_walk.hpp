// One number of a model moved while the places of break-points common to all the rows are searched again, for profile() and
// confidence_intervals(). Private to src/model.
#pragma once

#include "coefficient_restricted_fit.hpp"
#include "common_places.hpp"

#include "../break_point_values.hpp"

#include <laplace/engine/common_break_points.hpp>

namespace laplace::model::detail_fit {

class common_place_walk final : public profile_walk {
 public:
  common_place_walk(const fitted_model_data& d, opened_places& opened, const moved_number& number, double level, int budget,
                    const fit_progress_callback& progress)
      : profile_walk(number.coordinate < 0 ? d.certificate.criterion_search->tolerance : d.certificate.coefficient_search.tolerance, level,
                     number.coordinate < 0 && number.index < hypers_of(opened) ? longest_hyper_step : infinite),
        opened_(opened), hyper_(number.coordinate < 0 && number.index < hypers_of(opened) ? static_cast<int>(number.index) : -1),
        by_criterion_(number.coordinate < 0), progress_(progress) {
    const engine::common_break_point_problem& p = opened.search.problem;
    if (hyper_ < 0) coordinate_ = by_criterion_ ? d.on_criterion[number.index - hypers_of(opened)] : number.coordinate;
    if (!by_criterion_) refuse_restricted_coefficient(d, static_cast<std::size_t>(coordinate_), p.penalties);
    for (const lowered_break_point& b : opened.setup.lowered.break_points)
      for (int k = 0; k < b.count; ++k) places_of_.push_back({working_coordinate(b, k), b.kind == break_point_change::slope});
    opened.search.options.inner.max_iterations = opened.search.options.outer.max_iterations = budget;
    opened.search.options.trace = [this](const engine::common_break_point_progress& at) { return ask(at); };

    estimate_ = hyper_ >= 0 ? d.u[number.index] : opened.found.x[static_cast<std::size_t>(coordinate_)];
    from_[estimate_] = {opened.found.place, opened.found.x, opened.found.hyperparameter};
    const profile_place& at = compute(estimate_);
    if (at.state != "estimated")
      throw model_error(model_error_code::not_applicable, {}, "the function has no value at the estimate when it is computed again");
    lowest_ = at.value;
    if (by_criterion_) {
      const double variance = d.criterion_covariance.empty() ? 0.0 : d.criterion_covariance[number.index * (d.u.size() + 1)];
      if (variance > 0.0) scale_ = std::sqrt(variance);
      else flat_side_ = side_of_boundary(d, number.index, at.slope);
    } else if (at.curvature > 0.0 && std::isfinite(at.curvature)) {
      scale_ = 1.0 / std::sqrt(at.curvature);
    }
  }

 private:
  struct start {
    std::vector<numbers> place;
    numbers x, hyperparameter;  // all of them, the number that moves included
  };
  struct place_coordinate {
    int coordinate = -1;
    bool slope = false;
  };

  static std::size_t hypers_of(const opened_places& o) { return o.search.problem.hyperparameters.size(); }

  optimizers::optimizer_request ask(const engine::common_break_point_progress& at) {
    if (progress_ && progress_({.phase = by_criterion_ ? fit_phase::criterion_search : fit_phase::coefficient_search,
                                .iteration = ++computed_, .value = at.value,
                                .elapsed_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - began_).count()}) ==
                         fit_request::stop)
      throw model_error(model_error_code::unsupported_combination, {}, "the search of an interval or of a profile cannot be stopped in this version",
                        "Throw an exception to abandon it");
    return optimizers::optimizer_request::proceed;
  }

  const profile_place& compute(double t) override {
    // from the nearest value that has a fit
    const auto above = from_.lower_bound(t);
    auto nearest = above == from_.end() ? std::prev(above) : above;
    if (above != from_.end() && above != from_.begin() && t - std::prev(above)->first < above->first - t) nearest = std::prev(above);
    const start& s = nearest->second;

    engine::common_break_point_problem p = opened_.search.problem;
    for (std::size_t i = 0; i < p.terms.size(); ++i) p.terms[i].start = s.place[i];
    p.start = s.x, p.hyperparameter_start = s.hyperparameter;
    if (hyper_ >= 0) {
      hold_hyperparameter(p, t);
    } else {
      p.start[static_cast<std::size_t>(coordinate_)] = t;
      p.fixed.push_back(coordinate_);
      std::erase(p.on_criterion, coordinate_);
    }
    if (!by_criterion_) {  // the numbers on the criterion stay at their estimates
      p.marginal = false;
      for (const int c : p.on_criterion)
        if (!moves_a_slope(c)) p.fixed.push_back(c);
      p.on_criterion.clear();
      for (engine::common_break_point_term& term : p.terms)  // no determinant counts the place of a jump
        if (term.kind != engine::break_point_kind::slope)
          for (engine::common_break_point_change& change : term.change) change.working_entry = -1;
    }
    const engine::common_break_points r = engine::find_common_break_points<engine::law_table>(p, opened_.search.options);
    profile_place& out = places_[t] = {};
    using enum engine::common_break_point_status;
    if (r.status == fit_failed || r.status == not_settled || r.status == stopped) return out;

    start end{r.place, r.x, r.hyperparameter};
    if (hyper_ >= 0) end.hyperparameter.insert(end.hyperparameter.begin() + hyper_, t);
    out = derivatives_at(p.build(r.spec), r, end);
    if (out.state == "estimated") {
      from_[t] = std::move(end);
      if (out.value < lowest_ - 10.0 * tolerance_) out.state = "below_the_fit";  // never at the estimate, where lowest_ is NaN
    }
    return out;
  }

  // of the function of all the numbers, at the places found
  profile_place derivatives_at(const engine::row_model& model, const engine::common_break_points& r, const start& at) const {
    const engine::common_break_point_problem& all = opened_.search.problem;
    std::vector<int> on = all.on_criterion, fixed = all.fixed;
    std::size_t i = 0;  // a place at a limit, or that the data do not locate, does not move with the others
    for (std::size_t term = 0; term < r.at_limit.size(); ++term)
      for (std::size_t k = 0; k < r.at_limit[term].size(); ++k, ++i)
        if (places_of_[i].slope && (r.at_limit[term][k] || !r.located[term][k]) &&
            std::ranges::find(fixed, places_of_[i].coordinate) == fixed.end()) {
          std::erase(on, places_of_[i].coordinate);
          fixed.push_back(places_of_[i].coordinate);
        }
    profile_place out;
    if (by_criterion_) {
      engine::law_criterion c(model, all.penalties, all.hyperparameters, on, fixed, at.x, opened_.search.options.inner);
      if (opened_.search.options.configure) opened_.search.options.configure(c);
      if (!opened_.setup.counted.empty()) c.count_held_coordinates(opened_.setup.counted);
      out.u = at.hyperparameter;
      for (const int j : on) out.u.push_back(at.x[static_cast<std::size_t>(j)]);
      const std::size_t moved = hyper_ >= 0 ? static_cast<std::size_t>(hyper_)
                                            : at.hyperparameter.size() + static_cast<std::size_t>(std::ranges::find(on, coordinate_) - on.begin());
      add_criterion_derivatives(c, moved, numbers_beside(out.u.size(), moved), out);
      return out;
    }
    numbers natural(all.hyperparameters.size());
    for (std::size_t a = 0; a < natural.size(); ++a) natural[a] = all.hyperparameters[a].map.inverse(at.hyperparameter[a]);
    std::vector<int> held = fixed;
    for (const int j : on)
      if (!moves_a_slope(j)) held.push_back(j);
    engine::law_objective<optimizers::sparse_curvature_matrix> whole(model, all.penalties, natural,
                                                                     engine::row_curvature::observed_else_expected, held);
    numbers y;
    const restricted_place p =
        restricted_place_at(whole, optimizers::optimizer_point(host_copy(at.x)), held, static_cast<std::size_t>(coordinate_), y);
    if (!p.available) return out;
    out.value = p.values.value, out.slope = p.values.slope, out.curvature = 1.0 / p.values.variance;
    out.state = "estimated";
    return out;
  }

  bool moves_a_slope(int j) const {
    return std::ranges::any_of(places_of_, [&](const place_coordinate& p) { return p.slope && p.coordinate == j; });
  }

  // the hyperparameter hyper_ becomes a value of the penalties that read it
  void hold_hyperparameter(engine::common_break_point_problem& p, double t) const {
    const auto a = static_cast<std::ptrdiff_t>(hyper_);
    const double value = p.hyperparameters[static_cast<std::size_t>(hyper_)].map.inverse(t);
    for (engine::penalty_term& term : p.penalties) {
      for (int& c : term.design_coefficients) {
        if (c == hyper_)
          throw model_error(model_error_code::not_applicable, {},
                            "a coefficient of explanatory variables on a hyperparameter has only the Wald interval beside common break-points");
        if (c > hyper_) --c;
      }
      if (term.theta_value.size() < term.theta_source.size()) term.theta_value.resize(term.theta_source.size(), 0.0);
      for (std::size_t j = 0; j < term.theta_source.size(); ++j) {
        if (term.theta_source[j] == hyper_) term.theta_source[j] = -1, term.theta_value[j] = value;
        else if (term.theta_source[j] > hyper_) --term.theta_source[j];
      }
    }
    p.hyperparameters.erase(p.hyperparameters.begin() + a);
    p.hyperparameter_start.erase(p.hyperparameter_start.begin() + a);
  }

  opened_places& opened_;
  int hyper_ = -1, coordinate_ = -1;  // one of the two
  bool by_criterion_;
  const fit_progress_callback& progress_;
  std::vector<place_coordinate> places_of_;  // of every break-point, term after term
  std::map<double, start> from_;
  int computed_ = 0;
  std::chrono::steady_clock::time_point began_ = std::chrono::steady_clock::now();
};

}  // namespace laplace::model::detail_fit
