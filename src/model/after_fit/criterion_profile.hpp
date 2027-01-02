// The search along one number of a fit, and that number on the marginal criterion, shared by profile() and
// confidence_intervals(). Private to src/model.
#pragma once

#include "../fit_setup.hpp"

#include <laplace/dense/dense.hpp>
#include <laplace/math/normal.hpp>
#include <laplace/model/profile.hpp>
#include <laplace/optimizers/minimize.hpp>
#include <laplace/optimizers/newton.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace laplace::model::detail_fit {

inline constexpr double infinite = std::numeric_limits<double>::infinity();

inline optimizers::optimizer_vector host_copy(const numbers& v) {
  optimizers::optimizer_vector o("laplace::model::profile", v.size());
  std::ranges::copy(v, o.data());
  return o;
}

struct moved_number {
  std::size_t index = 0;                  // in the numbers of the criterion
  std::function<double(double)> natural;  // from the number of the criterion
  bool negated = false;                   // it is minus the coefficient of the description
  int coordinate = -1;                    // of an integrated coefficient, which is not on the criterion
};

// an integrated coefficient is refused, unless `integrated_too`
moved_number find_number(const fitted_model_data& d, const fitted_quantity& p, bool integrated_too = false);

// the coordinate behind a constant parameter: the one on the criterion, or the only one it has; -1 with several
int constant_coordinate(const fitted_model_data& d, const std::string& parameter);

// the numbers that move along a profile of the number `moved`: all the others, without those of `held`
inline std::vector<std::size_t> numbers_beside(std::size_t n, std::size_t moved, const std::vector<char>& held = {}) {
  std::vector<std::size_t> out;
  for (std::size_t a = 0; a < n; ++a)
    if (a != moved && (held.empty() || !held[a])) out.push_back(a);
  return out;
}

// the criterion as a function of the other numbers
struct other_numbers {
  using curvature_type = optimizers::dense_curvature_matrix;
  engine::law_criterion& criterion;
  const std::vector<std::size_t>& others;
  numbers u;

  std::size_t full(std::size_t i) const { return others[i]; }
  optimizers::optimizer_vector at(const optimizers::optimizer_point& v) {
    for (std::size_t i = 0; i < v.extent(0); ++i) u[full(i)] = v(i);
    return host_copy(u);
  }
  // the bounds of the step in the search of the fit
  double max_component_step(int i) const { return criterion.max_component_step(static_cast<int>(full(static_cast<std::size_t>(i)))); }
  double value(const optimizers::optimizer_point& v) { return criterion.value(at(v)); }
  double value_gradient(const optimizers::optimizer_point& v, const optimizers::optimizer_vector& g) {
    const optimizers::optimizer_vector all("laplace::model::profile_gradient", u.size());
    const double f = criterion.value_gradient(at(v), all);
    for (std::size_t i = 0; i < g.extent(0); ++i) g(i) = all(full(i));
    return f;
  }
  double value_gradient_curvature(const optimizers::optimizer_point& v, const optimizers::optimizer_vector& g,
                                  curvature_type& H) {
    const optimizers::optimizer_vector all("laplace::model::profile_gradient", u.size());
    curvature_type whole("laplace::model::profile_curvature", u.size(), u.size());
    const double f = criterion.value_gradient_curvature(at(v), all, whole);
    for (std::size_t i = 0; i < g.extent(0); ++i) {
      g(i) = all(full(i));
      for (std::size_t j = 0; j < g.extent(0); ++j) H(i, j) = whole(full(i), full(j));
    }
    return f;
  }
};
static_assert(optimizers::component_step_objective<other_numbers>);

struct profile_place {
  numbers u;
  double value = nan, slope = nan, curvature = nan;
  std::vector<std::size_t> beside;  // the numbers that were minimized over
  numbers tangent;  // their derivatives at the minimum
  std::string state = "not_converged";
};

inline numbers tangent_of(const optimizers::dense_curvature_matrix& h, std::size_t moved, const std::vector<std::size_t>& others) {
  const std::size_t m = others.size();
  numbers out(m, 0.0);
  if (m == 0) return out;
  optimizers::dense_curvature_matrix a("laplace::model::profile_block", m, m), l("laplace::model::profile_factor", m, m),
      b("laplace::model::profile_tangent", m, 1);
  for (std::size_t i = 0; i < m; ++i) {
    b(i, 0) = -h(others[i], moved);
    for (std::size_t j = 0; j < m; ++j) a(i, j) = h(others[i], others[j]);
  }
  if (!dense::cholesky_decomposition(a, l).success || !dense::cholesky_solve(l, b).success) return out;
  for (std::size_t i = 0; i < m; ++i) out[i] = b(i, 0);
  return out;
}

inline void add_criterion_derivatives(engine::law_criterion& c, std::size_t moved, const std::vector<std::size_t>& others, profile_place& p) {
  const std::size_t n = p.u.size();
  const optimizers::optimizer_vector g("laplace::model::profile_gradient", n);
  optimizers::dense_curvature_matrix h("laplace::model::profile_curvature", n, n);
  p.value = c.value_gradient_curvature(host_copy(p.u), g, h);
  if (!std::isfinite(p.value)) return;
  p.beside = others, p.tangent = tangent_of(h, moved, others);
  p.slope = g(moved);  // along the path of the minima: the rest of the gradient enters only at the second order
  p.curvature = h(moved, moved);
  for (std::size_t i = 0; i < p.tangent.size(); ++i) {
    const std::size_t k = others[i];
    p.slope += p.tangent[i] * g(k);
    p.curvature += p.tangent[i] * h(k, moved);
  }
  p.state = "estimated";
}

// The longest step along a hyperparameter, whose free scale is a logarithm or an inverse hyperbolic tangent: a factor of 55 in
// a standard deviation, of 3000 in the distance of a correlation from 1. The standard error of a number that the data do
// not determine is longer, and would lead to places where the criterion is only rounding.
inline constexpr double longest_hyper_step = 4.0;
// Whether the function no longer reaches the bound on this side: over a step of at least two standard errors, or of the
// longest step, it rises by rounding only, or by less than 1e-4 of the distance `left` to the bound, with a slope that would not add more.
inline bool flat_to_the_domain_end(double rise, double slope, double length, double scale, double longest_step, double left,
                                   double tolerance) {
  if (length < std::min(2.0 * scale, 0.999 * longest_step)) return false;
  return rise <= 10.0 * tolerance || (rise <= 1e-4 * left && slope * length <= 1e-4 * left);
}
// below this step, in standard errors, a search gives up beyond which no place has a minimum
inline constexpr double shortest_step = 1e-3;

struct interval_end {
  double free = nan;
  std::string state = "not_found";
};

// The places visited along one number, the ends of its interval and the places between them. A derived class computes a
// place, and gives the one at the estimate first.
class profile_walk {
 public:
  virtual ~profile_walk() = default;

  double signed_root(double t) const {
    const double r = std::sqrt(std::max(0.0, 2.0 * (places_.at(t).value - lowest_)));
    return t < estimate_ ? -r : r;
  }
  const std::map<double, profile_place>& places() const { return places_; }
  double lowest() const { return lowest_; }
  const profile_place& at(double t) {
    const auto i = places_.find(t);
    return i != places_.end() ? i->second : compute(t);
  }
  double estimate() const { return estimate_; }
  double scale() const { return scale_; }
  int flat_side() const { return flat_side_; }
  double longest_step() const { return longest_step_; }
  double tolerance() const { return tolerance_; }

  interval_end find_end(int side) {
    double inside = estimate_, latest = estimate_, outside = nan, reach = std::min(2.0 * scale_, longest_step_);
    for (int k = 0; k < 40; ++k) {
      const double root = std::abs(signed_root(latest)), slope = side * places_.at(latest).slope;
      double step = root > 0.0 && slope > 0.0 ? (bound_ - root) * root / slope
                    : flat_side_ == 0         ? bound_ * scale_
                                              : reach;
      double t = latest + side * step;
      const bool bracketed = !std::isnan(outside);
      if (side * (t - inside) <= 0.0 || (bracketed && side * (outside - t) <= 0.0))
        t = bracketed ? 0.5 * (inside + outside) : inside + side * reach;
      if (std::abs(t - inside) > reach) t = inside + side * reach;
      if (t == inside || t == outside) return {inside, "found"};
      const double before = places_.at(inside).value, length = std::abs(t - inside);
      const profile_place& p = compute(t);
      if (p.state == "below_the_fit") return {nan, p.state};
      if (p.state != "estimated") {
        reach = 0.5 * length, latest = inside;
        if (reach < shortest_step * scale_) return {nan, "no_fit_beyond"};
        continue;
      }
      const double r = std::abs(signed_root(t));
      if (std::abs(r - bound_) <= std::max(1e-8, tolerance_)) return {t, "found"};
      latest = t;
      if (r > bound_) {
        outside = t;
        continue;
      }
      inside = t;
      if (bracketed) continue;
      const double left = 0.5 * bound_ * bound_ - (p.value - lowest_);
      if ((flat_side_ == 0 || flat_side_ == side) &&
          flat_to_the_domain_end(p.value - before, side * p.slope, length, scale_, longest_step_, left, tolerance_))
        return {side * infinite, "domain_end"};
      reach = std::min(std::max(reach, 2.0 * length), longest_step_);
    }
    return {};
  }

  // about `count` places, evenly spread in the signed root between the first and the last ones that are within the bound
  void fill(int count) {
    std::vector<std::pair<double, double>> knots;  // signed root, free value
    for (const auto& [t, p] : places_)
      if (p.state == "estimated" && std::abs(signed_root(t)) <= bound_ + 1e-6 &&
          (knots.empty() || signed_root(t) > knots.back().first))
        knots.emplace_back(signed_root(t), t);
    if (knots.size() < 2) return;
    for (int k = 1; k <= count; ++k) {
      const double r = knots.front().first + (knots.back().first - knots.front().first) * k / (count + 1.0);
      if (std::abs(r) < 1e-3) continue;  // the estimate, which is there
      const auto above = std::ranges::upper_bound(knots, r, {}, &std::pair<double, double>::first);
      const auto below = above - 1;
      const double t = below->second + (above->second - below->second) * (r - below->first) / (above->first - below->first);
      if (!places_.contains(t)) compute(t);
    }
  }

 protected:
  profile_walk(double tolerance, double level, double longest_step)
      : tolerance_(tolerance), bound_(math::Phi_inv(0.5 * (1.0 + level))), longest_step_(longest_step) {}
  virtual const profile_place& compute(double t) = 0;  // keeps the place in places_

  double tolerance_, bound_, longest_step_;
  double scale_ = 1.0;  // the standard error, or 1 at a boundary
  int flat_side_ = 0;   // at a boundary: the side where the criterion no longer changes
  double estimate_ = nan, lowest_ = nan;
  std::map<double, profile_place> places_;
};

// The side to which a number at a boundary goes, as the fit found it: the slope there can be rounding. The sign of the slope
// where the certificate does not tell it.
inline int side_of_boundary(const fitted_model_data& d, std::size_t a, double slope) {
  const std::size_t hypers = d.penalties.coordinates.size();
  std::string owner, name;
  bool negated = false;
  if (a < hypers) {
    const penalty_coordinate& h = d.penalties.coordinates[a];
    const penalized_block& b = d.penalties.blocks[static_cast<std::size_t>(h.block)];
    owner = owner_text(b.equation, b.term), name = outer_label(d.penalties, a);
  } else {
    const lowered_coordinate& c = d.lowered.coordinates[static_cast<std::size_t>(d.on_criterion[a - hypers])];
    owner = owner_text(c.equation, c.term), name = c.label, negated = c.negated;
  }
  for (const boundary_coordinate& b : d.certificate.boundary)
    if (b.direction != 0 && b.owner == owner && b.name == name) return negated ? -b.direction : b.direction;
  return slope > 0.0 ? -1 : 1;
}

// a number on the marginal criterion
class profile_search final : public profile_walk {
 public:
  profile_search(engine::law_criterion& c, const fitted_model_data& d, std::size_t moved, const profile_request& request,
                 const fit_progress_callback& progress)
      : profile_walk(d.certificate.criterion_search->tolerance, request.level, step_limit(d, moved)),
        c_(c), moved_(moved), all_others_(numbers_beside(d.u.size(), moved)),
        others_inside_(numbers_beside(d.u.size(), moved, at_boundary(d))), progress_(progress) {
    newton_.stop_rule.tolerance = tolerance_;
    newton_.max_iterations = request.iteration_budget;
    const bool is_hyper = moved < d.u.size() - d.on_criterion.size();
    const double unit = is_hyper ? units_of_hyperparameters(d.penalties)[moved] : 1.0;
    const double variance = d.criterion_covariance.empty() || reaches_end(d.equation_ends, moved)
                                ? 0.0
                                : d.criterion_covariance[moved * (d.u.size() + 1)];
    const profile_place at = place_at(d.u, false);  // already a minimum
    if (at.state != "estimated")
      throw model_error(model_error_code::not_applicable, {},
                        "the criterion has no value at the estimate when it is computed again");
    estimate_ = d.u[moved], lowest_ = at.value, places_[estimate_] = at;
    if (variance > 0.0) scale_ = std::sqrt(variance);
    else scale_ = unit, flat_side_ = side_of_boundary(d, moved, at.slope);
  }

  // of a recursion: whether another start reaches a lower value at an end
  bool another_start_is_lower(double t) {
    c_.set_recursion_starts(true);
    (void)c_.value(host_copy(places_.at(t).u));
    const bool lower = c_.last_branch_switch();
    c_.set_recursion_starts(false);
    return lower;
  }

 private:
  // Far out at a boundary the derivatives along a number are rounding, and a search over it can fail: then it stays there.
  static std::vector<char> at_boundary(const fitted_model_data& d) {
    const std::size_t n = d.u.size();
    std::vector<char> out(n, 0);
    if (!d.criterion_covariance.empty())
      for (std::size_t a = 0; a < n; ++a) out[a] = d.criterion_covariance[a * (n + 1)] == 0.0;
    return out;
  }
  static double step_limit(const fitted_model_data& d, std::size_t moved) {
    if (moved >= d.u.size() - d.on_criterion.size()) return infinite;
    return longest_hyper_step * units_of_hyperparameters(d.penalties)[moved];
  }
  const profile_place& compute(double t) override {
    const auto above = places_.lower_bound(t);  // the nearest place with an estimate gives the start
    const profile_place* from = nullptr;
    double distance = infinite;
    for (auto i = above; i != places_.end(); ++i)
      if (i->second.state != "not_converged") {
        from = &i->second, distance = i->first - t;
        break;
      }
    for (auto i = above; i != places_.begin();)
      if ((--i)->second.state != "not_converged") {
        if (t - i->first < distance) from = &i->second;
        break;
      }
    numbers u = from->u;
    const double dt = t - u[moved_];
    double largest = 0.0;
    for (const double v : from->tangent) largest = std::max(largest, std::abs(v * dt));
    if (largest <= 4.0)
      for (std::size_t i = 0; i < from->tangent.size(); ++i) u[from->beside[i]] += from->tangent[i] * dt;
    u[moved_] = t;
    profile_place& p = places_[t] = place_at(u, true);
    if (p.state == "estimated" && p.value < lowest_ - 10.0 * tolerance_) p.state = "below_the_fit";
    return p;
  }

  // with `search`, the other numbers of `start` are where their search begins
  profile_place place_at(const numbers& start, bool search) {
    profile_place p{.u = start};
    if (!search) add_criterion_derivatives(c_, moved_, all_others_, p);
    else if (!minimize_over(all_others_, p) && others_inside_.size() < all_others_.size()) minimize_over(others_inside_, p);
    if (p.state != "estimated") return p;
    if (progress_ && progress_({.phase = fit_phase::criterion_search, .iteration = ++computed_, .value = p.value,
                                .elapsed_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - began_).count()}) ==
                         fit_request::stop)
      throw model_error(model_error_code::unsupported_combination, {}, "a profile cannot be stopped in this version",
                        "Ask for fewer points, or throw an exception to abandon it");
    return p;
  }

  bool minimize_over(const std::vector<std::size_t>& others, profile_place& p) {
    if (!others.empty()) {
      other_numbers f{c_, others, p.u};
      numbers rest;
      for (const std::size_t a : others) rest.push_back(p.u[a]);
      const optimizers::optimizer_report r = optimizers::minimize(newton_, f, optimizers::optimizer_point(host_copy(rest)));
      if (!optimizers::optimizer_succeeded(r.status)) return false;
      for (std::size_t i = 0; i < others.size(); ++i) p.u[others[i]] = r.point(i);
    }
    add_criterion_derivatives(c_, moved_, others, p);
    return p.state == "estimated";
  }

  engine::law_criterion& c_;
  std::size_t moved_;
  std::vector<std::size_t> all_others_, others_inside_;  // the second without those at a boundary
  const fit_progress_callback& progress_;
  optimizers::newton_optimizer<> newton_;
  int computed_ = 0;
  std::chrono::steady_clock::time_point began_ = std::chrono::steady_clock::now();
};

struct opened_criterion {
  fit_setup setup;
  std::unique_ptr<engine::law_criterion> criterion;
};

std::unique_ptr<opened_criterion> open_criterion(const fitted_model& fit, const data_table& data);

}  // namespace laplace::model::detail_fit
