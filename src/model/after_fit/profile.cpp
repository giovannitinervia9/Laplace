// profile(): the criterion of a fit minimized over its other numbers, along one of them.
//
// With V_p(t) that minimum and V its value at the estimate, the signed root r(t) = +-sqrt(2 (V_p(t) - V)) is close to a
// straight line. The ends of the interval solve |r| = z by Newton's method, with dr/dt = V_p'(t) / r and V_p'(t) the
// derivative of the criterion in t at the minimum, inside a bracket.
#include "../fit_setup.hpp"
#include "../name_list.hpp"

#include <laplace/dense/dense.hpp>
#include <laplace/math/normal.hpp>
#include <laplace/model/link_value.hpp>
#include <laplace/model/profile.hpp>
#include <laplace/optimizers/minimize.hpp>
#include <laplace/optimizers/newton.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>
#include <map>
#include <stdexcept>
#include <utility>

namespace laplace::model {

namespace {

using namespace detail_fit;
using code = model_error_code;
using detail_names::quoted;
constexpr double infinite = std::numeric_limits<double>::infinity();

optimizers::optimizer_vector host_copy(const numbers& v) {
  optimizers::optimizer_vector o("laplace::model::profile", v.size());
  std::ranges::copy(v, o.data());
  return o;
}

struct moved_number {
  std::size_t index = 0;                   // in the numbers of the criterion
  std::function<double(double)> natural;   // from the number of the criterion
  bool negated = false;                    // it is minus the coefficient of the description
};

moved_number find_number(const fitted_model_data& d, const fitted_quantity& p) {
  const model_error_place place{.parameter = p.equation, .term = p.term};
  const auto refuse = [&](const std::string& sentence, const std::string& remedy = {}) {
    throw model_error(code::not_applicable, place, sentence, remedy);
  };
  const std::size_t hypers = d.penalties.coordinates.size();
  const auto of_coefficient = [&](std::size_t j) {
    if (std::ranges::any_of(d.centred, [&](const centred_intercept& c) { return c.coordinate == static_cast<int>(j); }))
      refuse("the constant of " + quoted(p.equation) + " is shown with the means of the smooths beside it, and is no single number of the criterion");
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
    for (const int j : d.on_criterion) {
      const lowered_coordinate& c = d.lowered.coordinates[static_cast<std::size_t>(j)];
      if (c.equation != p.equation) continue;
      const lowered_parameter& of = d.lowered.parameters[static_cast<std::size_t>(c.parameters.front())];
      return {of_coefficient(static_cast<std::size_t>(j)),
              [link = of.link](double free) { return link_value(link, free).value; }};
    }
    refuse("the parameter " + quoted(p.equation) + " was integrated out, and is not on the criterion",
           "Fit again with the role `on_criterion` for its constant");
  }

  std::vector<std::string> names;
  for (const penalized_block& b : d.penalties.blocks) {
    if (b.equation != p.equation || b.term != p.term) continue;
    for (std::size_t k = 0; k < b.sources.size(); ++k) {
      names.push_back(hyperparameter_label(b, k));
      if (names.back() != p.name) continue;
      if (b.sources[k].coordinate < 0) refuse(quoted(p.name) + " is held at a value");
      return {static_cast<std::size_t>(b.sources[k].coordinate),
              [h = b.table.hyperparameters[k]](double free) { return hyperparameter_natural_value(h, free); }};
    }
  }
  for (std::size_t j = 0; j < d.x.size(); ++j) {
    const lowered_coordinate& c = d.lowered.coordinates[j];
    if (c.equation != p.equation || c.term != p.term) continue;
    names.push_back(c.label);
    if (c.label != p.name) continue;
    if (!d.roles[j]) refuse(quoted(p.name) + " is held at a value");
    if (d.roles[j] == integrated)
      refuse("the coefficient " + quoted(p.name) + " was integrated out, and is not on the criterion",
             "Fit again with the role `on_criterion` for it");
    return {of_coefficient(j), [sign = c.negated ? -1.0 : 1.0](double u) { return sign * u; }, c.negated};
  }
  throw model_error(code::unknown_name, place, "the fit has no number " + quoted(p.name) + " in " + owner_text(p.equation, p.term) +
                                                   "; it has " + detail_names::listed_names(names, p.name));
}

// the criterion as a function of the other numbers
struct other_numbers {
  using curvature_type = optimizers::dense_curvature_matrix;
  engine::law_criterion& criterion;
  std::size_t moved;
  numbers u;

  std::size_t full(std::size_t i) const { return i < moved ? i : i + 1; }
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
  double value_gradient_curvature(const optimizers::optimizer_point& v, const optimizers::optimizer_vector& g, curvature_type& H) {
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
  double value = nan, slope = nan;
  numbers tangent;  // the derivative of the other numbers at the minimum
  std::string state = "not_converged";
};

struct interval_end {
  double free = nan;
  std::string state = "not_found";
};

class profile_search {
 public:
  profile_search(engine::law_criterion& c, const fitted_model_data& d, std::size_t moved, const profile_request& request,
                 const fit_progress_callback& progress)
      : c_(c), moved_(moved), progress_(progress), tolerance_(d.certificate.criterion_search->tolerance),
        bound_(math::Phi_inv(0.5 * (1.0 + request.level))) {
    newton_.stop_rule.tolerance = tolerance_;
    newton_.max_iterations = request.iteration_budget;
    const double variance = d.criterion_covariance.empty() ? 0.0 : d.criterion_covariance[moved * (d.u.size() + 1)];
    const profile_place at = place_at(d.u, false);  // already a minimum
    if (at.state != "estimated")
      throw model_error(code::not_applicable, {}, "the criterion has no value at the estimate when it is computed again");
    estimate_ = d.u[moved], lowest_ = at.value, places_[estimate_] = at;
    if (variance > 0.0) scale_ = std::sqrt(variance);
    else flat_side_ = at.slope > 0.0 ? -1 : 1;
  }

  double signed_root(double t) const {
    const double r = std::sqrt(std::max(0.0, 2.0 * (places_.at(t).value - lowest_)));
    return t < estimate_ ? -r : r;
  }
  const std::map<double, profile_place>& places() const { return places_; }
  double lowest() const { return lowest_; }

  interval_end find_end(int side) {
    double inside = estimate_, latest = estimate_, outside = nan, reach = 2.0 * scale_;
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
      if (length >= 2.0 * scale_ && p.value - before <= 10.0 * tolerance_ && (flat_side_ == 0 || flat_side_ == side))
        return {side * infinite, "domain_end"};
      reach = std::max(reach, 2.0 * length);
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

  // of a recursion: whether another start reaches a lower value at an end
  bool another_start_is_lower(double t) {
    c_.set_recursion_starts(true);
    (void)c_.value(host_copy(places_.at(t).u));
    const bool lower = c_.last_branch_switch();
    c_.set_recursion_starts(false);
    return lower;
  }

 private:
  const profile_place& compute(double t) {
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
      for (std::size_t i = 0; i < from->tangent.size(); ++i) u[i < moved_ ? i : i + 1] += from->tangent[i] * dt;
    u[moved_] = t;
    profile_place& p = places_[t] = place_at(u, true);
    if (p.state == "estimated" && p.value < lowest_ - 10.0 * tolerance_) p.state = "below_the_fit";
    return p;
  }

  // with `search`, the other numbers of `start` are where their search begins
  profile_place place_at(const numbers& start, bool search) {
    profile_place p{.u = start};
    const std::size_t n = start.size();
    if (search && n > 1) {
      other_numbers f{c_, moved_, start};
      numbers rest;
      for (std::size_t a = 0; a < n; ++a)
        if (a != moved_) rest.push_back(start[a]);
      const optimizers::optimizer_report r = optimizers::minimize(newton_, f, optimizers::optimizer_point(host_copy(rest)));
      if (!optimizers::optimizer_succeeded(r.status)) return p;
      for (std::size_t i = 0; i + 1 < n; ++i) p.u[f.full(i)] = r.point(i);
    }
    const optimizers::optimizer_vector g("laplace::model::profile_gradient", n);
    optimizers::dense_curvature_matrix h("laplace::model::profile_curvature", n, n);
    p.value = c_.value_gradient_curvature(host_copy(p.u), g, h);
    if (!std::isfinite(p.value)) return p;
    p.tangent = tangent_of(h);
    p.slope = g(moved_);  // along the path of the minima: the rest of the gradient enters only at the second order
    for (std::size_t i = 0; i < p.tangent.size(); ++i) p.slope += p.tangent[i] * g(i < moved_ ? i : i + 1);
    p.state = "estimated";
    if (progress_ && progress_({.phase = fit_phase::criterion_search, .iteration = ++computed_, .value = p.value,
                                .elapsed_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - began_).count()}) ==
                         fit_request::stop)
      throw model_error(code::unsupported_combination, {}, "a profile cannot be stopped in this version",
                        "Ask for fewer points, or throw an exception to abandon it");
    return p;
  }

  numbers tangent_of(const optimizers::dense_curvature_matrix& h) const {
    const std::size_t m = h.extent(0) - 1;
    numbers out(m, 0.0);
    if (m == 0) return out;
    const auto full = [&](std::size_t i) { return i < moved_ ? i : i + 1; };
    optimizers::dense_curvature_matrix a("laplace::model::profile_block", m, m), l("laplace::model::profile_factor", m, m),
        b("laplace::model::profile_tangent", m, 1);
    for (std::size_t i = 0; i < m; ++i) {
      b(i, 0) = -h(full(i), moved_);
      for (std::size_t j = 0; j < m; ++j) a(i, j) = h(full(i), full(j));
    }
    if (!dense::cholesky_decomposition(a, l).success || !dense::cholesky_solve(l, b).success) return out;
    for (std::size_t i = 0; i < m; ++i) out[i] = b(i, 0);
    return out;
  }

  engine::law_criterion& c_;
  std::size_t moved_;
  const fit_progress_callback& progress_;
  optimizers::newton_optimizer<> newton_;
  double tolerance_, bound_;
  double scale_ = 1.0;     // the standard error, or 1 at a boundary
  int flat_side_ = 0;      // at a boundary: the side where the criterion no longer changes
  double estimate_ = nan, lowest_ = nan;
  std::map<double, profile_place> places_;
  int computed_ = 0;
  std::chrono::steady_clock::time_point began_ = std::chrono::steady_clock::now();
};

fitted_profile write_profile(const profile_search& s, const moved_number& number, double estimate, interval_end lower,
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
          result_table({{"estimate", numbers{number.natural(estimate)}}, {"lower", numbers{end(lower)}}, {"upper", numbers{end(upper)}},
                        {"lower_state", std::vector<std::string>{lower.state}}, {"upper_state", std::vector<std::string>{upper.state}}})};
}

}  // namespace

fitted_profile profile(const fitted_model& fit, const data_table& data, const fitted_quantity& coordinate,
                       const profile_request& request, const fit_progress_callback& progress) {
  const fitted_model_data& d = fit.data();
  refuse_break_points(d, "a profile", "`break_point_table()` has the intervals of the average positions");
  if (!(request.level > 0.0 && request.level < 1.0))
    throw model_error(code::invalid_number, {}, "the level of an interval is between 0 and 1");
  if (request.points < 0 || request.iteration_budget < 1)
    throw model_error(code::invalid_number, {}, "a profile takes no negative number of points and at least one step per search");
  if (d.criterion.kind != criterion_kind::laplace_marginal)
    throw model_error(code::not_applicable, {}, "the fit has no marginal criterion, so there is nothing to profile",
                      "Fit with the marginal criterion, and give the coefficient the role `on_criterion`");
  if (d.certificate.state != certificate_state::converged && d.certificate.state != certificate_state::boundary)
    throw model_error(code::not_applicable, {}, "the fit did not reach an estimate: " + d.certificate.reason);
  const moved_number number = find_number(d, coordinate);
  if (!Kokkos::is_initialized())
    throw model_error(code::missing_statement, {}, "the library is not started", "Call `Kokkos::initialize()` first");
  const auto other_data = [] {
    return model_error(code::not_applicable, {}, "these are not the data of the fit", "Give the table that fit() was given");
  };
  if (data.rows() != d.data_rows) throw other_data();

  std::optional<fit_setup> s;
  try {
    s = prepare_fit(d.description, data, d.plan, {.starts = start_from(fit)});
    if (s->lowered.coordinates != d.lowered.coordinates || s->on_criterion != d.on_criterion) throw other_data();
    const double again = conditional_log_likelihood(s->model, d.x);
    if (!(std::abs(again - d.conditional_log_likelihood) <= 1e-8 * (1.0 + std::abs(again)))) throw other_data();
    optimizers::newton_optimizer<> inner;
    inner.stop_rule.tolerance = d.certificate.coefficient_search.tolerance;
    engine::law_criterion c(s->model, make_lowered_penalty_terms(s->penalties, 0), lowered_outer_hyperparameters(s->penalties),
                            s->on_criterion, s->fixed, d.x, inner);
    set_criterion_options(c, d.plan.options);
    const bool recursion = c.n_recursion_starts() > 0;
    if (recursion) c.set_recursion_starts(false);  // along the path the start is the mode of the place before
    profile_search search(c, d, number.index, request, progress);
    interval_end lower = search.find_end(-1), upper = search.find_end(1);
    search.fill(request.points);
    for (interval_end* e : {&lower, &upper})
      if (recursion && e->state == "found" && search.another_start_is_lower(e->free)) *e = {nan, "below_the_fit"};
    return write_profile(search, number, d.u[number.index], lower, upper);
  } catch (const std::logic_error& e) {
    throw_engine_refusal(e.what(), s ? &s->lowered : nullptr, d.plan.rows);
  }
}

}  // namespace laplace::model
