// Confidence intervals of a fitted model, with Wald, likelihood ratio, score and gradient statistics.
#include <laplace/model/confidence_intervals.hpp>

#include "coefficient_curvature.hpp"
#include "criterion_profile.hpp"

#include <laplace/math/incomplete_inverse.hpp>
#include <laplace/math/normal.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace laplace::model {

namespace {

using namespace detail_fit;
using code = model_error_code;
using texts = std::vector<std::string>;

struct interval_rows {
  texts equation, term, name, lower_state, upper_state;
  numbers estimate, lower, upper, lower_lr, upper_lr;

  void push(const std::string& eq, const std::string& tm, const std::string& nm, double est, double lo, double hi,
            const std::string& lo_st, const std::string& hi_st, double lo_lr = nan, double hi_lr = nan) {
    equation.push_back(eq), term.push_back(tm), name.push_back(nm);
    estimate.push_back(est), lower.push_back(lo), upper.push_back(hi);
    lower_state.push_back(lo_st), upper_state.push_back(hi_st);
    lower_lr.push_back(lo_lr), upper_lr.push_back(hi_lr);
  }

  // `covariance`: that of a Wald interval, empty for the other statistics
  result_table table(const std::string& covariance = {}) const {
    return result_table({{"equation", equation},
                         {"term", term},
                         {"name", name},
                         {"estimate", estimate},
                         {"lower", lower},
                         {"upper", upper},
                         {"covariance", texts(name.size(), covariance)},
                         {"lower_state", lower_state},
                         {"upper_state", upper_state},
                         {"lower_likelihood_ratio", lower_lr},
                         {"upper_likelihood_ratio", upper_lr}});
  }
};

void check_request(const fitted_model_data& d, const interval_request& request) {
  refuse_break_points(d, "an interval of a coefficient",
                      "The table of the break-points has the intervals of the average positions");
  if (!(request.level > 0.0 && request.level < 1.0))
    throw model_error(code::invalid_number, {}, "the level of an interval is between 0 and 1");
  if (request.iteration_budget < 1)
    throw model_error(code::invalid_number, {}, "an interval search takes at least one step per restricted fit");
  if (d.certificate.state != certificate_state::converged && d.certificate.state != certificate_state::boundary)
    throw model_error(code::not_applicable, {}, "the fit did not reach an estimate: " + d.certificate.reason);
}

// The covariance of a Wald interval, when the request leaves it to the library.
covariance_kind covariance_of(const wald_statistic& wald) {
  return wald.covariance.value_or(wald.reference == wald_reference::satterthwaite ? covariance_kind::conditional
                                                                                  : covariance_kind::with_criterion_uncertainty);
}

bool at_criterion_boundary(const fitted_model_data& d, std::size_t a) {
  return !d.criterion_covariance.empty() && d.criterion_covariance[a * (d.u.size() + 1)] == 0.0;
}

// On the scale of the free number, then mapped; an integrated coefficient as coefficient_table() shows it.
void push_wald(interval_rows& out, const fitted_model_data& d, const fitted_quantity& q, const moved_number& number,
               const numbers& errors, double z, bool refuse_boundary) {
  const bool constant = q.term.empty() && q.name.empty();
  double free = nan, error = nan;
  std::function<double(double)> natural = number.natural;
  if (number.coordinate < 0) {
    if (refuse_boundary && at_criterion_boundary(d, number.index))
      throw model_error(code::not_applicable, {.parameter = q.equation, .term = q.term},
                        "a Wald interval is not defined at a boundary estimate");
    free = d.u[number.index];
    if (!d.criterion_covariance.empty()) error = std::sqrt(d.criterion_covariance[number.index * (d.u.size() + 1)]);
  } else {
    const auto j = static_cast<std::size_t>(number.coordinate);
    free = constant ? d.x[j] : d.coefficients.numbers("estimate")[j];
    error = errors[j];
    if (!constant) natural = [](double v) { return v; };
  }
  if (!(error > 0.0)) {
    out.push(q.equation, q.term, q.name, natural(free), nan, nan, "no_estimate", "no_estimate");
    return;
  }
  double lower = natural(free - z * error), upper = natural(free + z * error);
  if (lower > upper) std::swap(lower, upper);
  out.push(q.equation, q.term, q.name, natural(free), lower, upper, "found", "found");
}

// ---------------------------------------------------------------- restricted fits

struct restricted_place {
  engine::restricted_fit_values values;
  bool available = false;
};

struct searched_end {
  double free = nan;
  std::string state = "not_found";
  double likelihood_ratio = nan;
};

// Restricted fits for one integrated coefficient j, with the numbers on the criterion held at their estimates.
class coefficient_restricted_fit {
 public:
  coefficient_restricted_fit(const fitted_model_data& d, const fit_setup& setup, std::size_t j, int budget,
                             const fit_progress_callback& progress)
      : j_(j), progress_(progress), tolerance_(d.certificate.coefficient_search.tolerance) {
    if (std::ranges::any_of(d.centred, [&](const centred_intercept& c) { return c.coordinate == static_cast<int>(j); }))
      throw model_error(code::not_applicable, {},
                        "a coefficient shown with the means of the smooths beside it is a sum of coordinates, and has no single-coordinate "
                        "restricted fit");
    if (d.at_kink[j])
      throw model_error(code::not_applicable, {}, "a coefficient at the kink of its penalty has no restricted fit");
    if (d.closed[j])
      throw model_error(code::not_applicable, {}, "a coefficient of a component that has closed has no restricted fit");
    const std::vector<engine::penalty_term> terms = make_lowered_penalty_terms(setup.penalties, 0);
    for (const engine::penalty_term& t : terms)
      if (t.penalty->kinks() != penalty::penalty_kink_geometry::none)
        throw model_error(code::not_applicable, {},
                          "a restricted fit for a coefficient under a kinked penalty is not computed in this version");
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
      throw model_error(code::not_applicable, {}, "the objective has no value at the estimate when it is computed again");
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
    const std::size_t n = point.extent(0);
    const optimizers::optimizer_vector g("laplace::model::ci_gradient", n);
    const double val = whole_->value_gradient(point, g);
    if (!std::isfinite(val)) return out;
    out.x.assign(point.data(), point.data() + n);
    out.y = start_y;
    double variance = 0.0, slope = g(j_);
    try {
      engine::factorized_inner_curvature<engine::law_table> k(*whole_, point, held_);
      numbers e(n, 0.0);
      e[j_] = 1.0;
      out.y = k.inverse_curvature_times(std::move(e));
      variance = out.y[j_];
      double yg = 0.0;
      for (std::size_t i = 0; i < n; ++i) yg += out.y[i] * g(i);
      slope = yg / out.y[j_];
    } catch (const std::invalid_argument&) {
      // curvature not positive definite: variance 0, slope g_j, y unchanged from start
    }
    out.place = {{.value = val, .slope = slope, .variance = variance}, true};
    if (progress_ && progress_({.phase = fit_phase::coefficient_search,
                                .iteration = ++computed_,
                                .value = val,
                                .elapsed_seconds =
                                    std::chrono::duration<double>(std::chrono::steady_clock::now() - began_).count()}) ==
                         fit_request::stop)
      throw model_error(code::unsupported_combination, {}, "an interval search cannot be stopped in this version",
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

// ---------------------------------------------------------------- search of an end

struct visited_place {
  double t = nan;
  engine::interval_statistic_state state = engine::interval_statistic_state::computed;
  double lr = nan;
};

template <class Place>
searched_end search_side(int side, Place&& place, double estimate, const engine::restricted_fit_values& at_estimate,
                         double scale, double longest_step, int flat_side, double tolerance, const interval_request& request,
                         double z) {
  if (side == flat_side) return {side * infinite, "domain_end", nan};
  const double q = z * z;
  constexpr int max_places = 80;
  int used = 0;
  std::vector<visited_place> visited;

  const auto evaluate = [&](double t) {
    ++used;
    return place(t);
  };

  double inside = estimate, r_inside = -z, inside_value = at_estimate.value;
  restricted_place inside_place{at_estimate, true};
  double outside = nan, r_outside = nan;
  double step = std::min(z * scale, longest_step);
  double found_t = nan;
  restricted_place found_place{};

  // Outward phase: double the step while r < 0 until a sign change or a flat domain end.
  while (used < max_places) {
    const double t = inside + side * step;
    if (t == inside) break;
    const restricted_place p = evaluate(t);
    if (!p.available) {
      step *= 0.5;
      if (step < shortest_step * scale) return {nan, "no_fit_beyond", nan};
      continue;
    }
    if (p.values.value < at_estimate.value - 10.0 * tolerance) return {nan, "below_the_fit", nan};
    const engine::interval_statistic_result res =
        engine::interval_statistic_value(request.statistic, t - estimate, at_estimate, p.values);
    const double lr = 2.0 * (p.values.value - at_estimate.value);
    const double r = std::isinf(res.value) ? infinite : std::sqrt(res.value) - z;
    if (std::isnan(r)) {
      step *= 0.5;
      continue;
    }
    visited.push_back({t, res.state, lr});
    if (std::abs(r) <= 1e-8) {
      found_t = t, found_place = p;
      break;
    }
    if (r > 0.0) {
      outside = t, r_outside = r;
      break;
    }
    const double length = std::abs(t - inside);
    if (flat_side == 0 && flat_to_the_domain_end(p.values.value - inside_value, side * p.values.slope, length, scale,
                                                 longest_step, 0.5 * (q - lr), tolerance))
      return {side * infinite, "domain_end", nan};
    inside = t, r_inside = r, inside_value = p.values.value, inside_place = p;
    step = std::min(2.0 * step, longest_step);
  }

  // Bracketing phase: Illinois regula falsi on r, bisection when an r is infinite.
  if (std::isnan(found_t) && !std::isnan(outside)) {
    double a = inside, fa = r_inside, fa_w = r_inside;
    double b = outside, fb = r_outside, fb_w = r_outside;
    int last_updated = 0;
    while (used < max_places) {
      if (std::abs(b - a) < 1e-12 * (1.0 + std::abs(0.5 * (a + b)))) {
        found_t = a, found_place = inside_place;
        break;
      }
      double t = std::isinf(fa) || std::isinf(fb) ? 0.5 * (a + b) : (a * fb_w - b * fa_w) / (fb_w - fa_w);
      if ((t - a) * (b - t) <= 0.0) t = 0.5 * (a + b);
      restricted_place p = evaluate(t);
      while (!p.available && used < max_places) {
        t = 0.5 * (a + t);
        if (t == a) break;
        p = evaluate(t);
      }
      if (!p.available) break;
      if (p.values.value < at_estimate.value - 10.0 * tolerance) return {nan, "below_the_fit", nan};
      const engine::interval_statistic_result res =
          engine::interval_statistic_value(request.statistic, t - estimate, at_estimate, p.values);
      const double lr = 2.0 * (p.values.value - at_estimate.value);
      const double r = std::isinf(res.value) ? infinite : std::sqrt(res.value) - z;
      if (std::isnan(r)) break;
      visited.push_back({t, res.state, lr});
      if (std::abs(r) <= 1e-8) {
        found_t = t, found_place = p;
        break;
      }
      if (r < 0.0) {
        a = t, fa = fa_w = r, inside_place = p;
        if (last_updated == -1 && std::isfinite(fb_w)) fb_w *= 0.5;
        last_updated = -1;
      } else {
        b = t, fb = fb_w = r;
        if (last_updated == 1 && std::isfinite(fa_w)) fa_w *= 0.5;
        last_updated = 1;
      }
      if (std::abs(b - a) < 1e-12 * (1.0 + std::abs(t))) {
        found_t = std::isfinite(r) ? t : a;
        found_place = std::isfinite(r) ? p : inside_place;
        break;
      }
    }
  }

  if (std::isnan(found_t)) return {nan, "not_found", nan};

  const double T = 2.0 * (found_place.values.value - at_estimate.value);
  std::string state = "found";
  if (std::holds_alternative<score_statistic>(request.statistic) && T < q) {
    const bool seen_inflection = std::ranges::any_of(visited, [&](const visited_place& v) {
      return side * (v.t - found_t) > 0.0 && v.state == engine::interval_statistic_state::not_convex && v.lr < q;
    });
    if (seen_inflection) {
      state = "from_inflection";
    } else if (found_place.values.variance > 0.0) {
      const double s = std::abs(found_place.values.slope), k = 1.0 / found_place.values.variance;
      const double h = (q - T) / (s + std::sqrt(s * s + k * (q - T)));
      const double t_extra = found_t + side * h;
      const restricted_place p_extra = place(t_extra);
      if (p_extra.available) {
        if (p_extra.values.value < at_estimate.value - 10.0 * tolerance) return {nan, "below_the_fit", nan};
        const engine::interval_statistic_result res_extra =
            engine::interval_statistic_value(request.statistic, t_extra - estimate, at_estimate, p_extra.values);
        const double lr_extra = 2.0 * (p_extra.values.value - at_estimate.value);
        if (res_extra.state == engine::interval_statistic_state::not_convex && lr_extra < q) state = "from_inflection";
      }
    }
  }
  return {found_t, std::move(state), T};
}

template <class Place>
void push_searched_interval(interval_rows& out, const fitted_quantity& q, Place&& place, double estimate, double scale,
                            double longest_step, int flat_side, double tolerance, const std::function<double(double)>& natural,
                            const interval_request& request, double z) {
  const restricted_place at = place(estimate);
  if (!at.available)
    throw model_error(code::not_applicable, {.parameter = q.equation, .term = q.term},
                      "the function has no value at the estimate when it is computed again");
  searched_end lower = search_side(-1, place, estimate, at.values, scale, longest_step, flat_side, tolerance, request, z);
  searched_end upper = search_side(1, place, estimate, at.values, scale, longest_step, flat_side, tolerance, request, z);
  if (lower.state == "below_the_fit" || upper.state == "below_the_fit") lower = upper = {nan, "below_the_fit", nan};
  if (natural(estimate - 1e-3) > natural(estimate + 1e-3)) std::swap(lower, upper);
  const auto map_end = [&](const searched_end& e) { return std::isnan(e.free) ? nan : natural(e.free); };
  out.push(q.equation, q.term, q.name, natural(estimate), map_end(lower), map_end(upper), lower.state, upper.state,
           lower.likelihood_ratio, upper.likelihood_ratio);
}

}  // namespace

result_table confidence_intervals(const fitted_model& fit, const interval_request& request) {
  const fitted_model_data& d = fit.data();
  check_request(d, request);
  const auto* wald = std::get_if<wald_statistic>(&request.statistic);
  if (!wald || wald->reference == wald_reference::satterthwaite)
    throw model_error(code::not_applicable, {},
                      "only chi-squared Wald intervals are computed without the data and the quantities",
                      "Give the data and the quantities");

  const double z = math::Phi_inv(0.5 * (1.0 + request.level));
  const covariance_kind kind = covariance_of(*wald);
  const numbers& errors = coefficient_errors(d, kind);
  const result_table constants = fit.constant_parameter_table(kind);

  interval_rows out;
  const auto none = [&](const std::string& equation, const std::string& term, const std::string& name, double estimate) {
    out.push(equation, term, name, estimate, nan, nan, "no_estimate", "no_estimate");
  };
  for (std::size_t j = 0; j < d.x.size(); ++j) {
    const lowered_coordinate& c = d.lowered.coordinates[j];
    const double estimate = d.coefficients.numbers("estimate")[j];
    const double error = errors[j];
    if (error > 0.0)
      out.push(c.equation, c.term, c.label, estimate, estimate - z * error, estimate + z * error, "found", "found");
    else none(c.equation, c.term, c.label, estimate);
  }
  std::size_t row = 0;
  for (const penalized_block& b : d.penalties.blocks)
    for (std::size_t k = 0; k < b.sources.size(); ++k, ++row) {
      const fitted_quantity q{b.equation, b.term, hyperparameter_label(b, k)};
      if (b.sources[k].coordinate < 0) none(q.equation, q.term, q.name, d.hyperparameters.numbers("estimate")[row]);
      else push_wald(out, d, q, find_number(d, q), errors, z, false);
    }
  const texts& parameter = constants.text("parameter");
  for (std::size_t i = 0; i < parameter.size(); ++i) {
    const double estimate = constants.numbers("estimate")[i], error = constants.numbers("standard_error")[i];
    if (!(error > 0.0)) none(parameter[i], "", "", estimate);
    else if (constant_coordinate(d, parameter[i]) >= 0)
      push_wald(out, d, {parameter[i]}, find_number(d, {parameter[i]}, true), errors, z, false);
    else  // a probability of several coefficients
      out.push(parameter[i], "", "", estimate, estimate - z * error, estimate + z * error, "found", "found");
  }
  return out.table(covariance_name(kind));
}

result_table confidence_intervals(const fitted_model& fit, const data_table& data,
                                  const std::vector<fitted_quantity>& quantities, const interval_request& request,
                                  const fit_progress_callback& progress) {
  const fitted_model_data& d = fit.data();
  check_request(d, request);
  const double z = math::Phi_inv(0.5 * (1.0 + request.level));

  const auto* wald = std::get_if<wald_statistic>(&request.statistic);
  // a constant beside smooths is no single number of the criterion, and its Wald interval is that of coefficient_table()
  std::vector<std::optional<std::size_t>> summed(quantities.size());
  std::vector<moved_number> resolved;
  resolved.reserve(quantities.size());
  for (std::size_t i = 0; i < quantities.size(); ++i) {
    const fitted_quantity& q = quantities[i];
    if (wald && wald->reference == wald_reference::chi_squared && !q.term.empty())
      for (const centred_intercept& c : d.centred) {
        const auto j = static_cast<std::size_t>(c.coordinate);
        const lowered_coordinate& at = d.lowered.coordinates[j];
        if (d.roles[j] && at.equation == q.equation && at.term == q.term && at.label == q.name) summed[i] = j;
      }
    resolved.push_back(summed[i] ? moved_number{} : find_number(d, q, true));
  }

  interval_rows out;

  // Wald intervals
  if (wald) {
    const covariance_kind kind = covariance_of(*wald);
    const numbers& errors = coefficient_errors(d, kind);
    if (wald->reference == wald_reference::satterthwaite) {
      if (d.criterion.kind != criterion_kind::laplace_marginal)
        throw model_error(code::not_applicable, {}, "Satterthwaite degrees of freedom require a marginal criterion");
      if (kind != covariance_kind::conditional)
        throw model_error(code::not_applicable, {}, "Satterthwaite degrees of freedom require conditional covariance");
      if (d.criterion_covariance.empty())
        throw model_error(code::not_applicable, {},
                          "Satterthwaite degrees of freedom require the covariance of the numbers on the criterion");
      for (std::size_t i = 0; i < resolved.size(); ++i)
        if (resolved[i].coordinate < 0 || quantities[i].term.empty())
          throw model_error(code::not_applicable, {.parameter = quantities[i].equation, .term = quantities[i].term},
                            "Satterthwaite degrees of freedom apply only to integrated coefficients");
      if (quantities.empty()) return out.table(covariance_name(kind));
      const std::unique_ptr<opened_criterion> opened = open_criterion(fit, data);
      try {
        engine::law_criterion& criterion = *opened->criterion;
        (void)criterion.value(host_copy(d.u));
        const engine::curvature_derivative_entries dH = criterion.curvature_derivative();
        const std::size_t A = d.u.size();
        for (std::size_t i = 0; i < quantities.size(); ++i) {
          const auto j = static_cast<std::size_t>(resolved[i].coordinate);
          const double est = d.coefficients.numbers("estimate")[j];
          const double se = errors[j];
          if (!(se > 0.0)) {
            out.push(quantities[i].equation, quantities[i].term, quantities[i].name, est, nan, nan, "no_estimate",
                     "no_estimate");
            continue;
          }
          numbers w(d.x.size(), 0.0);
          for (const auto& [k, v] : shown_weights(d, j)) w[k] += v;
          const numbers y = criterion.inverse_curvature_times(w, engine::inner_curvature_directions::off_kinks);
          double v = 0.0;
          for (std::size_t k = 0; k < w.size(); ++k) v += w[k] * y[k];
          const numbers g = dH.quadratic_forms(y);
          double gWg = 0.0;
          for (std::size_t a = 0; a < A; ++a)
            for (std::size_t b = 0; b < A; ++b) gWg += g[a] * d.criterion_covariance[b * A + a] * g[b];
          double quantile = z;
          if (gWg > 0.0) {
            const double nu = 2.0 * v * v / gWg;
            const double b = math::ibeta_inv(0.5 * nu, 0.5, 1.0 - request.level);
            quantile = std::sqrt(nu * (1.0 - b) / b);
          }
          out.push(quantities[i].equation, quantities[i].term, quantities[i].name, est, est - quantile * se,
                   est + quantile * se, "found", "found");
        }
        return out.table(covariance_name(kind));
      } catch (const std::logic_error& e) {
        throw_engine_refusal(e.what(), &opened->setup.lowered, d.plan.rows);
      }
    }

    // Chi-squared Wald
    for (std::size_t i = 0; i < quantities.size(); ++i) {
      const fitted_quantity& q = quantities[i];
      if (!summed[i]) {
        push_wald(out, d, q, resolved[i], errors, z, true);
        continue;
      }
      const double estimate = d.coefficients.numbers("estimate")[*summed[i]], error = errors[*summed[i]];
      const char* const state = error > 0.0 ? "found" : "no_estimate";
      out.push(q.equation, q.term, q.name, estimate, estimate - z * error, estimate + z * error, state, state);
    }
    return out.table(covariance_name(kind));
  }

  // Restricted-fit statistics: likelihood ratio, score, gradient
  if (quantities.empty()) return out.table();
  for (std::size_t i = 0; i < quantities.size(); ++i) {
    if (resolved[i].coordinate < 0 && std::holds_alternative<gradient_statistic>(request.statistic) &&
        at_criterion_boundary(d, resolved[i].index))
      throw model_error(code::not_applicable, {.parameter = quantities[i].equation, .term = quantities[i].term},
                        "a gradient interval is not defined at a boundary estimate");
  }

  const std::unique_ptr<opened_criterion> opened = open_criterion(fit, data);
  try {
    for (std::size_t i = 0; i < quantities.size(); ++i) {
      const fitted_quantity& q = quantities[i];
      const moved_number& r = resolved[i];
      if (r.coordinate < 0) {
        engine::law_criterion& c = *opened->criterion;
        if (c.n_recursion_starts() > 0) c.set_recursion_starts(false);
        profile_search search(c, d, r.index, {.level = request.level, .points = 0, .iteration_budget = request.iteration_budget},
                              progress);
        const auto place = [&](double t) -> restricted_place {
          const profile_place& p = search.at(t);
          if (p.state == "not_converged") return {{}, false};
          return {{.value = p.value, .slope = p.slope, .variance = 1.0 / p.curvature}, true};
        };
        push_searched_interval(out, q, place, search.estimate(), search.scale(), search.longest_step(), search.flat_side(),
                               search.tolerance(), r.natural, request, z);
      } else {
        coefficient_restricted_fit search(d, opened->setup, static_cast<std::size_t>(r.coordinate), request.iteration_budget,
                                          progress);
        const auto place = [&](double t) { return search.at(t); };
        push_searched_interval(out, q, place, search.estimate(), search.scale(), infinite, 0, search.tolerance(), r.natural,
                               request, z);
      }
    }
    return out.table();
  } catch (const std::logic_error& e) {
    throw_engine_refusal(e.what(), &opened->setup.lowered, d.plan.rows);
  }
}

}  // namespace laplace::model
