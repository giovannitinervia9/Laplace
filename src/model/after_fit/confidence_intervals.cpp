// Confidence intervals of a fitted model, with Wald, likelihood ratio, score and gradient statistics.
#include "../lower_plain.hpp"

#include <laplace/model/confidence_intervals.hpp>

#include "coefficient_curvature.hpp"
#include "coefficient_restricted_fit.hpp"
#include "common_place_walk.hpp"
#include "common_places.hpp"
#include "criterion_profile.hpp"
#include "effect_spread.hpp"

#include <laplace/math/incomplete_inverse.hpp>
#include <laplace/math/normal.hpp>
#include <laplace/model/link_value.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <exception>
#include <functional>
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
  texts equation, term, name, covariance, lower_state, upper_state, note;
  numbers estimate, lower, upper, lower_lr, upper_lr;

  void push(const std::string& eq, const std::string& tm, const std::string& nm, double est, double lo, double hi,
            const std::string& lo_st, const std::string& hi_st, double lo_lr = nan, double hi_lr = nan) {
    equation.push_back(eq), term.push_back(tm), name.push_back(nm);
    estimate.push_back(est), lower.push_back(lo), upper.push_back(hi);
    covariance.emplace_back();
    lower_state.push_back(lo_st), upper_state.push_back(hi_st);
    lower_lr.push_back(lo_lr), upper_lr.push_back(hi_lr);
    note.emplace_back();
  }

  result_table table() const {
    return result_table({{"equation", equation},
                         {"term", term},
                         {"name", name},
                         {"estimate", estimate},
                         {"lower", lower},
                         {"upper", upper},
                         {"covariance", covariance},
                         {"lower_state", lower_state},
                         {"upper_state", upper_state},
                         {"lower_likelihood_ratio", lower_lr},
                         {"upper_likelihood_ratio", upper_lr},
                         {"note", note}});
  }
};

void check_request(const fitted_model_data& d, const interval_request& request) {
  if (!(request.level > 0.0 && request.level < 1.0))
    throw model_error(code::invalid_number, {}, "the level of an interval is between 0 and 1");
  if (request.iteration_budget < 1)
    throw model_error(code::invalid_number, {}, "an interval search takes at least one step per restricted fit");
  if (d.certificate.state != certificate_state::converged && d.certificate.state != certificate_state::boundary)
    throw model_error(code::not_applicable, {}, "the fit did not reach an estimate: " + d.certificate.reason);
}

// The covariance of a Wald interval, when the request leaves it to the library; with break-points of each subject the errors
// called conditional contain the uncertainty of the numbers on the criterion.
covariance_kind covariance_of(const fitted_model_data& d, const wald_statistic& wald) {
  return wald.covariance.value_or(
      d.plan.route == fit_route::break_points || wald.reference == wald_reference::satterthwaite
          ? covariance_kind::conditional
          : covariance_kind::with_criterion_uncertainty);
}

bool at_criterion_boundary(const fitted_model_data& d, std::size_t a) {
  return (!d.criterion_covariance.empty() && d.criterion_covariance[a * (d.u.size() + 1)] == 0.0) ||
         reaches_end(d.equation_ends, a);
}

// The gradient statistic reads the distance from the estimate, and at a boundary there is none.
bool lacks_distance(const fitted_model_data& d, const moved_number& r, const interval_request& request) {
  return r.coordinate < 0 && std::holds_alternative<gradient_statistic>(request.statistic) && at_criterion_boundary(d, r.index);
}

void push_no_estimate(interval_rows& out, const fitted_model_data& d, const fitted_quantity& q, const moved_number& r) {
  out.push(q.equation, q.term, q.name, r.natural(d.u[r.index]), nan, nan, "no_estimate", "no_estimate");
}

bool log_of_effect(const fitted_model_data& d, std::size_t j) {
  return detail_lowering::is_log_of_effect(d.description.content(), d.lowered, static_cast<int>(j));
}

// On the scale of the free number, then mapped; an integrated coefficient as coefficient_table() shows it.
void push_wald(interval_rows& out, const fitted_model_data& d, const fitted_quantity& q, const moved_number& number,
               const numbers& errors, double z) {
  const bool constant = q.term.empty() && q.name.empty();
  double free = nan, error = nan;
  std::function<double(double)> natural = number.natural;
  if (number.coordinate < 0) {
    free = d.u[number.index];
    if (!d.criterion_covariance.empty() && !at_criterion_boundary(d, number.index))
      error = std::sqrt(d.criterion_covariance[number.index * (d.u.size() + 1)]);
  } else {
    const auto j = static_cast<std::size_t>(number.coordinate);
    const bool positive = log_of_effect(d, j);  // its interval is that of its logarithm
    free = constant || positive ? d.x[j] : d.coefficients.numbers("estimate")[j];
    error = positive ? errors[j] / std::exp(free) : errors[j];
    if (!constant && !positive) natural = [](double v) { return v; };
  }
  if (!(error > 0.0)) {
    out.push(q.equation, q.term, q.name, natural(free), nan, nan, "no_estimate", "no_estimate");
    return;
  }
  double lower = natural(free - z * error), upper = natural(free + z * error);
  if (lower > upper) std::swap(lower, upper);
  out.push(q.equation, q.term, q.name, natural(free), lower, upper, "found", "found");
}

// The row of the constant parameters with a probability that reads the log-ratios of its whole set.
std::optional<std::size_t> row_of_share(const fitted_model_data& d, const std::string& parameter) {
  const texts& names = d.constants.text("parameter");
  const auto row = static_cast<std::size_t>(std::ranges::find(names, parameter) - names.begin());
  if (row == names.size() || d.constants.text("state")[row] == "held") return std::nullopt;
  const int j = constant_coordinate(d, parameter);
  if (j >= 0) {
    const int p = d.lowered.coordinates[static_cast<std::size_t>(j)].parameters.front();
    if (d.lowered.parameters[static_cast<std::size_t>(p)].link.name != "alr") return std::nullopt;
  }
  return row;
}

// On the logit of the probability, then mapped.
void push_share(interval_rows& out, const result_table& constants, std::size_t row, double z) {
  const std::string& name = constants.text("parameter")[row];
  const double p = constants.numbers("estimate")[row], error = constants.numbers("standard_error")[row];
  if (!(error > 0.0)) {
    out.push(name, "", "", p, nan, nan, "no_estimate", "no_estimate");
    return;
  }
  const double logit = std::log(p) - std::log1p(-p), half = z * error / (p * (1.0 - p));
  out.push(name, "", "", p, link_value(logit_map(), logit - half).value, link_value(logit_map(), logit + half).value, "found",
           "found");
}

// ---------------------------------------------------------------- search of an end

struct searched_end {
  double free = nan;
  std::string state = "not_found";
  double likelihood_ratio = nan;
};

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
  const covariance_kind kind = covariance_of(d, *wald);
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
    if (error > 0.0 && log_of_effect(d, j))
      out.push(c.equation, c.term, c.label, estimate, estimate * std::exp(-z * error / estimate),
               estimate * std::exp(z * error / estimate), "found", "found");
    else if (error > 0.0)
      out.push(c.equation, c.term, c.label, estimate, estimate - z * error, estimate + z * error, "found", "found");
    else none(c.equation, c.term, c.label, estimate);
  }
  std::size_t row = 0;
  for (const penalized_block& b : d.penalties.blocks)
    for (std::size_t k = 0; k < b.sources.size(); ++k) {
      const hyperparameter_source& src = b.sources[k];
      if (!src.equation.empty()) {
        for (const equation_column& col : src.equation) {
          if (col.label.empty()) continue;
          const fitted_quantity q{b.equation, b.term, equation_label(b, k, col)};
          if (col.coordinate < 0) none(q.equation, q.term, q.name, d.hyperparameters.numbers("estimate")[row]);
          else push_wald(out, d, q, find_number(d, q), errors, z);
          ++row;
        }
        continue;
      }
      const fitted_quantity q{b.equation, b.term, hyperparameter_label(b, k)};
      if (src.coordinate < 0) none(q.equation, q.term, q.name, d.hyperparameters.numbers("estimate")[row]);
      else push_wald(out, d, q, find_number(d, q), errors, z);
      ++row;
    }
  const texts& parameter = constants.text("parameter");
  for (std::size_t i = 0; i < parameter.size(); ++i) {
    const double estimate = constants.numbers("estimate")[i], error = constants.numbers("standard_error")[i];
    if (!(error > 0.0)) none(parameter[i], "", "", estimate);
    else if (const auto share = row_of_share(d, parameter[i])) push_share(out, constants, *share, z);
    else push_wald(out, d, {parameter[i]}, find_number(d, {parameter[i]}, true), errors, z);
  }
  out.covariance.assign(out.name.size(), covariance_name(kind));
  return out.table();
}

namespace {

// With break-points of each subject: the engine's intervals, by the marginal likelihood also after a fit by the restricted one.
void push_break_point_intervals(interval_rows& out, const fitted_model& fit, const data_table& data,
                                const std::vector<fitted_quantity>& quantities, const std::vector<moved_number>& resolved,
                                const interval_request& request, const fit_progress_callback& progress) {
  const fitted_model_data& d = fit.data();
  const std::size_t H = d.penalties.coordinates.size();
  const bool restricted = d.criterion.kind == criterion_kind::restricted_likelihood;
  std::vector<std::size_t> entries;
  for (std::size_t i = 0; i < resolved.size(); ++i) {
    const moved_number& r = resolved[i];
    const model_error_place at{.parameter = quantities[i].equation, .term = quantities[i].term};
    if (r.coordinate >= 0 && is_effect_of_level(d.lowered, r.coordinate))
      throw model_error(code::not_applicable, at, "the effect of a level is integrated out, and has no likelihood of its own",
                        "Use a Wald interval");
    if (restricted && r.coordinate < 0)
      throw model_error(code::not_applicable, at, "the restricted likelihood is maximized on this number, and only a Wald interval is computed from it",
                        "Use a Wald interval, or fit by maximum likelihood");
    if (lacks_distance(d, r, request)) continue;
    entries.push_back(r.coordinate >= 0 ? H + static_cast<std::size_t>(r.coordinate)
                      : r.index < H     ? r.index
                                        : H + static_cast<std::size_t>(d.on_criterion[r.index - H]));
  }
  const std::vector<engine::break_point_interval> intervals = break_point_intervals(fit, data, entries, request, progress);
  const auto state_of = [](const engine::break_point_limit& l) -> std::string {
    using enum engine::break_point_limit_state;
    switch (l.state) {
      case found: return l.from_inflection ? "from_inflection" : "found";
      case open: return "domain_end";
      case searches_ran_out: return "not_found";
      case failed: return "no_fit_beyond";
      case not_computed: break;
    }
    return "stopped";
  };
  std::size_t next = 0;
  for (std::size_t i = 0; i < quantities.size(); ++i) {
    const fitted_quantity& q = quantities[i];
    const moved_number& r = resolved[i];
    if (lacks_distance(d, r, request)) {
      push_no_estimate(out, d, q, r);
      continue;
    }
    const std::size_t k = next++;
    const double estimate = r.natural(r.coordinate >= 0 ? d.x[static_cast<std::size_t>(r.coordinate)] : d.u[r.index]);
    if (k >= intervals.size() || intervals[k].stopped) {
      out.push(q.equation, q.term, q.name, estimate, nan, nan, "stopped", "stopped");
    } else if (!intervals[k].higher.empty()) {
      out.push(q.equation, q.term, q.name, estimate, nan, nan, "below_the_fit", "below_the_fit");
    } else {
      const engine::break_point_limit *lower = &intervals[k].lower, *upper = &intervals[k].upper;
      if (r.natural(intervals[k].estimate - 1e-3) > r.natural(intervals[k].estimate + 1e-3)) std::swap(lower, upper);
      const auto end = [&](const engine::break_point_limit& l) { return std::isnan(l.value) ? nan : r.natural(l.value); };
      out.push(q.equation, q.term, q.name, estimate, end(*lower), end(*upper), state_of(*lower), state_of(*upper),
               lower->likelihood_ratio, upper->likelihood_ratio);
    }
    if (restricted) out.note.back() = "by the marginal likelihood: the fit is by the restricted one";
  }
}

interval_rows intervals_of_numbers(const fitted_model& fit, const data_table& data,
                                   const std::vector<fitted_quantity>& quantities, const interval_request& request,
                                   const fit_progress_callback& progress) {
  const fitted_model_data& d = fit.data();
  const double z = math::Phi_inv(0.5 * (1.0 + request.level));

  const auto* wald = std::get_if<wald_statistic>(&request.statistic);
  // a constant beside smooths is no single number of the criterion, and its Wald interval is that of coefficient_table()
  std::vector<std::optional<std::size_t>> summed(quantities.size()), shares(quantities.size());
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
    if (wald && wald->reference == wald_reference::chi_squared && q.term.empty() && q.name.empty())
      shares[i] = row_of_share(d, q.equation);
    resolved.push_back(summed[i] || shares[i] ? moved_number{} : find_number(d, q, true));
  }

  interval_rows out;

  // Wald intervals
  if (wald) {
    const covariance_kind kind = covariance_of(d, *wald);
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
      if (quantities.empty()) return out;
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
          const bool positive = log_of_effect(d, j);
          const double lower = positive ? est * std::exp(-quantile * se / est) : est - quantile * se;
          const double upper = positive ? est * std::exp(quantile * se / est) : est + quantile * se;
          out.push(quantities[i].equation, quantities[i].term, quantities[i].name, est, lower, upper, "found", "found");
        }
        out.covariance.assign(out.name.size(), covariance_name(kind));
        return out;
      } catch (const std::logic_error& e) {
        throw_engine_refusal(e.what(), &opened->setup.lowered, d.plan.rows);
      }
    }

    // Chi-squared Wald
    for (std::size_t i = 0; i < quantities.size(); ++i) {
      const fitted_quantity& q = quantities[i];
      if (shares[i]) {
        push_share(out, fit.constant_parameter_table(kind), *shares[i], z);
        continue;
      }
      if (!summed[i]) {
        push_wald(out, d, q, resolved[i], errors, z);
        continue;
      }
      const double estimate = d.coefficients.numbers("estimate")[*summed[i]], error = errors[*summed[i]];
      const char* const state = error > 0.0 ? "found" : "no_estimate";
      out.push(q.equation, q.term, q.name, estimate, estimate - z * error, estimate + z * error, state, state);
    }
    out.covariance.assign(out.name.size(), covariance_name(kind));
    return out;
  }

  // Restricted-fit statistics: likelihood ratio, score, gradient
  if (quantities.empty()) return out;
  if (d.plan.route == fit_route::break_points) {
    push_break_point_intervals(out, fit, data, quantities, resolved, request, progress);
    return out;
  }

  if (has_common_break_points(d.lowered)) {
    const std::unique_ptr<opened_places> opened = open_common_places(fit, data);
    try {
      for (std::size_t i = 0; i < quantities.size(); ++i) {
        if (lacks_distance(d, resolved[i], request)) {
          push_no_estimate(out, d, quantities[i], resolved[i]);
          continue;
        }
        common_place_walk search(d, *opened, resolved[i], request.level, request.iteration_budget, progress);
        const auto place = [&](double t) -> restricted_place {
          const profile_place& p = search.at(t);
          if (p.state == "not_converged") return {{}, false};
          return {{.value = p.value, .slope = p.slope, .variance = 1.0 / p.curvature}, true};
        };
        push_searched_interval(out, quantities[i], place, search.estimate(), search.scale(), search.longest_step(), search.flat_side(),
                               search.tolerance(), resolved[i].natural, request, z);
      }
      return out;
    } catch (const std::logic_error& e) {
      throw_engine_refusal(e.what(), &opened->setup.lowered, d.plan.rows);
    }
  }

  const std::unique_ptr<opened_criterion> opened = open_criterion(fit, data);
  try {
    for (std::size_t i = 0; i < quantities.size(); ++i) {
      const fitted_quantity& q = quantities[i];
      const moved_number& r = resolved[i];
      if (lacks_distance(d, r, request)) {
        push_no_estimate(out, d, q, r);
      } else if (r.coordinate < 0) {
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
    return out;
  } catch (const std::logic_error& e) {
    throw_engine_refusal(e.what(), &opened->setup.lowered, d.plan.rows);
  }
}

}  // namespace

static result_table intervals_of(const fitted_model& fit, const data_table& data,
                                 const std::vector<fitted_quantity>& quantities, const interval_request& request,
                                 const interval_statistic& of_places, const fit_progress_callback& progress) {
  const fitted_model_data& d = fit.data();
  check_request(d, request);

  const bool place_is_wald = std::holds_alternative<wald_statistic>(of_places);
  std::vector<std::optional<place_of_break_point>> places(quantities.size());
  std::vector<char> is_new(quantities.size(), 0);
  std::vector<char> is_level(quantities.size(), 0);
  bool any_new = false;
  for (std::size_t i = 0; i < quantities.size(); ++i) {
    places[i] = find_place(d, quantities[i]);
    if (places[i]) {
      const break_point_change kind = d.lowered.break_points[static_cast<std::size_t>(places[i]->term)].kind;
      if (!place_is_wald || kind != break_point_change::slope) {
        is_new[i] = 1;
        any_new = true;
      }
    }
  }
  if (d.plan.route == fit_route::break_points && !place_is_wald && std::holds_alternative<wald_statistic>(request.statistic)) {
    const std::size_t H = d.penalties.coordinates.size();
    for (std::size_t i = 0; i < quantities.size(); ++i) {
      if (is_new[i] || quantities[i].term.empty()) continue;
      const moved_number r = find_number(d, quantities[i], true);
      if (r.coordinate < 0 && r.index < H) continue;
      const std::size_t j =
          r.coordinate >= 0 ? static_cast<std::size_t>(r.coordinate) : static_cast<std::size_t>(d.on_criterion[r.index - H]);
      if (average_position_of(d.lowered, j).first >= 0) is_level[i] = 1;
    }
  }
  std::vector<fitted_quantity> other_quantities, level_quantities;
  for (std::size_t i = 0; i < quantities.size(); ++i) {
    if (is_new[i]) continue;
    (is_level[i] ? level_quantities : other_quantities).push_back(quantities[i]);
  }

  interval_request place_request = request;
  place_request.statistic = of_places;
  for (std::size_t i = 0; i < quantities.size(); ++i)
    if (is_new[i]) check_place_request(d, *places[i], quantities[i], place_request);

  interval_rows others, levels;
  if (!other_quantities.empty() || quantities.empty())
    others = intervals_of_numbers(fit, data, other_quantities, request, progress);
  if (!level_quantities.empty())
    levels = intervals_of_numbers(fit, data, level_quantities, place_request, progress);

  std::vector<place_set> sets(quantities.size());
  if (any_new) {
    const auto began = std::chrono::steady_clock::now();
    bool stopped = false;
    std::exception_ptr thrown;
    common_place_trace trace;
    if (progress) {
      trace = [&](const engine::common_break_point_progress& p) {
        if (stopped) return optimizers::optimizer_request::stop;
        try {
          const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
          stopped = progress({.phase = fit_phase::break_point_places, .iteration = p.round, .value = p.value,
                              .elapsed_seconds = elapsed}) == fit_request::stop;
        } catch (...) {
          thrown = std::current_exception();
          throw;
        }
        return stopped ? optimizers::optimizer_request::stop : optimizers::optimizer_request::proceed;
      };
    }
    const std::unique_ptr<opened_places> opened = open_common_places(fit, data, std::move(trace));
    try {
      for (std::size_t i = 0; i < quantities.size(); ++i)
        if (is_new[i]) sets[i] = confidence_set_of(*opened, *places[i], place_request);
    } catch (const std::logic_error& e) {
      if (thrown) std::rethrow_exception(thrown);
      throw_engine_refusal(e.what(), &opened->setup.lowered, d.plan.rows);
    }
  }

  interval_rows out;
  std::size_t other_row = 0, level_row = 0;
  const auto copy_row = [&](const interval_rows& from, std::size_t& row) {
    out.push(from.equation[row], from.term[row], from.name[row], from.estimate[row], from.lower[row], from.upper[row],
             from.lower_state[row], from.upper_state[row], from.lower_lr[row], from.upper_lr[row]);
    out.covariance.back() = from.covariance[row];
    out.note.back() = from.note[row];
    ++row;
  };
  for (std::size_t i = 0; i < quantities.size(); ++i) {
    const fitted_quantity& q = quantities[i];
    if (is_new[i]) {
      const place_set& s = sets[i];
      for (const place_piece& p : s.pieces) {
        out.push(q.equation, q.term, q.name, s.estimate, p.lower, p.upper, p.lower_state, p.upper_state);
        out.note.back() = s.note;
      }
    } else if (is_level[i]) {
      copy_row(levels, level_row);
    } else {
      copy_row(others, other_row);
    }
  }
  return out.table();
}

result_table confidence_intervals(const fitted_model& fit, const data_table& data,
                                  const std::vector<fitted_quantity>& quantities, const interval_request& request,
                                  const fit_progress_callback& progress) {
  return intervals_of(fit, data, quantities, request, request.statistic, progress);
}

result_table confidence_intervals(const fitted_model& fit, const data_table& data,
                                  const std::vector<fitted_quantity>& quantities, const usual_statistics& statistics,
                                  const fit_progress_callback& progress) {
  const interval_request request{wald_statistic{}, statistics.level, statistics.iteration_budget};
  return intervals_of(fit, data, quantities, request, lrt_statistic{}, progress);
}

}  // namespace laplace::model
