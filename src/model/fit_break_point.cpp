// fit() of a model with break-points: from the lowered model to the solver of its law, and what is read from it.
#include "break_point_values.hpp"
#include "fit_setup.hpp"

#include "name_list.hpp"

#include <laplace/model/register_break_point.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <functional>
#include <iterator>
#include <limits>
#include <numeric>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace laplace::model {

namespace detail_fit {

namespace {

using detail_names::number_text;
using detail_names::quoted;
using texts = std::vector<std::string>;

// Where the variance of a coefficient at the end of a fit, times its information at the start, is above this, the rows do not hold
// it back, as when a change separates the zeros from the ones. Correlated columns give at most some thousands.
constexpr double separated_variance_ratio = 1e6;
// The gain of a fit at the places of a start: how much it raises the log-likelihood of the rows less the penalty of the effects
// (minus the logarithm of their density). Above this gain for each subject the start is far from the data. Nearer starts stay as
// they are: with little information a change fitted at one place holds the search at that place.
constexpr double far_start_gain = 3.0;

std::string listed(const texts& names) {
  std::string text;
  for (std::size_t i = 0; i < std::min<std::size_t>(names.size(), 5); ++i) text += (i ? "; " : "") + names[i];
  if (names.size() > 5) text += " and " + std::to_string(names.size() - 5) + " more";
  return text;
}

std::size_t outer_entry(const fit_setup& s, std::size_t a) {
  const std::size_t H = s.penalties.coordinates.size();
  return a < H ? a : H + static_cast<std::size_t>(s.on_criterion[a - H]);
}

std::vector<engine::break_point_term> engine_break_points(const lowered_model& low) {
  std::vector<engine::break_point_term> out;
  out.reserve(low.break_points.size());
  for (const lowered_break_point& b : low.break_points) {
    engine::break_point_term t;
    t.predictor = b.predictor;
    t.kind = b.kind == break_point_change::slope  ? engine::break_point_kind::slope
             : b.kind == break_point_change::jump ? engine::break_point_kind::jump
                                                  : engine::break_point_kind::slope_and_jump;
    t.n_break_points = b.count;
    t.z = b.z;
    t.group_effect = b.group_effect;
    for (const lowered_break_point_constant& c : b.constants) t.constants.push_back({c.effect, c.coordinate, c.value});
    out.push_back(std::move(t));
  }
  return out;
}

numbers effects_of_subject(const break_point_solution& r, std::size_t g, int term, std::size_t n_effects, bool deviations) {
  numbers out(n_effects, nan);
  if (r.moments.empty()) return out;
  const engine::break_point_effect_moments& m = r.moments[g];
  for (std::size_t p = 0; p < r.effects.size(); ++p) {
    if (r.effects[p].term != term) continue;
    const auto e = static_cast<std::size_t>(r.effects[p].effect);
    out[e] = deviations ? std::sqrt(m.covariance[p * (p + 1) / 2 + p]) : m.mean[p];
  }
  return out;
}

// The inverse of a covariance matrix of the effects of a subject, `n` by `n` and scaled to unit diagonal before the factor;
// empty when it is singular.
numbers inverse_of_covariance(const numbers& V, std::size_t n) {
  if (n == 0) return {};
  numbers d(n);
  for (std::size_t i = 0; i < n; ++i) {
    const double v = V[i * n + i];
    if (!(v > 0.0) || !std::isfinite(v)) return {};
    d[i] = std::sqrt(v);
  }
  numbers L(n * n, 0.0);
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j <= i; ++j) {
      double sum = i == j ? 1.0 : V[i * n + j] / (d[i] * d[j]);
      if (!std::isfinite(sum)) return {};
      for (std::size_t k = 0; k < j; ++k) sum -= L[i * n + k] * L[j * n + k];
      if (i == j) {
        if (!(sum > 1e-12) || !std::isfinite(sum)) return {};
        L[i * n + i] = std::sqrt(sum);
      } else {
        L[i * n + j] = sum / L[j * n + j];
      }
    }
  }
  numbers inv(n * n, 0.0), y(n), z(n);
  for (std::size_t c = 0; c < n; ++c) {
    y[c] = 1.0 / L[c * n + c];
    for (std::size_t i = c + 1; i < n; ++i) {
      double sum = 0.0;
      for (std::size_t k = c; k < i; ++k) sum += L[i * n + k] * y[k];
      y[i] = -sum / L[i * n + i];
    }
    for (std::size_t i = n; i-- > c;) {
      double sum = y[i];
      for (std::size_t k = i + 1; k < n; ++k) sum -= L[k * n + i] * z[k];
      z[i] = sum / L[i * n + i];
      const double v = z[i] / (d[i] * d[c]);
      if (!std::isfinite(v)) return {};
      inv[i * n + c] = inv[c * n + i] = v;
    }
  }
  return inv;
}

void place_estimates(const fit_setup& s, const break_point_solution& r, fit_outcome& o) {
  const std::size_t H = s.penalties.coordinates.size();
  const auto C = static_cast<std::size_t>(s.lowered.spec.n_global);
  const auto W = static_cast<std::size_t>(s.lowered.spec.group_width);
  const auto G = static_cast<std::size_t>(s.lowered.spec.n_groups);

  o.u.resize(H + s.on_criterion.size());
  for (std::size_t a = 0; a < o.u.size(); ++a) o.u[a] = r.fit.estimate[outer_entry(s, a)];

  o.x.assign(C + G * W, nan);
  o.variance.assign(C + G * W, nan);
  for (std::size_t c = 0; c < C; ++c) o.x[c] = r.fit.estimate[H + c];

  // The shared coefficients are themselves on the criterion. The information of a subject is the inverse of the covariance of
  // its effects given its response, law included, so the curvature of the penalties stays empty; and where that matrix is
  // singular nothing is kept and the derivatives stay NaN, so that what reads those effects has no standard error.
  o.mode_derivative.assign(o.u.size() * o.x.size(), nan);
  for (std::size_t a = 0; a < o.u.size(); ++a)
    for (std::size_t c = 0; c < C; ++c)
      o.mode_derivative[a * o.x.size() + c] = a >= H && s.on_criterion[a - H] == static_cast<int>(c) ? 1.0 : 0.0;
  o.information.n = static_cast<int>(o.x.size());
  o.penalty_curvature.n = static_cast<int>(o.x.size());

  if (!r.moments.empty()) {
    std::vector<std::pair<std::size_t, std::size_t>> present;  // (column, p), sorted by column
    for (std::size_t p = 0; p < r.effects.size(); ++p)
      if (r.effects[p].column >= 0) present.emplace_back(static_cast<std::size_t>(r.effects[p].column), p);
    std::ranges::sort(present);
    const std::size_t n_sub = present.size();
    numbers V(n_sub * n_sub, 0.0);

    for (std::size_t g = 0; g < G; ++g) {
      const engine::break_point_effect_moments& m = r.moments[g];
      for (const auto& [column, p] : present) {
        const std::size_t j = C + g * W + column;
        o.x[j] = m.mean[p] - m.constant[p];
        o.variance[j] = m.covariance[p * (p + 1) / 2 + p];
      }
      for (std::size_t a = 0; a < n_sub; ++a) {
        const std::size_t pa = present[a].second;
        for (std::size_t b = 0; b <= a; ++b) {
          const std::size_t pb = present[b].second;
          const std::size_t hi = std::max(pa, pb), lo = std::min(pa, pb);
          V[a * n_sub + b] = V[b * n_sub + a] = m.covariance[hi * (hi + 1) / 2 + lo];
        }
      }
      const numbers inv = inverse_of_covariance(V, n_sub);
      if (inv.empty()) continue;
      for (std::size_t col = 0; col < n_sub; ++col) {
        const int c_idx = static_cast<int>(C + g * W + present[col].first);
        for (std::size_t row = col; row < n_sub; ++row) {
          const int r_idx = static_cast<int>(C + g * W + present[row].first);
          o.information.row.push_back(r_idx);
          o.information.column.push_back(c_idx);
          o.information.value.push_back(inv[row * n_sub + col]);
        }
      }
      if (r.mean_derivatives.size() <= g) continue;
      const engine::break_point_effect_mean_derivatives& md = r.mean_derivatives[g];
      const std::size_t m_entries = md.entry.size();
      for (std::size_t a = 0; a < o.u.size(); ++a) {
        const std::size_t target = outer_entry(s, a);
        const auto at = std::ranges::lower_bound(md.entry, target);
        const bool found = at != md.entry.end() && *at == target;
        const std::size_t k = found ? static_cast<std::size_t>(at - md.entry.begin()) : 0;
        for (const auto& [column, p] : present) {
          const std::size_t j = C + g * W + column;
          o.mode_derivative[a * o.x.size() + j] = found ? md.value[p * m_entries + k] : 0.0;
        }
      }
    }
  }

  o.at_kink.assign(C + G * W, 0);
  o.starts_tried = static_cast<int>(r.fit.maxima.size());
  o.value = -r.fit.criterion_value;
  for (const int entry : r.fit.undetermined)
    if (entry >= static_cast<int>(H)) o.undetermined.push_back(entry - static_cast<int>(H));

  for (std::size_t a = 0; a < o.u.size(); ++a) {
    if (std::ranges::find(r.fit.at_limit, static_cast<int>(outer_entry(s, a))) == r.fit.at_limit.end()) continue;
    o.boundary_index.push_back(static_cast<int>(a));
    o.boundary.push_back({.direction = 0});
  }
  describe_boundary(s, o);
}

criterion_covariance covariance_of(const fit_setup& s, const break_point_solution& r, const fit_outcome& o) {
  criterion_covariance w;
  const std::size_t H = s.penalties.coordinates.size();
  const auto C = static_cast<std::size_t>(s.lowered.spec.n_global);
  const std::size_t A = H + C;
  const numbers& M = r.fit.covariance_root;
  if (M.size() != A * A) return w;

  const std::size_t n = o.u.size();
  w.entries.assign(n * n, 0.0);
  const auto in = [](const std::vector<int>& list, std::size_t entry) {
    return std::ranges::find(list, static_cast<int>(entry)) != list.end();
  };
  for (std::size_t a = 0; a < n; ++a) {
    const std::size_t oa = outer_entry(s, a);
    for (std::size_t b = 0; b < n; ++b) {
      const std::size_t ob = outer_entry(s, b);
      if (in(r.fit.undetermined, oa) || in(r.fit.undetermined, ob)) {
        w.entries[b * n + a] = nan;
      } else if (in(r.fit.at_limit, oa) || in(r.fit.at_limit, ob)) {
        w.entries[b * n + a] = 0.0;
      } else {
        double v = 0.0;
        for (std::size_t k = 0; k < A; ++k) v += M[oa * A + k] * M[ob * A + k];
        w.entries[b * n + a] = v;
      }
    }
  }
  w.curvature.positive_definite = r.fit.undetermined.empty();
  return w;
}

void add_changes(fit_setup& s, const numbers& x) {
  lowered_model& low = s.lowered;
  engine::row_model_spec& spec = low.spec;
  add_break_points(low, x, false);
  const compiled_form_choice form = find_compiled_form(low.law, s.form_request);
  const int parameters = form.form.write_instance(low.law, spec.response_dimension, spec);
  s.model = engine::build_row_model(spec, parameters);
  engine::attach_law(s.model, *form.form.operations);
}

std::string two_digits(double v) {
  char text[32];
  std::snprintf(text, sizeof text, "%.2g", v);
  return text;
}

bool is_restricted(const break_point_solution& r) {
  return r.fit.criterion == engine::break_point_criterion::restricted_likelihood && !r.fit.integrated.empty();
}

// Whether the engine integrates the coefficients that the plan says; the roles are of the description, and the engine reads
// the columns.
void check_integrated(const fit_setup& s) {
  const lowered_model& low = s.lowered;
  std::set<int> read;  // by the predictor of a term, or by a constant of a break-point
  std::set<int> predictors;
  for (const lowered_break_point& b : low.break_points) {
    predictors.insert(b.predictor);
    for (const lowered_break_point_constant& c : b.constants) read.insert(c.coordinate);
  }
  for (const engine::design_entries& e : low.spec.design)
    if (predictors.contains(e.predictor)) read.insert(e.coefficient.begin(), e.coefficient.end());
  for (const int c : s.on_criterion)
    if (s.roles[static_cast<std::size_t>(c)] == integrated && !read.contains(c)) {
      const lowered_coordinate& at = low.coordinates[static_cast<std::size_t>(c)];
      throw model_error(model_error_code::unsupported_combination, {.parameter = at.equation, .term = at.term},
                        "the restricted likelihood integrates only the coefficients of the equation of the break-point, and not " +
                            coordinate_text(at),
                        "Give it the role `on_criterion`");
    }
}

fit_certificate break_point_certificate(const fit_setup& s, const break_point_solution& r, const fit_outcome& o,
                                        const criterion_covariance& w, const break_point_fit_settings& used, bool asked_restricted) {
  const lowered_grouping& subjects = s.lowered.groupings.front();
  const auto names = [&](const std::vector<int>& list) {
    std::string text = "the subjects ";
    for (std::size_t i = 0; i < std::min<std::size_t>(list.size(), 5); ++i)
      text += (i ? ", " : "") + quoted(subjects.levels[static_cast<std::size_t>(list[i])]);
    if (list.size() > 5) text += " and " + std::to_string(list.size() - 5) + " more";
    return text + " of " + quoted(subjects.factor);
  };

  fit_certificate c;
  c.route = fit_route::break_points;
  c.starts_tried = o.starts_tried;
  c.boundary = o.boundary;
  c.stopped_by_request = r.fit.stopped;
  c.events = s.events;
  c.criterion_search = search_summary{
      .status = r.fit.stopped && !r.fit.converged ? "stopped_by_request" : r.fit.settled ? "converged" : "not_settled",
      .value = o.value,
      .iterations = r.fit.rounds};
  if (!w.entries.empty()) c.criterion_curvature = w.curvature;

  break_point_integration bp;
  bp.merged_histories = r.route == engine::break_point_route::merged_histories;
  bp.no_histories = r.no_histories;
  bp.points = r.fit.n_points;
  bp.numerical_error = r.fit.numerical_error;
  bp.log_likelihood_error = r.fit.log_likelihood_error;
  const bool restricted = is_restricted(r);
  const bool checked = restricted && !(r.fit.stopped && !r.fit.converged);
  if (checked) {
    bp.laplace_error = r.fit.laplace_error;
    bp.laplace_error_deviation = r.fit.laplace_error_se;
    bp.laplace_effective_share = r.fit.laplace_effective_share;
  }
  for (const int g : r.fit.doubtful) bp.few_points.push_back(subjects.levels[static_cast<std::size_t>(g)]);
  c.break_points = std::move(bp);

  if (!r.fit.doubtful.empty())
    c.events.push_back({certificate_event_kind::inexact_integral, "few_effective_points",
                        static_cast<long>(r.fit.doubtful.size()),
                        c.break_points->merged_histories
                            ? "The integral over the positions of the break-points of " + names(r.fit.doubtful) +
                                  " does not reach its accuracy, because their density is too narrow: the estimates may be wrong."
                            : "Few points carry the likelihood of " + names(r.fit.doubtful) +
                                  ": their rows are far from what the model expects, and the estimates may be wrong."});
  if (r.fit.standard_error_change > 0.1)
    c.events.push_back({certificate_event_kind::inexact_integral, "standard_errors_depend_on_points", 1,
                        (std::isinf(r.fit.standard_error_change)
                             ? std::string("With another choice of the points the second derivatives are not those of a maximum: "
                                           "the standard errors are left out.")
                             : "With another choice of the points" +
                                   (r.fit.standard_error_points > 0 ? ", " + std::to_string(r.fit.standard_error_points) + " for each subject,"
                                                                    : std::string()) +
                                   " a standard error changes by " +
                                   number_text(100.0 * r.fit.standard_error_change) + " per cent: they are not reliable.") +
                            " This happens where a position hardly varies among the subjects."});
  if (r.fit.sent_on > 0)
    c.events.push_back({certificate_event_kind::fallback, "interval_found_higher_maximum", 1,
                        "The search of an interval found a higher maximum than the starts, and the fit went on from it."});

  const std::string off = "By " + std::to_string(r.fit.laplace_draws) + " random draws the Laplace approximation of the restricted "
                          "log-likelihood is off by " + two_digits(r.fit.laplace_error) + " (standard error " +
                          two_digits(r.fit.laplace_error_se) + ")";
  const std::string where = " This happens where the data hardly determine the standard deviation of a position";
  const std::string by_likelihood = where + ": compare with the fit by maximum likelihood, without the option `method`.";
  if (checked && std::fabs(r.fit.laplace_error) > 0.1)
    c.events.push_back({certificate_event_kind::inexact_integral, "restricted_likelihood_inexact", 1,
                        off + ", above 0.1." + by_likelihood});
  else if (checked && r.fit.laplace_effective_share < 0.1)
    c.events.push_back({certificate_event_kind::inexact_integral, "restricted_likelihood_inexact", 1,
                        "The check of the restricted likelihood is not reliable: only " + two_digits(r.fit.laplace_effective_share) +
                            " of its random draws carry the value." + by_likelihood});
  // the search by maximum likelihood comes first, and what it says stands when it did not end well
  const bool given_up = asked_restricted && r.fit.criterion != engine::break_point_criterion::restricted_likelihood;
  if (given_up)
    c.events.push_back({certificate_event_kind::fallback, "restricted_likelihood_not_computed", 1,
                        "The restricted likelihood was not maximized: the estimates and the criterion are those of maximum likelihood."});

  const auto no_standard_errors = [&] {
    for (std::size_t a = 0; a < r.fit.standard_error.size(); ++a) {
      if (std::ranges::find(r.fit.held, static_cast<int>(a)) != r.fit.held.end()) continue;
      if (!std::isnan(r.fit.standard_error[a])) return false;
    }
    return true;
  };

  // Too few points also keep the search from settling, and then they are what the user can change.
  const bool too_few_points =
      !c.break_points->merged_histories && std::isfinite(r.fit.numerical_error) && r.fit.numerical_error > used.tolerance;

  using enum certificate_state;
  const auto say = [&](certificate_state state, const char* code, std::string reason) {
    c.state = state;
    c.reason_code = code;
    c.reason = std::move(reason);
  };
  if (r.fit.stopped && !r.fit.converged) {
    say(not_converged, "stopped_by_request",
        "The progress function asked to stop the fit. The estimates are the best found so far, and nothing was checked.");
  } else if (!std::isfinite(r.fit.log_likelihood)) {
    std::string who;
    if (r.fit.not_finite >= 0 && static_cast<std::size_t>(r.fit.not_finite) < subjects.levels.size())
      who = " for the subject " + quoted(subjects.levels[static_cast<std::size_t>(r.fit.not_finite)]) + " of " +
            quoted(subjects.factor);
    say(not_converged, "likelihood_not_finite",
        "The likelihood is zero or not a number" + who +
            ": a row that the law makes impossible, or break-points that cannot be in order. Give other starts, or look "
            "at its rows.");
  } else if (c.break_points->merged_histories && !r.fit.doubtful.empty() && !r.fit.converged) {
    say(not_converged, "integral_inexact",
        "The integral over the positions of the break-points of " + names(r.fit.doubtful) +
            " does not reach its accuracy, because their density is too narrow for the quadrature. Use fewer effects by "
            "subject, or a residual standard deviation that is not so small.");
  } else if (given_up && !std::isnan(r.fit.narrow_position)) {
    say(not_converged, "restricted_likelihood_not_computed",
        "The position of a break-point varies too little among the subjects for the restricted likelihood by weighted points: "
        "its standard deviation is " + number_text(r.fit.narrow_position) +
            ", less than 0.3 of the distance between two rows of a subject. The estimates are those of maximum likelihood.");
  } else if (given_up && std::fabs(r.fit.laplace_error) > 0.5) {
    say(not_converged, "laplace_approximation_inexact",
        "The search of the restricted likelihood has an end that is not used. " + off +
            ", above the limit of 0.5: the estimates are those of maximum likelihood." + where + ".");
  } else if (given_up && !r.fit.search_ends.empty()) {
    say(not_converged, "restricted_likelihood_not_computed",
        "The search of the restricted likelihood ended where it cannot be computed." + by_likelihood);
  } else if (restricted && !r.fit.settled) {
    say(not_converged, "search_not_settled", "The search of the restricted likelihood did not settle." + by_likelihood);
  } else if (!r.fit.settled && !too_few_points) {
    say(not_converged, "search_not_settled",
        "The search did not settle after " + std::to_string(r.fit.rounds) +
            " choices of the points. Raise the option `iteration_budget`, or use fewer effects by subject.");
  } else if (no_standard_errors() && r.fit.at_limit.empty() && !std::isinf(r.fit.standard_error_change)) {
    say(not_converged, "not_a_maximum",
        "The second derivatives at the estimate are not those of a maximum, so there are no standard errors. "
        "Use fewer effects by subject, or a simpler law of the effects.");
  } else if (r.fit.numerical_error > used.tolerance) {
    if (c.break_points->merged_histories) {
      say(not_converged, "integral_inexact",
          "Estimated again with twice the normals, " + std::to_string(r.fit.n_points) +
              " in a history, an estimate still moves by " + number_text(r.fit.numerical_error) +
              " standard errors, above the limit of " + number_text(used.tolerance) +
              ". Use fewer effects by subject, or a simpler law of the effects.");
    } else {
      std::vector<int> worst = r.fit.doubtful;
      if (worst.empty() && !r.fit.subjects.empty()) {
        std::vector<int> order(r.fit.subjects.size());
        std::iota(order.begin(), order.end(), 0);
        std::ranges::stable_sort(
            order, {}, [&](int g) { return r.fit.subjects[static_cast<std::size_t>(g)].effective_share; });
        order.resize(std::min<std::size_t>(order.size(), 3));
        worst = std::move(order);
      }
      say(not_converged, "integral_inexact",
          "Estimated again with other points, " + std::to_string(r.fit.n_points) +
              " for each subject, an estimate still moves by " + number_text(r.fit.numerical_error) +
              " standard errors, above the limit of " + number_text(used.tolerance) +
              ". The points serve worst " + names(worst) + "." +
              (r.fit.settled ? ""
                             : " The search did not settle either, after " + std::to_string(r.fit.rounds) +
                                   " choices of the points.") +
              " Use fewer effects by subject, or a simpler law of the effects.");
    }
  } else if (!r.fit.undetermined.empty()) {
    const std::size_t H = s.penalties.coordinates.size();
    texts what;
    for (const int entry : r.fit.undetermined) {
      if (entry < static_cast<int>(H)) {
        const penalty_coordinate& h = s.penalties.coordinates[static_cast<std::size_t>(entry)];
        const penalized_block& b = s.penalties.blocks[static_cast<std::size_t>(h.block)];
        what.push_back(owner_text(b.equation, b.term) + ", " +
                       quoted(hyperparameter_label(b, static_cast<std::size_t>(h.hyperparameter))));
      } else {
        what.push_back(coordinate_text(s.lowered.coordinates[static_cast<std::size_t>(entry) - H]));
      }
    }
    say(unknown, "estimates_not_determined", "The data do not determine these numbers: " + listed(what) + ".");
  } else if (given_up) {
    say(not_converged, "restricted_likelihood_not_computed",
        "The restricted likelihood cannot be computed at the estimates of maximum likelihood." + by_likelihood);
  } else if (!r.fit.converged) {
    say(not_converged, "higher_maximum_found",
        "The search of an interval found a higher maximum again. Give more `places` in the option `break_points`.");
  } else if (!r.fit.at_limit.empty()) {
    texts what;
    for (const boundary_coordinate& b : o.boundary) what.push_back(b.owner + ", " + quoted(b.name));
    say(boundary, "at_boundary",
        std::string(restricted ? "The restricted likelihood" : "The likelihood") + " no longer changes along: " + listed(what) + ".");
  } else {
    say(converged, "converged",
        std::string(restricted ? "The restricted likelihood" : "The likelihood") + " has a maximum at the estimate.");
  }
  return c;
}

std::string limit_state_text(engine::break_point_limit_state state) {
  using enum engine::break_point_limit_state;
  switch (state) {
    case found: return "found";
    case open: return "open";
    case searches_ran_out: return "searches_ran_out";
    case failed: return "failed";
    case not_computed: return "not_computed";
  }
  return "not_computed";
}

void write_break_points(const fit_setup& s, const std::vector<engine::break_point_term>& terms,
                        const break_point_solution& r, bool trusted, bool intervals, fitted_model_data& d) {
  const lowered_model& low = s.lowered;
  const lowered_grouping& subjects = low.groupings.front();
  const std::size_t G = subjects.levels.size();
  const int H = static_cast<int>(s.penalties.coordinates.size());
  const int C = low.spec.n_global;
  const auto A = static_cast<std::size_t>(H + C);

  texts s_eq, s_term, s_subject;
  numbers s_bp, s_pos, s_pos_sd, s_chg, s_chg_sd, s_jmp, s_jmp_sd, s_share;

  texts b_eq, b_term, b_lo_state, b_hi_state, b_note;
  numbers b_bp, b_avg, b_se, b_lo, b_hi;

  for (std::size_t t = 0; t < low.break_points.size(); ++t) {
    const lowered_break_point& b = low.break_points[t];
    const int block = static_cast<int>(b.group_effect.size()) / b.count;
    const bool has_jump = b.kind == break_point_change::slope_and_jump;

    std::vector<numbers> mean(G), sd(G);
    for (std::size_t g = 0; g < G; ++g) {
      mean[g] = effects_of_subject(r, g, static_cast<int>(t), b.group_effect.size(), false);
      sd[g] = trusted ? effects_of_subject(r, g, static_cast<int>(t), b.group_effect.size(), true)
                      : numbers(b.group_effect.size(), nan);
    }

    for (int k = 0; k < b.count; ++k) {
      const auto base = static_cast<std::size_t>(k * block);
      const auto pos_idx = base + static_cast<std::size_t>(block - 1);

      for (std::size_t g = 0; g < G; ++g) {
        s_eq.push_back(b.equation);
        s_term.push_back(b.term);
        s_bp.push_back(static_cast<double>(k + 1));
        s_subject.push_back(subjects.levels[g]);
        s_pos.push_back(mean[g][pos_idx]);
        s_pos_sd.push_back(sd[g][pos_idx]);
        s_chg.push_back(mean[g][base]);
        s_chg_sd.push_back(sd[g][base]);
        s_jmp.push_back(has_jump ? mean[g][base + 1] : nan);
        s_jmp_sd.push_back(has_jump ? sd[g][base + 1] : nan);
        s_share.push_back(r.moments.empty() ? nan : r.moments[g].effective_share);
      }

      const numbers w = engine::break_point_level_weights(terms[t], k, H, H + C);
      double avg = 0.0;
      if (r.fit.estimate.size() == A) {
        for (std::size_t a = 0; a < A; ++a) avg += w[a] * r.fit.estimate[a];
      } else {
        avg = nan;
      }

      const auto iv = std::ranges::find_if(r.fit.levels, [&](const engine::break_point_interval& one) {
        return one.term == static_cast<int>(t) && one.break_point == k;
      });

      double se = nan, lo = nan, hi = nan;
      std::string lo_state = "not_computed", hi_state = "not_computed";
      if (iv != r.fit.levels.end()) {
        lo = iv->lower.value;
        hi = iv->upper.value;
        lo_state = limit_state_text(iv->lower.state);
        hi_state = limit_state_text(iv->upper.state);
      }
      if (iv != r.fit.levels.end() && iv->criterion == r.fit.criterion) {
        se = trusted ? iv->standard_error : nan;
      } else if (trusted && r.fit.covariance_root.size() == A * A) {
        const bool any_undetermined = std::ranges::any_of(r.fit.undetermined, [&](int a) {
          return a >= 0 && static_cast<std::size_t>(a) < A && w[static_cast<std::size_t>(a)] != 0.0;
        });
        if (!any_undetermined) {
          double var = 0.0;
          for (std::size_t j = 0; j < A; ++j) {
            double sum = 0.0;
            for (std::size_t a = 0; a < A; ++a) sum += w[a] * r.fit.covariance_root[a * A + j];
            var += sum * sum;
          }
          se = std::sqrt(var);
        }
      }

      const int position_effect = (k + 1) * block - 1;
      const bool explained = std::ranges::any_of(b.constants, [&](const lowered_break_point_constant& c) {
        return c.effect == position_effect && !c.value.empty();
      });
      std::string note;
      if (explained)
        note = "The average over the subjects, whose positions depend on explanatory variables: it is not the constant of "
               "the equation.";
      if (iv != r.fit.levels.end() && (iv->lower.from_inflection || iv->upper.from_inflection))
        note += (note.empty() ? "" : " ") + std::string("The score interval ends where the profile stops being convex.");
      if (iv != r.fit.levels.end() && iv->criterion != r.fit.criterion)
        note += (note.empty() ? "" : " ") + std::string("The interval is by maximum likelihood") +
                (avg < lo || avg > hi ? ", and the estimate by restricted likelihood is outside it." : ".");
      if (!intervals && r.fit.converged)
        note += (note.empty() ? "" : " ") + std::string("The option `intervals` left the interval out") +
                (explained ? "." : "; the confidence intervals of the fit give it.");

      b_eq.push_back(b.equation);
      b_term.push_back(b.term);
      b_bp.push_back(static_cast<double>(k + 1));
      b_avg.push_back(avg);
      b_se.push_back(se);
      b_lo.push_back(lo);
      b_hi.push_back(hi);
      b_lo_state.push_back(std::move(lo_state));
      b_hi_state.push_back(std::move(hi_state));
      b_note.push_back(std::move(note));
    }
  }

  d.subject_break_points = result_table({{"equation", std::move(s_eq)},
                                         {"term", std::move(s_term)},
                                         {"break_point", std::move(s_bp)},
                                         {"subject", std::move(s_subject)},
                                         {"position", std::move(s_pos)},
                                         {"position_standard_deviation", std::move(s_pos_sd)},
                                         {"change", std::move(s_chg)},
                                         {"change_standard_deviation", std::move(s_chg_sd)},
                                         {"jump", std::move(s_jmp)},
                                         {"jump_standard_deviation", std::move(s_jmp_sd)},
                                         {"effective_share", std::move(s_share)}});
  const numbers none(b_eq.size(), nan);
  d.break_points = result_table({{"equation", std::move(b_eq)},
                                 {"term", std::move(b_term)},
                                 {"break_point", std::move(b_bp)},
                                 {"position", std::move(b_avg)},
                                 {"standard_error", std::move(b_se)},
                                 {"lower", std::move(b_lo)},
                                 {"upper", std::move(b_hi)},
                                 {"lower_state", std::move(b_lo_state)},
                                 {"upper_state", std::move(b_hi_state)},
                                 {"between_lower", none},
                                 {"between_upper", none},
                                 {"note", std::move(b_note)}});
}

break_point_problem break_point_problem_of(const fit_setup& s, const break_point_fit_settings& used,
                                           const fit_options& options) {
  const lowered_model& low = s.lowered;
  const int H = static_cast<int>(s.penalties.coordinates.size());
  const int C = low.spec.n_global;

  break_point_problem p;
  p.model = &s.model;
  p.terms = engine_break_points(low);
  p.penalties = make_lowered_penalty_terms(s.penalties, 0);
  p.hyperparameters = lowered_outer_hyperparameters(s.penalties);
  p.integration.n_points = used.points;
  if (options.memory_limit) p.integration.memory_limit = static_cast<std::size_t>(*options.memory_limit);

  numbers u = s.hyper_start;
  u.insert(u.end(), s.starts.front().begin(), s.starts.front().begin() + C);
  p.starts = {u};

  p.fit.criterion = engine::break_point_criterion::maximum_likelihood;  // automatic would be the restricted one
  p.fit.last_points = used.points;
  p.fit.first_points = std::min(p.fit.first_points, used.points);
  p.fit.search_points = std::min(p.fit.search_points, used.points);
  p.fit.max_points = used.max_points;
  p.fit.tolerance = used.tolerance;
  p.fit.level_intervals = used.intervals;
  p.fit.refine_standard_errors = used.refine_standard_errors;
  p.fit.interval = used.interval;
  if (options.iteration_budget) p.fit.max_rounds = *options.iteration_budget;
  p.fit.optimizer = options.outer_optimizer;
  for (int c = 0; c < C; ++c)
    if (!s.roles[static_cast<std::size_t>(c)])
      p.fit.held.push_back({H + c, s.starts.front()[static_cast<std::size_t>(c)]});
  return p;
}

break_point_solution solved(const std::string& law, break_point_problem& p, const fit_progress_callback& callback,
                            std::exception_ptr& thrown,
                            const std::function<void(const engine::break_point_fit_options&)>& before = {}) {
  const auto began = std::chrono::steady_clock::now();
  bool stopped = false;  // once it has asked to stop the user's function is not called again
  if (callback) {
    p.fit.progress = [&](const engine::break_point_progress& at) -> optimizers::optimizer_request {
      if (stopped) return optimizers::optimizer_request::stop;
      fit_phase phase = fit_phase::break_point_starts;
      switch (at.stage) {
        case engine::break_point_stage::starts: phase = fit_phase::break_point_starts; break;
        case engine::break_point_stage::finish: phase = fit_phase::break_point_search; break;
        case engine::break_point_stage::check: phase = fit_phase::break_point_check; break;
        case engine::break_point_stage::limits: phase = fit_phase::break_point_limits; break;
        case engine::break_point_stage::intervals: phase = fit_phase::break_point_intervals; break;
        case engine::break_point_stage::restricted: phase = fit_phase::break_point_search; break;
      }
      const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
      try {
        const fit_progress info{
            .phase = phase, .iteration = at.rounds, .value = -at.log_likelihood, .elapsed_seconds = elapsed};
        stopped = callback(info) == fit_request::stop;
        return stopped ? optimizers::optimizer_request::stop : optimizers::optimizer_request::proceed;
      } catch (...) {
        thrown = std::current_exception();
        throw;
      }
    };
  }

  const break_point_solver solver = find_break_point_solver(law);
  if (!solver) throw std::logic_error("the plan names a law without a break-point unit");
  if (before) before(p.fit);
  return solver(p);
}

[[noreturn]] void rethrow_break_point_refusal(const engine::break_point_refusal& e, const lowered_model* lowered,
                                              const std::vector<std::int64_t>& rows) {
  const std::string text = e.what();
  if (text.find("memory_limit") != std::string::npos)
    throw model_error(model_error_code::capacity_exceeded,
                      {.capacity = exceeded_capacity("memory_bytes", nan, nan)},
                      "the points of the subjects take more than the option `memory_limit` allows",
                      "Give a larger `memory_limit`, or fewer `points` in the option `break_points`");
  throw_engine_refusal(text, lowered, rows);
}

}  // namespace

void add_break_points(lowered_model& low, const numbers& x, bool new_rows) {
  if (has_common_break_points(low)) return write_change_columns(low, x);
  engine::row_model_spec& spec = low.spec;
  const std::size_t rows = spec.group.size();
  const auto width = static_cast<std::size_t>(spec.group_width);
  for (const lowered_break_point& b : low.break_points) {
    const std::size_t block = b.group_effect.size() / static_cast<std::size_t>(b.count);
    spec.offset.resize(static_cast<std::size_t>(spec.n_predictors));
    numbers& offset = spec.offset[static_cast<std::size_t>(b.predictor)];
    offset.resize(rows, 0.0);
    numbers effects(b.group_effect.size());
    for (std::size_t i = 0; i < rows; ++i) {
      const int subject = spec.group[i];  // -1: one that the fit does not have
      for (std::size_t e = 0; e < effects.size(); ++e)
        effects[e] = subject < 0 || b.group_effect[e] < 0
                         ? 0.0
                         : x[static_cast<std::size_t>(spec.n_global) + static_cast<std::size_t>(subject) * width +
                             static_cast<std::size_t>(b.group_effect[e])];
      for (const lowered_break_point_constant& c : b.constants)
        effects[static_cast<std::size_t>(c.effect)] +=
            x[static_cast<std::size_t>(c.coordinate)] *
            (c.value.empty() ? 1.0 : c.value[new_rows ? i : static_cast<std::size_t>(subject)]);
      for (std::size_t e = 0; e < effects.size(); e += block)
        offset[i] += break_point_value_at(b.kind, &effects[e], b.z[i]).value;
    }
  }
  if (!low.break_points.empty())
    for (int& subject : spec.group) subject = std::max(subject, 0);  // the engine wants a level, of which such a row reads nothing
}

bool start_at_held_places(const fit_setup& s, const std::vector<start_value>& given, bool expected,
                          const optimizers::optimizer_trace& trace, numbers& u) {
  const lowered_model& low = s.lowered;
  const std::size_t H = s.penalties.coordinates.size();
  const auto C = static_cast<std::size_t>(low.spec.n_global);

  numbers x = s.starts.front();
  for (std::size_t c = 0; c < C; ++c) x[c] = u[H + c];

  const std::vector<engine::penalty_hyperparameter> hyper = lowered_outer_hyperparameters(s.penalties);
  numbers natural(H);
  for (std::size_t a = 0; a < H; ++a) natural[a] = hyper[a].map.inverse(u[a]);

  std::vector<int> held = s.fixed;
  for (std::size_t c = 0; c < low.coordinates.size(); ++c) {
    const lowered_coordinate& coord = low.coordinates[c];
    const bool is_given = std::ranges::any_of(given, [&](const start_value& v) {
      return v.parameter == coord.equation && v.term == coord.term && v.label == coord.label;
    });
    if (is_given) held.push_back(static_cast<int>(c));
  }

  engine::row_model_spec spec = low.spec;
  const std::size_t rows = spec.group.size();
  for (const lowered_break_point& b : low.break_points) {
    const int block = static_cast<int>(b.group_effect.size()) / b.count;
    for (int k = 0; k < b.count; ++k) {
      const int pos_effect = (k + 1) * block - 1;
      numbers psi(rows, 0.0);
      for (const lowered_break_point_constant& c : b.constants) {
        if (c.effect != pos_effect) continue;
        held.push_back(c.coordinate);
        const double xc = x[static_cast<std::size_t>(c.coordinate)];
        for (std::size_t i = 0; i < rows; ++i)
          psi[i] += xc * (c.value.empty() ? 1.0 : c.value[static_cast<std::size_t>(spec.group[i])]);
      }
      const int pos_group = b.group_effect[static_cast<std::size_t>(pos_effect)];
      if (pos_group >= 0) {
        for (int g = 0; g < spec.n_groups; ++g) held.push_back(spec.n_global + g * spec.group_width + pos_group);
      }
      for (int e = k * block; e <= (k + 1) * block - 2; ++e) {
        const bool jump =
            b.kind == break_point_change::jump || (b.kind == break_point_change::slope_and_jump && e % block == 1);
        numbers base(rows);
        for (std::size_t i = 0; i < rows; ++i) {
          const double beyond = b.z[i] - psi[i];
          base[i] = jump ? (beyond > 0.0 ? 1.0 : 0.0) : std::max(beyond, 0.0);
        }
        for (const lowered_break_point_constant& c : b.constants) {
          if (c.effect != e) continue;
          numbers v(rows);
          for (std::size_t i = 0; i < rows; ++i)
            v[i] = base[i] * (c.value.empty() ? 1.0 : c.value[static_cast<std::size_t>(spec.group[i])]);
          spec.design.push_back(engine::design_column(b.predictor, v, c.coordinate));
        }
        const int chg_group = b.group_effect[static_cast<std::size_t>(e)];
        if (chg_group >= 0)
          spec.design.push_back(engine::design_group_effect(spec, b.predictor, std::move(base), chg_group));
      }
    }
  }
  std::ranges::sort(held);
  held.erase(std::ranges::unique(held).begin(), held.end());

  const auto host_copy = [](const numbers& v) {
    optimizers::optimizer_vector o("laplace::model::start_at_held_places", v.size());
    std::ranges::copy(v, o.data());
    return o;
  };

  try {
    const compiled_form_choice form = find_compiled_form(low.law, s.form_request);
    const int parameters = form.form.write_instance(low.law, spec.response_dimension, spec);
    engine::row_model model = engine::build_row_model(spec, parameters);
    engine::attach_law(model, *form.form.operations);

    std::vector<engine::penalty_term> terms = make_lowered_penalty_terms(s.penalties, 0);
    for (const engine::penalty_term& t : terms)
      if (t.penalty->kinks() != penalty::penalty_kink_geometry::none) return false;

    engine::law_objective<optimizers::sparse_curvature_matrix> objective(
        model, std::move(terms), natural, engine::row_curvature::observed_else_expected, held);

    const auto moves = [&](std::size_t c) { return !std::ranges::binary_search(held, static_cast<int>(c)); };
    const numbers information = information_diagonal(model, expected, x);
    for (std::size_t c = 0; c < C; ++c)
      if (moves(c) && !(information[c] > 0.0)) return false;

    optimizers::newton_optimizer<> newton;
    newton.trace = trace;
    newton.max_iterations = 50;
    newton.stop_rule.tolerance = 1e-6;
    const engine::inner_fit_report report = engine::fit_inner(objective, host_copy(x), newton);
    if (!optimizers::optimizer_succeeded(report.optimizer.status) || !std::isfinite(report.optimizer.value))
      return false;

    if (!(objective.value(host_copy(x)) - report.optimizer.value > far_start_gain * spec.n_groups)) return false;
    const optimizers::optimizer_vector& end = report.optimizer.point;
    engine::factorized_inner_curvature<engine::law_table> curvature(objective, end, held, engine::free_direction_rule::hold);
    if (!curvature.undetermined().empty()) return false;
    for (std::size_t c = 0; c < C; ++c) {
      const int j = static_cast<int>(c);
      if (!std::isfinite(end(c))) return false;
      if (moves(c) && !(curvature.inverse_curvature_entry(j, j) * information[c] <= separated_variance_ratio)) return false;
    }
    for (std::size_t c = 0; c < C; ++c) u[H + c] = end(c);
    return true;
  } catch (const std::invalid_argument&) {
    return false;
  }
}

void fit_with_break_points(fitted_model_data& d, const data_table& data, const fit_options& options,
                           const fit_progress_callback& callback) {
  if (!Kokkos::SpaceAccessibility<Kokkos::HostSpace, Kokkos::DefaultExecutionSpace::memory_space>::accessible)
    throw model_error(model_error_code::unsupported_combination, {},
                      "break-points with an effect of each subject are fitted on the processor only, and this library is built "
                      "for a graphics card",
                      "Use the library for the processor");
  std::optional<fit_setup> s;
  std::exception_ptr thrown;  // by the user's function, which the errors of the engine must not hide
  try {
    s = prepare_fit(d.description, data, d.plan, options);
    const break_point_fit_settings used = options.break_points.value_or(break_point_fit_settings{});
    const int H = static_cast<int>(s->penalties.coordinates.size());
    break_point_problem p = break_point_problem_of(*s, used, options);

    const auto starts_count = std::ranges::find(d.plan.counts, "starts", &planned_count::what);
    if (starts_count == d.plan.counts.end() || starts_count->count > 1) {
      for (const engine::break_point_term& term : p.terms) {
        std::vector<numbers> next;
        const int places = std::max(used.places, term.n_break_points + 1);
        for (const numbers& v : p.starts) {
          std::vector<numbers> more = engine::break_point_starts({term}, H, v, places);
          std::ranges::move(more, std::back_inserter(next));
        }
        p.starts = std::move(next);
      }
    }

    const bool restricted = options.method == fit_method::marginal_laplace;
    if (restricted) {
      check_integrated(*s);
      p.fit.criterion = engine::break_point_criterion::restricted_likelihood;
      for (const int c : s->on_criterion)
        if (s->roles[static_cast<std::size_t>(c)] == on_criterion) p.fit.on_criterion.push_back(c);
    }

    const auto before = [&](const engine::break_point_fit_options& fit) {
      bool stopped = false;
      optimizers::optimizer_trace trace;
      if (fit.progress) {
        trace = [&](const optimizers::optimizer_trace_point& at) {
          const optimizers::optimizer_request r = fit.progress({engine::break_point_stage::starts, 1, 0, -at.value});
          if (r == optimizers::optimizer_request::stop) stopped = true;
          return r;
        };
      }
      for (numbers& u : p.starts) {
        if (stopped || thrown) break;
        start_at_held_places(*s, options.starts, d.plan.law.expected_information, trace, u);
      }
      if (thrown) std::rethrow_exception(thrown);
    };

    const break_point_solution solution = solved(d.plan.law.law, p, callback, thrown, before);

    fit_outcome o;
    place_estimates(*s, solution, o);
    if (!solution.moments.empty()) add_changes(*s, o.x);
    o.centred = s->centred;
    o.conditional = conditional_log_likelihood(s->model, o.x);
    const criterion_covariance w = covariance_of(*s, solution, o);
    d.criterion.options = d.plan.options;
    d.criterion.kind = is_restricted(solution) ? criterion_kind::restricted_likelihood : criterion_kind::marginal_likelihood;
    d.criterion.value = o.value;
    d.conditional_log_likelihood = o.conditional;
    d.certificate = break_point_certificate(*s, solution, o, w, used, restricted);
    write_tables(*s, o, w, d);
    write_break_points(*s, p.terms, solution, d.certificate.state != certificate_state::not_converged, used.intervals, d);
    keep_for_later(d, *s, o, w, data.rows());
  } catch (const engine::break_point_refusal& e) {
    if (thrown) std::rethrow_exception(thrown);
    rethrow_break_point_refusal(e, s ? &s->lowered : nullptr, d.plan.rows);
  } catch (const std::logic_error& e) {
    if (thrown) std::rethrow_exception(thrown);
    throw_engine_refusal(e.what(), s ? &s->lowered : nullptr, d.plan.rows);
  }
}

std::pair<int, int> average_position_of(const lowered_model& low, std::size_t j) {
  for (std::size_t t = 0; t < low.break_points.size(); ++t) {
    const lowered_break_point& b = low.break_points[t];
    if (b.group_effect.empty()) continue;
    const int block = static_cast<int>(b.group_effect.size()) / b.count;
    for (int k = 0; k < b.count; ++k) {
      int found = 0;
      bool alone = false;
      for (const lowered_break_point_constant& c : b.constants)
        if (c.effect == (k + 1) * block - 1) ++found, alone = c.coordinate == static_cast<int>(j) && c.value.empty();
      if (found == 1 && alone) return {static_cast<int>(t), k};
    }
  }
  return {-1, 0};
}

std::vector<engine::break_point_interval> break_point_intervals(const fitted_model& fit, const data_table& data,
                                                                const std::vector<std::size_t>& entries,
                                                                const engine::interval_request& request,
                                                                const fit_progress_callback& callback) {
  const fitted_model_data& d = fit.data();
  const auto other_data = [] {
    return model_error(model_error_code::not_applicable, {}, "these are not the data of the fit",
                       "Give the data that the model was fitted to");
  };
  if (!Kokkos::is_initialized())
    throw model_error(model_error_code::missing_statement, {}, "the library is not started", "Start it before the first fit");
  if (data.rows() != d.data_rows) throw other_data();
  std::optional<fit_setup> s;
  std::exception_ptr thrown;
  try {
    const fit_options options{.starts = start_from(fit)};
    s = prepare_fit(d.description, data, d.plan, options);
    if (s->lowered.coordinates != d.lowered.coordinates || s->lowered.held != d.lowered.held || s->on_criterion != d.on_criterion)
      throw other_data();
    s->penalties = d.penalties;
    {
      fit_setup at_estimates = *s;
      add_changes(at_estimates, d.x);
      const double again = conditional_log_likelihood(at_estimates.model, d.x);
      if (!(std::abs(again - d.conditional_log_likelihood) <= 1e-8 * (1.0 + std::abs(again)))) throw other_data();
    }

    // one start, at the estimates, with the points that the fit ended with
    break_point_fit_settings used;
    if (!d.certificate.break_points->merged_histories) used.points = used.max_points = d.certificate.break_points->points;
    used.tolerance = std::numeric_limits<double>::max();  // the fit has judged its numerical error
    used.intervals = false;
    used.interval = request;
    break_point_problem p = break_point_problem_of(*s, used, options);
    const std::size_t H = s->penalties.coordinates.size();
    for (std::size_t a = 0; a < H; ++a) p.starts.front()[a] = d.u[a];
    for (const std::size_t e : entries) {
      asked_break_point_interval a{.entry = static_cast<int>(e)};
      if (e < H) {
        // beyond this distance on the free scale a standard deviation is zero or infinite, and a correlation one
        a.lower = d.u[e] - 12.0, a.upper = d.u[e] + 12.0;
      } else if (const auto [term, k] = average_position_of(s->lowered, e - H); term >= 0) {
        const auto [lowest, highest] = std::ranges::minmax(s->lowered.break_points[static_cast<std::size_t>(term)].z);
        a.term = term, a.break_point = k, a.lower = lowest, a.upper = highest;
      }
      p.intervals.push_back(a);
    }
    break_point_solution solution = solved(d.plan.law.law, p, callback, thrown);
    if (!solution.fit.converged && !solution.fit.stopped)
      throw model_error(model_error_code::not_applicable, {},
                        "the likelihood was maximized again from the estimates, and that search did not converge: " + solution.fit.message);
    if (d.criterion.kind == criterion_kind::marginal_likelihood && -solution.fit.criterion_value < d.criterion.value - 0.05 - 3.0 * solution.fit.log_likelihood_error)
      for (engine::break_point_interval& i : solution.intervals) i.higher = solution.fit.estimate;  // the fit was not at the maximum
    return std::move(solution.intervals);
  } catch (const engine::break_point_refusal& e) {
    if (thrown) std::rethrow_exception(thrown);
    rethrow_break_point_refusal(e, s ? &s->lowered : nullptr, d.plan.rows);
  } catch (const std::logic_error& e) {
    if (thrown) std::rethrow_exception(thrown);
    throw_engine_refusal(e.what(), s ? &s->lowered : nullptr, d.plan.rows);
  }
}

}  // namespace detail_fit

void refuse_break_points(const fitted_model_data& f, const std::string& what, const std::string& remedy) {
  if (f.plan.route == fit_route::break_points)
    throw model_error(model_error_code::not_applicable, {},
                      what + " is not available for a model with a break-point term in this version", remedy);
}

}  // namespace laplace::model
