// Test of one more break-point at a place common to all the rows, by the largest score statistic or by parametric bootstrap.
#include <laplace/model/break_point_test.hpp>

#include "common_places.hpp"

#include "../break_point_values.hpp"
#include "../name_list.hpp"

#include <laplace/engine/break_point_scan.hpp>
#include <laplace/engine/common_break_points.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace laplace::model {

namespace {

using namespace detail_fit;
using code = model_error_code;
using detail_names::listed_names;
using detail_names::quoted;
using texts = std::vector<std::string>;

struct largest_score {
  engine::break_point_scan scan;
  int count = 0;
};

const char* change_name(break_point_change c) {
  switch (c) {
    case break_point_change::slope: return "slope";
    case break_point_change::jump: return "jump";
    case break_point_change::slope_and_jump: return "slope_and_jump";
  }
  return "slope";
}

engine::break_point_kind engine_kind(break_point_change c) {
  switch (c) {
    case break_point_change::slope: return engine::break_point_kind::slope;
    case break_point_change::jump: return engine::break_point_kind::jump;
    case break_point_change::slope_and_jump: return engine::break_point_kind::slope_and_jump;
  }
  return engine::break_point_kind::slope;
}

const char* method_name(break_point_test_method m) {
  return m == break_point_test_method::bootstrap ? "bootstrap" : "score";
}

texts equation_names(const lowered_model& low) {
  texts out;
  const auto add = [&](const std::string& name) {
    if (!name.empty() && std::ranges::find(out, name) == out.end()) out.push_back(name);
  };
  for (const lowered_coordinate& c : low.coordinates) add(c.equation);
  for (const lowered_parameter& p : low.parameters)
    add(p.component > 0 ? p.name + "[" + std::to_string(p.component) + "]" : p.name);
  for (const lowered_break_point& b : low.break_points) add(b.equation);
  return out;
}

bool has_kinked_penalty(const std::vector<engine::penalty_term>& penalties) {
  return std::ranges::any_of(penalties, [](const engine::penalty_term& pt) {
    return pt.penalty &&
           (pt.penalty->kinks() != penalty::penalty_kink_geometry::none || pt.penalty->beta_regularity() < 2);
  });
}

// The places where a new change is tried: evenly spaced for a slope, else the middles between neighbouring values, with at
// least `least_values` different values of z on each side and between each and every one of `others`.
numbers candidate_places(const numbers& z, break_point_change change, const numbers& others, engine::break_point_place_options o,
                         int least_values) {
  o.least_values = least_values;
  if (change != break_point_change::slope)
    return engine::places_between_values(z, engine::break_point_kind::jump, others, o).place;
  numbers out;
  for (const double place : engine::evenly_spaced_places(z))
    if (engine::break_point_places_are_admissible(z, {place}, least_values) && std::ranges::all_of(others, [&](double other) {
          return engine::break_point_places_are_admissible(z, {std::min(place, other), std::max(place, other)}, least_values);
        }))
      out.push_back(place);
  return out;
}

engine::break_point_scan scan_of(const fitted_model& fit, const data_table& data, const break_point_test_request& r) {
  const std::unique_ptr<opened_places> opened = open_common_places(fit, data);
  const lowered_model& lowered = opened->setup.lowered;

  int term = -1;
  for (std::size_t t = 0; t < lowered.break_points.size(); ++t) {
    const lowered_break_point& b = lowered.break_points[t];
    if (b.equation == r.equation && b.column == r.column) {
      term = static_cast<int>(t);
      break;
    }
  }

  const int least_values = r.least_distinct_values_per_segment.value_or(opened->search.options.places.least_values);
  const auto too_few_values = [&] {
    return model_error(code::not_applicable, {.parameter = r.equation, .column = r.column},
                       "the column " + quoted(r.column) + " has no place for one more break-point with at least " +
                           std::to_string(least_values) + " different values on each side");
  };

  try {
    if (term >= 0) {
      numbers place;  // empty: the engine's own, by the rule of the fit
      if (r.least_distinct_values_per_segment) {
        const lowered_break_point& b = lowered.break_points[static_cast<std::size_t>(term)];
        place = candidate_places(b.z, b.kind, opened->found.place[static_cast<std::size_t>(term)], opened->search.options.places,
                                 least_values);
        if (place.empty()) throw too_few_values();
        // the engine holds the places of the fit to its rule as well, and they follow that of the fit
        int& rule = opened->search.options.places.least_values;
        rule = std::min(rule, least_values);
      }
      return engine::scan_one_more_break_point<engine::law_table>(opened->search.problem, opened->search.options,
                                                                  opened->found, term, place);
    }

    const engine::common_break_point_problem& p = opened->search.problem;
    const engine::common_break_point_options<engine::law_table>& o = opened->search.options;
    const engine::common_break_points& found = opened->found;
    const numbers& x = found.x;
    const engine::row_model_spec spec = engine::with_break_point_columns(p, found.place, found.share, x);

    int predictor = -1;
    for (const engine::design_entries& entry : spec.design) {
      for (const int c : entry.coefficient) {
        if (c >= 0 && lowered.coordinates[static_cast<std::size_t>(c)].equation == r.equation) {
          predictor = entry.predictor;
          break;
        }
      }
      if (predictor >= 0) break;
    }
    if (predictor < 0)
      throw model_error(code::not_applicable, {.parameter = r.equation},
                        "the equation " + quoted(r.equation) + " has no coefficient, so a change in it cannot be tested");

    const std::size_t n_coords = x.size();
    std::vector<char> read_by_predictor(n_coords, 0);
    for (const engine::design_entries& entry : spec.design) {
      if (entry.predictor != predictor) continue;
      for (const int c : entry.coefficient)
        if (c >= 0 && static_cast<std::size_t>(c) < n_coords) read_by_predictor[static_cast<std::size_t>(c)] = 1;
    }
    std::vector<char> is_held(n_coords, 0);
    for (const int c : p.fixed) is_held[static_cast<std::size_t>(c)] = 1;
    for (const int c : p.on_criterion)
      if (!read_by_predictor[static_cast<std::size_t>(c)]) is_held[static_cast<std::size_t>(c)] = 1;
    std::vector<int> held;
    for (std::size_t c = 0; c < n_coords; ++c)
      if (is_held[c]) held.push_back(static_cast<int>(c));

    numbers natural(p.hyperparameters.size());
    for (std::size_t a = 0; a < p.hyperparameters.size(); ++a)
      natural[a] = p.hyperparameters[a].map.inverse(found.hyperparameter[a]);

    numbers all_z(static_cast<std::size_t>(data.rows()));
    data.read_column(r.column, all_z);
    numbers z;
    z.reserve(lowered.rows.size());
    for (const std::int64_t row : lowered.rows) {
      const double v = all_z[static_cast<std::size_t>(row)];
      if (std::isnan(v))
        throw model_error(code::missing_value, {.parameter = r.equation, .column = r.column},
                          "the column " + quoted(r.column) + " has missing values on rows of the fit",
                          "Fit the model to the rows where it is known");
      z.push_back(v);
    }

    const engine::fitted_row_derivatives fitted = engine::fitted_row_derivatives_of_predictor<engine::law_table>(
        spec, p.build, x, p.penalties, natural, held, predictor, o.scan_information, o.inner_curvature);

    engine::break_point_candidates cand;
    cand.kind = engine_kind(r.change);
    cand.z = z;
    if (r.change == break_point_change::slope) {
      if (std::ranges::all_of(z, [](double v) { return std::isfinite(v); })) {
        try {
          cand.place = candidate_places(z, r.change, {}, o.places, least_values);
        } catch (const std::invalid_argument&) {
          // evenly_spaced_places refuses equal trimmed ends; leave cand.place empty for the model_error below.
        }
      } else {
        (void)engine::evenly_spaced_places(z);
      }
    } else {
      cand.place = candidate_places(z, r.change, {}, o.places, least_values);
    }
    if (cand.place.empty()) throw too_few_values();

    return engine::scan_break_points(fitted.rows, fitted.penalty, fitted.held, cand);
  } catch (const std::logic_error& e) {
    throw_engine_refusal(e.what(), &opened->setup.lowered, fit.data().plan.rows);
  }
}

result_table make_result(const break_point_test_request& r, int count, double statistic, double place, double p_value,
                         break_point_test_method method, int samples, int samples_used, int samples_left_out,
                         int places_left_out, std::string state, std::string note) {
  return result_table({{"equation", texts{r.equation}},
                       {"column", texts{r.column}},
                       {"change", texts{change_name(r.change)}},
                       {"break_points", numbers{static_cast<double>(count)}},
                       {"statistic", numbers{statistic}},
                       {"place", numbers{place}},
                       {"p_value", numbers{p_value}},
                       {"method", texts{method_name(method)}},
                       {"samples", numbers{static_cast<double>(samples)}},
                       {"samples_used", numbers{static_cast<double>(samples_used)}},
                       {"samples_left_out", numbers{static_cast<double>(samples_left_out)}},
                       {"places_left_out", numbers{static_cast<double>(places_left_out)}},
                       {"state", texts{std::move(state)}},
                       {"note", texts{std::move(note)}}});
}

fit_options bootstrap_fit_options(const fitted_model_data& d) {
  fit_options options;
  const bool marginal = d.plan.route == fit_route::marginal_criterion;
  options.method = marginal ? fit_method::marginal_laplace : fit_method::penalized_likelihood;
  if (marginal) options.determinant_information = d.plan.options.determinant_information;
  options.inner_curvature = d.plan.options.inner_curvature;
  options.kink_correction = d.plan.options.kink_correction;
  options.kink_integral = d.plan.options.kink_integral;
  if (d.plan.options.kink_correction || d.plan.options.kink_integral)
    options.kink_orthant_limit = d.plan.options.kink_orthant_limit;
  if (d.description.content().distrib && d.description.content().distrib->components)
    options.restarts = d.plan.options.restarts;
  options.selection = d.plan.options.selection;
  if (has_common_break_points(d.lowered))
    options.least_distinct_values_per_segment = d.plan.options.least_distinct_values_per_segment;
  options.inner_tolerance = d.certificate.coefficient_search.tolerance;
  if (d.certificate.criterion_search) options.outer_tolerance = d.certificate.criterion_search->tolerance;
  options.missing = missing_rule::drop_rows;
  return options;
}

}  // namespace

result_table break_point_test(const fitted_model& fit, const data_table& data, const break_point_test_request& request,
                              const fit_progress_callback& progress) {
  const fitted_model_data& d = fit.data();
  const model_error_place place{.parameter = request.equation};

  refuse_break_points(d, "a test of one more break-point");

  if (d.certificate.state != certificate_state::converged && d.certificate.state != certificate_state::boundary)
    throw model_error(code::not_applicable, {}, "the fit did not reach an estimate: " + d.certificate.reason);

  const texts equations = equation_names(d.lowered);
  if (std::ranges::find(equations, request.equation) == equations.end())
    throw model_error(code::unknown_name, place,
                      "the model has no equation " + quoted(request.equation) + "; it has " +
                          listed_names(equations, request.equation));

  if (!data.has_column(request.column))
    throw model_error(code::unknown_name, {.parameter = request.equation, .column = request.column},
                      "the data have no column " + quoted(request.column) + "; they have " +
                          listed_names(data.column_names(), request.column));
  if (data.kind(request.column) != column_kind::numeric)
    throw model_error(code::wrong_kind, {.parameter = request.equation, .column = request.column},
                      "the column " + quoted(request.column) + " is not numeric");

  int matching_terms = 0;
  const lowered_break_point* existing = nullptr;
  for (const lowered_break_point& b : d.lowered.break_points) {
    if (b.equation == request.equation && b.column == request.column) {
      ++matching_terms;
      existing = &b;
    }
  }
  if (matching_terms > 1)
    throw model_error(code::not_applicable, {.parameter = request.equation, .column = request.column},
                      "the equation " + quoted(request.equation) + " has more than one break-point term along " +
                          quoted(request.column));
  if (existing && existing->kind != request.change)
    throw model_error(code::not_applicable, {.parameter = request.equation, .column = request.column},
                      "the change of the break-points of this column is " + quoted(change_name(existing->kind)),
                      "Ask for the same change");

  if (has_kinked_penalty(make_lowered_penalty_terms(d.penalties, 0)))
    throw model_error(code::not_applicable, place, "a penalty with a kink has no score statistic");

  if (request.samples < 19)
    throw model_error(code::invalid_number, place, "at least 19 samples are needed");
  if (request.least_distinct_values_per_segment && *request.least_distinct_values_per_segment < 1)
    throw model_error(code::invalid_number, place, "`least_distinct_values_per_segment` must be at least 1");

  const break_point_test_method method =
      request.method != break_point_test_method::automatic ? request.method
      : request.change == break_point_change::slope        ? break_point_test_method::score
                                                           : break_point_test_method::bootstrap;

  std::string response_column;
  if (method == break_point_test_method::bootstrap) {
    const std::optional<response_description>& resp = d.description.content().response;
    if (!resp || resp->kind != response_kind::columns || resp->columns.size() != 1 ||
        !resp->entry_column.empty() || !resp->exit_column.empty())
      throw model_error(code::not_applicable, place,
                        "the bootstrap needs a response that is one plain numeric column", "Use the score");
    response_column = resp->columns.front();
    if (!data.has_column(response_column) || data.kind(response_column) != column_kind::numeric)
      throw model_error(code::not_applicable, {.parameter = request.equation, .column = response_column},
                        "the bootstrap needs a response that is one plain numeric column", "Use the score");
  }

  const largest_score observed{scan_of(fit, data, request), existing ? existing->count : 0};
  const engine::break_point_scan& scan = observed.scan;
  const int k = observed.count;

  if (scan.best < 0) {
    const int asked = method == break_point_test_method::bootstrap ? request.samples : 0;
    return make_result(request, k, nan, nan, nan, method, asked, 0, 0, scan.left_out, "no_place",
                       "No place leaves enough information on both sides.");
  }

  const double stat = scan.largest;
  const double best_place = scan.place[static_cast<std::size_t>(scan.best)];

  if (method == break_point_test_method::score) {
    double p_value = nan;
    try {
      p_value = request.change == break_point_change::slope && scan.block == 1
                    ? engine::largest_score_curve_bound(scan)
                    : engine::largest_score_normal_draws(scan, 10000, request.seed);
    } catch (const std::logic_error& e) {
      throw_engine_refusal(e.what(), &d.lowered, d.plan.rows);
    }
    p_value = std::min(1.0, p_value);
    std::string note;
    if (request.change != break_point_change::slope && k >= 1)
      note = "The places already found are taken as known, so the test may reject too seldom.";
    return make_result(request, k, stat, best_place, p_value, method, 0, 0, 0, scan.left_out, "computed",
                       std::move(note));
  }

  const result_table draws = fit.simulate(data, request.samples, request.seed, {.missing = missing_rule::drop_rows});
  numbers orig_y(static_cast<std::size_t>(data.rows()));
  data.read_column(response_column, orig_y);

  const fit_options options = bootstrap_fit_options(d);
  const auto began = std::chrono::steady_clock::now();
  bool stopped = false;
  std::exception_ptr user_thrown;
  int sample = 0;
  fit_progress_callback forward;
  if (progress) {
    forward = [&](const fit_progress&) {
      if (stopped) return fit_request::stop;
      try {
        const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
        stopped = progress({.phase = fit_phase::break_point_samples, .iteration = sample,
                            .elapsed_seconds = elapsed}) == fit_request::stop;
      } catch (...) {
        user_thrown = std::current_exception();
        throw;
      }
      return stopped ? fit_request::stop : fit_request::proceed;
    };
  }

  int samples_used = 0;
  int samples_left_out = 0;
  int ge = 0;
  for (sample = 1; sample <= request.samples; ++sample) {
    if (stopped) break;
    const numbers& drawn = draws.numbers("draw[" + std::to_string(sample) + "]");
    numbers y = orig_y;
    for (const std::int64_t row : d.plan.rows) {
      const auto idx = static_cast<std::size_t>(row);
      if (!std::isnan(drawn[idx])) y[idx] = drawn[idx];
    }
    data_table table = data;
    table.remove_column(response_column);
    table.add_column(response_column, std::move(y));
    try {
      const fitted_model g = laplace::model::fit(d.description, table, options, forward);
      if (user_thrown) std::rethrow_exception(user_thrown);
      if (stopped) break;
      if (g.certificate().state == certificate_state::not_converged) {
        ++samples_left_out;
        continue;
      }
      const engine::break_point_scan s_b = scan_of(g, table, request);
      if (s_b.best < 0) {
        ++samples_left_out;
        continue;
      }
      if (s_b.largest >= stat) ++ge;
      ++samples_used;
    } catch (const model_error&) {
      if (user_thrown) std::rethrow_exception(user_thrown);
      if (stopped) break;
      ++samples_left_out;
    } catch (const std::invalid_argument&) {
      if (user_thrown) std::rethrow_exception(user_thrown);
      if (stopped) break;
      ++samples_left_out;
    } catch (const std::runtime_error&) {
      if (user_thrown) std::rethrow_exception(user_thrown);
      if (stopped) break;
      ++samples_left_out;
    }
  }

  if (stopped) {
    return make_result(request, k, stat, best_place, nan, method, request.samples, samples_used, samples_left_out,
                       scan.left_out, "stopped", {});
  }

  const double p_value =
      samples_used > 0 ? static_cast<double>(1 + ge) / static_cast<double>(1 + samples_used) : nan;
  std::string note;
  if (samples_left_out > 0.05 * static_cast<double>(request.samples))
    note = std::to_string(samples_left_out) + " of the " + std::to_string(request.samples) +
           " samples have no statistic: the p-value is not to be trusted.";
  return make_result(request, k, stat, best_place, p_value, method, request.samples, samples_used, samples_left_out,
                     scan.left_out, "computed", std::move(note));
}

}  // namespace laplace::model
