// Turns a model_plan or a fit_certificate into named result_tables. Each struct shown in a table is taken apart by a
// structured binding with all of its members, so that adding a member without showing it in a table stops the build.
#include "plan_tables.hpp"

#include "description_names.hpp"
#include "name_list.hpp"
#include "optimizer_settings.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace laplace::model::detail_tables {

namespace {

using texts = std::vector<std::string>;
using numbers = std::vector<double>;

constexpr double nan = std::numeric_limits<double>::quiet_NaN();

using detail_description_names::names_of;

#define LAPLACE_ENUM_NAME(type, value) std::pair{type::value, std::string_view(#value)}

constexpr auto names_of(fit_route) {
  return std::array{LAPLACE_ENUM_NAME(fit_route, penalized_likelihood),
                    LAPLACE_ENUM_NAME(fit_route, marginal_criterion),
                    LAPLACE_ENUM_NAME(fit_route, break_points)};
}
constexpr auto names_of(recursion_step_choice) {
  return std::array{LAPLACE_ENUM_NAME(recursion_step_choice, none),
                    LAPLACE_ENUM_NAME(recursion_step_choice, one_lag),
                    LAPLACE_ENUM_NAME(recursion_step_choice, several_lags),
                    LAPLACE_ENUM_NAME(recursion_step_choice, joint_levels),
                    LAPLACE_ENUM_NAME(recursion_step_choice, two_states),
                    LAPLACE_ENUM_NAME(recursion_step_choice, several_states)};
}
constexpr auto names_of(start_origin) {
  return std::array{LAPLACE_ENUM_NAME(start_origin, user), LAPLACE_ENUM_NAME(start_origin, law),
                    LAPLACE_ENUM_NAME(start_origin, margins), LAPLACE_ENUM_NAME(start_origin, curve),
                    LAPLACE_ENUM_NAME(start_origin, components),
                    LAPLACE_ENUM_NAME(start_origin, break_point)};
}
constexpr auto names_of(certificate_state) {
  return std::array{LAPLACE_ENUM_NAME(certificate_state, converged),
                    LAPLACE_ENUM_NAME(certificate_state, boundary),
                    LAPLACE_ENUM_NAME(certificate_state, not_converged),
                    LAPLACE_ENUM_NAME(certificate_state, unknown)};
}
constexpr auto names_of(certificate_event_kind) {
  return std::array{LAPLACE_ENUM_NAME(certificate_event_kind, fallback),
                    LAPLACE_ENUM_NAME(certificate_event_kind, inexact_integral),
                    LAPLACE_ENUM_NAME(certificate_event_kind, failed_evaluation),
                    LAPLACE_ENUM_NAME(certificate_event_kind, end_of_candidates),
                    LAPLACE_ENUM_NAME(certificate_event_kind, flat_start),
                    LAPLACE_ENUM_NAME(certificate_event_kind, points_left_out)};
}

constexpr auto names_of(likelihood_kind) {
  return std::array{LAPLACE_ENUM_NAME(likelihood_kind, conditional), LAPLACE_ENUM_NAME(likelihood_kind, marginal),
                    LAPLACE_ENUM_NAME(likelihood_kind, marginal_numerical)};
}
constexpr auto names_of(criterion_kind) {
  return std::array{LAPLACE_ENUM_NAME(criterion_kind, penalized_likelihood),
                    LAPLACE_ENUM_NAME(criterion_kind, laplace_marginal),
                    LAPLACE_ENUM_NAME(criterion_kind, marginal_likelihood),
                    LAPLACE_ENUM_NAME(criterion_kind, restricted_likelihood)};
}

#undef LAPLACE_ENUM_NAME

template <class Enum>
std::string enum_name(Enum value) {
  for (const auto& [item, name] : names_of(value))
    if (item == value) return std::string(name);
  return {};
}

template <class Enum>
std::string optional_enum_name(const std::optional<Enum>& value) {
  return value ? enum_name(*value) : std::string{};
}

double flag(bool value) { return value ? 1.0 : 0.0; }

std::string joined(const texts& items, std::string_view separator) {
  std::string out;
  for (std::size_t i = 0; i < items.size(); ++i) {
    if (i > 0) out += separator;
    out += items[i];
  }
  return out;
}

std::string joined_numbers(const numbers& values) {
  std::string out;
  for (std::size_t i = 0; i < values.size(); ++i) {
    if (i > 0) out += ", ";
    out += detail_names::number_text(values[i]);
  }
  return out;
}

struct summary_builder {
  texts name;
  texts text;
  numbers number;

  void add_text(std::string row_name, std::string value) {
    name.push_back(std::move(row_name));
    text.push_back(std::move(value));
    number.push_back(nan);
  }

  void add_number(std::string row_name, double value) {
    name.push_back(std::move(row_name));
    text.push_back({});
    number.push_back(value);
  }

  result_table finish() {
    return result_table({{"name", std::move(name)}, {"text", std::move(text)}, {"number", std::move(number)}});
  }
};

// The rule that chooses among candidate values, `prefix` before the names of its rows.
void add_rule(summary_builder& out, const std::string& prefix, const selection_rule& rule) {
  const auto& [kind, folds, criterion, by, one_standard_error, observations] = rule;
  out.add_text(prefix + "kind", enum_name(kind));
  out.add_number(prefix + "folds", static_cast<double>(folds));
  out.add_text(prefix + "criterion", criterion);
  out.add_text(prefix + "by", by);
  out.add_number(prefix + "one_standard_error", flag(one_standard_error));
  out.add_number(prefix + "observations", observations.value_or(nan));
}

// The name of an optimizer, and its settings that are not at their default.
template <class Choice>
void add_optimizer(summary_builder& out, const std::string& option, const std::optional<Choice>& choice) {
  out.add_text(option, choice ? std::string(optimizers::optimizer_name(*choice)) : std::string{});
  if (!choice) return;
  std::visit([&](const auto& settings) {
    detail_optimizers::each_changed_setting(settings, [&](const char* name, const auto& value) {
      const std::string row = option + "." + name;
      using type = std::remove_cvref_t<decltype(value)>;
      if constexpr (std::is_enum_v<type>) out.add_text(row, enum_name(value));
      else if constexpr (std::is_arithmetic_v<type>) out.add_number(row, static_cast<double>(value));
      else out.add_number(row, static_cast<double>(*value));  // one that is set
    });
  }, *choice);
}

void add_options(summary_builder& out, const planned_options& options) {
  const auto& [determinant_information, inner_curvature, kink_correction, kink_integral, kink_orthant_limit, integral_points,
               least_distinct_values_per_segment, restarts, selection, inner_optimizer, outer_optimizer] = options;
  out.add_text("determinant_information", enum_name(determinant_information));
  out.add_text("inner_curvature", enum_name(inner_curvature));
  out.add_text("kink_correction", optional_enum_name(kink_correction));
  out.add_text("kink_integral", optional_enum_name(kink_integral));
  out.add_number("kink_orthant_limit", static_cast<double>(kink_orthant_limit));
  out.add_number("integral_points", static_cast<double>(integral_points));
  out.add_number("least_distinct_values_per_segment", static_cast<double>(least_distinct_values_per_segment));
  out.add_number("restarts", static_cast<double>(restarts));
  if (selection) add_rule(out, "selection_", *selection);
  add_optimizer(out, "inner_optimizer", inner_optimizer);
  add_optimizer(out, "outer_optimizer", outer_optimizer);
}

result_table plan_summary_table(fit_route route, const std::string& route_reason, const planned_law& law,
                                recursion_step_choice step, std::int64_t candidate_count, std::int64_t fit_count,
                                const planned_options& options) {
  const auto& [law_name, form, form_cost, needed, windowed, held_by_offset, expected_information] = law;
  const auto& [needs_rows, needs_smooth_of_value, needs_response_through_node, needs_score_recursion,
               needs_hidden_states, needs_latent_classes, needs_vector_response, needs_third_cumulant] = needed;

  summary_builder out;
  out.add_text("route", enum_name(route));
  out.add_text("route_reason", route_reason);
  out.add_text("law", law_name);
  out.add_text("form", form);
  out.add_text("form_cost", form_cost);
  out.add_text("held_by_offset", joined(held_by_offset, ", "));
  out.add_number("windowed", flag(windowed));
  out.add_number("expected_information", flag(expected_information));
  out.add_number("needs_rows", flag(needs_rows));
  out.add_number("needs_smooth_of_value", flag(needs_smooth_of_value));
  out.add_number("needs_response_through_node", flag(needs_response_through_node));
  out.add_number("needs_score_recursion", flag(needs_score_recursion));
  out.add_number("needs_hidden_states", static_cast<double>(needs_hidden_states));
  out.add_number("needs_latent_classes", static_cast<double>(needs_latent_classes));
  out.add_number("needs_vector_response", flag(needs_vector_response));
  out.add_number("needs_third_cumulant", flag(needs_third_cumulant));
  out.add_text("recursion_step", enum_name(step));
  out.add_number("candidate_count", static_cast<double>(candidate_count));
  out.add_number("fit_count", static_cast<double>(fit_count));
  add_options(out, options);
  return out.finish();
}

result_table plan_links_table(const std::vector<planned_link>& links) {
  texts parameters, link_names, link_numbers;
  numbers by_defaults, constants;
  for (const planned_link& item : links) {
    const auto& [parameter, link, by_default, constant] = item;
    parameters.push_back(parameter);
    link_names.push_back(link.name);
    link_numbers.push_back(joined_numbers(link.numbers));
    by_defaults.push_back(flag(by_default));
    constants.push_back(flag(constant));
  }
  return result_table({{"parameter", std::move(parameters)}, {"link", std::move(link_names)},
                       {"numbers", std::move(link_numbers)}, {"by_default", std::move(by_defaults)},
                       {"constant", std::move(constants)}});
}

result_table plan_terms_table(const std::vector<planned_term>& terms) {
  texts equations, term_names, coefficient_names, roles, reasons;
  for (const planned_term& item : terms) {
    const auto& [equation, term, coefficients, role, reason, free_on_criterion] = item;
    const std::string role_name = role ? enum_name(*role) : "held";
    if (coefficients.empty()) {
      equations.push_back(equation);
      term_names.push_back(term);
      coefficient_names.push_back({});
      roles.push_back(role_name);
      reasons.push_back(reason);
    } else {
      for (const std::string& coefficient : coefficients) {
        equations.push_back(equation);
        term_names.push_back(term);
        coefficient_names.push_back(coefficient);
        roles.push_back(role_name);
        reasons.push_back(reason);
      }
    }
  }
  return result_table({{"equation", std::move(equations)}, {"term", std::move(term_names)},
                       {"coefficient", std::move(coefficient_names)}, {"role", std::move(roles)},
                       {"reason", std::move(reasons)}});
}

result_table plan_hyperparameters_table(const std::vector<planned_hyperparameter>& hyperparameters) {
  texts equations, term_names, parts, names, states, shared_names, equation_terms;
  numbers candidate_counts;
  for (const planned_hyperparameter& item : hyperparameters) {
    const auto& [equation, term, part, name, state, shared_name, eq_terms, candidates] = item;
    equations.push_back(equation);
    term_names.push_back(term);
    parts.push_back(part);
    names.push_back(name);
    states.push_back(enum_name(state));
    shared_names.push_back(shared_name);
    equation_terms.push_back(joined(eq_terms, "; "));
    candidate_counts.push_back(static_cast<double>(candidates));
  }
  return result_table({{"equation", std::move(equations)}, {"term", std::move(term_names)}, {"part", std::move(parts)},
                       {"name", std::move(names)}, {"state", std::move(states)},
                       {"shared_name", std::move(shared_names)}, {"equation_terms", std::move(equation_terms)},
                       {"candidates", std::move(candidate_counts)}});
}

result_table plan_counts_table(const std::vector<planned_count>& counts) {
  texts whats, details;
  numbers count_values, limit_values;
  for (const planned_count& item : counts) {
    const auto& [what, count, limit, detail] = item;
    whats.push_back(what);
    count_values.push_back(static_cast<double>(count));
    limit_values.push_back(limit ? static_cast<double>(*limit) : nan);
    details.push_back(detail);
  }
  return result_table({{"what", std::move(whats)}, {"count", std::move(count_values)},
                       {"limit", std::move(limit_values)}, {"detail", std::move(details)}});
}

result_table plan_starts_table(const std::vector<planned_start>& starts) {
  texts parameters, origins;
  for (const planned_start& item : starts) {
    const auto& [parameter, origin] = item;
    parameters.push_back(parameter);
    origins.push_back(enum_name(origin));
  }
  return result_table({{"parameter", std::move(parameters)}, {"origin", std::move(origins)}});
}

result_table plan_rows_table(const std::vector<std::int64_t>& rows) {
  numbers one_based;
  one_based.reserve(rows.size());
  for (const std::int64_t row : rows) one_based.push_back(static_cast<double>(row + 1));
  return result_table({{"row", std::move(one_based)}});
}

result_table certificate_searches_table(const std::optional<search_summary>& criterion_search,
                                        const search_summary& coefficient_search,
                                        const std::optional<search_summary>& first_coefficient_search) {
  texts searches, statuses;
  numbers values, decrements, tolerances, iteration_counts, value_evals, gradient_evals, curvature_evals;
  const auto append = [&](std::string label, const search_summary& summary) {
    const auto& [status, value, decrement, tolerance, iterations, value_evaluations, gradient_evaluations,
                 curvature_evaluations] = summary;
    searches.push_back(std::move(label));
    statuses.push_back(status);
    values.push_back(value);
    decrements.push_back(decrement);
    tolerances.push_back(tolerance);
    iteration_counts.push_back(static_cast<double>(iterations));
    value_evals.push_back(static_cast<double>(value_evaluations));
    gradient_evals.push_back(static_cast<double>(gradient_evaluations));
    curvature_evals.push_back(static_cast<double>(curvature_evaluations));
  };
  if (criterion_search) append("criterion", *criterion_search);
  if (first_coefficient_search) append("coefficients_first", *first_coefficient_search);
  if (!coefficient_search.status.empty()) append("coefficients", coefficient_search);  // empty with a break-point term
  return result_table({{"search", std::move(searches)}, {"status", std::move(statuses)}, {"value", std::move(values)},
                       {"decrement", std::move(decrements)}, {"tolerance", std::move(tolerances)},
                       {"iterations", std::move(iteration_counts)}, {"value_evaluations", std::move(value_evals)},
                       {"gradient_evaluations", std::move(gradient_evals)},
                       {"curvature_evaluations", std::move(curvature_evals)}});
}

result_table certificate_curvatures_table(const curvature_summary& coefficient_curvature,
                                          const std::optional<curvature_summary>& determinant_curvature,
                                          const std::optional<curvature_summary>& criterion_curvature) {
  texts matrices;
  numbers positive_definites, smallest_pivots, largest_pivots;
  const auto append = [&](std::string label, const curvature_summary& summary) {
    const auto& [positive_definite, smallest_pivot, largest_pivot] = summary;
    matrices.push_back(std::move(label));
    positive_definites.push_back(flag(positive_definite));
    smallest_pivots.push_back(smallest_pivot);
    largest_pivots.push_back(largest_pivot);
  };
  append("coefficients", coefficient_curvature);
  if (determinant_curvature) append("determinant", *determinant_curvature);
  if (criterion_curvature) append("criterion", *criterion_curvature);
  return result_table({{"matrix", std::move(matrices)}, {"positive_definite", std::move(positive_definites)},
                       {"smallest_pivot", std::move(smallest_pivots)}, {"largest_pivot", std::move(largest_pivots)}});
}

result_table certificate_boundary_table(const std::vector<boundary_coordinate>& boundary) {
  texts owners, names;
  numbers values, directions;
  for (const boundary_coordinate& item : boundary) {
    const auto& [owner, name, value, direction] = item;
    owners.push_back(owner);
    names.push_back(name);
    values.push_back(value);
    directions.push_back(static_cast<double>(direction));
  }
  return result_table({{"owner", std::move(owners)}, {"name", std::move(names)}, {"value", std::move(values)},
                       {"direction", std::move(directions)}});
}

result_table certificate_events_table(const std::vector<certificate_event>& events) {
  texts kinds, names, event_texts;
  numbers counts;
  for (const certificate_event& item : events) {
    const auto& [kind, name, count, text] = item;
    kinds.push_back(enum_name(kind));
    names.push_back(name);
    counts.push_back(static_cast<double>(count));
    event_texts.push_back(text);
  }
  return result_table({{"kind", std::move(kinds)}, {"name", std::move(names)}, {"count", std::move(counts)},
                       {"text", std::move(event_texts)}});
}

}  // namespace

std::vector<named_result_table> plan_tables(const model_plan& plan) {
  const auto& [route, route_reason, law, step, links, terms, hyperparameters, counts, starts, options, candidate_count,
               fit_count, remarks, remark_codes, rows] = plan;
  std::vector<named_result_table> out;
  out.push_back({"summary", plan_summary_table(route, route_reason, law, step, candidate_count, fit_count, options)});
  out.push_back({"links", plan_links_table(links)});
  out.push_back({"terms", plan_terms_table(terms)});
  out.push_back({"hyperparameters", plan_hyperparameters_table(hyperparameters)});
  out.push_back({"counts", plan_counts_table(counts)});
  out.push_back({"starts", plan_starts_table(starts)});
  out.push_back({"remarks", result_table({{"text", remarks}, {"code", remark_codes}})});
  out.push_back({"rows", plan_rows_table(rows)});
  return out;
}

std::vector<named_result_table> certificate_tables(const fit_certificate& certificate) {
  const auto& [state, reason, reason_code, stopped_by_request, route, criterion_search, coefficient_search,
               first_coefficient_search, coefficient_curvature, determinant_curvature, criterion_curvature, boundary, coefficients_at_kink,
               break_points, common_break_points, integral, events, starts_tried, elapsed_seconds] = certificate;

  summary_builder summary;
  summary.add_text("state", enum_name(state));
  summary.add_text("reason", reason);
  summary.add_text("reason_code", reason_code);
  summary.add_number("stopped_by_request", flag(stopped_by_request));
  summary.add_text("route", enum_name(route));
  summary.add_number("starts_tried", static_cast<double>(starts_tried));
  summary.add_number("elapsed_seconds", elapsed_seconds);

  std::vector<named_result_table> out;
  out.push_back({"summary", summary.finish()});
  out.push_back({"searches", certificate_searches_table(criterion_search, coefficient_search, first_coefficient_search)});
  out.push_back(
      {"curvatures", certificate_curvatures_table(coefficient_curvature, determinant_curvature, criterion_curvature)});
  out.push_back({"boundary", certificate_boundary_table(boundary)});
  out.push_back({"at_kink", result_table({{"coefficient", coefficients_at_kink}})});
  out.push_back({"events", certificate_events_table(events)});
  if (break_points) {
    const auto& [merged_histories, no_histories, points, numerical_error, log_likelihood_error, few_points, laplace_error,
                 laplace_error_deviation, laplace_effective_share] = *break_points;
    summary_builder integration;
    integration.add_number("merged_histories", flag(merged_histories));
    integration.add_text("no_histories", no_histories);
    integration.add_number("points", static_cast<double>(points));
    integration.add_number("numerical_error", numerical_error);
    integration.add_number("log_likelihood_error", log_likelihood_error);
    integration.add_number("laplace_error", laplace_error);
    integration.add_number("laplace_error_deviation", laplace_error_deviation);
    integration.add_number("laplace_effective_share", laplace_effective_share);
    out.push_back({"integration", integration.finish()});
    out.push_back({"few_points", result_table({{"subject", few_points}})});
  }
  if (integral) {
    summary_builder by_points;
    by_points.add_number("points", static_cast<double>(integral->points));
    by_points.add_number("check_points", static_cast<double>(integral->check_points));
    by_points.add_number("log_likelihood_change", integral->change);
    out.push_back({"integral", by_points.finish()});
  }
  if (common_break_points) {
    const auto& [status, rounds, fits, criterion_fits, scans, places_tried, places_possible, by_scores] = *common_break_points;
    summary_builder places;
    places.add_text("status", status);
    places.add_number("rounds", static_cast<double>(rounds));
    places.add_number("fits", static_cast<double>(fits));
    places.add_number("criterion_fits", static_cast<double>(criterion_fits));
    places.add_number("scans", static_cast<double>(scans));
    places.add_number("by_scores", flag(by_scores));
    out.push_back({"places", places.finish()});
    out.push_back({"places_tried", result_table({{"tried", std::vector<double>(places_tried.begin(), places_tried.end())},
                                                 {"possible", std::vector<double>(places_possible.begin(), places_possible.end())}})});
  }
  return out;
}

std::vector<named_result_table> selection_tables(const std::optional<selection_summary>& selection,
                                                 const result_table& candidates, const result_table& coefficients) {
  summary_builder summary;
  if (selection) {
    const auto& [rule, chosen_row, at_end_of_grid, fits, seed] = *selection;
    add_rule(summary, {}, rule);
    summary.add_number("chosen_row", static_cast<double>(chosen_row) + 1.0);
    summary.add_number("at_end_of_grid", flag(at_end_of_grid));
    summary.add_number("fits", static_cast<double>(fits));
    summary.add_text("seed", std::to_string(seed));  // a double does not hold all of them
  }
  return {{"summary", summary.finish()}, {"candidates", candidates}, {"coefficients", coefficients}};
}

std::vector<named_result_table> likelihood_tables(const fitted_likelihood& likelihood, double conditional,
                                                  const fitted_criterion& criterion) {
  texts kinds{enum_name(likelihood.kind)};
  numbers values{likelihood.value};
  if (likelihood.kind != likelihood_kind::conditional) {
    kinds.push_back(enum_name(likelihood_kind::conditional));
    values.push_back(conditional);
  }
  const auto& [kind, value, free_part_constant, options] = criterion;
  summary_builder summary;
  summary.add_text("kind", enum_name(kind));
  summary.add_number("value", value);
  summary.add_number("free_part_constant", free_part_constant);
  add_options(summary, options);

  std::vector<named_result_table> out;
  out.push_back({"likelihood", result_table({{"kind", std::move(kinds)}, {"value", std::move(values)}})});
  out.push_back({"criterion", summary.finish()});
  return out;
}

}  // namespace laplace::model::detail_tables
