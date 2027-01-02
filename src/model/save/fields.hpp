// Field lists and last_of() overloads for saving and loading fitted_model_data via ADL. Private to src/model/save.
#pragma once

#include "../fitted_model_data.hpp"
#include <bit>
#include <cstdint>

#include <laplace/engine/inner_curvature.hpp>
#include <laplace/engine/law_capabilities.hpp>
#include <laplace/model/block_laws.hpp>
#include <laplace/model/block_penalties.hpp>
#include <laplace/model/compiled_forms.hpp>
#include <laplace/model/data_table.hpp>
#include <laplace/model/description.hpp>
#include <laplace/model/distrib_catalogue.hpp>
#include <laplace/model/distrib_description.hpp>
#include <laplace/model/fitted_model.hpp>
#include <laplace/model/lowering_decision.hpp>
#include <laplace/model/model_plan.hpp>
#include <laplace/model/penalty_lowering.hpp>
#include <laplace/model/plain_lowering.hpp>
#include <laplace/model/terms.hpp>

namespace laplace::engine {

template <class A>
void fields(A& a, law_capabilities& v) {
  auto& [rows, smooth_of_value, response_through_node, score_recursion, hidden_states, latent_classes, vector_response,
         third_cumulant] = v;
  a("rows", rows), a("smooth_of_value", smooth_of_value), a("response_through_node", response_through_node);
  a("score_recursion", score_recursion), a("hidden_states", hidden_states), a("latent_classes", latent_classes);
  a("vector_response", vector_response), a("third_cumulant", third_cumulant);
}

template <class A>
void fields(A& a, symmetric_entries& v) {
  auto& [n, row, column, value] = v;
  a("n", n), a("row", row), a("column", column), a("value", value);
}

}  // namespace laplace::engine

namespace laplace::model {

// ---------------------------------------------------------------- last_of() for enumerations

constexpr certificate_state last_of(certificate_state) { return certificate_state::unknown; }
constexpr certificate_event_kind last_of(certificate_event_kind) { return certificate_event_kind::points_left_out; }
constexpr fit_route last_of(fit_route) { return fit_route::break_points; }
constexpr criterion_kind last_of(criterion_kind) { return criterion_kind::restricted_likelihood; }
constexpr coordinate_role last_of(coordinate_role) { return coordinate_role::on_criterion; }
constexpr hyper_state last_of(hyper_state) { return hyper_state::candidates; }
constexpr recursion_step_choice last_of(recursion_step_choice) { return recursion_step_choice::several_states; }
constexpr start_origin last_of(start_origin) { return start_origin::break_point; }
constexpr information_kind last_of(information_kind) { return information_kind::expected; }
constexpr curvature_kind last_of(curvature_kind) { return curvature_kind::observed_else_expected; }
constexpr kink_correction_kind last_of(kink_correction_kind) { return kink_correction_kind::cubic; }
constexpr kink_integral_kind last_of(kink_integral_kind) { return kink_integral_kind::expectation_propagation; }
constexpr smooth_basis last_of(smooth_basis) { return smooth_basis::legendre; }
constexpr factor_coding last_of(factor_coding) { return factor_coding::full; }
constexpr column_kind last_of(column_kind) { return column_kind::sparse_matrix; }
constexpr break_point_change last_of(break_point_change) { return break_point_change::slope_and_jump; }
constexpr selection_kind last_of(selection_kind) { return selection_kind::marginal_criterion; }
constexpr block_owner_kind last_of(block_owner_kind) { return block_owner_kind::joined_terms; }
constexpr block_law_form last_of(block_law_form) { return block_law_form::quadratic; }
constexpr block_start_rule last_of(block_start_rule) { return block_start_rule::trace_ratio; }
constexpr described_parameter_role last_of(described_parameter_role) { return described_parameter_role::initial_state; }
constexpr parameter_extent last_of(parameter_extent) { return parameter_extent::per_label; }

// ---------------------------------------------------------------- fitted_model.hpp

template <class A>
void fields(A& a, search_summary& v) {
  auto& [status, value, decrement, tolerance, iterations, value_evaluations, gradient_evaluations,
         curvature_evaluations] = v;
  a("status", status), a("value", value), a("decrement", decrement), a("tolerance", tolerance);
  a("iterations", iterations), a("value_evaluations", value_evaluations);
  a("gradient_evaluations", gradient_evaluations), a("curvature_evaluations", curvature_evaluations);
}

template <class A>
void fields(A& a, curvature_summary& v) {
  auto& [positive_definite, smallest_pivot, largest_pivot] = v;
  a("positive_definite", positive_definite), a("smallest_pivot", smallest_pivot), a("largest_pivot", largest_pivot);
}

template <class A>
void fields(A& a, certificate_event& v) {
  auto& [kind, name, count, text] = v;
  a("kind", kind), a("name", name), a("count", count), a("text", text);
}

template <class A>
void fields(A& a, boundary_coordinate& v) {
  auto& [owner, name, value, direction] = v;
  a("owner", owner), a("name", name), a("value", value), a("direction", direction);
}

template <class A>
void fields(A& a, break_point_integration& v) {
  auto& [merged_histories, no_histories, points, numerical_error, log_likelihood_error, few_points, laplace_error,
         laplace_error_deviation, laplace_effective_share] = v;
  a("merged_histories", merged_histories), a("no_histories", no_histories), a("points", points);
  a("numerical_error", numerical_error), a("log_likelihood_error", log_likelihood_error), a("few_points", few_points);
  a("laplace_error", laplace_error), a("laplace_error_deviation", laplace_error_deviation);
  a("laplace_effective_share", laplace_effective_share);
}

template <class A>
void fields(A& a, quadrature_check& v) {
  auto& [points, check_points, change] = v;
  a("points", points), a("check_points", check_points), a("change", change);
}

template <class A>
void fields(A& a, common_break_point_search& v) {
  auto& [status, rounds, fits, criterion_fits, scans, places_tried, places_possible, by_scores] = v;
  a("status", status), a("rounds", rounds), a("fits", fits), a("criterion_fits", criterion_fits), a("scans", scans);
  a("places_tried", places_tried), a("places_possible", places_possible), a("by_scores", by_scores);
}

template <class A>
void fields(A& a, fit_certificate& v) {
  auto& [state, reason, reason_code, stopped_by_request, route, criterion_search, coefficient_search,
         first_coefficient_search, coefficient_curvature, determinant_curvature, criterion_curvature, boundary, coefficients_at_kink,
         break_points, common_break_points, integral, events, starts_tried, elapsed_seconds] = v;
  a("state", state), a("reason", reason), a("reason_code", reason_code);
  a("stopped_by_request", stopped_by_request), a("route", route);
  a("criterion_search", criterion_search), a("coefficient_search", coefficient_search);
  a("first_coefficient_search", first_coefficient_search);
  a("coefficient_curvature", coefficient_curvature), a("determinant_curvature", determinant_curvature);
  a("criterion_curvature", criterion_curvature), a("boundary", boundary);
  a("coefficients_at_kink", coefficients_at_kink), a("break_points", break_points);
  a("common_break_points", common_break_points), a("integral", integral), a("events", events);
  a("starts_tried", starts_tried), a("elapsed_seconds", elapsed_seconds);
}

template <class A>
void fields(A& a, selection_rule& v) {
  auto& [kind, folds, criterion, by, one_standard_error, observations] = v;
  a("kind", kind), a("folds", folds), a("criterion", criterion), a("by", by);
  a("one_standard_error", one_standard_error), a("observations", observations);
}

template <class A>
void fields(A& a, selection_summary& v) {
  auto& [rule, chosen_row, at_end_of_grid, fits, seed] = v;
  auto seed_bits = std::bit_cast<std::int64_t>(seed);
  a("rule", rule), a("chosen_row", chosen_row), a("at_end_of_grid", at_end_of_grid), a("fits", fits);
  a("seed", seed_bits);
  seed = std::bit_cast<std::uint64_t>(seed_bits);
}

template <class A>
void fields(A& a, fitted_criterion& v) {
  auto& [kind, value, free_part_constant, options] = v;
  a("kind", kind), a("value", value), a("free_part_constant", free_part_constant), a("options", options);
}

// ---------------------------------------------------------------- model_plan.hpp

template <class A>
void fields(A& a, planned_law& v) {
  auto& [law, form, cost, needed, windowed, held_by_offset, expected_information] = v;
  a("law", law), a("form", form), a("cost", cost), a("needed", needed);
  a("windowed", windowed), a("held_by_offset", held_by_offset), a("expected_information", expected_information);
}

template <class A>
void fields(A& a, planned_link& v) {
  auto& [parameter, link, by_default, constant] = v;
  a("parameter", parameter), a("link", link), a("by_default", by_default), a("constant", constant);
}

template <class A>
void fields(A& a, planned_term& v) {
  auto& [equation, term, coefficients, role, reason, free_on_criterion] = v;
  a("equation", equation), a("term", term), a("coefficients", coefficients), a("role", role), a("reason", reason);
  a("free_on_criterion", free_on_criterion);
}

template <class A>
void fields(A& a, planned_hyperparameter& v) {
  auto& [equation, term, part, name, state, shared_name, terms, candidates] = v;
  a("equation", equation), a("term", term), a("part", part), a("name", name);
  a("state", state), a("shared_name", shared_name), a("terms", terms), a("candidates", candidates);
}

template <class A>
void fields(A& a, planned_count& v) {
  auto& [what, count, limit, detail] = v;
  a("what", what), a("count", count), a("limit", limit), a("detail", detail);
}

template <class A>
void fields(A& a, planned_start& v) {
  auto& [parameter, origin] = v;
  a("parameter", parameter), a("origin", origin);
}

template <class A>
void fields(A& a, planned_options& v) {
  auto& [determinant_information, inner_curvature, kink_correction, kink_integral, kink_orthant_limit, integral_points,
         least_distinct_values_per_segment, restarts, selection, inner_optimizer, outer_optimizer] = v;
  a("determinant_information", determinant_information), a("inner_curvature", inner_curvature);
  a("kink_correction", kink_correction), a("kink_integral", kink_integral);
  a("kink_orthant_limit", kink_orthant_limit), a("integral_points", integral_points);
  a("least_distinct_values_per_segment", least_distinct_values_per_segment);
  a("restarts", restarts), a("selection", selection);
  a("inner_optimizer", inner_optimizer), a("outer_optimizer", outer_optimizer);
}

template <class A>
void fields(A& a, model_plan& v) {
  auto& [route, route_reason, law, step, links, terms, hyperparameters, counts, starts, options, candidate_count,
         fit_count, remarks, remark_codes, rows] = v;
  a("route", route), a("route_reason", route_reason), a("law", law), a("step", step);
  a("links", links), a("terms", terms), a("hyperparameters", hyperparameters), a("counts", counts);
  a("starts", starts), a("options", options), a("candidate_count", candidate_count), a("fit_count", fit_count);
  a("remarks", remarks), a("remark_codes", remark_codes), a("rows", rows);
}

// ---------------------------------------------------------------- lowering_decision.hpp

template <class A>
void fields(A& a, lowering_decision& v) {
  auto& [equation, term, text, held] = v;
  a("equation", equation), a("term", term), a("text", text), a("held", held);
}

// ---------------------------------------------------------------- plain_lowering.hpp

template <class A>
void fields(A& a, lowered_coordinate& v) {
  auto& [equation, term, label, parameters, negated] = v;
  a("equation", equation), a("term", term), a("label", label), a("parameters", parameters), a("negated", negated);
}

template <class A>
void fields(A& a, lowered_term& v) {
  auto& [equation, term, first, count, grouping, source, coordinates] = v;
  a("equation", equation), a("term", term), a("first", first), a("count", count);
  a("grouping", grouping), a("source", source), a("coordinates", coordinates);
}

template <class A>
void fields(A& a, held_coordinate& v) {
  auto& [coordinate, value] = v;
  a("coordinate", coordinate), a("value", value);
}

template <class A>
void fields(A& a, lowered_parameter& v) {
  auto& [name, link, held, component, to, free_scale] = v;
  a("name", name), a("link", link), a("held", held);
  a("component", component), a("to", to), a("free_scale", free_scale);
}

template <class A>
void fields(A& a, lowered_grouping& v) {
  auto& [factor, column, levels, first_coordinate, width, read_from] = v;
  a("factor", factor), a("column", column), a("levels", levels);
  a("first_coordinate", first_coordinate), a("width", width), a("read_from", read_from);
}

template <class A>
void fields(A& a, lowered_margin& v) {
  auto& [column, basis, dimension, degree, lower, upper, penalty] = v;
  a("column", column), a("basis", basis), a("dimension", dimension), a("degree", degree);
  a("lower", lower), a("upper", upper), a("penalty", penalty);
}

template <class A>
void fields(A& a, lowered_smooth_place& v) {
  auto& [equation, term, column] = v;
  a("equation", equation), a("term", term), a("column", column);
}

template <class A>
void fields(A& a, lowered_smooth& v) {
  auto& [equation, term, margins, by, levels, first, columns, curves, free_columns, dropped_column, transform, penalty, also_at] = v;
  a("equation", equation), a("term", term), a("margins", margins), a("by", by), a("levels", levels);
  a("first", first), a("columns", columns), a("curves", curves), a("free_columns", free_columns);
  a("dropped_column", dropped_column);
  a("transform", transform), a("penalty", penalty), a("also_at", also_at);
}

template <class A>
void fields(A& a, lowered_factor& v) {
  auto& [equation, term, column, levels, coding] = v;
  a("equation", equation), a("term", term), a("column", column), a("levels", levels), a("coding", coding);
}

template <class A>
void fields(A& a, lowered_column& v) {
  auto& [name, kind, width, column_names] = v;
  a("name", name), a("kind", kind), a("width", width), a("column_names", column_names);
}

template <class A>
void fields(A& a, lowered_nonlinear_parameter& v) {
  auto& [name, link, value, start] = v;
  a("name", name), a("link", link), a("value", value), a("start", start);
}

template <class A>
void fields(A& a, lowered_nonlinear_term& v) {
  auto& [equation, term, value, parameters] = v;
  a("equation", equation), a("term", term), a("value", value), a("parameters", parameters);
}

template <class A>
void fields(A& a, lowered_recursion_coefficient& v) {
  auto& [name, equation, parameter, source, of_level, lag, coordinate, predictor] = v;
  a("name", name), a("equation", equation), a("parameter", parameter), a("source", source);
  a("of_level", of_level), a("lag", lag), a("coordinate", coordinate), a("predictor", predictor);
}

template <class A>
void fields(A& a, lowered_recursion_level& v) {
  auto& [parameter, constant, stationary] = v;
  a("parameter", parameter), a("constant", constant), a("stationary", stationary);
}

template <class A>
void fields(A& a, lowered_recursion& v) {
  auto& [levels, coefficients] = v;
  a("levels", levels), a("coefficients", coefficients);
}

template <class A>
void fields(A& a, lowered_break_point_constant& v) {
  auto& [effect, coordinate, value] = v;
  a("effect", effect), a("coordinate", coordinate), a("value", value);
}

template <class A>
void fields(A& a, lowered_break_point& v) {
  auto& [equation, term, column, predictor, kind, count, z, group_effect, constants, common, same_equation, changes, places,
         shares] = v;
  (void)changes;  // the rows make them again
  a("equation", equation), a("term", term), a("column", column), a("predictor", predictor);
  a("kind", kind), a("count", count), a("z", z), a("group_effect", group_effect), a("constants", constants);
  a("common", common), a("same_equation", same_equation), a("places", places), a("shares", shares);
}

template <class A>
void fields(A& a, lowered_centered_columns& v) {
  auto& [term, predictor, coordinates, mean] = v;
  a("term", term), a("predictor", predictor), a("coordinates", coordinates), a("mean", mean);
}

template <class A>
void fields(A& a, lowered_model& v) {
  auto& [spec, rows, law, windowed, response_coordinates, parameters, coordinates, terms, groupings, smooths, factors,
         columns, nonlinear_terms, value_bases, recursion, break_points, held, centered, decisions] = v;
  a("response_dimension", spec.response_dimension), a("first_response", spec.y);
  a("rows", rows), a("law", law), a("windowed", windowed);
  a("response_coordinates", response_coordinates), a("parameters", parameters), a("coordinates", coordinates);
  a("terms", terms), a("groupings", groupings), a("smooths", smooths), a("factors", factors);
  a("columns", columns), a("nonlinear_terms", nonlinear_terms);
  (void)value_bases;  // the data make them again
  a("recursion", recursion), a("break_points", break_points), a("held", held), a("centered", centered);
  a("decisions", decisions);
}

// ---------------------------------------------------------------- distrib_catalogue.hpp

template <class A>
void fields(A& a, distrib_parameter& v) {
  auto& [name, lower, upper, circular, default_link, meaning, continuous_order, kinks, kinks_continuous_order, location,
         extent] = v;
  a("name", name), a("lower", lower), a("upper", upper), a("circular", circular);
  a("default_link", default_link), a("meaning", meaning), a("continuous_order", continuous_order);
  a("kinks", kinks), a("kinks_continuous_order", kinks_continuous_order), a("location", location), a("extent", extent);
}

template <class A>
void fields(A& a, described_parameter& v) {
  fields(a, static_cast<distrib_parameter&>(v));
  a("role", v.role), a("component", v.component), a("to", v.to), a("bare_name", v.bare_name);
  a("of_matrix", v.of_matrix), a("on_link_scale", v.on_link_scale);
}

// ---------------------------------------------------------------- block_laws.hpp, block_penalties.hpp

template <class A>
void fields(A& a, block_hyperparameter& v) {
  fields(a, static_cast<described_parameter&>(v));
  a("setting", v.setting), a("outer_map", v.outer_map), a("start", v.start), a("law", v.law);
  a("link_given", v.link_given);
}

template <class A>
void fields(A& a, block_law_entry& v) {
  auto& [form, law, structure, location, constants] = v;
  a("form", form), a("law", law), a("structure", structure), a("location", location), a("constants", constants);
}

template <class A>
void fields(A& a, block_law_table& v) {
  auto& [coordinates, laws, hyperparameters, difference_order, weights, matrices, score_correlation] = v;
  a("coordinates", coordinates), a("laws", laws), a("hyperparameters", hyperparameters);
  a("difference_order", difference_order), a("weights", weights), a("matrices", matrices);
  a("score_correlation", score_correlation);
}

template <class A>
void fields(A& a, block_matrix& v) {
  auto& [size, entries, factor] = v;
  a("size", size), a("entries", entries), a("factor", factor);
}

// ---------------------------------------------------------------- penalty_lowering.hpp

template <class A>
void fields(A& a, equation_column& v) {
  auto& [coordinate, value, weights, term, label] = v;
  a("coordinate", coordinate), a("value", value), a("weights", weights), a("term", term), a("label", label);
}

template <class A>
void fields(A& a, hyperparameter_source& v) {
  auto& [coordinate, value, equation] = v;
  a("coordinate", coordinate), a("value", value), a("equation", equation);
}

template <class A>
void fields(A& a, penalized_block& v) {
  auto& [owner, equation, term, part, table, replicates, replicate_labels, matrices, sources, equation_models] = v;
  a("owner", owner), a("equation", equation), a("term", term), a("part", part);
  a("table", table), a("replicates", replicates), a("replicate_labels", replicate_labels);
  a("matrices", matrices), a("sources", sources), a("equation_models", equation_models);
}

template <class A>
void fields(A& a, penalty_coordinate& v) {
  auto& [name, block, hyperparameter, coefficient] = v;
  a("name", name), a("block", block), a("hyperparameter", hyperparameter), a("coefficient", coefficient);
}

template <class A>
void fields(A& a, lowered_penalties& v) {
  auto& [blocks, coordinates, held, decisions] = v;
  a("blocks", blocks), a("coordinates", coordinates), a("held", held), a("decisions", decisions);
}

// ---------------------------------------------------------------- compiled_forms.hpp

template <class A>
void fields(A& a, compiled_form_request& v) {
  auto& [capabilities, windowed] = v;
  a("capabilities", capabilities), a("windowed", windowed);
}

// ---------------------------------------------------------------- fitted_model_data.hpp

template <class A>
void fields(A& a, centred_intercept& v) {
  auto& [coordinate, means] = v;
  a("coordinate", coordinate), a("means", means);
}

template <class A>
void fields(A& a, observed_rows& v) {
  auto& [response, upper, window, data] = v;
  a("response", response), a("upper", upper), a("window", window), a("data", data);
}

template <class A>
void fields(A& a, fitted_model_data& v) {
  auto& [description, plan, coefficients, hyperparameters, constants, rows, subject_break_points, break_points,
         probabilities, decisions, selection, candidates, candidate_coefficients, certificate, criterion, conditional_log_likelihood, lowered, penalties, form_request, response_dimension, data_rows, observation_count, response_mark,
         x, u, roles, on_criterion, at_kink, closed, criterion_hessian, mode_derivative, information, penalty_curvature,
         centred, smooth_products, conditional_errors, constant_conditional_errors, criterion_covariance, link_values,
         observed, equation_ends] = v;
  a("description", description), a("plan", plan);
  a("coefficients", coefficients), a("hyperparameters", hyperparameters);
  a("constants", constants), a("rows", rows);
  a("subject_break_points", subject_break_points), a("break_points", break_points);
  a("probabilities", probabilities), a("decisions", decisions);
  a("selection", selection), a("candidates", candidates), a("candidate_coefficients", candidate_coefficients);
  a("certificate", certificate), a("criterion", criterion);
  a("conditional_log_likelihood", conditional_log_likelihood);
  a("lowered", lowered), a("penalties", penalties), a("form_request", form_request);
  a("response_dimension", response_dimension), a("data_rows", data_rows), a("observation_count", observation_count);
  a("response_mark", response_mark);
  a("x", x), a("u", u), a("roles", roles), a("on_criterion", on_criterion);
  a("at_kink", at_kink), a("closed", closed);
  a("criterion_hessian", criterion_hessian), a("mode_derivative", mode_derivative);
  a("information", information), a("penalty_curvature", penalty_curvature);
  a("centred", centred), a("smooth_products", smooth_products);
  a("conditional_errors", conditional_errors), a("constant_conditional_errors", constant_conditional_errors);
  a("criterion_covariance", criterion_covariance), a("link_values", link_values);
  a("observed", observed), a("equation_ends", equation_ends);
}

}  // namespace laplace::model
