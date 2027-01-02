// The canonical names of the enumerators of laplace::model, shared by the writer and the reader of a description text.
// Private to src/model.
#pragma once

#include <array>
#include <string_view>
#include <utility>

#include <laplace/model/description.hpp>

namespace laplace::model::detail_description_names {

#define LAPLACE_ENUM_NAME(type, value) std::pair{type::value, std::string_view(#value)}

constexpr auto names_of(hyper_state) {
  return std::array{LAPLACE_ENUM_NAME(hyper_state, estimate), LAPLACE_ENUM_NAME(hyper_state, hold),
                    LAPLACE_ENUM_NAME(hyper_state, candidates)};
}
constexpr auto names_of(atom_kind) {
  return std::array{LAPLACE_ENUM_NAME(atom_kind, inflated), LAPLACE_ENUM_NAME(atom_kind, adjusted)};
}
constexpr auto names_of(ordinal_comparison) {
  return std::array{LAPLACE_ENUM_NAME(ordinal_comparison, cumulative), LAPLACE_ENUM_NAME(ordinal_comparison, adjacent),
                    LAPLACE_ENUM_NAME(ordinal_comparison, sequential)};
}
constexpr auto names_of(component_kind) {
  return std::array{LAPLACE_ENUM_NAME(component_kind, mixture), LAPLACE_ENUM_NAME(component_kind, latent_classes),
                    LAPLACE_ENUM_NAME(component_kind, hidden_states)};
}
constexpr auto names_of(chain_initial_law) {
  return std::array{LAPLACE_ENUM_NAME(chain_initial_law, uniform), LAPLACE_ENUM_NAME(chain_initial_law, free)};
}
constexpr auto names_of(coordinate_role) {
  return std::array{LAPLACE_ENUM_NAME(coordinate_role, integrated), LAPLACE_ENUM_NAME(coordinate_role, on_criterion)};
}
constexpr auto names_of(factor_coding) {
  return std::array{LAPLACE_ENUM_NAME(factor_coding, treatment), LAPLACE_ENUM_NAME(factor_coding, sum),
                    LAPLACE_ENUM_NAME(factor_coding, full)};
}
constexpr auto names_of(smooth_basis) {
  return std::array{LAPLACE_ENUM_NAME(smooth_basis, bspline), LAPLACE_ENUM_NAME(smooth_basis, cyclic),
                    LAPLACE_ENUM_NAME(smooth_basis, fourier), LAPLACE_ENUM_NAME(smooth_basis, legendre)};
}
constexpr auto names_of(smooth_penalty_kind) {
  return std::array{LAPLACE_ENUM_NAME(smooth_penalty_kind, derivative),
                    LAPLACE_ENUM_NAME(smooth_penalty_kind, oscillator),
                    LAPLACE_ENUM_NAME(smooth_penalty_kind, harmonic),
                    LAPLACE_ENUM_NAME(smooth_penalty_kind, difference)};
}
constexpr auto names_of(recursion_start_kind) {
  return std::array{LAPLACE_ENUM_NAME(recursion_start_kind, stationary),
                    LAPLACE_ENUM_NAME(recursion_start_kind, given), LAPLACE_ENUM_NAME(recursion_start_kind, free)};
}
constexpr auto names_of(break_point_change) {
  return std::array{LAPLACE_ENUM_NAME(break_point_change, slope), LAPLACE_ENUM_NAME(break_point_change, jump),
                    LAPLACE_ENUM_NAME(break_point_change, slope_and_jump)};
}
constexpr auto names_of(response_kind) {
  return std::array{LAPLACE_ENUM_NAME(response_kind, columns), LAPLACE_ENUM_NAME(response_kind, interval),
                    LAPLACE_ENUM_NAME(response_kind, right_censored),
                    LAPLACE_ENUM_NAME(response_kind, left_censored), LAPLACE_ENUM_NAME(response_kind, box_cox),
                    LAPLACE_ENUM_NAME(response_kind, yeo_johnson), LAPLACE_ENUM_NAME(response_kind, joint)};
}
constexpr auto names_of(fit_method) {
  return std::array{LAPLACE_ENUM_NAME(fit_method, marginal_laplace),
                    LAPLACE_ENUM_NAME(fit_method, penalized_likelihood)};
}
constexpr auto names_of(information_kind) {
  return std::array{LAPLACE_ENUM_NAME(information_kind, observed), LAPLACE_ENUM_NAME(information_kind, expected)};
}
constexpr auto names_of(curvature_kind) {
  return std::array{LAPLACE_ENUM_NAME(curvature_kind, observed), LAPLACE_ENUM_NAME(curvature_kind, expected),
                    LAPLACE_ENUM_NAME(curvature_kind, observed_else_expected)};
}
constexpr auto names_of(kink_correction_kind) {
  return std::array{LAPLACE_ENUM_NAME(kink_correction_kind, none), LAPLACE_ENUM_NAME(kink_correction_kind, cubic)};
}
constexpr auto names_of(kink_integral_kind) {
  return std::array{LAPLACE_ENUM_NAME(kink_integral_kind, orthant_sum),
                    LAPLACE_ENUM_NAME(kink_integral_kind, expectation_propagation)};
}
constexpr auto names_of(missing_rule) {
  return std::array{LAPLACE_ENUM_NAME(missing_rule, refuse), LAPLACE_ENUM_NAME(missing_rule, drop_rows),
                    LAPLACE_ENUM_NAME(missing_rule, keep_observed)};
}
constexpr auto names_of(device_kind) {
  return std::array{LAPLACE_ENUM_NAME(device_kind, cpu), LAPLACE_ENUM_NAME(device_kind, gpu)};
}
constexpr auto names_of(selection_kind) {
  return std::array{LAPLACE_ENUM_NAME(selection_kind, cross_validation),
                    LAPLACE_ENUM_NAME(selection_kind, information_criterion),
                    LAPLACE_ENUM_NAME(selection_kind, marginal_criterion)};
}

constexpr auto names_of(optimizers::conjugate_gradient_beta) {
  using optimizers::conjugate_gradient_beta;
  return std::array{LAPLACE_ENUM_NAME(conjugate_gradient_beta, fletcher_reeves),
                    LAPLACE_ENUM_NAME(conjugate_gradient_beta, polak_ribiere_plus),
                    LAPLACE_ENUM_NAME(conjugate_gradient_beta, hestenes_stiefel),
                    LAPLACE_ENUM_NAME(conjugate_gradient_beta, dai_yuan), LAPLACE_ENUM_NAME(conjugate_gradient_beta, hager_zhang)};
}
constexpr auto names_of(optimizers::barzilai_borwein_step) {
  using optimizers::barzilai_borwein_step;
  return std::array{LAPLACE_ENUM_NAME(barzilai_borwein_step, long_step), LAPLACE_ENUM_NAME(barzilai_borwein_step, short_step),
                    LAPLACE_ENUM_NAME(barzilai_borwein_step, alternating)};
}

#undef LAPLACE_ENUM_NAME

}  // namespace laplace::model::detail_description_names
