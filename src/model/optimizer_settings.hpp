// The settings of the optimizers by name, for the text of the options, the table of the plan and the checks. Private to
// src/model.
#pragma once

#include <laplace/optimizers/optimizer_choice.hpp>

#include <cmath>
#include <optional>
#include <string_view>
#include <type_traits>

namespace laplace::model::detail_optimizers {

// What a setting can be.
enum class setting_range {
  positive,              // above 0 and finite
  positive_or_infinite,  // above 0
  share,                 // between 0 and 1, both left out
  share_or_zero,         // from 0, below 1
  from_one,              // at least 1 and finite
  from_zero,             // at least 0 and finite
  any
};

// Calls f(name, value, range) for each setting of one optimizer, in the order of its structure; the tolerance and the
// iterations are optional.
template <class Settings, class F>
void each_setting(Settings& s, F&& f) {
  using namespace optimizers;
  using enum setting_range;
  using type = std::remove_const_t<Settings>;
  constexpr auto is = []<class T>(std::type_identity<T>) { return std::is_same_v<type, T>; };
  f("tolerance", s.tolerance, positive);
  f("max_iterations", s.max_iterations, from_one);
  if constexpr (is(std::type_identity<newton_settings>{})) {
    f("max_step", s.max_step, positive_or_infinite);
    f("eigen_floor", s.eigen_floor, share);
    f("max_modified_step", s.max_modified_step, positive);
    f("modified_step_growth", s.modified_step_growth, from_one);
    f("sufficient_decrease", s.sufficient_decrease, share);
  } else if constexpr (is(std::type_identity<trust_region_settings>{})) {
    f("initial_radius", s.initial_radius, positive);
    f("max_radius", s.max_radius, positive_or_infinite);
    f("acceptance", s.acceptance, share_or_zero);
  } else if constexpr (is(std::type_identity<bfgs_settings>{})) {
    f("sufficient_decrease", s.sufficient_decrease, share);
    f("curvature", s.curvature, share);
    f("max_skipped_updates", s.max_skipped_updates, from_one);
  } else if constexpr (is(std::type_identity<lbfgs_settings>{})) {
    f("memory", s.memory, from_one);
    f("sufficient_decrease", s.sufficient_decrease, share);
    f("curvature", s.curvature, share);
  } else if constexpr (is(std::type_identity<conjugate_gradient_settings>{})) {
    f("beta", s.beta, any);
    f("restart_interval", s.restart_interval, from_zero);
    f("powell_restart", s.powell_restart, positive_or_infinite);
    f("sufficient_decrease", s.sufficient_decrease, share);
    f("curvature", s.curvature, share);
  } else if constexpr (is(std::type_identity<barzilai_borwein_settings>{})) {
    f("step", s.step, any);
    f("min_step", s.min_step, positive);
    f("max_step", s.max_step, positive);
  } else if constexpr (is(std::type_identity<gradient_descent_settings>{})) {
    f("sufficient_decrease", s.sufficient_decrease, share);
  } else if constexpr (is(std::type_identity<adam_settings>{})) {
    f("learning_rate", s.learning_rate, positive);
    f("beta1", s.beta1, share_or_zero);
    f("beta2", s.beta2, share_or_zero);
    f("epsilon", s.epsilon, positive);
  } else if constexpr (is(std::type_identity<bundle_settings>{})) {
    f("initial_step", s.initial_step, positive);
    f("max_bundle_size", s.max_bundle_size, from_zero);
    f("serious_fraction", s.serious_fraction, share);
  } else if constexpr (is(std::type_identity<nelder_mead_settings>{})) {
    f("initial_step", s.initial_step, positive);
    f("adaptive_coefficients", s.adaptive_coefficients, any);
    f("max_restarts", s.max_restarts, from_zero);
  } else if constexpr (is(std::type_identity<compass_settings>{})) {
    f("initial_step", s.initial_step, positive);
    f("expansion", s.expansion, from_one);
    f("contraction", s.contraction, share);
  } else if constexpr (is(std::type_identity<brent_settings>{})) {
    f("initial_step", s.initial_step, positive);
    f("max_expansions", s.max_expansions, from_one);
  } else if constexpr (is(std::type_identity<proximal_newton_settings>{})) {
    f("max_inner_sweeps", s.max_inner_sweeps, from_one);
    f("inner_fraction", s.inner_fraction, share);
    f("max_backtracks", s.max_backtracks, from_one);
  } else {
    static_assert(is(std::type_identity<proximal_gradient_settings>{}));
    f("shrink", s.shrink, share);
    f("max_backtracks", s.max_backtracks, from_one);
  }
}

// The settings of `s` that are not at their default.
template <class Settings, class F>
void each_changed_setting(const Settings& s, F&& f) {
  const Settings defaults;
  // both walks give the same settings in the same order
  each_setting(s, [&](const char* name, const auto& value, setting_range) {
    each_setting(defaults, [&](const char* other, const auto& usual, setting_range) {
      if constexpr (std::is_same_v<decltype(value), decltype(usual)>)
        if (std::string_view(name) == other && value != usual) f(name, value);
    });
  });
}

// What is wrong with a value; nullptr: nothing.
template <class T>
const char* wrong_setting(const T& value, setting_range range) {
  using enum setting_range;
  if constexpr (std::is_same_v<T, std::optional<double>> || std::is_same_v<T, std::optional<int>>) {
    return value ? wrong_setting(*value, range) : nullptr;
  } else if constexpr (std::is_arithmetic_v<T>) {
    const double v = static_cast<double>(value);
    const bool finite = std::isfinite(v);
    switch (range) {
      case positive: return v > 0.0 && finite ? nullptr : "it must be a number above 0";
      case positive_or_infinite: return v > 0.0 ? nullptr : "it must be above 0";
      case share: return v > 0.0 && v < 1.0 ? nullptr : "it is between 0 and 1, both left out";
      case share_or_zero: return v >= 0.0 && v < 1.0 ? nullptr : "it goes from 0 to 1, left out";
      case from_one: return v >= 1.0 && finite ? nullptr : "it must be at least 1";
      case from_zero: return v >= 0.0 && finite ? nullptr : "it must be at least 0";
      case any: return nullptr;
    }
  }
  return nullptr;
}

}  // namespace laplace::model::detail_optimizers
