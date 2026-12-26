#pragma once

// A stop request that reaches an optimizer from inside its objective, beside
// the answer of its own trace callback (report.hpp). An objective that runs
// something long of its own, such as an inner optimization, can be asked to
// stop there; it says so with stop_requested(), and the optimizer ends at its
// last accepted point instead of reading the failed evaluation as a refused
// trial point.

#include "laplace/optimizers/objective.hpp"
#include "laplace/optimizers/report.hpp"

#include <concepts>

namespace laplace::optimizers {

/**
 * \ingroup optimizers
 * \brief Concept for an objective that a stop request can reach during an evaluation.
 *
 * The objective has a member `bool stop_requested() const`. The evaluation
 * during which it turns `true` and every later one return a value that is not
 * finite, with a gradient that is not finite, at no cost. The optimizer then
 * ends with `optimizer_status::stopped_by_request` at its last accepted point,
 * with the value there, and does not call its `trace` again. When the request
 * arrives at the starting point, no point was accepted and
 * `optimizer_report::value` is not finite.
 *
 * An objective without the member costs nothing.
 *
 * \tparam O Objective type.
 * \see \ref optimizers, optimizer_trace, optimizer_request
 */
template <class O>
concept stoppable_objective = requires(const O& objective) {
  { objective.stop_requested() } -> std::same_as<bool>;
};

namespace detail {

// whether a stop request reached the objective; the constant false for an objective without the member
template <class O>
bool stop_requested(const O& objective) {
  if constexpr (stoppable_objective<O>) return objective.stop_requested();
  else return false;
}

// the status a run ends with: stopped_by_request in place of any other once the objective was asked to stop
template <class O>
optimizer_status final_status(const O& objective, optimizer_status status) {
  return stop_requested(objective) ? optimizer_status::stopped_by_request : status;
}

}  // namespace detail

}  // namespace laplace::optimizers
