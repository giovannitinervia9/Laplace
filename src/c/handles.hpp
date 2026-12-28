// What the handles of the C interface hold, and the progress of a fit as C sees it.
#pragma once

#include <laplace/c/laplace.h>
#include <laplace/model/data_table.hpp>
#include <laplace/model/fit.hpp>
#include <laplace/model/fitted_model.hpp>

struct laplace_data {
  laplace::model::data_table table;
};

struct laplace_fitted {
  laplace::model::fitted_model fit;
};

namespace laplace::c_interface {

// `fit` and `fits` count the fits of a question, or those of the choice among candidate values
inline laplace_progress progress_of(const model::fit_progress& p, int fit, int fits) {
  using enum model::fit_phase;
  static_assert(int(criterion_search) == LAPLACE_CRITERION_SEARCH && int(coefficient_search) == LAPLACE_COEFFICIENT_SEARCH &&
                int(break_point_starts) == LAPLACE_BREAK_POINT_STARTS && int(break_point_search) == LAPLACE_BREAK_POINT_SEARCH &&
                int(break_point_check) == LAPLACE_BREAK_POINT_CHECK && int(break_point_limits) == LAPLACE_BREAK_POINT_LIMITS &&
                int(break_point_intervals) == LAPLACE_BREAK_POINT_INTERVALS && int(break_point_places) == LAPLACE_BREAK_POINT_PLACES &&
                int(break_point_samples) == LAPLACE_BREAK_POINT_SAMPLES);
  return {int(p.phase), p.iteration, p.coefficient_searches, p.value, p.decrement, p.elapsed_seconds, fit, fits};
}

}  // namespace laplace::c_interface
