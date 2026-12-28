// From a description and its data to a fitted model.
#pragma once

#include <cstdint>
#include <functional>
#include <limits>
#include <vector>

#include <laplace/model/data_table.hpp>
#include <laplace/model/description.hpp>
#include <laplace/model/fitted_model.hpp>

namespace laplace::model {

/// \ingroup model_fits
/// \brief Which search a fit_progress is about.
enum class fit_phase {
  criterion_search,     ///< over the numbers on the criterion
  coefficient_search,   ///< over the coefficients, with those numbers fixed
  break_point_starts,   ///< with a break-point term: the search with few points from every start
  break_point_search,   ///< the searches from the best starts, with more points
  break_point_check,    ///< the search with other points
  break_point_limits,   ///< the hyperparameters whose likelihood may level off
  break_point_intervals, ///< the intervals of the average positions
  break_point_places,   ///< with places common to all the rows: a fit of the search for them, before the other two
  break_point_samples   ///< break_point_test(): the simulated responses, each fitted again; its iteration is their number so far
};

/// \ingroup model_fits
/// \brief Where a fit is.
struct fit_progress {
  fit_phase phase = fit_phase::criterion_search;                ///< the search that made a step
  /// Its number in that search, from one; with a break-point term, how many times the points were chosen.
  int iteration = 0;
  long coefficient_searches = 0;                                ///< the searches over the coefficients that have made a step so far
  double value = std::numeric_limits<double>::quiet_NaN();      ///< the function that the search minimizes
  double decrement = std::numeric_limits<double>::quiet_NaN();  ///< the decrease that one more step predicts
  double elapsed_seconds = 0.0;                                 ///< since fit() was called
  /// Among candidate values: the number of the fit that makes the step, from one; 0 without candidates.
  std::int64_t selection_fit = 0;
  std::int64_t selection_fits = 0;  ///< how many fits the choice takes: a few more when a grid from the data has to grow
};

/// \ingroup model_fits
/// \brief The answer of a callback.
enum class fit_request {
  proceed,  ///< go on
  stop      ///< end the fit at the last point that a search accepted
};

/// \ingroup model_fits
/// \brief A function called on the calling thread after each step of a search. An exception that it throws ends the fit and
/// reaches the caller of fit().
using fit_progress_callback = std::function<fit_request(const fit_progress&)>;

/// \ingroup model_fits
/// \brief Fits a model.
///
/// It follows check(): the route, the roles and the options are those of the plan. A fit that does not converge is
/// returned with a certificate that says so, and so is one that `progress` stops: fit_certificate::stopped_by_request is
/// then `true`, the state is `not_converged`, and the estimates are the last accepted point. With candidate values the
/// model is fitted at each of them, and the result is the fit at the value that the rule fit_options::selection chooses;
/// a request to stop before the choice is refused (`not_applicable`). Kokkos must be initialized.
/// \param model The model.
/// \param data Its data, which the result does not keep.
/// \param options The options.
/// \param progress Called after each step; empty: nothing is called.
/// \return The fitted model.
/// \throw laplace::model::model_error For what check() refuses, for a start that names nothing, for a number of threads
///   other than that of the program and a choice that no candidate allows (code `not_applicable`), when Kokkos is not
///   initialized (`missing_statement`), and for a model that the engine refuses although check() accepted it
///   (`internal_error`).
fitted_model fit(const model_description& model, const data_table& data, const fit_options& options = {},
                 const fit_progress_callback& progress = {});

/// \ingroup model_fits
/// \brief The estimates of a fit as starting values of another, for fit_options::starts.
///
/// A row for each coefficient and each hyperparameter that is estimated.
std::vector<start_value> start_from(const fitted_model& fit);

}  // namespace laplace::model
