// Test of one more break-point at a place common to all the rows.
#pragma once

#include <cstdint>
#include <optional>
#include <string>

#include <laplace/model/data_table.hpp>
#include <laplace/model/description.hpp>
#include <laplace/model/fit.hpp>
#include <laplace/model/fitted_model.hpp>
#include <laplace/model/result_table.hpp>

namespace laplace::model {

/// \ingroup model_fits
/// \brief How break_point_test() finds the p-value.
enum class break_point_test_method {
  automatic,  ///< `score` for a slope, `bootstrap` for a jump and for a slope with a jump
  score,      ///< the law of the largest score statistic over the places, from the data at hand
  bootstrap   ///< responses simulated from the fit, each fitted again
};

/// \ingroup model_fits
/// \brief What break_point_test() tests and how it computes the p-value.
struct break_point_test_request {
  std::string equation;                                  ///< the equation, such as `mu`
  std::string column;                                    ///< the explanatory variable along which the change happens
  break_point_change change = break_point_change::slope; ///< what changes
  break_point_test_method method = break_point_test_method::automatic;  ///< how to compute the p-value
  int samples = 199;                                     ///< the simulated responses of the bootstrap
  std::uint64_t seed = 1;                                ///< the seed of the bootstrap, and of the normal draws of the score
  /// The least number of different values of the column on each side of a candidate place, and between it and a place of the
  /// fit, at least 1; not set: fit_options::least_distinct_values_per_segment of the fit.
  std::optional<int> least_distinct_values_per_segment{};
};

/// \ingroup model_fits
/// \brief Tests the k break-points common to all the rows that the fit has in an equation along a column (k may be 0)
/// against k + 1.
///
/// Returns a table with one row and the columns, in order: text `equation`, `column`, `change` (`slope`, `jump` or
/// `slope_and_jump`); numbers `break_points` (k), `statistic`, `place` (where the statistic is largest), `p_value`; text
/// `method` (`score` or `bootstrap`); numbers `samples` (asked), `samples_used`, `samples_left_out`, `places_left_out`; text
/// `state` (`computed`, `stopped` or `no_place`); and text `note`. For `score` the three sample columns are 0.
/// \param fit The fitted model.
/// \param data The data of the fit, which it does not keep.
/// \param request The equation, column, change, method, number of bootstrap samples and seed.
/// \param progress Called during the bootstrap with `fit_phase::break_point_samples` and the sample number from one as its
///   iteration; empty: nothing is called.
/// \return A one-row table with the test statistic, place, p-value, counts, state and note.
/// \throw laplace::model::model_error With code `unknown_name` for an equation the model does not have or a column the
///   data do not have; `wrong_kind` for a column that is not numeric; `missing_value` for missing values in the column
///   on rows of the fit; `invalid_number` for `samples < 19`; `not_applicable` for a fit without an estimate,
///   break-points of each subject, an equation without coefficients, more than one break-point term in the same equation
///   and column, a `change` other than that of the existing term, a penalty with a kink, too few distinct values in the
///   column, a bootstrap on a response that is not one plain numeric column, or data that are not those of the fit.
result_table break_point_test(const fitted_model& fit, const data_table& data, const break_point_test_request& request,
                              const fit_progress_callback& progress = {});

}  // namespace laplace::model
