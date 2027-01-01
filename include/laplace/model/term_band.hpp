// Confidence band of a centred curve with a break-point at places common to all the rows.
#pragma once

#include <string>
#include <vector>

#include <laplace/model/data_table.hpp>
#include <laplace/model/fitted_model.hpp>
#include <laplace/model/result_table.hpp>

namespace laplace::model {

/// \ingroup model_fits
/// \brief How term_band() computes the confidence band of a centred curve with common break-points.
enum class band_kind {
  standard_errors,   ///< Wald band from the standard errors of the shifted curve at the estimates; the default for every change
  likelihood_ratio,  ///< profile likelihood-ratio band over the confidence sets of the slope places
  both_sides         ///< envelope of the Wald intervals over both sides of every jump whose confidence hull holds the grid point
};

/// \ingroup model_fits
/// \brief What term_band() computes and at which confidence level.
struct term_band_request {
  std::string equation;                              ///< the equation, such as `mu`
  std::vector<std::string> terms;                    ///< the terms of the curve, including one common break-point term
  band_kind kind = band_kind::standard_errors;       ///< how the band is constructed
  double level = 0.95;                               ///< the confidence level, between 0 and 1
};

/// \ingroup model_fits
/// \brief Computes the centred curve \f$f(x) - m\f$ and its pointwise confidence band on `grid` for a sum of terms in one
/// equation that contains one break-point term with places common to all the rows.
///
/// With \f$f(x)\f$ the sum of the requested terms, \f$m\f$ the mean of \f$f\f$ over the rows of the fit, and \f$o\f$ the
/// sum over the remaining non-grouping coordinates of the equation of their mean design values times their coefficients, the
/// band is computed for \f$q(x) = o + f(x)\f$ and shifted down by \f$o + m\f$ at the estimates.
///
/// Returns a table with one row per row of `grid` and the columns, in order: numbers `estimate`, `lower`, `upper`; and text
/// `note` (empty when the band is computed; otherwise why there is no band, with `lower` and `upper` equal to NaN).
/// \param fit The fitted model.
/// \param data The data of the fit, which it does not keep. A row that the fit dropped may have missing values.
/// \param grid The explanatory values at which the curve and band are evaluated, none of them missing.
/// \param request The equation, terms, band kind and confidence level.
/// \return A table with columns `estimate`, `lower`, `upper` and `note`.
/// \throw laplace::model::model_error With code `missing_statement` when `terms` is empty; `duplicate_name` when a term is
///   named twice; `invalid_number` when `level` is not between 0 and 1; `missing_value` when a row of `grid` lacks a value; `not_applicable` when the fit did not reach an
///   estimate, when `terms` does not include exactly one break-point term with common places, when `likelihood_ratio` is
///   asked for a kind with a jump or `both_sides` for a change of slope, or when `data` are not those of the fit.
result_table term_band(const fitted_model& fit, const data_table& data, const data_table& grid,
                       const term_band_request& request);

}  // namespace laplace::model
