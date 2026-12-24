// The checks of a model description against itself, the catalogue of laws and the data, before anything is fitted
// (laplace::model::validate).
//
// Host code on the standard library only.
#pragma once

#include <laplace/model/data_table.hpp>
#include <laplace/model/description.hpp>
#include <laplace/model/model_error.hpp>

#include <cstdint>
#include <vector>

namespace laplace::model {

/// \ingroup model_validation
/// \brief Everything that validate() found wrong in a model.
///
/// The code, the place, the sentence and the remedy are those of the first error. `what()` is the text of the error when
/// there is one, and otherwise their number followed by a line for each.
class model_validation_error : public model_error {
 public:
  /// \brief Builds the error from the errors found, of which there is at least one.
  explicit model_validation_error(std::vector<model_error> errors);
  /// \brief The errors, in the order in which they were found.
  const std::vector<model_error>& errors() const noexcept { return errors_; }
  /// \brief The text of all the errors.
  const char* what() const noexcept override { return text_.c_str(); }

 private:
  std::vector<model_error> errors_;
  std::string text_;
};

/// \ingroup model_validation
/// \brief Checks a model without data: names of laws, parameters and declared objects, contradictions, counts.
///
/// The laws are looked up in distrib_catalogue(). The names of the columns are not checked.
/// \param model The model.
/// \throw laplace::model::model_validation_error With every error found.
void validate(const model_description& model);

/// \ingroup model_validation
/// \brief Checks a model against its data: all that the other form checks, then the columns, their kinds and their
///        values.
/// \param model The model.
/// \param data The data.
/// \param missing What is done with a row that has a missing value in a column that the model reads. A row of an
///        `mvgaussian` or `mvstudent` response is complete when one of the responses is there.
/// \return The rows of the data that a fit uses, counted from zero and in increasing order.
/// \throw laplace::model::model_validation_error With every error found.
std::vector<std::int64_t> validate(const model_description& model, const data_table& data,
                                   missing_rule missing = missing_rule::refuse);

}  // namespace laplace::model
