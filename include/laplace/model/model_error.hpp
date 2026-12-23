// The one error type of the model interface (laplace::model): a stable code, the place in the user's terms, a
// sentence and, when one is known, a remedy.
//
// Host code on the standard library only.
#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>

namespace laplace::model {

/**
 * \ingroup model_data_table
 * \brief What was refused. The numbers are stable: a number is never given to another error.
 */
enum class model_error_code : int {
  empty_name = 1,                 ///< A column or an auxiliary matrix was given the empty name.
  duplicate_name = 2,             ///< The name is already taken.
  unknown_name = 3,               ///< No column or auxiliary matrix has the name.
  length_mismatch = 4,            ///< Two lengths that must agree differ.
  wrong_kind = 5,                 ///< The column is of another kind than the function reads.
  wrong_element_type = 6,         ///< An array that must hold integers holds floating numbers.
  invalid_shape = 7,              ///< A negative length, a matrix without columns, a null address, a wrong count.
  invalid_code = 8,               ///< A factor's code has no label.
  duplicate_label = 9,            ///< A label appears twice.
  unknown_label = 10,             ///< No row of an auxiliary matrix has the label.
  invalid_sparse_structure = 11,  ///< The offsets or the indices of a sparse matrix do not describe a matrix.
  missing_value = 12,             ///< A value is missing where all are needed.
  inexact_integer = 13,           ///< A 64-bit integer that no double holds exactly.
  invalid_number = 100,           ///< A number of a description is out of its range, or is NaN.
  contradictory_statement = 101,  ///< A law is given a property that excludes one it has.
  missing_statement = 102,        ///< A description needs something that was not given.
  not_applicable = 103            ///< The object does not have what is asked of it.
};

/**
 * \ingroup model_data_table
 * \brief Where an error is, in the user's terms. An empty string or a zero means that the member does not apply.
 */
struct model_error_place {
  std::string parameter{};  ///< Parameter of the law.
  std::string term{};       ///< Identifier of the term.
  std::string column{};     ///< Column or auxiliary matrix of the data.
  std::string level{};      ///< Label of a level.
  std::int64_t row = 0;     ///< The user's row number, counted from one.
};

/**
 * \ingroup model_data_table
 * \brief The error thrown by laplace::model. `what()` is the sentence, followed by a period and the remedy when
 * there is one.
 */
class model_error : public std::runtime_error {
 public:
  /// Builds the error from its code, its place, a sentence and an optional remedy.
  model_error(model_error_code code, model_error_place place, const std::string& sentence, std::string remedy = {})
      : std::runtime_error(remedy.empty() ? sentence : sentence + ". " + remedy),
        code_(code),
        place_(std::move(place)),
        sentence_(sentence),
        remedy_(std::move(remedy)) {}

  /// The stable code.
  model_error_code code() const noexcept { return code_; }
  /// The place in the user's terms.
  const model_error_place& place() const noexcept { return place_; }
  /// What is wrong, in one sentence.
  const std::string& sentence() const noexcept { return sentence_; }
  /// What to do about it; empty when no remedy is known.
  const std::string& remedy() const noexcept { return remedy_; }

 private:
  model_error_code code_;
  model_error_place place_;
  std::string sentence_;
  std::string remedy_;
};

}  // namespace laplace::model
