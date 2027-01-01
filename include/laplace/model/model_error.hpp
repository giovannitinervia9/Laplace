// The one error type of the model interface (laplace::model): a stable code, the place in the user's terms, a
// sentence and, when one is known, a remedy.
//
// Host code on the standard library only.
#pragma once

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace laplace::model {

/**
 * \ingroup model_data_table
 * \brief What was refused. The numbers are stable: a number is never given to another error. Those from 200 to 299 belong
 * to the C interface (laplace/c/laplace.h), which returns the others as they are.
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
  not_applicable = 103,           ///< The object does not have what is asked of it.
  outside_support = 104,          ///< A value of the response is not one that its law can take.
  bounds_out_of_order = 105,      ///< The lower end of an interval or of a window is not below the upper one.
  cyclic_definition = 106,        ///< Values or parameters of a model read each other in a circle.
  capacity_exceeded = 107,        ///< The model needs more of something than the engine holds.
  unsupported_combination = 108,  ///< Two parts of a model that cannot be fitted together in this version.
  not_constant_in_level = 109,    ///< A column that must have one value within a level has several.
  repeated_position = 110,        ///< Two rows, or two levels, have the same position in an order.
  not_identified = 111,           ///< Coefficients that no data can tell apart.
  not_compiled = 112,             ///< The program does not hold the kernels of the law in the form asked.
  internal_error = 113,           ///< The engine refused a model that the checks had accepted; the text is the engine's.
  invalid_formula = 114,          ///< The text of a formula cannot be read or differentiated.
  library_not_loaded = 116,       ///< A file is not a library of compiled laws, or the system does not load it.
  incompatible_library = 117,     ///< A library of compiled laws was built otherwise than the program.
  invalid_text = 118,             ///< The text of a description, or of the options of a fit, is not of the known form.
  invalid_file = 119,             ///< A file or its bytes are not a fitted model, or the file cannot be read or written.
  law_check_failed = 120          ///< Two functions of a law that a user wrote disagree.
};

/**
 * \ingroup model_data_table
 * \brief What was counted against a limit, for the code `capacity_exceeded`. The codes of `counted` are listed in
 * \ref model_error_codes.
 */
struct exceeded_capacity {
  std::string counted{};  ///< What is counted, a code such as `linear_predictors`; empty: nothing.
  double needed = std::numeric_limits<double>::quiet_NaN();  ///< The number needed; NaN when it is not known.
  double limit = std::numeric_limits<double>::quiet_NaN();   ///< The most that there can be; NaN when it is not known.

  /// Nothing is counted.
  exceeded_capacity() = default;
  /// What is counted, the number needed and the limit. A constructor and not an aggregate: MSVC refuses integers here otherwise.
  exceeded_capacity(std::string counted_code, double number_needed, double greatest)
      : counted(std::move(counted_code)), needed(number_needed), limit(greatest) {}
};

/**
 * \ingroup model_data_table
 * \brief Where an error is, in the user's terms, and the facts that a program would otherwise read from its text.
 * An empty string or list, or a zero, means that the member does not apply.
 */
struct model_error_place {
  std::string parameter{};  ///< Parameter of the law.
  std::string term{};       ///< Identifier of the term.
  std::string column{};     ///< Column or auxiliary matrix of the data.
  std::string level{};      ///< Label of a level.
  std::int64_t row = 0;     ///< The user's row number, counted from one.
  std::string unit{};       ///< Unit to compile for a law that is not compiled in this form, as law_unit_name() gives it.
  /// For a law that is not compiled: what the nearest compiled form of the law lacks, as codes (\ref model_error_codes).
  std::vector<std::string> missing_parts{};
  exceeded_capacity capacity{};  ///< For the code `capacity_exceeded`: what was counted, the number needed and the limit.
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
