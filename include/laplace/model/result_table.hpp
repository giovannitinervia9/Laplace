// A table of results: named columns of texts or of numbers, all of one length. Plain host data on the standard library.
#pragma once

#include <cstddef>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace laplace::model {

/// \ingroup model_fits
/// \brief A column of a result_table.
struct result_column {
  std::string name;                                                   ///< its name
  std::variant<std::vector<std::string>, std::vector<double>> values;  ///< texts, or numbers; a number that does not exist is NaN
  /// Whether two columns have the same name and values; NaN is equal to nothing.
  bool operator==(const result_column&) const = default;
};

/// \ingroup model_fits
/// \brief Named columns of one length.
///
/// The columns of a table are read by reference; those of a temporary table, which ends before the loop over them, by value.
class result_table {
 public:
  /// A table without columns.
  result_table() = default;
  /// \brief Builds a table.
  /// \param columns The columns.
  /// \throw laplace::model::model_error If two names are equal (code `duplicate_name`) or two lengths differ
  /// (`length_mismatch`).
  explicit result_table(std::vector<result_column> columns);
  /// The number of rows.
  std::size_t row_count() const;
  /// The columns, in order.
  const std::vector<result_column>& columns() const& { return columns_; }
  /// The columns of a temporary table, by value.
  std::vector<result_column> columns() && { return std::move(columns_); }
  /// \brief The values of a column of texts.
  /// \throw laplace::model::model_error If there is no such column (code `unknown_name`) or it has numbers (`wrong_kind`).
  const std::vector<std::string>& text(std::string_view column) const&;
  /// The same of a temporary table, by value.
  std::vector<std::string> text(std::string_view column) && { return text(column); }  // the function above: *this is an lvalue
  /// \brief The values of a column of numbers.
  /// \throw laplace::model::model_error If there is no such column (code `unknown_name`) or it has texts (`wrong_kind`).
  const std::vector<double>& numbers(std::string_view column) const&;
  /// The same of a temporary table, by value.
  std::vector<double> numbers(std::string_view column) && { return numbers(column); }

 private:
  const result_column& named(std::string_view column) const;
  std::vector<result_column> columns_;
};

}  // namespace laplace::model
