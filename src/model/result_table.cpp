// The functions of result_table.
#include <laplace/model/result_table.hpp>

#include "name_list.hpp"

#include <laplace/model/model_error.hpp>

#include <set>
#include <string>
#include <utility>

namespace laplace::model {

result_table::result_table(std::vector<result_column> columns) : columns_(std::move(columns)) {
  std::set<std::string> names;
  const auto length = [](const result_column& c) { return std::visit([](const auto& v) { return v.size(); }, c.values); };
  for (const result_column& c : columns_) {
    if (!names.insert(c.name).second)
      throw model_error(model_error_code::duplicate_name, {.column = c.name},
                        "two columns of the table are called " + detail_names::quoted(c.name));
    if (length(c) != length(columns_.front()))
      throw model_error(model_error_code::length_mismatch, {.column = c.name},
                        detail_names::quoted(c.name) + " has " + std::to_string(length(c)) + " values and " +
                            detail_names::quoted(columns_.front().name) + " has " + std::to_string(length(columns_.front())));
  }
}

std::size_t result_table::row_count() const {
  return columns_.empty() ? 0 : std::visit([](const auto& v) { return v.size(); }, columns_.front().values);
}

const result_column& result_table::named(std::string_view column) const {
  std::vector<std::string> names;
  for (const result_column& c : columns_) {
    if (c.name == column) return c;
    names.push_back(c.name);
  }
  throw model_error(model_error_code::unknown_name, {.column = std::string(column)},
                    "there is no column " + detail_names::quoted(column) + "; the columns are " +
                        detail_names::listed_names(names, column));
}

const std::vector<std::string>& result_table::text(std::string_view column) const& {
  const auto* v = std::get_if<std::vector<std::string>>(&named(column).values);
  if (!v)
    throw model_error(model_error_code::wrong_kind, {.column = std::string(column)},
                      "the column " + detail_names::quoted(column) + " has numbers", "Read it as a column of numbers");
  return *v;
}

const std::vector<double>& result_table::numbers(std::string_view column) const& {
  const auto* v = std::get_if<std::vector<double>>(&named(column).values);
  if (!v)
    throw model_error(model_error_code::wrong_kind, {.column = std::string(column)},
                      "the column " + detail_names::quoted(column) + " has texts", "Read it as a column of text");
  return *v;
}

}  // namespace laplace::model
