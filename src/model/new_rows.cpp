// The columns of new data against those that the fit read (new_rows.hpp).
#include "new_rows.hpp"

#include "name_list.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <string>

namespace laplace::model::detail_lowering {
namespace {

using detail_names::quoted;

const char* kind_text(column_kind kind) {
  if (kind == column_kind::numeric) return "a numeric column";
  return kind == column_kind::factor ? "a factor" : "a matrix";
}

// whether the numbers of a row are finite; those of a factor always are
std::function<bool(std::size_t)> finite_rows(const data_table& data, const std::string& name) {
  const column_kind kind = data.kind(name);
  if (kind == column_kind::factor) return [](std::size_t) { return true; };
  const auto finite = [](const double* from, const double* to) {
    return std::all_of(from, to, [](double x) { return std::isfinite(x); });
  };
  if (kind == column_kind::sparse_matrix)
    return [=, all = data.read_sparse_rows(name)](std::size_t i) {
      return finite(all.values.data() + all.offsets[i], all.values.data() + all.offsets[i + 1]);
    };
  const auto width = static_cast<std::size_t>(data.width(name));
  std::vector<double> all(static_cast<std::size_t>(data.rows()) * width);
  if (kind == column_kind::numeric)
    data.read_column(name, all);
  else
    data.read_matrix(name, all, matrix_order::row_major);
  return [=, all = std::move(all)](std::size_t i) { return finite(all.data() + i * width, all.data() + (i + 1) * width); };
}

}  // namespace

void check_new_columns(const lowered_model& fitted, const data_table& data, const std::vector<std::int64_t>& rows) {
  for (const lowered_column& c : fitted.columns) {
    const column_kind kind = data.kind(c.name);  // refuses a name that no column has
    if (std::string(kind_text(kind)) != kind_text(c.kind))
      throw model_error(model_error_code::wrong_kind, {.column = c.name},
                        "column " + quoted(c.name) + " is " + kind_text(kind) + ", and in the data of the fit it was " + kind_text(c.kind));
    if (data.width(c.name) != c.width)
      throw model_error(model_error_code::length_mismatch, {.column = c.name},
                        "matrix " + quoted(c.name) + " has " + std::to_string(data.width(c.name)) +
                            " columns, and in the data of the fit it had " + std::to_string(c.width));
    if (!c.column_names.empty() && (kind == column_kind::dense_matrix || kind == column_kind::sparse_matrix)) {
      const std::vector<std::string>& names = data.matrix_column_names(c.name);
      if (!names.empty())
        for (std::size_t j = 0; j < c.column_names.size(); ++j)
          if (names[j] != c.column_names[j])
            throw model_error(model_error_code::unknown_label, {.column = c.name},
                              "column " + std::to_string(j + 1) + " of matrix " + quoted(c.name) + " is " +
                                  quoted(names[j]) + ", and in the data of the fit it was " +
                                  quoted(c.column_names[j]));
    }
    const std::vector<std::int64_t> complete = data.complete_rows({c.name});
    const auto finite = finite_rows(data, c.name);
    for (const std::int64_t row : rows) {
      const bool missing = !std::ranges::binary_search(complete, row);
      if (missing || !finite(static_cast<std::size_t>(row)))
        throw model_error(missing ? model_error_code::missing_value : model_error_code::invalid_number,
                          {.column = c.name, .row = row + 1},
                          "column " + quoted(c.name) + (missing ? " has a missing value" : " is infinite") + " in row " +
                              std::to_string(row + 1));
    }
  }
}

}  // namespace laplace::model::detail_lowering
