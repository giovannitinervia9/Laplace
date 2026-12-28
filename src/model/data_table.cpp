// The data of a model by name: see include/laplace/model/data_table.hpp.
#include <laplace/model/data_table.hpp>

#include "name_list.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <unordered_map>
#include <unordered_set>

namespace laplace::model {

namespace {

using detail::table_entries;
using detail::table_entry;
using detail_names::listed_names;
using detail_names::quoted;

// ---- messages ------------------------------------------------------------------------------------------------------

std::string counted(std::int64_t n, const char* noun) {
  return std::to_string(n) + " " + noun + (n == 1 ? "" : "s");
}

const char* noun_of(bool auxiliary) { return auxiliary ? "auxiliary matrix" : "column"; }

[[noreturn]] void refuse(model_error_code code, std::string_view name, const std::string& sentence,
                         std::int64_t row = 0, std::string_view level = {}, std::string remedy = {}) {
  model_error_place place;
  place.column = name;
  place.level = level;
  place.row = row;
  throw model_error(code, std::move(place), sentence, std::move(remedy));
}

std::vector<std::string> names_of(const table_entries& list) {
  std::vector<std::string> names;
  for (const table_entry& e : list.entries) names.push_back(e.name);
  return names;
}

const table_entry& find_entry(const table_entries& list, std::string_view name, const char* remedy = "") {
  const auto at = list.index.find(name);
  if (at != list.index.end()) return list.entries[at->second];
  const std::string plural = list.auxiliary ? "auxiliary matrices" : "columns";
  refuse(model_error_code::unknown_name, name,
         std::string("the data have no ") + noun_of(list.auxiliary) + " " + quoted(name) + "; " +
             (list.entries.empty() ? "they have no " + plural
                                   : "their " + plural + " are " + listed_names(names_of(list), name)),
         0, {}, remedy);
}

const char* kind_text(column_kind kind) {
  switch (kind) {
    case column_kind::numeric: return "a numeric column";
    case column_kind::factor: return "a factor";
    case column_kind::dense_matrix: return "a dense matrix";
    case column_kind::sparse_matrix: break;
  }
  return "a sparse matrix";
}

void check_kind(const table_entry& e, bool auxiliary, bool fits, const char* needed) {
  if (!fits)
    refuse(model_error_code::wrong_kind, e.name,
           std::string(noun_of(auxiliary)) + " " + quoted(e.name) + " is " + kind_text(e.kind) + ", not " + needed);
}

// ---- memory --------------------------------------------------------------------------------------------------------

// The element `offset` bytes after `data`, which need not be aligned.
template <class T>
T load(const void* data, std::ptrdiff_t offset) {
  T value;
  std::memcpy(&value, static_cast<const unsigned char*>(data) + offset, sizeof(T));
  return value;
}

template <class F>
void with_type(element_type type, F&& f) {
  switch (type) {
    case element_type::float64: return f(std::type_identity<double>{});
    case element_type::float32: return f(std::type_identity<float>{});
    case element_type::int32: return f(std::type_identity<std::int32_t>{});
    case element_type::int64: return f(std::type_identity<std::int64_t>{});
  }
}

bool holds_integers(const numeric_array& a) { return a.type == element_type::int32 || a.type == element_type::int64; }

std::int64_t integer_at(const numeric_array& a, std::int64_t i) {
  const std::ptrdiff_t offset = static_cast<std::ptrdiff_t>(i) * a.stride;
  return a.type == element_type::int32 ? load<std::int32_t>(a.data, offset) : load<std::int64_t>(a.data, offset);
}

template <class T>
bool is_nan(T value) {
  if constexpr (std::is_floating_point_v<T>) return std::isnan(value);
  else return false;
}

template <class T>
bool exact_in_double(T value) {
  if constexpr (std::is_same_v<T, std::int64_t>) {
    const double d = static_cast<double>(value);
    return d < 9223372036854775808.0 && static_cast<std::int64_t>(d) == value;  // 2^63 is outside int64
  } else {
    return true;
  }
}

// f(i, value) for every element.
template <class F>
void for_each_element(const numeric_array& a, F&& f) {
  with_type(a.type, [&]<class T>(std::type_identity<T>) {
    for (std::int64_t i = 0; i < a.length; ++i) f(i, load<T>(a.data, static_cast<std::ptrdiff_t>(i) * a.stride));
  });
}

// f(row, column, value) for every entry, along the memory.
template <class F>
void for_each_entry(const dense_matrix& m, F&& f) {
  with_type(m.type, [&]<class T>(std::type_identity<T>) {
    const auto at = [&](std::int64_t i, std::int64_t j) {
      f(i, j, load<T>(m.data, static_cast<std::ptrdiff_t>(i) * m.row_stride +
                                  static_cast<std::ptrdiff_t>(j) * m.column_stride));
    };
    if (std::abs(m.row_stride) >= std::abs(m.column_stride)) {
      for (std::int64_t i = 0; i < m.rows; ++i)
        for (std::int64_t j = 0; j < m.columns; ++j) at(i, j);
    } else {
      for (std::int64_t j = 0; j < m.columns; ++j)
        for (std::int64_t i = 0; i < m.rows; ++i) at(i, j);
    }
  });
}

// f(row, column, value) for every stored entry, in the stored order.
template <class F>
void for_each_entry(const sparse_matrix& m, F&& f) {
  const bool by_rows = m.format == sparse_format::compressed_rows;
  with_type(m.values.type, [&]<class T>(std::type_identity<T>) {
    const std::int64_t major = by_rows ? m.rows : m.columns;
    for (std::int64_t k = 0; k < major; ++k) {
      const std::int64_t end = integer_at(m.offsets, k + 1);
      for (std::int64_t p = integer_at(m.offsets, k); p < end; ++p) {
        const std::int64_t minor = integer_at(m.indices, p);
        f(by_rows ? k : minor, by_rows ? minor : k,
          load<T>(m.values.data, static_cast<std::ptrdiff_t>(p) * m.values.stride));
      }
    }
  });
}

// ---- checks of what is added ---------------------------------------------------------------------------------------

// Whether rows * columns == count, without the product.
bool fits_shape(std::int64_t rows, std::int64_t columns, std::int64_t count) {
  if (rows < 0 || columns < 0) return false;
  if (rows == 0 || columns == 0) return count == 0;
  return count % columns == 0 && count / columns == rows;
}

std::string shape_text(std::int64_t rows, std::int64_t columns) {
  return counted(rows, "row") + " and " + counted(columns, "column");
}

std::string wrong_count_text(std::int64_t rows, std::int64_t columns, std::int64_t count) {
  return " is declared with " + shape_text(rows, columns) + " and its values are " + counted(count, "number");
}

void check_name(const table_entries& list, const std::string& name) {
  const std::string article = list.auxiliary ? "an " : "a ";
  const std::string noun = noun_of(list.auxiliary);
  if (name.empty())
    refuse(model_error_code::empty_name, name, article + noun + " needs a name: the name given is empty");
  if (list.index.contains(name))
    refuse(model_error_code::duplicate_name, name, "the data already have " + article + noun + " " + quoted(name));
}

void check_memory(const std::string& subject, const std::string& name, const void* data, bool empty) {
  if (data == nullptr && !empty)
    refuse(model_error_code::invalid_shape, name, subject + " has no memory: its address is null");
}

void check_array(const std::string& subject, const std::string& name, const numeric_array& a) {
  if (a.length < 0)
    refuse(model_error_code::invalid_shape, name, subject + " has an invalid length: " + std::to_string(a.length));
  check_memory(subject, name, a.data, a.length == 0);
}

void check_shape(const std::string& subject, const std::string& name, std::int64_t rows, std::int64_t columns) {
  if (rows < 0 || columns < 1)
    refuse(model_error_code::invalid_shape, name, subject + " has an invalid shape: " + shape_text(rows, columns));
}

void check_matrix(const std::string& subject, const std::string& name, const dense_matrix& m) {
  check_shape(subject, name, m.rows, m.columns);
  check_memory(subject, name, m.data, m.rows == 0);
}

void check_matrix(const std::string& subject, const std::string& name, const sparse_matrix& m) {
  check_shape(subject, name, m.rows, m.columns);
  if (!holds_integers(m.offsets) || !holds_integers(m.indices))
    refuse(model_error_code::wrong_element_type, name,
           "the offsets and the indices of sparse matrix " + quoted(name) + " must be 32 or 64 bit integers");
  for (const numeric_array* a : {&m.offsets, &m.indices, &m.values}) check_array(subject, name, *a);

  const auto invalid = [&](const std::string& reason) {
    refuse(model_error_code::invalid_sparse_structure, name,
           "sparse matrix " + quoted(name) + " is not valid: " + reason);
  };
  const bool by_rows = m.format == sparse_format::compressed_rows;
  const std::int64_t major = by_rows ? m.rows : m.columns;
  const std::int64_t minor = by_rows ? m.columns : m.rows;
  if (m.offsets.length - 1 != major)
    invalid("it has " + counted(m.offsets.length, "offset") + " and needs one more than its " +
            counted(major, by_rows ? "row" : "column"));
  if (m.indices.length != m.values.length)
    invalid("it has " + std::to_string(m.indices.length) + (m.indices.length == 1 ? " index" : " indices") + " and " +
            counted(m.values.length, "value"));
  if (integer_at(m.offsets, 0) != 0)
    invalid("its first offset is " + std::to_string(integer_at(m.offsets, 0)) + " and must be 0");
  for (std::int64_t k = 1; k <= major; ++k)
    if (integer_at(m.offsets, k) < integer_at(m.offsets, k - 1))
      invalid("offset " + std::to_string(k + 1) + " is smaller than the one before it");
  if (integer_at(m.offsets, major) != m.values.length)
    invalid("its last offset is " + std::to_string(integer_at(m.offsets, major)) + " and it has " +
            counted(m.values.length, "value"));
  for (std::int64_t p = 0; p < m.indices.length; ++p) {
    const std::int64_t index = integer_at(m.indices, p);
    if (index < 0 || index >= minor)
      invalid("entry " + std::to_string(p + 1) + " has the index " + std::to_string(index) + " and the matrix has " +
              counted(minor, by_rows ? "column" : "row"));
  }
}

void check_labels(const std::string& subject, const std::string& name, const std::vector<std::string>& labels) {
  std::unordered_set<std::string_view> seen;
  for (const std::string& label : labels)
    if (!seen.insert(label).second)
      refuse(model_error_code::duplicate_label, name, subject + " has the label " + quoted(label) + " twice", 0, label);
}

void check_column_names(const std::string& name, std::int64_t columns, const std::vector<std::string>& names) {
  if (names.empty()) return;
  const std::string subject = "matrix " + quoted(name);
  if (std::ssize(names) != columns)
    refuse(model_error_code::length_mismatch, name,
           subject + " has " + counted(columns, "column") + " and " + counted(std::ssize(names), "column name"));
  for (std::size_t k = 0; k < names.size(); ++k)
    if (names[k].empty())
      refuse(model_error_code::empty_name, name,
             subject + ": the name of its column " + std::to_string(k + 1) + " is empty");
  std::unordered_set<std::string_view> seen;
  for (const std::string& column : names)
    if (!seen.insert(column).second)
      refuse(model_error_code::duplicate_name, name, subject + " has two columns named " + quoted(column));
}

void insert_entry(table_entries& list, table_entry entry) {
  list.entries.push_back(std::move(entry));
  list.index.emplace(list.entries.back().name, list.entries.size() - 1);
}

template <class Matrix>
void add_auxiliary(table_entries& list, std::string name, Matrix matrix, std::vector<std::string> labels) {
  check_name(list, name);
  const std::string subject = "auxiliary matrix " + quoted(name);
  check_matrix(subject, name, matrix);
  if (!labels.empty()) {
    if (matrix.rows != matrix.columns)
      refuse(model_error_code::invalid_shape, name,
             subject + " has labels, so it must be square: it has " + shape_text(matrix.rows, matrix.columns));
    if (std::ssize(labels) != matrix.rows)
      refuse(model_error_code::length_mismatch, name,
             subject + " has " + counted(matrix.rows, "row") + " and " + counted(std::ssize(labels), "label"));
    check_labels(subject, name, labels);
  }
  table_entry entry;
  entry.name = std::move(name);
  entry.kind = std::is_same_v<Matrix, dense_matrix> ? column_kind::dense_matrix : column_kind::sparse_matrix;
  entry.matrix = std::move(matrix);
  entry.labels = std::move(labels);
  insert_entry(list, std::move(entry));
}

// ---- reads ---------------------------------------------------------------------------------------------------------

void check_output(const std::string& subject, const std::string& name, std::int64_t rows, std::int64_t columns,
                  std::size_t size) {
  if (!fits_shape(rows, columns, static_cast<std::int64_t>(size)))
    refuse(model_error_code::length_mismatch, name,
           subject + " holds " + counted(rows * columns, "number") + " and the memory given holds " +
               std::to_string(size));
}

// The value as a double; `matrix_column` is negative for a numeric column.
template <class T>
double as_double(T value, const std::string& subject, const std::string& name, std::int64_t row,
                 std::int64_t matrix_column = -1) {
  if (!exact_in_double(value))
    refuse(model_error_code::inexact_integer, name,
           subject + " has the integer " + std::to_string(value) + " at row " + std::to_string(row + 1) +
               (matrix_column < 0 ? "" : ", matrix column " + std::to_string(matrix_column + 1)) +
               ", which a double cannot hold exactly",
           row + 1);
  return static_cast<double>(value);
}

std::pair<std::int64_t, std::int64_t> shape_of(const table_entry& e) {
  return std::visit([](const auto& m) { return std::pair(m.rows, m.columns); }, e.matrix);
}

bool is_matrix(const table_entry& e) {
  return e.kind == column_kind::dense_matrix || e.kind == column_kind::sparse_matrix;
}

void read_matrix_entry(const table_entry& e, bool auxiliary, std::span<double> out, matrix_order order) {
  check_kind(e, auxiliary, is_matrix(e), "a dense or sparse matrix");
  const std::string subject = std::string(noun_of(auxiliary)) + " " + quoted(e.name);
  const auto [rows, columns] = shape_of(e);
  check_output(subject, e.name, rows, columns, out.size());
  const std::int64_t row_step = order == matrix_order::row_major ? columns : 1;
  const std::int64_t column_step = order == matrix_order::row_major ? 1 : rows;
  const auto place = [&](std::int64_t i, std::int64_t j) -> double& {
    return out[static_cast<std::size_t>(i * row_step + j * column_step)];
  };
  if (const auto* dense = std::get_if<dense_matrix>(&e.matrix)) {
    for_each_entry(*dense, [&](std::int64_t i, std::int64_t j, auto v) {
      place(i, j) = as_double(v, subject, e.name, i, j);
    });
  } else {
    std::fill(out.begin(), out.end(), 0.0);
    for_each_entry(std::get<sparse_matrix>(e.matrix), [&](std::int64_t i, std::int64_t j, auto v) {
      place(i, j) += as_double(v, subject, e.name, i, j);
    });
  }
}

sparse_rows read_sparse_entry(const table_entry& e, bool auxiliary) {
  check_kind(e, auxiliary, e.kind == column_kind::sparse_matrix, "a sparse matrix");
  const std::string subject = std::string(noun_of(auxiliary)) + " " + quoted(e.name);
  const auto& m = std::get<sparse_matrix>(e.matrix);
  sparse_rows out;
  out.rows = m.rows;
  out.columns = m.columns;
  out.offsets.assign(static_cast<std::size_t>(m.rows) + 1, 0);
  out.indices.resize(static_cast<std::size_t>(m.values.length));
  out.values.resize(static_cast<std::size_t>(m.values.length));
  for_each_entry(m, [&](std::int64_t i, std::int64_t, auto) { ++out.offsets[static_cast<std::size_t>(i) + 1]; });
  std::partial_sum(out.offsets.begin(), out.offsets.end(), out.offsets.begin());
  std::vector<std::int64_t> next(out.offsets.begin(), out.offsets.end() - 1);
  for_each_entry(m, [&](std::int64_t i, std::int64_t j, auto v) {
    const auto p = static_cast<std::size_t>(next[static_cast<std::size_t>(i)]++);
    out.indices[p] = j;
    out.values[p] = as_double(v, subject, e.name, i, j);
  });
  return out;
}

// f(row, matrix column) for every missing value; the matrix column is 0 for a numeric column and for a factor.
template <class F>
void for_each_missing(const table_entry& e, F&& f) {
  switch (e.kind) {
    case column_kind::numeric:
      if (!holds_integers(e.values))
        for_each_element(e.values, [&](std::int64_t i, auto v) {
          if (is_nan(v)) f(i, std::int64_t{0});
        });
      return;
    case column_kind::factor:
      for (std::int64_t i = 0; i < e.values.length; ++i)
        if (integer_at(e.values, i) < 0) f(i, std::int64_t{0});
      return;
    case column_kind::dense_matrix:
    case column_kind::sparse_matrix:
      std::visit(
          [&](const auto& m) {
            for_each_entry(m, [&](std::int64_t i, std::int64_t j, auto v) {
              if (is_nan(v)) f(i, j);
            });
          },
          e.matrix);
  }
}

}  // namespace

dense_matrix::dense_matrix(const numeric_array& values, std::int64_t n_rows, std::int64_t n_columns,
                           matrix_order order)
    : data(values.data), type(values.type), rows(n_rows), columns(n_columns), owner(values.owner) {
  if (!fits_shape(n_rows, n_columns, values.length))
    refuse(model_error_code::invalid_shape, {},
           "a dense matrix" + wrong_count_text(n_rows, n_columns, values.length));
  const bool by_rows = order == matrix_order::row_major;
  row_stride = by_rows ? static_cast<std::ptrdiff_t>(n_columns) * values.stride : values.stride;
  column_stride = by_rows ? values.stride : static_cast<std::ptrdiff_t>(n_rows) * values.stride;
}

// ---- adding --------------------------------------------------------------------------------------------------------

void data_table::add_entry(table_entry entry, std::int64_t entry_rows) {
  if (!columns_.entries.empty() && entry_rows != rows_)
    refuse(model_error_code::length_mismatch, entry.name,
           quoted(entry.name) + " has " + counted(entry_rows, "row") + " and " + quoted(columns_.entries.front().name) +
               " has " + std::to_string(rows_));
  insert_entry(columns_, std::move(entry));
  rows_ = entry_rows;
}

void data_table::remove_column(std::string_view name) {
  const auto at = columns_.index.find(name);
  if (at == columns_.index.end()) return;
  columns_.entries.erase(columns_.entries.begin() + static_cast<std::ptrdiff_t>(at->second));
  columns_.index.clear();
  for (std::size_t i = 0; i < columns_.entries.size(); ++i) columns_.index.emplace(columns_.entries[i].name, i);
  if (columns_.entries.empty()) rows_ = 0;
}

void data_table::add_column(std::string name, numeric_array values) {
  check_name(columns_, name);
  check_array("column " + quoted(name), name, values);
  table_entry entry;
  entry.name = std::move(name);
  entry.values = std::move(values);
  const std::int64_t n = entry.values.length;
  add_entry(std::move(entry), n);
}

void data_table::add_factor(std::string name, numeric_array codes, std::vector<std::string> labels) {
  check_name(columns_, name);
  check_array("column " + quoted(name), name, codes);
  const std::string subject = "factor " + quoted(name);
  if (!holds_integers(codes))
    refuse(model_error_code::wrong_element_type, name,
           "the codes of " + subject + " must be 32 or 64 bit integers");
  check_labels(subject, name, labels);
  const std::int64_t n_labels = std::ssize(labels);
  for (std::int64_t i = 0; i < codes.length; ++i) {
    const std::int64_t code = integer_at(codes, i);
    if (code < n_labels) continue;
    std::string known = ", and its " + std::to_string(n_labels) + " labels have codes 0 to " +
                        std::to_string(n_labels - 1);
    if (n_labels == 0) known = ", and it has no labels";
    if (n_labels == 1) known = ", and its only label has code 0";
    refuse(model_error_code::invalid_code, name,
           subject + " has the code " + std::to_string(code) + " at row " + std::to_string(i + 1) + known, i + 1);
  }
  table_entry entry;
  entry.name = std::move(name);
  entry.kind = column_kind::factor;
  entry.values = std::move(codes);
  entry.labels = std::move(labels);
  const std::int64_t n = entry.values.length;
  add_entry(std::move(entry), n);
}

void data_table::add_matrix(std::string name, dense_matrix matrix, std::vector<std::string> column_names) {
  check_name(columns_, name);
  check_matrix("column " + quoted(name), name, matrix);
  check_column_names(name, matrix.columns, column_names);
  const std::int64_t n = matrix.rows;
  table_entry entry;
  entry.name = std::move(name);
  entry.kind = column_kind::dense_matrix;
  entry.matrix = std::move(matrix);
  entry.labels = std::move(column_names);
  add_entry(std::move(entry), n);
}

void data_table::add_matrix(std::string name, const numeric_array& values, std::int64_t rows, std::int64_t columns,
                            matrix_order order, std::vector<std::string> column_names) {
  check_name(columns_, name);
  const std::string subject = "column " + quoted(name);
  check_shape(subject, name, rows, columns);
  check_array(subject, name, values);
  if (!fits_shape(rows, columns, values.length))
    refuse(model_error_code::invalid_shape, name, subject + wrong_count_text(rows, columns, values.length));
  add_matrix(std::move(name), dense_matrix(values, rows, columns, order), std::move(column_names));
}

void data_table::add_sparse_matrix(std::string name, sparse_matrix matrix, std::vector<std::string> column_names) {
  check_name(columns_, name);
  check_matrix("column " + quoted(name), name, matrix);
  check_column_names(name, matrix.columns, column_names);
  const std::int64_t n = matrix.rows;
  table_entry entry;
  entry.name = std::move(name);
  entry.kind = column_kind::sparse_matrix;
  entry.matrix = std::move(matrix);
  entry.labels = std::move(column_names);
  add_entry(std::move(entry), n);
}

void data_table::add_auxiliary_matrix(std::string name, dense_matrix matrix, std::vector<std::string> labels) {
  add_auxiliary(auxiliary_, std::move(name), std::move(matrix), std::move(labels));
}

void data_table::add_auxiliary_matrix(std::string name, sparse_matrix matrix, std::vector<std::string> labels) {
  add_auxiliary(auxiliary_, std::move(name), std::move(matrix), std::move(labels));
}

// ---- lookup --------------------------------------------------------------------------------------------------------

const table_entry& data_table::column(std::string_view name) const {
  return find_entry(columns_, name,
                    has_auxiliary_matrix(name)
                        ? "An auxiliary matrix has this name; auxiliary matrices are not columns."
                        : "");
}

std::vector<std::string> data_table::column_names() const { return names_of(columns_); }

std::vector<std::string> data_table::auxiliary_names() const { return names_of(auxiliary_); }

bool data_table::has_column(std::string_view name) const { return columns_.index.contains(name); }

bool data_table::has_auxiliary_matrix(std::string_view name) const { return auxiliary_.index.contains(name); }

column_kind data_table::kind(std::string_view name) const { return column(name).kind; }

std::int64_t data_table::width(std::string_view name) const {
  const table_entry& e = column(name);
  return is_matrix(e) ? shape_of(e).second : 1;
}

const std::vector<std::string>& data_table::labels(std::string_view name) const {
  const table_entry& e = column(name);
  check_kind(e, false, e.kind == column_kind::factor, "a factor");
  return e.labels;
}

const std::vector<std::string>& data_table::matrix_column_names(std::string_view name) const {
  const table_entry& e = column(name);
  check_kind(e, false, is_matrix(e), "a dense or sparse matrix");
  return e.labels;
}

// ---- reading -------------------------------------------------------------------------------------------------------

void data_table::read_column(std::string_view name, std::span<double> out) const {
  const table_entry& e = column(name);
  check_kind(e, false, e.kind == column_kind::numeric, "a numeric column");
  const std::string subject = "column " + quoted(name);
  check_output(subject, e.name, rows_, 1, out.size());
  for_each_element(e.values, [&](std::int64_t i, auto v) {
    out[static_cast<std::size_t>(i)] = as_double(v, subject, e.name, i);
  });
}

void data_table::read_codes(std::string_view name, std::span<std::int32_t> out) const {
  const table_entry& e = column(name);
  check_kind(e, false, e.kind == column_kind::factor, "a factor");
  check_output("column " + quoted(name), e.name, rows_, 1, out.size());
  for (std::int64_t i = 0; i < rows_; ++i)
    out[static_cast<std::size_t>(i)] =
        static_cast<std::int32_t>(std::max(integer_at(e.values, i), std::int64_t{-1}));
}

void data_table::read_matrix(std::string_view name, std::span<double> out, matrix_order order) const {
  read_matrix_entry(column(name), false, out, order);
}

sparse_rows data_table::read_sparse_rows(std::string_view name) const { return read_sparse_entry(column(name), false); }

// ---- auxiliary matrices --------------------------------------------------------------------------------------------

std::int64_t data_table::auxiliary_rows(std::string_view name) const {
  return shape_of(find_entry(auxiliary_, name)).first;
}

std::int64_t data_table::auxiliary_columns(std::string_view name) const {
  return shape_of(find_entry(auxiliary_, name)).second;
}

bool data_table::auxiliary_is_sparse(std::string_view name) const {
  return find_entry(auxiliary_, name).kind == column_kind::sparse_matrix;
}

const std::vector<std::string>& data_table::auxiliary_labels(std::string_view name) const {
  return find_entry(auxiliary_, name).labels;
}

void data_table::read_auxiliary_matrix(std::string_view name, std::span<double> out, matrix_order order) const {
  read_matrix_entry(find_entry(auxiliary_, name), true, out, order);
}

sparse_rows data_table::read_auxiliary_sparse_rows(std::string_view name) const {
  return read_sparse_entry(find_entry(auxiliary_, name), true);
}

std::vector<std::int64_t> data_table::match_auxiliary_labels(std::string_view name,
                                                             const std::vector<std::string>& labels) const {
  const table_entry& e = find_entry(auxiliary_, name);
  const std::string subject = "auxiliary matrix " + quoted(name);
  if (e.labels.empty()) refuse(model_error_code::unknown_label, name, subject + " was given without labels");
  std::unordered_map<std::string_view, std::int64_t> row_of;
  for (std::size_t i = 0; i < e.labels.size(); ++i) row_of.emplace(e.labels[i], static_cast<std::int64_t>(i));
  std::vector<std::int64_t> matched;
  for (const std::string& label : labels) {
    const auto at = row_of.find(label);
    if (at == row_of.end())
      refuse(model_error_code::unknown_label, name,
             subject + " has no row with the label " + quoted(label) + "; its labels are " +
                 listed_names(e.labels, label),
             0, label);
    matched.push_back(at->second);
  }
  return matched;
}

// ---- missing values ------------------------------------------------------------------------------------------------

std::vector<std::int64_t> data_table::complete_rows(const std::vector<std::string>& names) const {
  std::vector<char> missing(static_cast<std::size_t>(rows_), 0);
  for (const std::string& name : names)
    for_each_missing(column(name), [&](std::int64_t i, std::int64_t) { missing[static_cast<std::size_t>(i)] = 1; });
  std::vector<std::int64_t> kept;
  for (std::int64_t i = 0; i < rows_; ++i)
    if (!missing[static_cast<std::size_t>(i)]) kept.push_back(i);
  return kept;
}

void data_table::require_complete(const std::vector<std::string>& names) const {
  constexpr std::int64_t none = std::numeric_limits<std::int64_t>::max();
  for (const std::string& name : names) {
    const table_entry& e = column(name);
    std::vector<std::int64_t> first(static_cast<std::size_t>(rows_), none);  // first missing matrix column of each row
    for_each_missing(e, [&](std::int64_t i, std::int64_t j) {
      auto& f = first[static_cast<std::size_t>(i)];
      f = std::min(f, j);
    });
    const auto at = std::find_if(first.begin(), first.end(), [](std::int64_t j) { return j != none; });
    if (at == first.end()) continue;
    const std::int64_t row = at - first.begin() + 1;
    const std::int64_t n_missing = rows_ - std::count(first.begin(), first.end(), none);
    refuse(model_error_code::missing_value, name,
           "column " + quoted(name) + " has a missing value at row " + std::to_string(row) +
               (is_matrix(e) ? ", matrix column " + std::to_string(*at + 1) : "") + " (" +
               counted(n_missing, "row") + " with missing values in this column)",
           row, {}, "Remove the rows with missing values or give a complete column.");
  }
}

}  // namespace laplace::model
