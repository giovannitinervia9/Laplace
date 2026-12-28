// The data of a model by name (laplace::model::data_table): numeric columns, factors, dense and sparse matrices, and
// auxiliary matrices that do not have one row per observation.
//
// Host code on the standard library only. Row and column indices that functions take or return count from zero; row
// and column numbers in the messages of errors, and model_error_place::row, count from one. Strides are in bytes.
#pragma once

#include <laplace/model/model_error.hpp>

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace laplace::model {

/**
 * \ingroup model_data_table
 * \brief The type of the numbers of an array.
 */
enum class element_type {
  float64,  ///< `double`
  float32,  ///< `float`
  int32,    ///< Signed integer of 32 bits.
  int64     ///< Signed integer of 64 bits.
};

/**
 * \ingroup model_data_table
 * \brief The C++ types an array may hold: `float`, `double` and the signed integers of 4 or 8 bytes.
 */
template <class T>
concept table_element = std::same_as<T, float> || std::same_as<T, double> || std::same_as<T, int> ||
                        ((std::same_as<T, long> || std::same_as<T, long long>) && (sizeof(T) == 4 || sizeof(T) == 8));

/**
 * \ingroup model_data_table
 * \brief The element_type of a C++ type, by its size (`long` has 4 bytes on Windows and 8 on Linux).
 */
template <table_element T>
constexpr element_type element_type_of() {
  if constexpr (std::is_floating_point_v<T>)
    return sizeof(T) == 8 ? element_type::float64 : element_type::float32;
  else
    return sizeof(T) == 8 ? element_type::int64 : element_type::int32;
}

/**
 * \ingroup model_data_table
 * \brief An array described by address, type, length and stride, with the owner of its memory if it has one.
 *
 * An array without an owner is a view: the memory belongs to the user and must stay valid until it is last read. The
 * memory need not be aligned.
 */
struct numeric_array {
  const void* data = nullptr;                  ///< Address of element 0.
  element_type type = element_type::float64;   ///< Type of the elements.
  std::int64_t length = 0;                     ///< Number of elements.
  std::ptrdiff_t stride = 0;                   ///< Bytes from one element to the next; negative or zero are allowed.
  std::shared_ptr<const void> owner;           ///< Owner of the memory; null for a view.

  /// An array of no elements.
  numeric_array() = default;

  /// A view of any memory, with the stride in bytes.
  numeric_array(const void* address, element_type element, std::int64_t n, std::ptrdiff_t byte_stride)
      : data(address), type(element), length(n), stride(byte_stride) {}

  /// A view of a vector, which is not copied.
  template <table_element T>
  numeric_array(const std::vector<T>& values)
      : numeric_array(values.data(), static_cast<std::int64_t>(values.size())) {}

  /// Takes over a vector that is moved in or temporary, and owns it.
  template <table_element T>
  numeric_array(std::vector<T>&& values) {
    const auto kept = std::make_shared<const std::vector<T>>(std::move(values));
    *this = numeric_array(*kept);
    owner = kept;
  }

  /// Refused: a view of a constant temporary would outlive it.
  template <table_element T>
  numeric_array(const std::vector<T>&&) = delete;

  /// A view of `n` elements from `values` on, `step` elements apart; a negative step reads backwards.
  template <table_element T>
  numeric_array(const T* values, std::int64_t n, std::int64_t step = 1)
      : numeric_array(values, element_type_of<T>(), n, static_cast<std::ptrdiff_t>(step) * std::ptrdiff_t{sizeof(T)}) {}
};

/**
 * \ingroup model_data_table
 * \brief How the entries of a dense matrix follow each other in memory.
 */
enum class matrix_order {
  row_major,    ///< Row after row.
  column_major  ///< Column after column.
};

/**
 * \ingroup model_data_table
 * \brief A dense matrix: entry (i, j) is `i * row_stride + j * column_stride` bytes after `data`.
 */
struct dense_matrix {
  const void* data = nullptr;                 ///< Address of entry (0, 0).
  element_type type = element_type::float64;  ///< Type of the entries.
  std::int64_t rows = 0;                      ///< Number of rows.
  std::int64_t columns = 0;                   ///< Number of columns.
  std::ptrdiff_t row_stride = 0;              ///< Bytes from one row to the next.
  std::ptrdiff_t column_stride = 0;           ///< Bytes from one column to the next.
  std::shared_ptr<const void> owner;          ///< Owner of the memory; null for a view.

  /// A matrix without rows and columns.
  dense_matrix() = default;

  /// A view of any memory, with both strides in bytes.
  dense_matrix(const void* address, element_type element, std::int64_t n_rows, std::int64_t n_columns,
               std::ptrdiff_t bytes_between_rows, std::ptrdiff_t bytes_between_columns)
      : data(address),
        type(element),
        rows(n_rows),
        columns(n_columns),
        row_stride(bytes_between_rows),
        column_stride(bytes_between_columns) {}

  /// A matrix over an array of its entries, whose owner it shares.
  /// \throws model_error If the array does not hold `n_rows * n_columns` numbers.
  dense_matrix(const numeric_array& values, std::int64_t n_rows, std::int64_t n_columns, matrix_order order);
};

/**
 * \ingroup model_data_table
 * \brief The direction along which a sparse matrix is compressed.
 */
enum class sparse_format {
  compressed_rows,    ///< The entries of a row are contiguous.
  compressed_columns  ///< The entries of a column are contiguous.
};

/**
 * \ingroup model_data_table
 * \brief A sparse matrix in compressed form.
 *
 * With compressed rows, the entries of row m are at the positions `offsets[m]` to `offsets[m + 1] - 1` of `indices`,
 * which holds their columns counted from zero, and of `values`. With compressed columns the roles of rows and columns
 * are exchanged. The entries need not be sorted, and entries at the same position add up.
 */
struct sparse_matrix {
  sparse_format format = sparse_format::compressed_rows;  ///< What is compressed.
  std::int64_t rows = 0;                                  ///< Number of rows.
  std::int64_t columns = 0;                               ///< Number of columns.
  numeric_array offsets;                                  ///< Integers: one more than the rows (or the columns).
  numeric_array indices;                                  ///< Integers: column (or row) of each stored entry.
  numeric_array values;                                   ///< The stored entries.
};

/**
 * \ingroup model_data_table
 * \brief The stored entries of a sparse matrix by rows, in memory of its own.
 */
struct sparse_rows {
  std::int64_t rows = 0;              ///< Number of rows.
  std::int64_t columns = 0;           ///< Number of columns.
  std::vector<std::int64_t> offsets;  ///< Row i has the entries `offsets[i]` to `offsets[i + 1] - 1`.
  std::vector<std::int64_t> indices;  ///< Column of each entry, from zero.
  std::vector<double> values;         ///< The entries.
};

/**
 * \ingroup model_data_table
 * \brief The kinds of column.
 */
enum class column_kind {
  numeric,       ///< One number per row.
  factor,        ///< One level per row, by integer code.
  dense_matrix,  ///< One row of a dense matrix per row.
  sparse_matrix  ///< One row of a sparse matrix per row.
};

namespace detail {

// One column or one auxiliary matrix.
struct table_entry {
  std::string name;
  column_kind kind = column_kind::numeric;
  numeric_array values;                              // the numbers of a column, the codes of a factor
  std::variant<dense_matrix, sparse_matrix> matrix;  // of the two matrix kinds
  std::vector<std::string> labels;                   // of a factor or of an auxiliary matrix; the names of the columns of a matrix
};

// The entries of one name space, in the order they were added.
struct table_entries {
  bool auxiliary = false;
  std::vector<table_entry> entries;
  std::map<std::string, std::size_t, std::less<>> index;
};

}  // namespace detail

/**
 * \ingroup model_data_table
 * \brief The data of a model: columns by name, all with the same number of rows, and auxiliary matrices by name.
 *
 * The table views the user's memory, or owns the vectors that are moved into it; a copy of the table shares both. Every
 * read copies into memory of the caller. The first column added fixes the number of rows. Auxiliary matrices take no
 * part in it, and their names are apart from those of the columns.
 *
 * Every refusal is a model_error that names the column. A function that adds and fails leaves the table as it was. The
 * codes of a factor and the structure of a sparse matrix are checked when they are added, not at each read.
 */
class data_table {
 public:
  /// Adds a numeric column. A NaN is a missing value; an integer column has none.
  void add_column(std::string name, numeric_array values);

  /// Adds a factor: integer codes from zero, with one label per level. A negative code is a missing value.
  void add_factor(std::string name, numeric_array codes, std::vector<std::string> labels);

  /// Adds a dense matrix with one row per row of the table. Column names are optional, one per column; a model then
  /// calls the coefficients by them.
  void add_matrix(std::string name, dense_matrix matrix, std::vector<std::string> column_names = {});

  /// Adds a dense matrix whose entries are contiguous rows or columns of an array. Column names are optional, one per
  /// column; a model then calls the coefficients by them.
  void add_matrix(std::string name, const numeric_array& values, std::int64_t rows, std::int64_t columns,
                  matrix_order order, std::vector<std::string> column_names = {});

  /// Adds a sparse matrix with one row per row of the table. Column names are optional, one per column; a model then
  /// calls the coefficients by them.
  void add_sparse_matrix(std::string name, sparse_matrix matrix, std::vector<std::string> column_names = {});

  /// Adds a dense matrix that is not made of rows of the table. With labels, one per row, it must be square.
  void add_auxiliary_matrix(std::string name, dense_matrix matrix, std::vector<std::string> labels = {});

  /// Adds a sparse matrix that is not made of rows of the table. With labels, one per row, it must be square.
  void add_auxiliary_matrix(std::string name, sparse_matrix matrix, std::vector<std::string> labels = {});

  /// Takes a column out of this table; a copy made before keeps it. A name that no column has changes nothing.
  void remove_column(std::string_view name);

  /// The number of rows; 0 for a table without columns.
  std::int64_t rows() const noexcept { return rows_; }
  /// The names of the columns, in the order they were added.
  std::vector<std::string> column_names() const;
  /// The names of the auxiliary matrices, in the order they were added.
  std::vector<std::string> auxiliary_names() const;
  /// Whether a column has the name.
  bool has_column(std::string_view name) const;
  /// Whether an auxiliary matrix has the name.
  bool has_auxiliary_matrix(std::string_view name) const;

  /// The kind of a column.
  column_kind kind(std::string_view name) const;
  /// The number of columns of a matrix; 1 for a numeric column and for a factor.
  std::int64_t width(std::string_view name) const;
  /// The labels of a factor; code c has the label c, from zero.
  const std::vector<std::string>& labels(std::string_view name) const;
  /// The names of the columns of a dense or sparse matrix; empty when it was given without names.
  const std::vector<std::string>& matrix_column_names(std::string_view name) const;

  /// Copies a numeric column into `out`, which holds rows() numbers.
  /// \throws model_error Also for a 64-bit integer that a double cannot hold exactly.
  void read_column(std::string_view name, std::span<double> out) const;

  /// Copies the codes of a factor into `out`, which holds rows() integers. Every missing code becomes -1.
  void read_codes(std::string_view name, std::span<std::int32_t> out) const;

  /// Copies a dense or sparse matrix into `out`, which holds rows() * width(name) numbers, in the given order.
  void read_matrix(std::string_view name, std::span<double> out, matrix_order order) const;

  /// Copies the stored entries of a sparse matrix by rows. Repeated entries stay apart. The entries of a row keep their
  /// stored order with compressed rows and come by increasing column with compressed columns.
  sparse_rows read_sparse_rows(std::string_view name) const;

  /// The number of rows of an auxiliary matrix.
  std::int64_t auxiliary_rows(std::string_view name) const;
  /// The number of columns of an auxiliary matrix.
  std::int64_t auxiliary_columns(std::string_view name) const;
  /// Whether an auxiliary matrix is stored as a sparse matrix.
  bool auxiliary_is_sparse(std::string_view name) const;
  /// The labels of the rows of an auxiliary matrix; empty when it was given without labels.
  const std::vector<std::string>& auxiliary_labels(std::string_view name) const;
  /// Copies an auxiliary matrix, as read_matrix() does for a column.
  void read_auxiliary_matrix(std::string_view name, std::span<double> out, matrix_order order) const;
  /// Copies the stored entries of a sparse auxiliary matrix, as read_sparse_rows() does for a column.
  sparse_rows read_auxiliary_sparse_rows(std::string_view name) const;

  /// For each of the given labels, the row (from zero) of the auxiliary matrix that carries it. The matrix may have
  /// other labels too.
  /// \throws model_error If no row has one of the labels.
  std::vector<std::int64_t> match_auxiliary_labels(std::string_view name, const std::vector<std::string>& labels) const;

  /// The rows, from zero and in increasing order, where none of the named columns has a missing value. The result is
  /// the map from a kept row to the row of the user. Without names it holds every row.
  std::vector<std::int64_t> complete_rows(const std::vector<std::string>& names) const;

  /// Checks that none of the named columns has a missing value.
  /// \throws model_error For the first of the names with a missing value, with its first row and their number.
  void require_complete(const std::vector<std::string>& names) const;

 private:
  void add_entry(detail::table_entry entry, std::int64_t entry_rows);
  const detail::table_entry& column(std::string_view name) const;

  std::int64_t rows_ = 0;
  detail::table_entries columns_{};
  detail::table_entries auxiliary_{.auxiliary = true, .entries = {}, .index = {}};
};

}  // namespace laplace::model
