// The data of the C interface: a data_table of views.
#include "call_guard.hpp"
#include "handles.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

namespace {

namespace lm = laplace::model;
using laplace::c_interface::guarded;
using laplace::c_interface::refuse_argument;
using laplace::c_interface::required;

lm::element_type element(int e, const char* function) {
  switch (e) {
    case LAPLACE_FLOAT64: return lm::element_type::float64;
    case LAPLACE_FLOAT32: return lm::element_type::float32;
    case LAPLACE_INT32: return lm::element_type::int32;
    case LAPLACE_INT64: return lm::element_type::int64;
  }
  refuse_argument(function, "`element` is " + std::to_string(e) + ", which is no type of number");
}

lm::numeric_array view(const laplace_array& a, const char* function) {
  return {a.data, element(a.element, function), a.length, std::ptrdiff_t(a.stride)};
}

lm::dense_matrix view(const laplace_matrix& m, const char* function) {
  return {m.data, element(m.element, function), m.rows, m.columns, std::ptrdiff_t(m.row_stride),
          std::ptrdiff_t(m.column_stride)};
}

lm::sparse_matrix view(const laplace_sparse& m, const char* function) {
  if (m.format != LAPLACE_COMPRESSED_ROWS && m.format != LAPLACE_COMPRESSED_COLUMNS)
    refuse_argument(function, "`format` is " + std::to_string(m.format) + ", which is no sparse format");
  lm::sparse_matrix s;
  s.format = m.format == LAPLACE_COMPRESSED_ROWS ? lm::sparse_format::compressed_rows : lm::sparse_format::compressed_columns;
  s.rows = m.rows;
  s.columns = m.columns;
  s.offsets = view(m.offsets, function);
  s.indices = view(m.indices, function);
  s.values = view(m.values, function);
  return s;
}

// `what`: label or name
std::vector<std::string> texts(const char* const* labels, std::int64_t count, const char* function,
                               const std::string& what = "label") {
  if (count < 0) refuse_argument(function, "`" + what + "_count` is negative");
  if (count > 0) required(labels, function, (what + "s").c_str());
  std::vector<std::string> out;
  for (std::int64_t i = 0; i < count; ++i) {
    if (!labels[i]) refuse_argument(function, what + " " + std::to_string(i + 1) + " is null");
    out.emplace_back(labels[i]);
  }
  return out;
}

// The codes counted from zero, in memory of their own; a missing one becomes -1.
lm::numeric_array from_zero(const std::string& name, const lm::numeric_array& codes, std::int64_t first, std::int64_t labels) {
  std::vector<std::int32_t> out(std::size_t(codes.length));
  const char* at = static_cast<const char*>(codes.data);
  for (std::int64_t i = 0; i < codes.length; ++i, at += codes.stride) {
    std::int64_t code;
    if (codes.type == lm::element_type::int64) {
      std::memcpy(&code, at, sizeof code);
    } else {
      std::int32_t c;
      std::memcpy(&c, at, sizeof c);
      code = c;
    }
    // unsigned: the difference of two 64-bit integers may not fit in one
    const std::uint64_t from = std::uint64_t(code) - std::uint64_t(first);
    if (code >= first && from >= std::uint64_t(labels))
      throw lm::model_error(lm::model_error_code::invalid_code, {.column = name, .row = i + 1},
                            "the factor `" + name + "` has the code " + std::to_string(code) + " at row " +
                                std::to_string(i + 1) + ", and its " + std::to_string(labels) +
                                " labels have codes from " + std::to_string(first));
    out[std::size_t(i)] = code < first ? -1 : std::int32_t(from);
  }
  return out;
}

}  // namespace

int laplace_data_create(laplace_data** out) {
  if (out) *out = nullptr;
  return guarded([&] { required(out, "laplace_data_create", "out") = new laplace_data; });
}

int laplace_data_add_column(laplace_data* data, const char* name, const laplace_array* values) {
  static constexpr const char* f = "laplace_data_add_column";
  return guarded([&] {
    required(data, f, "data").table.add_column(&required(name, f, "name"), view(required(values, f, "values"), f));
  });
}

int laplace_data_add_factor(laplace_data* data, const char* name, const laplace_array* codes, int64_t first_code,
                            const char* const* labels, int64_t label_count) {
  static constexpr const char* f = "laplace_data_add_factor";
  return guarded([&] {
    lm::data_table& table = required(data, f, "data").table;
    const std::string column = &required(name, f, "name");
    lm::numeric_array v = view(required(codes, f, "codes"), f);
    std::vector<std::string> names = texts(labels, label_count, f);
    // what is not an array of integers goes to the table as it is, which refuses it
    const bool integers = v.type == lm::element_type::int32 || v.type == lm::element_type::int64;
    if (first_code != 0 && integers && v.data && v.length > 0) v = from_zero(column, v, first_code, label_count);
    table.add_factor(column, std::move(v), std::move(names));
  });
}

int laplace_data_add_matrix(laplace_data* data, const char* name, const laplace_matrix* values, const char* const* names,
                            int64_t name_count) {
  static constexpr const char* f = "laplace_data_add_matrix";
  return guarded([&] {
    required(data, f, "data").table.add_matrix(&required(name, f, "name"), view(required(values, f, "values"), f),
                                              texts(names, name_count, f, "name"));
  });
}

int laplace_data_add_sparse_matrix(laplace_data* data, const char* name, const laplace_sparse* values,
                                   const char* const* names, int64_t name_count) {
  static constexpr const char* f = "laplace_data_add_sparse_matrix";
  return guarded([&] {
    required(data, f, "data").table.add_sparse_matrix(&required(name, f, "name"), view(required(values, f, "values"), f),
                                                     texts(names, name_count, f, "name"));
  });
}

int laplace_data_add_auxiliary_matrix(laplace_data* data, const char* name, const laplace_matrix* values,
                                      const char* const* labels, int64_t label_count) {
  static constexpr const char* f = "laplace_data_add_auxiliary_matrix";
  return guarded([&] {
    required(data, f, "data").table.add_auxiliary_matrix(&required(name, f, "name"), view(required(values, f, "values"), f),
                                                         texts(labels, label_count, f));
  });
}

int laplace_data_add_auxiliary_sparse_matrix(laplace_data* data, const char* name, const laplace_sparse* values,
                                             const char* const* labels, int64_t label_count) {
  static constexpr const char* f = "laplace_data_add_auxiliary_sparse_matrix";
  return guarded([&] {
    required(data, f, "data").table.add_auxiliary_matrix(&required(name, f, "name"), view(required(values, f, "values"), f),
                                                         texts(labels, label_count, f));
  });
}

void laplace_data_free(laplace_data* data) { delete data; }
