/* The data: every type, strides, factors from any first code, both sparse forms; a refusal leaves the data usable. */
#include "check.h"

#define N 4

static laplace_array array_of(const void* data, int element, int64_t length, int64_t stride) {
  laplace_array a;
  a.data = data, a.element = element, a.length = length, a.stride = stride;
  return a;
}

int main(void) {
  const double y[N] = {0.5, 1.5, 2.5, 3.5};
  const float f[N] = {1, 2, 3, 4};
  const int32_t i32[N] = {1, 2, 3, 4}, r_codes[N] = {1, 2, INT32_MIN, 3}, bad_codes[N] = {1, 2, 4, 3};
  const int32_t zero_codes[N] = {0, 1, -1, 2}, offsets[N + 1] = {0, 1, 2, 3, 4}, indices[N] = {0, 1, 0, 1};
  const int32_t by_column[3] = {0, 2, 4}, rows[N] = {0, 2, 1, 3}, bad_rows[N] = {0, 2, 1, 4};
  const int64_t i64[N] = {1, 2, 3, 4}, inexact[N] = {1, 2, 3, INT64_C(9007199254740993)};
  const int64_t wide_codes[N] = {10, 11, INT64_MIN, 12};
  const double x[N * N] = {1, 2, 3, 4, 5, 6, 7, 8};
  const char *const labels[3] = {"a", "b", "c"}, *const four[N] = {"a", "b", "c", "d"};
  unsigned char unaligned[N * 8 + 1];
  laplace_data* d = NULL;
  laplace_array v;
  laplace_matrix m, square;
  laplace_sparse s;
  laplace_error e;

  CHECK_CODE(laplace_data_create(&d), LAPLACE_OK);
  v = array_of(y, LAPLACE_FLOAT64, N, 8);
  CHECK_CODE(laplace_data_add_column(d, "y", &v), LAPLACE_OK);
  v = array_of(f, LAPLACE_FLOAT32, N, 4);
  CHECK_CODE(laplace_data_add_column(d, "f", &v), LAPLACE_OK);
  v = array_of(i32, LAPLACE_INT32, N, 4);
  CHECK_CODE(laplace_data_add_column(d, "i32", &v), LAPLACE_OK);
  v = array_of(i64, LAPLACE_INT64, N, 8);
  CHECK_CODE(laplace_data_add_column(d, "i64", &v), LAPLACE_OK);
  v = array_of(y + N - 1, LAPLACE_FLOAT64, N, -8);
  CHECK_CODE(laplace_data_add_column(d, "backwards", &v), LAPLACE_OK);
  v = array_of(y, LAPLACE_FLOAT64, N, 0);
  CHECK_CODE(laplace_data_add_column(d, "constant", &v), LAPLACE_OK);
  memcpy(unaligned + 1, y, sizeof y);
  v = array_of(unaligned + 1, LAPLACE_FLOAT64, N, 8);
  CHECK_CODE(laplace_data_add_column(d, "unaligned", &v), LAPLACE_OK);

  /* refusals */
  v = array_of(y, LAPLACE_FLOAT64, N - 1, 8);
  CHECK_CODE(laplace_data_add_column(d, "short", &v), LAPLACE_LENGTH_MISMATCH);
  v = array_of(y, 7, N, 8);
  CHECK_CODE(laplace_data_add_column(d, "type", &v), LAPLACE_INVALID_ARGUMENT);
  v = array_of(NULL, LAPLACE_FLOAT64, N, 8);
  CHECK_CODE(laplace_data_add_column(d, "null", &v), LAPLACE_INVALID_SHAPE);
  v = array_of(y, LAPLACE_FLOAT64, -1, 8);
  CHECK_CODE(laplace_data_add_column(d, "negative", &v), LAPLACE_INVALID_SHAPE);
  v = array_of(y, LAPLACE_FLOAT64, N, 8);
  CHECK_CODE(laplace_data_add_column(d, "", &v), LAPLACE_EMPTY_NAME);
  v = array_of(inexact, LAPLACE_INT64, N, 8);
  CHECK_CODE(laplace_data_add_column(d, "inexact", &v), LAPLACE_OK); /* refused when it is read */

  /* factors: from zero in place, from one with R's missing code, from ten in 64 bits */
  v = array_of(zero_codes, LAPLACE_INT32, N, 4);
  CHECK_CODE(laplace_data_add_factor(d, "g0", &v, 0, labels, 3), LAPLACE_OK);
  v = array_of(r_codes, LAPLACE_INT32, N, 4);
  CHECK_CODE(laplace_data_add_factor(d, "g1", &v, 1, labels, 3), LAPLACE_OK);
  v = array_of(wide_codes, LAPLACE_INT64, N, 8);
  CHECK_CODE(laplace_data_add_factor(d, "g10", &v, 10, labels, 3), LAPLACE_OK);
  v = array_of(bad_codes, LAPLACE_INT32, N, 4);
  CHECK_CODE(laplace_data_add_factor(d, "bad", &v, 1, labels, 3), LAPLACE_INVALID_CODE);
  CHECK_CODE(laplace_error_at(0, &e), LAPLACE_OK);
  CHECK(e.row == 3 && strcmp(e.column, "bad") == 0);
  CHECK_TEXT(e.text, "code 4"); /* the code of the caller, not the one counted from zero */
  v = array_of(wide_codes, LAPLACE_INT64, N, 8);
  CHECK_CODE(laplace_data_add_factor(d, "far", &v, INT64_MIN, labels, 3), LAPLACE_INVALID_CODE);
  v = array_of(y, LAPLACE_FLOAT64, N, 8);
  CHECK_CODE(laplace_data_add_factor(d, "real", &v, 1, labels, 3), LAPLACE_WRONG_ELEMENT_TYPE);
  v = array_of(NULL, LAPLACE_INT32, N, 4);
  CHECK_CODE(laplace_data_add_factor(d, "null", &v, 1, labels, 3), LAPLACE_INVALID_SHAPE);
  v = array_of(r_codes, LAPLACE_INT32, N, 4);
  CHECK_CODE(laplace_data_add_factor(d, "count", &v, 1, labels, -1), LAPLACE_INVALID_ARGUMENT);

  /* matrices */
  m.data = x, m.element = LAPLACE_FLOAT64, m.rows = N, m.columns = 2, m.row_stride = 8, m.column_stride = 8 * N;
  CHECK_CODE(laplace_data_add_matrix(d, "by_columns", &m, NULL, 0), LAPLACE_OK);
  CHECK_CODE(laplace_data_add_matrix(d, "named", &m, labels, 2), LAPLACE_OK);
  CHECK_CODE(laplace_data_add_matrix(d, "misnamed", &m, labels, 3), LAPLACE_LENGTH_MISMATCH);
  CHECK_CODE(laplace_data_add_matrix(d, "unnamed", &m, NULL, 2), LAPLACE_INVALID_ARGUMENT);
  CHECK_TEXT(laplace_last_error(), "`names` is null");
  m.row_stride = 16, m.column_stride = 8;
  square = m, square.columns = N, square.row_stride = 8 * N;
  CHECK_CODE(laplace_data_add_matrix(d, "by_rows", &m, NULL, 0), LAPLACE_OK);
  CHECK_CODE(laplace_data_add_auxiliary_matrix(d, "aux", &square, four, N), LAPLACE_OK);
  CHECK_CODE(laplace_data_add_auxiliary_matrix(d, "aux2", &m, NULL, 0), LAPLACE_OK);
  CHECK_CODE(laplace_data_add_auxiliary_matrix(d, "aux3", &m, labels, 3), LAPLACE_INVALID_SHAPE);
  m.element = -1;
  CHECK_CODE(laplace_data_add_matrix(d, "type", &m, NULL, 0), LAPLACE_INVALID_ARGUMENT);

  s.format = LAPLACE_COMPRESSED_ROWS, s.rows = N, s.columns = 2;
  s.offsets = array_of(offsets, LAPLACE_INT32, N + 1, 4);
  s.indices = array_of(indices, LAPLACE_INT32, N, 4);
  s.values = array_of(y, LAPLACE_FLOAT64, N, 8);
  CHECK_CODE(laplace_data_add_sparse_matrix(d, "csr", &s, NULL, 0), LAPLACE_OK);
  CHECK_CODE(laplace_data_add_auxiliary_sparse_matrix(d, "aux_csr", &s, NULL, 0), LAPLACE_OK);
  s.columns = N;
  CHECK_CODE(laplace_data_add_auxiliary_sparse_matrix(d, "aux_labels", &s, four, N), LAPLACE_OK);
  s.columns = 2;
  s.format = LAPLACE_COMPRESSED_COLUMNS;
  s.offsets = array_of(by_column, LAPLACE_INT32, 3, 4);
  s.indices = array_of(rows, LAPLACE_INT32, N, 4);
  CHECK_CODE(laplace_data_add_sparse_matrix(d, "csc", &s, NULL, 0), LAPLACE_OK);
  s.indices = array_of(bad_rows, LAPLACE_INT32, N, 4);
  CHECK_CODE(laplace_data_add_sparse_matrix(d, "outside", &s, NULL, 0), LAPLACE_INVALID_SPARSE_STRUCTURE);
  s.format = 2;
  CHECK_CODE(laplace_data_add_sparse_matrix(d, "format", &s, NULL, 0), LAPLACE_INVALID_ARGUMENT);

  /* the names of what was refused are free */
  v = array_of(y, LAPLACE_FLOAT64, N, 8);
  CHECK_CODE(laplace_data_add_column(d, "bad", &v), LAPLACE_OK);
  laplace_data_free(d);
  return TEST_RESULT;
}
