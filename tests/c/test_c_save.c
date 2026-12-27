/* A fitted model as bytes and as a file: the same bytes and the same answers when it comes back, and what is refused. */
#include "models.h"

#include <stdlib.h>

#define COEFFICIENTS "{\"format\": 1, \"ask\": \"coefficients\"}"

static void same_estimates(const laplace_fitted* a, const laplace_fitted* b) {
  laplace_tables *t = ask(a, COEFFICIENTS, NULL), *u = ask(b, COEFFICIENTS, NULL);
  const int64_t n = rows_of(t, "coefficients");
  const laplace_column x = column_of(t, "coefficients", "estimate"), y = column_of(u, "coefficients", "estimate");
  CHECK(n > 0 && rows_of(u, "coefficients") == n);
  CHECK(x.numbers && y.numbers && memcmp(x.numbers, y.numbers, (size_t)n * sizeof(double)) == 0);
  laplace_tables_free(t);
  laplace_tables_free(u);
}

static void came_back(const laplace_fitted* fit, const char* bytes, int64_t size, const laplace_fitted* back) {
  int64_t again = 0;
  char* copy = (char*)malloc((size_t)size);
  CHECK_CODE(laplace_fitted_to_bytes(back, copy, size, &again), LAPLACE_OK);
  CHECK(again == size && memcmp(copy, bytes, (size_t)size) == 0);
  same_estimates(fit, back);
  free(copy);
}

int main(void) {
  static const char file[] = "test_c_save_\xc3\xa0.bin"; /* a letter outside ASCII */
  test_data values;
  laplace_data* d;
  laplace_fitted *fit, *back = NULL;
  laplace_tables* t;
  int64_t size = -1, needed;
  char* bytes;

  fill(&values);
  d = data_of(&values);
  CHECK_CODE(laplace_start(2), LAPLACE_OK);
  fit = fit_of(GROUPS, d);
  if (!fit) return 1;

  CHECK_CODE(laplace_fitted_to_bytes(fit, NULL, 0, &size), LAPLACE_OK);
  CHECK(size > 1000);
  needed = size;
  bytes = (char*)malloc((size_t)needed);
  bytes[0] = 'x';
  CHECK_CODE(laplace_fitted_to_bytes(fit, bytes, needed - 1, &size), LAPLACE_INVALID_ARGUMENT);
  CHECK_TEXT(laplace_last_error(), "capacity");
  CHECK(size == needed && bytes[0] == 'x');
  CHECK_CODE(laplace_fitted_to_bytes(fit, bytes, needed, &size), LAPLACE_OK);
  CHECK(size == needed);

  CHECK_CODE(laplace_fitted_from_bytes(bytes, size, &back), LAPLACE_OK);
  if (back) {
    came_back(fit, bytes, size, back);
    t = ask(back, "{\"format\": 1, \"ask\": \"prediction\"}", d); /* it computes with the law */
    CHECK(rows_of(t, "prediction") == ROWS);
    laplace_tables_free(t);
  }
  laplace_fitted_free(back);

  CHECK_CODE(laplace_fitted_save(fit, file), LAPLACE_OK);
  back = NULL;
  CHECK_CODE(laplace_fitted_load(file, &back), LAPLACE_OK);
  if (back) {
    came_back(fit, bytes, size, back);
    CHECK_CODE(laplace_fitted_save(back, file), LAPLACE_OK); /* over the file that is there */
  }
  laplace_fitted_free(back);
#ifndef _WIN32
  CHECK(remove(file) == 0);
#endif

  /* refusals */
  back = fit;
  CHECK_CODE(laplace_fitted_from_bytes(bytes, size - 1, &back), LAPLACE_INVALID_FILE);
  CHECK(back == NULL);
  CHECK_CODE(laplace_fitted_from_bytes(bytes, 3, &back), LAPLACE_INVALID_FILE);
  CHECK_CODE(laplace_fitted_from_bytes(bytes, -1, &back), LAPLACE_INVALID_ARGUMENT);
  CHECK_CODE(laplace_fitted_from_bytes(NULL, 0, &back), LAPLACE_INVALID_ARGUMENT);
  CHECK_CODE(laplace_fitted_from_bytes(bytes, size, NULL), LAPLACE_INVALID_ARGUMENT);
  CHECK_CODE(laplace_fitted_to_bytes(NULL, bytes, size, &size), LAPLACE_INVALID_ARGUMENT);
  CHECK_CODE(laplace_fitted_to_bytes(fit, NULL, 0, NULL), LAPLACE_INVALID_ARGUMENT);
  CHECK_CODE(laplace_fitted_load("no_such_file.bin", &back), LAPLACE_INVALID_FILE);
  CHECK_TEXT(laplace_last_error(), "no_such_file.bin");
  CHECK_CODE(laplace_fitted_save(fit, "no_such_folder/fit.bin"), LAPLACE_INVALID_FILE);
  CHECK_CODE(laplace_fitted_save(fit, NULL), LAPLACE_INVALID_ARGUMENT);

  free(bytes);
  laplace_fitted_free(fit);
  laplace_data_free(d);
  return TEST_RESULT;
}
