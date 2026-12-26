/* The errors: null arguments, the parts of an error, one list for each thread. */
#include "check.h"

#ifdef _WIN32
#include <windows.h>
#else
#include <pthread.h>
#endif

static void in_another_thread(void) {
  laplace_data* data = NULL;
  CHECK(laplace_error_count() == 0); /* the error of the first thread is not here */
  CHECK_CODE(laplace_data_create(&data), LAPLACE_OK);
  CHECK_CODE(laplace_data_add_column(data, "z", NULL), LAPLACE_INVALID_ARGUMENT);
  CHECK_TEXT(laplace_last_error(), "`values` is null");
  laplace_data_free(data);
}

#ifdef _WIN32
static DWORD WINAPI run(LPVOID unused) {
  (void)unused;
  in_another_thread();
  return 0;
}
static void run_thread(void) {
  HANDLE t = CreateThread(NULL, 0, run, NULL, 0, NULL);
  CHECK(t != NULL);
  if (t) WaitForSingleObject(t, INFINITE), CloseHandle(t);
}
#else
static void* run(void* unused) {
  (void)unused;
  in_another_thread();
  return NULL;
}
static void run_thread(void) {
  pthread_t t;
  const int refused = pthread_create(&t, NULL, run, NULL);
  CHECK(refused == 0);
  if (!refused) pthread_join(t, NULL);
}
#endif

#define NULL_ARGUMENT(call)                                \
  do {                                                     \
    CHECK_CODE(call, LAPLACE_INVALID_ARGUMENT);            \
    CHECK_TEXT(laplace_last_error(), "is null");           \
    CHECK(laplace_error_count() == 1);                     \
  } while (0)

int main(void) {
  const double y[2] = {1, 2};
  const int32_t offsets[3] = {0, 1, 2}, indices[2] = {0, 1};
  const char* labels[2] = {"a", NULL};
  laplace_array v = {NULL, LAPLACE_FLOAT64, 2, 8}, codes = {NULL, LAPLACE_INT32, 2, 4};
  laplace_matrix m = {NULL, LAPLACE_FLOAT64, 2, 1, 8, 16};
  laplace_sparse s = {LAPLACE_COMPRESSED_ROWS, 2, 2, {NULL, LAPLACE_INT32, 3, 4}, {NULL, LAPLACE_INT32, 2, 4}, {NULL, LAPLACE_FLOAT64, 2, 8}};
  laplace_data* d = NULL;
  laplace_tables* t = NULL;
  laplace_table_info info;
  laplace_column column;
  laplace_error e;

  v.data = y, codes.data = indices, m.data = y;
  s.offsets.data = offsets, s.indices.data = indices, s.values.data = y;

  NULL_ARGUMENT(laplace_data_create(NULL));
  CHECK_CODE(laplace_data_create(&d), LAPLACE_OK);
  NULL_ARGUMENT(laplace_data_add_column(NULL, "x", &v));
  NULL_ARGUMENT(laplace_data_add_column(d, NULL, &v));
  NULL_ARGUMENT(laplace_data_add_column(d, "x", NULL));
  NULL_ARGUMENT(laplace_data_add_factor(NULL, "x", &codes, 0, labels, 1));
  NULL_ARGUMENT(laplace_data_add_factor(d, NULL, &codes, 0, labels, 1));
  NULL_ARGUMENT(laplace_data_add_factor(d, "x", NULL, 0, labels, 1));
  NULL_ARGUMENT(laplace_data_add_factor(d, "x", &codes, 0, NULL, 1));
  NULL_ARGUMENT(laplace_data_add_factor(d, "x", &codes, 0, labels, 2));
  NULL_ARGUMENT(laplace_data_add_matrix(NULL, "x", &m));
  NULL_ARGUMENT(laplace_data_add_matrix(d, NULL, &m));
  NULL_ARGUMENT(laplace_data_add_matrix(d, "x", NULL));
  NULL_ARGUMENT(laplace_data_add_sparse_matrix(NULL, "x", &s));
  NULL_ARGUMENT(laplace_data_add_sparse_matrix(d, NULL, &s));
  NULL_ARGUMENT(laplace_data_add_sparse_matrix(d, "x", NULL));
  NULL_ARGUMENT(laplace_data_add_auxiliary_matrix(NULL, "x", &m, NULL, 0));
  NULL_ARGUMENT(laplace_data_add_auxiliary_matrix(d, NULL, &m, NULL, 0));
  NULL_ARGUMENT(laplace_data_add_auxiliary_matrix(d, "x", NULL, NULL, 0));
  NULL_ARGUMENT(laplace_data_add_auxiliary_matrix(d, "x", &m, NULL, 1));
  NULL_ARGUMENT(laplace_data_add_auxiliary_sparse_matrix(NULL, "x", &s, NULL, 0));
  NULL_ARGUMENT(laplace_data_add_auxiliary_sparse_matrix(d, NULL, &s, NULL, 0));
  NULL_ARGUMENT(laplace_data_add_auxiliary_sparse_matrix(d, "x", NULL, NULL, 0));
  NULL_ARGUMENT(laplace_data_add_auxiliary_sparse_matrix(d, "x", &s, NULL, 1));
  NULL_ARGUMENT(laplace_table_describe(NULL, 0, &info));
  NULL_ARGUMENT(laplace_table_column(NULL, 0, 0, &column));
  NULL_ARGUMENT(laplace_catalogue(NULL));
  CHECK_CODE(laplace_catalogue(&t), LAPLACE_OK);
  NULL_ARGUMENT(laplace_table_describe(t, 0, NULL));
  NULL_ARGUMENT(laplace_table_column(t, 0, 0, NULL));
  laplace_tables_free(t);
  laplace_data_free(NULL);
  laplace_tables_free(NULL);
  CHECK(laplace_tables_count(NULL) == 0);

  /* the parts of an error of the model interface, and its code */
  CHECK_CODE(laplace_data_add_column(d, "y", &v), LAPLACE_OK);
  CHECK_CODE(laplace_data_add_column(d, "y", &v), LAPLACE_DUPLICATE_NAME);
  CHECK(laplace_error_count() == 1);
  CHECK_CODE(laplace_error_at(0, &e), LAPLACE_OK);
  CHECK(e.code == LAPLACE_DUPLICATE_NAME);
  CHECK(strcmp(e.column, "y") == 0);
  CHECK(strcmp(e.text, laplace_last_error()) == 0);
  CHECK_TEXT(e.text, e.sentence);
  CHECK(strcmp(e.parameter, "") == 0 && strcmp(e.term, "") == 0 && strcmp(e.level, "") == 0 && e.row == 0);
  CHECK(e.remedy != NULL);

  /* reading an error badly leaves it there */
  CHECK_CODE(laplace_error_at(1, &e), LAPLACE_INVALID_ARGUMENT);
  CHECK_CODE(laplace_error_at(-1, &e), LAPLACE_INVALID_ARGUMENT);
  CHECK_CODE(laplace_error_at(0, NULL), LAPLACE_INVALID_ARGUMENT);
  CHECK(laplace_error_count() == 1);

  run_thread();
  CHECK_TEXT(laplace_last_error(), "y"); /* still that of this thread */
  CHECK(laplace_error_count() == 1);

  /* a success empties it */
  CHECK_CODE(laplace_data_add_column(d, "z", &v), LAPLACE_OK);
  CHECK(laplace_error_count() == 0 && strcmp(laplace_last_error(), "") == 0);
  laplace_data_free(d);
  return TEST_RESULT;
}
