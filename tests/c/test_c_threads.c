/* Two threads that fit at once, each with a stack of 1 MB, against the fits of the main thread. A fit with a smooth holds
   memory of Kokkos, and is freed while the other thread computes. */
#include "models.h"

#include <math.h>

#ifdef _WIN32
#include <windows.h>
#else
#include <pthread.h>
#endif

#define MOST 32
#define TIMES 4
#define STACK_BYTES (1 << 20)

typedef struct job {
  const char* description;
  const laplace_data* data;
  int code;
  int64_t rows;
  double estimates[MOST];
  char text[256]; /* of the error, which belongs to its thread */
} job;

static void work(job* w) {
  laplace_fitted* fit = NULL;
  laplace_tables* t = NULL;
  w->rows = 0;
  w->code = laplace_fit(w->description, w->data, NULL, NULL, NULL, &fit);
  if (w->code == 0)
    w->code = laplace_query((const laplace_fitted* const*)&fit, 1, "{\"format\": 1, \"ask\": \"coefficients\"}", NULL, NULL,
                            NULL, &t);
  w->text[0] = 0;
  strncat(w->text, laplace_last_error(), sizeof w->text - 1);
  if (w->code == 0) {
    laplace_table_info info;
    laplace_column c;
    int64_t j;
    for (j = 0; laplace_table_describe(t, 0, &info) == 0 && j < info.columns; ++j)
      if (laplace_table_column(t, 0, j, &c) == 0 && strcmp(c.name, "estimate") == 0 && info.rows <= MOST) {
        w->rows = info.rows;
        memcpy(w->estimates, c.numbers, (size_t)info.rows * sizeof(double));
      }
  }
  laplace_tables_free(t);
  laplace_fitted_free(fit);
}

static void repeat(job* w) {
  int i;
  for (i = 0; i < TIMES; ++i) work(w + i);
}

#ifdef _WIN32
typedef HANDLE thread_handle;
static DWORD WINAPI run(LPVOID jobs) {
  repeat((job*)jobs);
  return 0;
}
static int start_thread(thread_handle* t, job* jobs) {
  *t = CreateThread(NULL, STACK_BYTES, run, jobs, STACK_SIZE_PARAM_IS_A_RESERVATION, NULL);
  return *t != NULL;
}
static void end_thread(thread_handle t) { WaitForSingleObject(t, INFINITE), CloseHandle(t); }
#else
typedef pthread_t thread_handle;
static void* run(void* jobs) {
  repeat((job*)jobs);
  return NULL;
}
static int start_thread(thread_handle* t, job* jobs) {
  pthread_attr_t a;
  return pthread_attr_init(&a) == 0 && pthread_attr_setstacksize(&a, STACK_BYTES) == 0 &&
         pthread_create(t, &a, run, jobs) == 0;
}
static void end_thread(thread_handle t) { pthread_join(t, NULL); }
#endif

int main(void) {
  static const char* const descriptions[2] = {GROUPS, SMOOTH};
  static job alone[2], jobs[2][TIMES];
  test_data values;
  laplace_data* d;
  thread_handle threads[2];
  int started[2], i, j;
  int64_t k;

  fill(&values);
  d = data_of(&values);
  CHECK_CODE(laplace_start(2), LAPLACE_OK);
  for (i = 0; i < 2; ++i) {
    alone[i].description = descriptions[i], alone[i].data = d;
    work(&alone[i]);
    CHECK(alone[i].code == 0 && alone[i].rows > 2);
  }
  for (i = 0; i < 2; ++i) {
    for (j = 0; j < TIMES; ++j) jobs[i][j].description = descriptions[(i + j) % 2], jobs[i][j].data = d;
    started[i] = start_thread(&threads[i], jobs[i]);
    CHECK(started[i]);
  }
  for (i = 0; i < 2; ++i) {
    if (!started[i]) continue;
    end_thread(threads[i]);
    for (j = 0; j < TIMES; ++j) {
      const job *w = &jobs[i][j], *reference = &alone[(i + j) % 2];
      if (w->code) printf("a thread: %s\n", w->text);
      CHECK(w->code == 0 && w->rows == reference->rows);
      for (k = 0; k < w->rows; ++k)
        CHECK(fabs(w->estimates[k] - reference->estimates[k]) <= 1e-9 * (1 + fabs(reference->estimates[k])));
    }
  }
  laplace_data_free(d);
  return TEST_RESULT;
}
