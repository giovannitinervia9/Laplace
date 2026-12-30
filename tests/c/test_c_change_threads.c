/* The number of threads changed while the library runs: fits, fitted models of another number, a law of a library,
   a progress function. */
#include "models.h"

#include <math.h>

#ifdef _WIN32
#include <windows.h>
#else
#include <pthread.h>
#endif

#define FILE_OF(name) PLUGIN_DIR name PLUGIN_SUFFIX
#define WAITING RESPONSE("w", "exponential") "\"parameters\": {\"mu\": {\"terms\": [{\"kind\": \"intercept\"}]}}}"
#define PROFILE "{\"format\": 1, \"ask\": \"profile\", \"equation\": \"sigma\", \"points\": 5}"
#define STACK_BYTES (1 << 20)

static const int numbers[] = {4, 1, 6, 2, 8, 4};

typedef struct estimates {
  int64_t rows;
  double values[32];
} estimates;

static void estimates_of(const laplace_fitted* fit, estimates* out) {
  laplace_tables* t = ask(fit, "{\"format\": 1, \"ask\": \"coefficients\"}", NULL);
  out->rows = 0;
  if (t) {
    const int64_t n = rows_of(t, "coefficients");
    const laplace_column c = column_of(t, "coefficients", "estimate");
    CHECK(n > 0 && n <= 32 && c.numbers != NULL);
    if (n > 0 && n <= 32 && c.numbers) {
      out->rows = n;
      memcpy(out->values, c.numbers, (size_t)n * sizeof(double));
    }
    laplace_tables_free(t);
  }
}

static int close_array(const double* a, const double* b, int64_t n) {
  int64_t i;
  for (i = 0; i < n; ++i)
    if (!(fabs(a[i] - b[i]) <= 1e-9 * (1.0 + fabs(b[i])))) return 0;
  return 1;
}

static int close_to(const estimates* a, const estimates* b) {
  if (a->rows <= 0 || a->rows != b->rows) return 0;
  return close_array(a->values, b->values, a->rows);
}

static void predicted_of(const laplace_fitted* fit, const laplace_data* d, double out[ROWS]) {
  laplace_tables* t = ask(fit, "{\"format\": 1, \"ask\": \"prediction\"}", d);
  memset(out, 0, ROWS * sizeof(double));
  if (t) {
    const int64_t n = rows_of(t, "prediction");
    const laplace_column c = column_of(t, "prediction", "mu");
    CHECK(n == ROWS && c.numbers != NULL);
    if (n == ROWS && c.numbers) memcpy(out, c.numbers, ROWS * sizeof(double));
    laplace_tables_free(t);
  }
}

typedef struct change_attempt {
  int calls;
  int change_code;
  int zero_code;
} change_attempt;

static int ask_a_change(const laplace_progress* now, void* user) {
  change_attempt* a = (change_attempt*)user;
  (void)now;
  ++a->calls;
  a->change_code = laplace_start(3);
  a->zero_code = laplace_start(0);
  return 0;
}

typedef struct worker_state {
  const char* const* descriptions;
  const laplace_data* data;
  const estimates* reference;
  int bad;
} worker_state;

static void fit_in_thread(worker_state* s) {
  int i;
  s->bad = 0;
  for (i = 0; i < 16; ++i) {
    const int which = i % 2;
    laplace_fitted* fit = NULL;
    laplace_tables* t = NULL;
    estimates got;
    int code = laplace_fit(s->descriptions[which], s->data, NULL, NULL, NULL, &fit);
    got.rows = 0;
    if (code == LAPLACE_OK && fit)
      code = laplace_query((const laplace_fitted* const*)&fit, 1, "{\"format\": 1, \"ask\": \"coefficients\"}", NULL,
                           NULL, NULL, &t);
    if (code == LAPLACE_OK && t) {
      laplace_table_info info;
      laplace_column c;
      int64_t j;
      if (laplace_table_describe(t, 0, &info) == LAPLACE_OK && info.rows > 0 && info.rows <= 32) {
        for (j = 0; j < info.columns; ++j)
          if (laplace_table_column(t, 0, j, &c) == LAPLACE_OK && strcmp(c.name, "estimate") == 0 && c.numbers) {
            got.rows = info.rows;
            memcpy(got.values, c.numbers, (size_t)info.rows * sizeof(double));
            break;
          }
      }
    }
    if (code != LAPLACE_OK || !close_to(&got, &s->reference[which])) ++s->bad;
    laplace_tables_free(t);
    laplace_fitted_free(fit);
  }
}

#ifdef _WIN32
typedef HANDLE thread_handle;
static DWORD WINAPI run_worker(LPVOID arg) {
  fit_in_thread((worker_state*)arg);
  return 0;
}
static int start_thread(thread_handle* t, worker_state* s) {
  *t = CreateThread(NULL, STACK_BYTES, run_worker, s, STACK_SIZE_PARAM_IS_A_RESERVATION, NULL);
  return *t != NULL;
}
static void end_thread(thread_handle t) { WaitForSingleObject(t, INFINITE), CloseHandle(t); }
#else
typedef pthread_t thread_handle;
static void* run_worker(void* arg) {
  fit_in_thread((worker_state*)arg);
  return NULL;
}
static int start_thread(thread_handle* t, worker_state* s) {
  pthread_attr_t a;
  int ok;
  if (pthread_attr_init(&a) != 0) return 0;
  ok = pthread_attr_setstacksize(&a, STACK_BYTES) == 0 && pthread_create(t, &a, run_worker, s) == 0;
  pthread_attr_destroy(&a);
  return ok;
}
static void end_thread(thread_handle t) { pthread_join(t, NULL); }
#endif

int main(void) {
  static const char* const descriptions[3] = {GROUPS, SMOOTH, COUNTS};
  test_data values;
  laplace_data *d, *dw = NULL;
  laplace_fitted* first[3] = {NULL, NULL, NULL};
  estimates at_first[3];
  double first_pred[3][ROWS];
  double w[ROWS], sum = 0;
  laplace_array w_values = {w, LAPLACE_FLOAT64, ROWS, 8};
  int i, code;
  size_t k;

  CHECK_CODE(laplace_start(4), LAPLACE_OK);
  if (laplace_threads() == 1) {
    printf("a library without threads\n");
    return TEST_RESULT;
  }

  fill(&values);
  d = data_of(&values);
  for (i = 0; i < 3; ++i) {
    first[i] = fit_of(descriptions[i], d);
    at_first[i].rows = 0;
    memset(first_pred[i], 0, sizeof first_pred[i]);
    if (first[i]) {
      estimates_of(first[i], &at_first[i]);
      predicted_of(first[i], d, first_pred[i]);
    }
  }

  code = laplace_load_laws(FILE_OF("test_same_law"), NULL);
  CHECK(code == LAPLACE_OK || code == LAPLACE_DUPLICATE_NAME);
  for (i = 0; i < ROWS; ++i) w[i] = 0.1 + (i * 7919) % 101 / 40.0, sum += w[i];
  CHECK_CODE(laplace_data_create(&dw), LAPLACE_OK);
  CHECK_CODE(laplace_data_add_column(dw, "w", &w_values), LAPLACE_OK);

  for (k = 0; k < sizeof numbers / sizeof numbers[0]; ++k) {
    const int n = numbers[k];
    laplace_fitted* fit;
    laplace_tables* t;
    CHECK_CODE(laplace_start(n), LAPLACE_OK);
    CHECK(laplace_threads() == n);
    CHECK_CODE(laplace_start(0), LAPLACE_OK);
    CHECK(laplace_threads() == n);
    for (i = 0; i < 3; ++i) {
      estimates got;
      double pred[ROWS];
      fit = fit_of(descriptions[i], d);
      if (fit) {
        estimates_of(fit, &got);
        CHECK(close_to(&got, &at_first[i]));
        laplace_fitted_free(fit);
      }
      if (first[i]) {
        predicted_of(first[i], d, pred);
        CHECK(close_array(pred, first_pred[i], ROWS));
      }
    }
    fit = fit_of(WAITING, dw);
    if (fit) {
      t = ask(fit, "{\"format\": 1, \"ask\": \"coefficients\"}", NULL);
      if (t) {
        const laplace_column c = column_of(t, "coefficients", "estimate");
        CHECK(c.numbers != NULL && fabs(c.numbers[0] - log(sum / ROWS)) <= 1e-10);
        laplace_tables_free(t);
      }
      laplace_fitted_free(fit);
    }
  }

  CHECK_CODE(laplace_start(6), LAPLACE_OK);
  CHECK(laplace_threads() == 6);
  if (first[0]) {
    laplace_tables* t = ask(first[0], PROFILE, d);
    CHECK(t != NULL && find_table(t, "points") == 0 && find_table(t, "interval") == 1);
    laplace_tables_free(t);
  }

  {
    change_attempt a = {0, -1, -1};
    laplace_fitted* fit = NULL;
    CHECK_CODE(laplace_start(2), LAPLACE_OK);
    CHECK_CODE(laplace_fit(GROUPS, d, NULL, ask_a_change, &a, &fit), LAPLACE_OK);
    CHECK(a.calls >= 1 && a.change_code == LAPLACE_BUSY && a.zero_code == LAPLACE_OK);
    CHECK(laplace_threads() == 2);
    laplace_fitted_free(fit);
    CHECK_CODE(laplace_start(3), LAPLACE_OK);
    CHECK(laplace_threads() == 3);
  }

  {
    worker_state ws = {descriptions, d, at_first, 0};
    thread_handle th;
    int started = start_thread(&th, &ws);
    CHECK(started);
    for (i = 0; i < 20; ++i) CHECK_CODE(laplace_start(1 + i % 5), LAPLACE_OK);
    if (started) {
      end_thread(th);
      CHECK(ws.bad == 0);
    }
  }

  {
    laplace_fitted *one_a, *six, *one_b;
    estimates est_a, est_b;
    CHECK_CODE(laplace_start(1), LAPLACE_OK);
    one_a = fit_of(GROUPS, d);
    CHECK_CODE(laplace_start(6), LAPLACE_OK);
    six = fit_of(GROUPS, d);
    CHECK_CODE(laplace_start(1), LAPLACE_OK);
    one_b = fit_of(GROUPS, d);
    if (one_a && one_b) {
      estimates_of(one_a, &est_a);
      estimates_of(one_b, &est_b);
      CHECK(est_a.rows > 0 && est_a.rows == est_b.rows &&
            memcmp(est_a.values, est_b.values, (size_t)est_a.rows * sizeof(double)) == 0);
    }
    laplace_fitted_free(one_a);
    laplace_fitted_free(six);
    laplace_fitted_free(one_b);
  }

  for (i = 0; i < 3; ++i) laplace_fitted_free(first[i]);
  laplace_data_free(dw);
  laplace_data_free(d);
  return TEST_RESULT;
}
