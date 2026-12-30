/* A false library with the functions of laplace.h, for the tests: its fit only counts steps. The description of the model is
 * `steps ms press fail`: how many steps, the milliseconds of each, the step at which the Esc key is pressed (0: never), and
 * whether the fit ends with an error. Every third step is of the criterion. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <windows.h>
__declspec(dllimport) extern int UserBreak; /* what the Esc key sets in R for Windows */
static void press_esc(void) { UserBreak = 1; }
static void pause_ms(int ms) { if (ms) Sleep(ms); }
#else
#include <signal.h>
#include <unistd.h>
static void press_esc(void) { raise(SIGINT); }
static void pause_ms(int ms) { if (ms) usleep(1000 * ms); }
#endif
#define LAPLACE_C_BUILD
#include "laplace.h"

struct laplace_data { int columns; };
struct laplace_fitted { int steps; };

/* what the tests read with .C(): the fitted models and the data that were not freed, the steps of the last fit */
static int live_fits = 0, live_data = 0, last_steps = 0;
LAPLACE_C_API void false_counts(int* out) { out[0] = live_fits, out[1] = live_data, out[2] = last_steps; }

int laplace_interface_version(void) { return LAPLACE_INTERFACE_VERSION; }
const char* laplace_library_version(void) { return "false"; }
int laplace_device(void) { return LAPLACE_CPU; }
const char* laplace_last_error(void) { return "the false fit was told to fail"; }
int laplace_error_count(void) { return 0; }
int laplace_error_at(int i, laplace_error* e) { (void)i, (void)e; return LAPLACE_INVALID_ARGUMENT; }
const char* laplace_error_name(int code) { return code == LAPLACE_INTERNAL_ERROR ? "internal_error" : ""; }
const char* laplace_error_unit(int i) { (void)i; return ""; }
const char* laplace_error_data(int i) { (void)i; return "{}"; }
int laplace_start(int n) { (void)n; return 0; }
int laplace_threads(void) { return 1; }
int laplace_tables_count(const laplace_tables* t) { (void)t; return 0; }
int laplace_table_describe(const laplace_tables* t, int i, laplace_table_info* o) { (void)t, (void)i, (void)o; return 0; }
int laplace_table_column(const laplace_tables* t, int i, int64_t j, laplace_column* o) { (void)t, (void)i, (void)j, (void)o; return 0; }
void laplace_tables_free(laplace_tables* t) { (void)t; }
int laplace_catalogue(laplace_tables** o) { *o = NULL; return 0; }
int laplace_load_laws(const char* f, laplace_tables** o) { (void)f; *o = NULL; return 0; }
int laplace_read_law_library(const char* f, laplace_tables** o) { (void)f; *o = NULL; return 0; }
int laplace_law_unit_source(const char* u, laplace_tables** o) { (void)u; *o = NULL; return 0; }
int laplace_units_to_compile(const char* d, laplace_tables** o) { (void)d; *o = NULL; return 0; }
int laplace_check_law_library(const char* f, laplace_law_check_function s, void* u, laplace_tables** o) { (void)f; (void)s; (void)u; *o = NULL; return 0; }

int laplace_data_create(laplace_data** o) { *o = calloc(1, sizeof **o); ++live_data; return 0; }
int laplace_data_add_column(laplace_data* d, const char* n, const laplace_array* v) { (void)n, (void)v; ++d->columns; return 0; }
int laplace_data_add_factor(laplace_data* d, const char* n, const laplace_array* v, int64_t first, const char* const* l, int64_t c) {
  (void)n, (void)v, (void)first, (void)l, (void)c; ++d->columns; return 0;
}
int laplace_data_add_matrix(laplace_data* d, const char* n, const laplace_matrix* m, const char* const* l, int64_t c) {
  (void)n, (void)m, (void)l, (void)c; ++d->columns; return 0;
}
int laplace_data_add_sparse_matrix(laplace_data* d, const char* n, const laplace_sparse* m, const char* const* l, int64_t c) {
  (void)n, (void)m, (void)l, (void)c; ++d->columns; return 0;
}
int laplace_data_add_auxiliary_matrix(laplace_data* d, const char* n, const laplace_matrix* m, const char* const* l, int64_t c) {
  (void)n, (void)m, (void)l, (void)c; ++d->columns; return 0;
}
void laplace_data_free(laplace_data* d) { if (d) --live_data; free(d); }

int laplace_fit(const char* description, const laplace_data* data, const char* options, laplace_progress_function progress,
                void* user, laplace_fitted** out) {
  int steps = 0, ms = 0, press = 0, fail = 0;
  (void)data, (void)options;
  *out = NULL;
  last_steps = 0;
  if (sscanf(description, "%d %d %d %d", &steps, &ms, &press, &fail) != 4) return LAPLACE_INVALID_ARGUMENT;
  for (int k = 1; k <= steps; ++k) {
    pause_ms(ms);
    if (k == press) press_esc();
    last_steps = k;
    const int criterion = k % 3 == 0;
    laplace_progress now = {.phase = criterion ? LAPLACE_CRITERION_SEARCH : LAPLACE_COEFFICIENT_SEARCH,
                            .iteration = criterion ? k / 3 : 1 + (k - 1) % 3, .coefficient_searches = 1 + (k - 1) / 3,
                            .value = 100.0 + 1.0 / k, .decrement = k == 1 ? strtod("nan", NULL) : 1.0 / k,
                            .elapsed_seconds = 0.001 * ms * k, .fit = 1, .fits = 1};
    if (progress(&now, user)) break;
  }
  if (fail) return LAPLACE_INTERNAL_ERROR;
  *out = calloc(1, sizeof **out);
  ++live_fits;
  return 0;
}
int laplace_check(const char* m, const laplace_data* d, const char* o, laplace_tables** out) {
  (void)m, (void)d, (void)o; *out = NULL; return LAPLACE_INTERNAL_ERROR;
}
int laplace_simulate(const char* m, const laplace_data* d, const char* q, laplace_tables** out) {
  (void)m, (void)d, (void)q; *out = NULL; return LAPLACE_INTERNAL_ERROR;
}
int laplace_query(const laplace_fitted* const* f, int n, const char* q, const laplace_data* d, laplace_progress_function p,
                  void* u, laplace_tables** out) {
  (void)f, (void)n, (void)q, (void)d, (void)p, (void)u; *out = NULL; return LAPLACE_INTERNAL_ERROR;
}
void laplace_fitted_free(laplace_fitted* fit) { if (fit) --live_fits; free(fit); }
int laplace_fitted_to_bytes(const laplace_fitted* f, void* b, int64_t c, int64_t* n) { (void)f, (void)b, (void)c; *n = 0; return 0; }
int laplace_fitted_from_bytes(const void* b, int64_t n, laplace_fitted** f) { (void)b, (void)n; *f = NULL; return LAPLACE_INTERNAL_ERROR; }
