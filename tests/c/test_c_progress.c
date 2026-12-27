/* The progress of a fit and of a question, how they are stopped, and data that are freed right after a fit. */
#include "models.h"

#include <stdlib.h>

#define PROFILE "{\"format\": 1, \"ask\": \"profile\", \"equation\": \"sigma\", \"points\": 5}"

typedef struct watched {
  int calls, bad, stop_at; /* 0: never */
  int question;            /* whether it is of a question, whose fits are counted */
  int last_fit;
  int candidates;          /* how many candidate values the model has: the fits are at least as many */
  const laplace_data* inside; /* a fit is tried from inside */
  int inside_code;
} watched;

static int watch(const laplace_progress* now, void* user) {
  watched* w = (watched*)user;
  ++w->calls;
  if (w->question)
    w->bad += now->fits != 0 || now->fit != w->last_fit + 1;
  else if (w->candidates)
    w->bad += now->fits < w->candidates || now->fit < w->last_fit || now->fit < 1 || now->fit > now->fits;
  else
    w->bad += now->fits != 1 || now->fit != 1;
  w->last_fit = now->fit;
  w->bad += now->iteration < 1 || !(now->elapsed_seconds >= 0) ||
            (now->phase != LAPLACE_CRITERION_SEARCH && now->phase != LAPLACE_COEFFICIENT_SEARCH);
  if (w->inside) {
    laplace_fitted* fit = NULL;
    w->inside_code = laplace_fit(REGRESSION, w->inside, NULL, NULL, NULL, &fit);
    w->bad += fit != NULL || laplace_threads() < 1;
  }
  return w->calls == w->stop_at ? -7 : 0; /* any number other than 0 stops */
}

int main(void) {
  test_data* values = (test_data*)malloc(sizeof(test_data));
  laplace_data* d;
  laplace_fitted* fit = NULL;
  laplace_tables* t = NULL;
  watched w = {0, 0, 0, 0, 0, 0, NULL, 0};
  const watched fresh = {0, 0, 0, 0, 0, 0, NULL, 0};

  if (!values) return 1;
  fill(values);
  d = data_of(values);
  CHECK_CODE(laplace_start(2), LAPLACE_OK);

  CHECK_CODE(laplace_fit(GROUPS, d, NULL, watch, &w, &fit), LAPLACE_OK);
  CHECK(w.calls >= 1 && w.bad == 0);

  /* candidate values: the fits are counted, and a stop before the choice leaves no fitted model */
  {
    laplace_fitted* chosen = NULL;
    w = fresh, w.candidates = 3;
    CHECK_CODE(laplace_fit(CANDIDATES, d, NULL, watch, &w, &chosen), LAPLACE_OK);
    CHECK(w.last_fit >= 3 && w.bad == 0);
    laplace_fitted_free(chosen);
    chosen = NULL;
    w = fresh, w.candidates = 3, w.stop_at = 1;
    CHECK_CODE(laplace_fit(CANDIDATES, d, NULL, watch, &w, &chosen), LAPLACE_STOPPED);
    CHECK(w.calls == 1 && chosen == NULL);
  }

  /* a profile: the function is called once for each place */
  w = fresh, w.question = 1;
  CHECK_CODE(laplace_query((const laplace_fitted* const*)&fit, 1, PROFILE, d, watch, &w, &t), LAPLACE_OK);
  CHECK(w.calls >= 5 && w.bad == 0);
  CHECK(laplace_tables_count(t) == 2 && find_table(t, "points") == 0 && find_table(t, "interval") == 1);
  laplace_tables_free(t);
  t = NULL;
  w = fresh, w.question = 1, w.stop_at = 2;
  CHECK_CODE(laplace_query((const laplace_fitted* const*)&fit, 1, PROFILE, d, watch, &w, &t), LAPLACE_STOPPED);
  CHECK(w.calls == 2 && t == NULL);
  laplace_fitted_free(fit);

  /* a fit from inside is refused, and the one outside goes on */
  w = fresh, w.inside = d;
  CHECK_CODE(laplace_fit(GROUPS, d, NULL, watch, &w, &fit), LAPLACE_OK);
  CHECK(w.calls >= 1 && w.bad == 0 && w.inside_code == LAPLACE_BUSY);
  laplace_fitted_free(fit);

  /* a fit that is stopped is a fitted model */
  w = fresh, w.stop_at = 2;
  CHECK_CODE(laplace_fit(GROUPS, d, NULL, watch, &w, &fit), LAPLACE_OK);
  CHECK(w.calls == 2);
  if ((t = ask(fit, "{\"format\": 1, \"ask\": \"certificate\"}", NULL)) != NULL) {
    CHECK(number_named(t, "summary", "stopped_by_request") == 1);
    CHECK(strcmp(text_named(t, "summary", "state"), "not_converged") == 0);
  }
  laplace_tables_free(t);
  laplace_fitted_free(fit);

  /* the fitted model keeps nothing of the data */
  fit = fit_of(GROUPS, d);
  if ((t = ask(fit, "{\"format\": 1, \"ask\": \"fitted_values\"}", NULL)) != NULL) {
    laplace_tables* after;
    laplace_data_free(d);
    memset(values, 0, sizeof *values);
    free(values);
    after = ask(fit, "{\"format\": 1, \"ask\": \"fitted_values\"}", NULL);
    CHECK(after && rows_of(t, "fitted_values") == ROWS && rows_of(after, "fitted_values") == ROWS);
    if (after)
      CHECK(memcmp(column_of(t, "fitted_values", "mu").numbers, column_of(after, "fitted_values", "mu").numbers,
                   ROWS * sizeof(double)) == 0);
    laplace_tables_free(after);
  }
  laplace_tables_free(t);
  laplace_fitted_free(fit);
  return TEST_RESULT;
}
