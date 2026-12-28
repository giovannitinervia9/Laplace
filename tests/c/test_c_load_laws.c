/* A law that the library does not hold, loaded from a library of compiled laws and fitted. */
#include "models.h"

#include <math.h>

#define FILE_OF(name) PLUGIN_DIR name PLUGIN_SUFFIX
#define WAITING RESPONSE("w", "exponential") "\"parameters\": {\"mu\": {\"terms\": [{\"kind\": \"intercept\"}]}}}"
#define UNIT "exponential-plain"

static int in_catalogue(const char* unit) {
  laplace_tables* t = NULL;
  int found = 0;
  int64_t i;
  CHECK_CODE(laplace_catalogue(&t), LAPLACE_OK);
  for (i = 0; i < rows_of(t, "forms"); ++i) found += strcmp(column_of(t, "forms", "unit").texts[i], unit) == 0;
  laplace_tables_free(t);
  return found;
}

static void refused(const char* file, int code, const char* part) {
  laplace_tables* t = (laplace_tables*)&failures; /* set to null by the function */
  CHECK_CODE(laplace_load_laws(file, &t), code);
  CHECK(t == NULL);
  CHECK_TEXT(laplace_last_error(), part);
}

int main(void) {
  double w[ROWS], sum = 0;
  laplace_array values = {w, LAPLACE_FLOAT64, ROWS, 8};
  laplace_data* d = NULL;
  laplace_fitted* fit = NULL;
  laplace_tables* t = NULL;
  int i, held;

  /* the file read, and the source of a unit written, before the start */
  CHECK_CODE(laplace_read_law_library(FILE_OF("test_same_law"), &t), LAPLACE_OK);
  CHECK(column_of(t, "library", "matches").numbers[0] == 1);
  CHECK(rows_of(t, "build") == 7);
  CHECK(rows_of(t, "forms") == 1 && strcmp(column_of(t, "forms", "form").texts[0], UNIT) == 0);
  laplace_tables_free(t);
  CHECK_CODE(laplace_read_law_library(FILE_OF("test_other_build"), &t), LAPLACE_OK);
  CHECK(column_of(t, "library", "matches").numbers[0] == 0);
  CHECK(rows_of(t, "forms") == 0);
  laplace_tables_free(t);
  CHECK_CODE(laplace_read_law_library(FILE_OF("test_no_plugin"), &t), LAPLACE_LIBRARY_NOT_LOADED);
  CHECK(t == NULL);
  CHECK_CODE(laplace_law_unit_source(UNIT, &t), LAPLACE_OK);
  CHECK_TEXT(column_of(t, "source", "text").texts[0], "LAPLACE_REGISTER_LAW_AS(\"exponential-plain\"");
  laplace_tables_free(t);
  CHECK_CODE(laplace_law_unit_source("exponential", &t), LAPLACE_UNKNOWN_NAME);
  CHECK(t == NULL);
  CHECK_CODE(laplace_law_unit_source("poisson-breakpoint", &t), LAPLACE_NOT_APPLICABLE);

  refused(NULL, LAPLACE_INVALID_ARGUMENT, "`file` is null");
  refused(FILE_OF("test_same_law"), LAPLACE_NOT_STARTED, "laplace_start()");
  CHECK_CODE(laplace_start(2), LAPLACE_OK);

  for (i = 0; i < ROWS; ++i) w[i] = 0.1 + (i * 7919) % 101 / 40.0, sum += w[i];
  CHECK_CODE(laplace_data_create(&d), LAPLACE_OK);
  CHECK_CODE(laplace_data_add_column(d, "w", &values), LAPLACE_OK);
  held = in_catalogue(UNIT);
  if (!held) {
    CHECK_CODE(laplace_fit(WAITING, d, NULL, NULL, NULL, &fit), LAPLACE_NOT_COMPILED);
    CHECK(strcmp(laplace_error_unit(0), UNIT) == 0);
  }

  refused(FILE_OF("no_such_file"), LAPLACE_LIBRARY_NOT_LOADED, "there is no file");
  refused(FILE_OF("test_no_plugin"), LAPLACE_LIBRARY_NOT_LOADED, "is not a library of compiled laws");
  refused(FILE_OF("test_other_build"), LAPLACE_INCOMPATIBLE_LIBRARY, "was built for another program");
  CHECK(in_catalogue(UNIT) == held);

  if (held) { /* a library built with LAPLACE_LAW_UNITS=broad has the law */
    refused(FILE_OF("test_same_law"), LAPLACE_DUPLICATE_NAME, "exponential");
  } else {
    CHECK_CODE(laplace_load_laws(FILE_OF("test_same_law"), NULL), LAPLACE_OK);
    CHECK_CODE(laplace_load_laws(FILE_OF("test_same_law"), &t), LAPLACE_OK); /* the first answer again */
    CHECK(rows_of(t, "forms") == 1);
    CHECK_TEXT(column_of(t, "forms", "text").texts[0], "`exponential` in the form `plain`");
    laplace_tables_free(t);
    CHECK(in_catalogue(UNIT) == 1);
  }

  /* the estimate is the logarithm of the mean */
  fit = fit_of(WAITING, d);
  t = ask(fit, "{\"format\": 1, \"ask\": \"coefficients\"}", NULL);
  CHECK(fabs(column_of(t, "coefficients", "estimate").numbers[0] - log(sum / ROWS)) < 1e-12);
  laplace_tables_free(t);
  laplace_fitted_free(fit);
  laplace_data_free(d);
  return TEST_RESULT;
}
