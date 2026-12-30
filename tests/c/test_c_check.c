/* A model checked without a fit: before the start, the tables of its plan, and refusals. */
#include "models.h"

static laplace_tables* refused(const char* model, const laplace_data* d, const char* options, int code, const char* part) {
  laplace_tables* t = NULL;
  CHECK_CODE(laplace_check(model, d, options, &t), code);
  CHECK(t == NULL);
  CHECK_TEXT(laplace_last_error(), part);
  return t;
}

int main(void) {
  static const char* const names[] = {"summary", "links",   "terms", "hyperparameters", "counts",
                                      "starts",  "remarks", "rows",  "coefficients"};
  static const char* const models[] = {REGRESSION, GROUPS, COUNTS, SMOOTH};
  static const int least[] = {2, 2 + LEVELS, 2 + LEVELS, 2}; /* coefficients */
  const char cut[] = "{\"format\": 1, \"response\": {\"columns\": [\"y\"";
  test_data values;
  laplace_data* d;
  laplace_tables* t = NULL;
  laplace_error e;
  int i, j;

  fill(&values);
  d = data_of(&values);

  /* without data no start is needed */
  CHECK_CODE(laplace_check(REGRESSION, NULL, NULL, &t), LAPLACE_OK);
  CHECK(t != NULL && laplace_tables_count(t) == 0);
  laplace_tables_free(t);
  refused(REGRESSION, d, NULL, LAPLACE_NOT_STARTED, "laplace_start");

  /* the units that a model needs, without a start and without data */
  t = NULL;
  CHECK_CODE(laplace_units_to_compile(RESPONSE("y", "gumbel") MU(LINEAR("\"x\"")), &t), LAPLACE_OK);
  CHECK(t != NULL && laplace_tables_count(t) == 1);
  CHECK(find_table(t, "units") == 0);
  {
    const laplace_column unit = column_of(t, "units", "unit");
    CHECK(unit.texts != NULL && unit.numbers == NULL);
    if (rows_of(t, "units") == 1) CHECK(unit.texts && strcmp(unit.texts[0], "gumbel-plain") == 0);
  }
  laplace_tables_free(t);
  t = NULL;
  CHECK_CODE(laplace_units_to_compile("{\"format\": 1, \"bogus\": 1}", &t), LAPLACE_INVALID_TEXT);
  CHECK(t == NULL);
  CHECK_CODE(laplace_units_to_compile(NULL, &t), LAPLACE_INVALID_ARGUMENT);
  CHECK(t == NULL);

  CHECK_CODE(laplace_start(2), LAPLACE_OK);
  for (i = 0; i < 4; ++i) {
    laplace_table_info info;
    t = NULL;
    CHECK_CODE(laplace_check(models[i], d, "", &t), LAPLACE_OK);
    CHECK(laplace_tables_count(t) == 9);
    for (j = 0; j < laplace_tables_count(t); ++j) {
      CHECK_CODE(laplace_table_describe(t, j, &info), LAPLACE_OK);
      CHECK(j < 9 && strcmp(info.name, names[j]) == 0);
    }
    CHECK(rows_of(t, "rows") == ROWS);
    if (rows_of(t, "rows") == ROWS) {
      const laplace_column rows = column_of(t, "rows", "row");
      CHECK(rows.numbers && rows.numbers[0] == 1 && rows.numbers[ROWS - 1] == ROWS);
    }
    CHECK(rows_of(t, "coefficients") >= least[i]);
    CHECK(column_of(t, "coefficients", "label").texts != NULL);
    laplace_tables_free(t);
  }

  refused(cut, NULL, NULL, LAPLACE_INVALID_TEXT, "");
  refused("{\"format\": 1, \"bogus\": 1}", NULL, NULL, LAPLACE_INVALID_TEXT, "bogus");
  refused(REGRESSION, d, "{\"format\": 1, \"bogus\": 1}", LAPLACE_INVALID_TEXT, "bogus");
  refused(RESPONSE("y", "gaussian1") MU(LINEAR("\"z\"")), d, NULL, LAPLACE_UNKNOWN_NAME, "z");
  CHECK_CODE(laplace_error_at(0, &e), LAPLACE_OK);
  CHECK(strcmp(e.column, "z") == 0);
  refused(RESPONSE("y", "gaussian1") MU(LINEAR("\"z\", \"w\"")), d, NULL, LAPLACE_UNKNOWN_NAME, "w");
  CHECK(laplace_error_count() >= 2);

  /* the unit to compile, in a library that does not have this law */
  t = NULL;
  if (laplace_check(RESPONSE("y", "gumbel") MU(LINEAR("\"x\"")), d, NULL, &t) == LAPLACE_OK) {
    laplace_tables_free(t);
  } else {
    CHECK_CODE(laplace_error_at(0, &e), LAPLACE_OK);
    CHECK_CODE(e.code, LAPLACE_NOT_COMPILED);
    CHECK(strcmp(laplace_error_unit(0), "gumbel-plain") == 0);
    CHECK(strcmp(laplace_error_data(0), "{\"missing_parts\": [\"law\"]}") == 0);
  }
  laplace_data_free(d);
  return TEST_RESULT;
}
