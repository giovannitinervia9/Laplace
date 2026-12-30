/* The data and the models that the C programs share, and how they read tables. */
#ifndef LAPLACE_TESTS_C_MODELS_H
#define LAPLACE_TESTS_C_MODELS_H

#include "check.h"

#define ROWS 120
#define LEVELS 12

#define RESPONSE(column, law) \
  "{\"format\": 1, \"response\": {\"columns\": [\"" column "\"], \"distrib\": {\"name\": \"" law "\"}}, "
#define MU(terms) "\"parameters\": {\"mu\": {\"terms\": [{\"kind\": \"intercept\"}, " terms "]}}}"
#define LINEAR(columns) "{\"kind\": \"linear\", \"columns\": [" columns "]}"
#define BY_GROUP "{\"kind\": \"random\", \"grouping\": \"g\", \"columns\": [\"1\"]}"

#define REGRESSION RESPONSE("y", "gaussian1") MU(LINEAR("\"x\""))
#define GROUPS RESPONSE("y", "gaussian1") MU(LINEAR("\"x\"") ", " BY_GROUP)
#define COUNTS RESPONSE("count", "poisson") MU(LINEAR("\"x\"") ", " BY_GROUP)
#define CANDIDATES                                                                                        \
  RESPONSE("y", "gaussian1") MU("{\"kind\": \"random\", \"grouping\": \"g\", \"columns\": [\"1\"], \"hyper\": " \
                                "{\"sd\": {\"state\": \"candidates\", \"values\": [0.125, 0.25, 0.5]}}}")
#define SMOOTH RESPONSE("y", "gaussian1") MU("{\"kind\": \"smooth\", \"column\": \"x\", \"dimension\": 8}")
#define YEO_JOHNSON \
  "{\"format\": 1, \"response\": {\"kind\": \"yeo_johnson\", \"columns\": [\"signed_y\"], \"distrib\": {\"name\": \"gaussian1\"}}, " \
  MU(LINEAR("\"x\""))

typedef struct test_data {
  double y[ROWS], x[ROWS], count[ROWS], signed_y[ROWS];
  int32_t g[ROWS];
} test_data;

static inline void fill(test_data* d) {
  int i;
  for (i = 0; i < ROWS; ++i) {
    d->x[i] = (i % 24) / 24.0;
    d->g[i] = i % LEVELS + 1;
    d->y[i] = 1 + 2 * d->x[i] + 0.4 * ((d->g[i] * 5) % LEVELS - 5.5) / 5.5 + 0.7 * ((i * 7919) % 101) / 101.0 - 0.35;
    d->signed_y[i] = d->y[i] - 2.0;
    d->count[i] = (i * 31 + 3 * (i % 24)) % 7;
  }
}

static inline laplace_data* data_of(const test_data* d) {
  static const char* const labels[LEVELS] = {"g01", "g02", "g03", "g04", "g05", "g06", "g07", "g08", "g09", "g10", "g11", "g12"};
  laplace_data* out = NULL;
  laplace_array v = {NULL, LAPLACE_FLOAT64, ROWS, 8};
  CHECK_CODE(laplace_data_create(&out), LAPLACE_OK);
  v.data = d->y;
  CHECK_CODE(laplace_data_add_column(out, "y", &v), LAPLACE_OK);
  v.data = d->x;
  CHECK_CODE(laplace_data_add_column(out, "x", &v), LAPLACE_OK);
  v.data = d->count;
  CHECK_CODE(laplace_data_add_column(out, "count", &v), LAPLACE_OK);
  v.data = d->signed_y;
  CHECK_CODE(laplace_data_add_column(out, "signed_y", &v), LAPLACE_OK);
  v.data = d->g, v.element = LAPLACE_INT32, v.stride = 4;
  CHECK_CODE(laplace_data_add_factor(out, "g", &v, 1, labels, LEVELS), LAPLACE_OK);
  return out;
}

static inline int find_table(const laplace_tables* t, const char* name) {
  laplace_table_info info;
  int i;
  for (i = 0; i < laplace_tables_count(t); ++i)
    if (laplace_table_describe(t, i, &info) == 0 && strcmp(info.name, name) == 0) return i;
  return -1;
}

static inline int64_t rows_of(const laplace_tables* t, const char* table) {
  laplace_table_info info = {NULL, 0, 0};
  const int at = find_table(t, table);
  if (at >= 0) CHECK_CODE(laplace_table_describe(t, at, &info), LAPLACE_OK);
  return info.rows;
}

/* the column, all null when there is none, which is a failure */
static inline laplace_column column_of(const laplace_tables* t, const char* table, const char* column) {
  laplace_column c = {NULL, NULL, NULL};
  laplace_table_info info;
  const int at = find_table(t, table);
  if (at >= 0 && laplace_table_describe(t, at, &info) == 0) {
    int64_t j;
    for (j = 0; j < info.columns; ++j)
      if (laplace_table_column(t, at, j, &c) == 0 && strcmp(c.name, column) == 0) return c;
  }
  ++failures, printf("no column `%s` in the table `%s`\n", column, table);
  c.name = NULL, c.numbers = NULL, c.texts = NULL;
  return c;
}

/* the row of a table with the columns `name`, `text` and `number`; -1 without it */
static inline int64_t row_named(const laplace_tables* t, const char* table, const char* name) {
  const laplace_column names = column_of(t, table, "name");
  int64_t i;
  for (i = 0; names.texts && i < rows_of(t, table); ++i)
    if (strcmp(names.texts[i], name) == 0) return i;
  ++failures, printf("no row `%s` in the table `%s`\n", name, table);
  return -1;
}

static inline double number_named(const laplace_tables* t, const char* table, const char* name) {
  const int64_t i = row_named(t, table, name);
  return i < 0 ? -1 : column_of(t, table, "number").numbers[i];
}

static inline const char* text_named(const laplace_tables* t, const char* table, const char* name) {
  const int64_t i = row_named(t, table, name);
  return i < 0 ? "" : column_of(t, table, "text").texts[i];
}

static inline laplace_fitted* fit_of(const char* model, const laplace_data* d) {
  laplace_fitted* fit = NULL;
  CHECK_CODE(laplace_fit(model, d, NULL, NULL, NULL, &fit), LAPLACE_OK);
  CHECK(fit != NULL);
  return fit;
}

/* a question on one fit; null after an error, which is a failure */
static inline laplace_tables* ask(const laplace_fitted* fit, const char* request, const laplace_data* d) {
  laplace_tables* out = NULL;
  CHECK_CODE(laplace_query(&fit, 1, request, d, NULL, NULL, &out), LAPLACE_OK);
  return out;
}

#endif
