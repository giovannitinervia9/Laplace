/* The probabilities of the categories of the response, for the ordinal law and the multinomial. */
#include "models.h"

#include <math.h>

#define ASK(question) "{\"format\": 1, \"ask\": \"" question "\"}"
#define ASK_WITH(question, members) "{\"format\": 1, \"ask\": \"" question "\", " members "}"
#define PROBABILITIES "\"quantities\": [\"category_probabilities\"]"
#define CUMULATIVE                                                                                 \
  "{\"format\": 1, \"response\": {\"columns\": [\"pain\"], \"distrib\": {\"name\": \"ordinal\", " \
  "\"ordinal\": {\"type\": \"cumulative\", \"link\": {\"name\": \"logit\"}}}}, " MU(LINEAR("\"x\""))
#define SHARES                                                                                              \
  "{\"format\": 1, \"response\": {\"columns\": [\"a\", \"b\", \"c\"], \"fields\": {\"size\": \"trials\"}, " \
  "\"distrib\": {\"name\": \"multinomial\"}}, " \
  MU(LINEAR("\"x\""))

/* one column for each category, in order, whose rows sum to one; `crossed` is a row of NaN, -1 without it */
static void check_probabilities(const laplace_tables* t, const char* table, const char* const* names, int64_t rows,
                                int64_t crossed) {
  laplace_table_info info = {NULL, 0, 0};
  laplace_column c[3];
  int64_t i, k;
  CHECK_CODE(laplace_table_describe(t, 0, &info), LAPLACE_OK);
  CHECK(info.columns == 3 && info.rows == rows && strcmp(info.name, table) == 0);
  if (info.columns != 3 || info.rows != rows) return;
  for (k = 0; k < 3; ++k) {
    CHECK_CODE(laplace_table_column(t, 0, k, &c[k]), LAPLACE_OK);
    CHECK(strcmp(c[k].name, names[k]) == 0);
    if (!c[k].numbers) return;
  }
  for (i = 0; i < rows; ++i) {
    double sum = 0;
    for (k = 0; k < 3; ++k) {
      const double p = c[k].numbers[i];
      CHECK(i == crossed ? isnan(p) : p > 0 && p < 1);
      sum += p;
    }
    if (i != crossed) CHECK(fabs(sum - 1) <= 1e-14);
  }
}

int main(void) {
  static const char* const labels[3] = {"none", "mild", "severe"};
  static const char* const of_labels[3] = {"probability[none]", "probability[mild]", "probability[severe]"};
  static const char* const of_columns[3] = {"probability[a]", "probability[b]", "probability[c]"};
  static const char* const counts[3] = {"a", "b", "c"};
  double x[ROWS], n[3][ROWS], trials[ROWS], far[2] = {0.5, 0};
  int32_t pain[ROWS];
  laplace_array v = {NULL, LAPLACE_FLOAT64, ROWS, 8};
  laplace_data *d = NULL, *grid = NULL;
  laplace_fitted* fit;
  laplace_tables* t;
  int i, k;
  for (i = 0; i < ROWS; ++i) {
    const int u = (i * 37) % 60; /* the middle category grows with x, so the two slopes differ */
    x[i] = (i % 24) / 24.0;
    pain[i] = u < 20 - 10 * x[i] ? 1 : u < 35 + 5 * x[i] ? 2 : 3;
    trials[i] = 0;
    for (k = 0; k < 3; ++k) n[k][i] = 1 + (i * (k + 2)) % (3 + k), trials[i] += n[k][i];
  }
  CHECK_CODE(laplace_start(2), LAPLACE_OK);
#ifdef LAWS_FILE /* the laws that the library does not hold */
  CHECK_CODE(laplace_load_laws(LAWS_FILE, NULL), LAPLACE_OK);
#endif
  CHECK_CODE(laplace_data_create(&d), LAPLACE_OK);
  v.data = x;
  CHECK_CODE(laplace_data_add_column(d, "x", &v), LAPLACE_OK);
  for (k = 0; k < 3; ++k) {
    v.data = n[k];
    CHECK_CODE(laplace_data_add_column(d, counts[k], &v), LAPLACE_OK);
  }
  v.data = trials;
  CHECK_CODE(laplace_data_add_column(d, "trials", &v), LAPLACE_OK);
  v.data = pain, v.element = LAPLACE_INT32, v.stride = 4;
  CHECK_CODE(laplace_data_add_factor(d, "pain", &v, 1, labels, 3), LAPLACE_OK);

  if ((fit = fit_of(CUMULATIVE, d)) != NULL) {
    laplace_column names, estimates;
    double slope[2] = {0, 0};
    int found = 0;
    int64_t j;
    t = ask(fit, ASK_WITH("fitted_values", PROBABILITIES), NULL);
    check_probabilities(t, "fitted_values", of_labels, ROWS, -1);
    laplace_tables_free(t);

    /* far enough on the side where the second threshold falls below the first */
    t = ask(fit, ASK("coefficients"), NULL);
    names = column_of(t, "coefficients", "label"), estimates = column_of(t, "coefficients", "estimate");
    for (j = 0; names.texts && estimates.numbers && j < rows_of(t, "coefficients"); ++j)
      if (strcmp(names.texts[j], "x") == 0 && found < 2) slope[found++] = estimates.numbers[j];
    laplace_tables_free(t);
    CHECK(found == 2 && slope[0] != slope[1]);
    far[1] = slope[1] < slope[0] ? 1e3 : -1e3;
    CHECK_CODE(laplace_data_create(&grid), LAPLACE_OK);
    v.data = far, v.element = LAPLACE_FLOAT64, v.stride = 8, v.length = 2;
    CHECK_CODE(laplace_data_add_column(grid, "x", &v), LAPLACE_OK);
    t = ask(fit, ASK_WITH("prediction", PROBABILITIES), grid);
    check_probabilities(t, "prediction", of_labels, 2, 1);
    laplace_tables_free(t);
    laplace_fitted_free(fit);
  }
  if ((fit = fit_of(SHARES, d)) != NULL) {
    t = ask(fit, ASK_WITH("fitted_values", PROBABILITIES), NULL);
    check_probabilities(t, "fitted_values", of_columns, ROWS, -1);
    laplace_tables_free(t);
    t = ask(fit, ASK_WITH("prediction", PROBABILITIES), d);
    check_probabilities(t, "prediction", of_columns, ROWS, -1);
    laplace_tables_free(t);
    laplace_fitted_free(fit);
  }
  laplace_data_free(grid);
  laplace_data_free(d);
  return TEST_RESULT;
}
