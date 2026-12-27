/* The law of a transformed variable, from a library of compiled laws whose one unit, gaussian1-transformed, serves every map. */
#include "models.h"

#include <math.h>

#define TERMS MU(LINEAR("\"x\"") ", " BY_GROUP)
#define UNDER(map) \
  "{\"format\": 1, \"response\": {\"columns\": [\"" map "\"], \"distrib\": {\"name\": \"gaussian1\", \"transformed\": {\"name\": \"" map "\"}}}, " TERMS
#define COEFFICIENTS "{\"format\": 1, \"ask\": \"coefficients\"}"
#define UNIT "gaussian1-transformed"

/* the fit of g(X) to the column named by the map g has the coefficients of the fit of X */
static double check_same(const char* model, const laplace_data* d, const laplace_tables* of_x) {
  static const char* const columns[2] = {"estimate", "standard_error"};
  laplace_fitted* fit = fit_of(model, d);
  laplace_tables* t = ask(fit, COEFFICIENTS, NULL);
  double worst = 0;
  int64_t i;
  int k;
  CHECK(rows_of(t, "coefficients") == rows_of(of_x, "coefficients") && rows_of(t, "coefficients") >= 2 + LEVELS);
  for (k = 0; k < 2; ++k)
    for (i = 0; i < rows_of(t, "coefficients"); ++i) {
      const double a = column_of(t, "coefficients", columns[k]).numbers[i];
      const double b = column_of(of_x, "coefficients", columns[k]).numbers[i];
      CHECK(fabs(a - b) <= 1e-10);
      if (fabs(a - b) > worst) worst = fabs(a - b);
    }
  laplace_tables_free(t);
  laplace_fitted_free(fit);
  return worst;
}

int main(void) {
  test_data values;
  double exp_y[ROWS], asinh_y[ROWS];
  laplace_array v = {NULL, LAPLACE_FLOAT64, ROWS, 8};
  laplace_data* d;
  laplace_fitted* fit;
  laplace_tables* of_x;
  int i;
  fill(&values);
  d = data_of(&values);
  for (i = 0; i < ROWS; ++i) exp_y[i] = exp(values.y[i]), asinh_y[i] = asinh(values.y[i]);
  v.data = exp_y;
  CHECK_CODE(laplace_data_add_column(d, "exp", &v), LAPLACE_OK);
  v.data = asinh_y;
  CHECK_CODE(laplace_data_add_column(d, "asinh", &v), LAPLACE_OK);
  CHECK_CODE(laplace_start(2), LAPLACE_OK);

#ifdef LAWS_FILE /* the library does not hold the law */
  fit = NULL;
  CHECK_CODE(laplace_fit(UNDER("exp"), d, NULL, NULL, NULL, &fit), LAPLACE_NOT_COMPILED);
  CHECK(strcmp(laplace_error_unit(0), UNIT) == 0);
  CHECK_CODE(laplace_load_laws(LAWS_FILE, NULL), LAPLACE_OK);
#endif
  fit = fit_of(GROUPS, d);
  of_x = ask(fit, COEFFICIENTS, NULL);
  printf("largest difference: exp %.1e", check_same(UNDER("exp"), d, of_x));
  printf(", asinh %.1e\n", check_same(UNDER("asinh"), d, of_x));
  laplace_tables_free(of_x);
  laplace_fitted_free(fit);
  laplace_data_free(d);
  return TEST_RESULT;
}
