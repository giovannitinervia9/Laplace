/* Every question on a fitted model, and the refusals. */
#include "models.h"

#include <math.h>

#define ASK(question) "{\"format\": 1, \"ask\": \"" question "\"}"
#define ASK_WITH(question, members) "{\"format\": 1, \"ask\": \"" question "\", " members "}"
#define JOINED                                                                                                         \
  RESPONSE("y", "gamma1")                                                                                              \
  "\"parameters\": {\"mu\": {\"terms\": [{\"kind\": \"intercept\"}, " LINEAR("\"x\"")                                  \
  ", {\"kind\": \"block_coordinate\", \"block\": \"u\", \"coordinate\": \"level\"}]}, "                                \
  "\"phi\": {\"terms\": [{\"kind\": \"intercept\"}, "                                                                  \
  "{\"kind\": \"block_coordinate\", \"block\": \"u\", \"coordinate\": \"spread\"}]}}, "                                \
  "\"blocks\": {\"u\": {\"by\": \"g\", \"coordinates\": [{\"name\": \"level\", \"law\": {\"name\": \"student_t1\"}}, " \
  "{\"name\": \"spread\", \"law\": {\"name\": \"gaussian1\"}}], "                                                      \
  "\"coupling\": {\"name\": \"gaussian\", \"correlation\": {\"name\": \"unstructured_correlation\"}}}}}"
#define JOINED_T                                                                                                       \
  RESPONSE("y", "gamma1")                                                                                              \
  "\"parameters\": {\"mu\": {\"terms\": [{\"kind\": \"intercept\"}, " LINEAR("\"x\"")                                  \
  ", {\"kind\": \"block_coordinate\", \"block\": \"u\", \"coordinate\": \"level\"}]}, "                                \
  "\"phi\": {\"terms\": [{\"kind\": \"intercept\"}, "                                                                  \
  "{\"kind\": \"block_coordinate\", \"block\": \"u\", \"coordinate\": \"spread\"}]}}, "                                \
  "\"blocks\": {\"u\": {\"by\": \"g\", \"coordinates\": [{\"name\": \"level\", \"law\": {\"name\": \"student_t1\"}}, " \
  "{\"name\": \"spread\", \"law\": {\"name\": \"gaussian1\"}}], "                                                      \
  "\"coupling\": {\"name\": \"student\", \"correlation\": {\"name\": \"unstructured_correlation\"}}}}}"

static const struct {
  const char* request;
  int reads_data;
} requests[] = {
    {ASK("coefficients"), 0},
    {ASK("effects"), 0},
    {ASK_WITH("coefficients", "\"covariance\": \"conditional\""), 0},
    {ASK_WITH("effects", "\"covariance\": \"conditional\""), 0},
    {ASK_WITH("constant_parameters", "\"covariance\": \"with_criterion_uncertainty\""), 0},
    {ASK("hyperparameters"), 0},
    {ASK("hyper_values"), 0},
    {ASK_WITH("hyper_values", "\"level\": 0.9"), 0},
    {ASK("hyper_values_of_data"), 1},
    {ASK("constant_parameters"), 0},
    {ASK("correlations"), 0},
    {ASK_WITH("correlations", "\"interval\": {\"level\": 0.9}, \"standard_deviations\": true"), 0},
    {ASK("rows"), 0},
    {ASK("certificate"), 0},
    {ASK("plan"), 0},
    {ASK("likelihood"), 0},
    {ASK("description"), 0},
    {ASK("decisions"), 0},
    {ASK("starts"), 0},
    {ASK_WITH("covariance", "\"kind\": \"conditional\", \"terms\": [\"linear(x)\"]"), 0},
    {ASK_WITH("covariance", "\"kind\": \"with_criterion_uncertainty\""), 0},
    {ASK_WITH("covariance", "\"hyper_equations\": true"), 0},
    {ASK("selection"), 0},
    {ASK("criterion_covariance"), 0},
    {ASK_WITH("linear_combinations",
              "\"combinations\": [[{\"equation\": \"mu\", \"term\": \"linear(x)\", \"name\": \"x\", \"weight\": 1}], "
              "[{\"equation\": \"mu\", \"term\": \"linear(x)\", \"name\": \"x\", \"weight\": 2}]], "
              "\"covariance\": \"conditional\""),
     0},
    {ASK_WITH("fitted_values", "\"quantities\": [\"parameters\", \"link_values\"]"), 0},
    {ASK_WITH("fitted_values", "\"quantities\": [{\"kind\": \"parameters\"}, \"mean\", {\"kind\": \"quantile\", \"probability\": 0.5}]"), 0},
    {ASK("residuals"), 0},
    {ASK_WITH("simulation", "\"draws\": 2, \"seed\": 0"), 1},
    {ASK_WITH("prediction", "\"effects\": \"at_zero\", \"new_levels\": \"at_zero\", \"missing\": \"drop_rows\""), 1},
    {ASK_WITH("prediction", "\"effects\": \"averaged_over_law\""), 1},
    {ASK_WITH("prediction", "\"standard_errors\": true"), 1},
    {ASK_WITH("prediction", "\"covariance\": \"conditional\""), 1},
    {ASK_WITH("prediction", "\"quantities\": [{\"kind\": \"predictive_quantile\", \"probability\": 0.5}]"), 1},
    {ASK_WITH("term_curve", "\"equation\": \"mu\", \"term\": \"linear(x)\""), 1},
    {ASK_WITH("term_curve", "\"equation\": \"mu\", \"terms\": [\"intercept\", \"linear(x)\"]"), 1},
    {ASK_WITH("term_curve", "\"equation\": \"mu\", \"term\": \"linear(x)\", \"covariance\": \"conditional\""), 1},
    {ASK_WITH("working_residuals", "\"equation\": \"mu\""), 1},
    {ASK("degrees_of_freedom"), 0},
    {ASK("term_tests"), 0},
    {ASK_WITH("information_criteria", "\"observations\": 12"), 0},
    {ASK_WITH("information_criterion_comparison", "\"observations\": 12"), 0},
    {ASK("wald_intervals"), 0},
    {ASK_WITH("wald_intervals", "\"interval\": {\"covariance\": \"with_criterion_uncertainty\", \"level\": 0.9}"), 0},
    {ASK_WITH("confidence_intervals", "\"of\": [{\"equation\": \"sigma\"}], \"interval\": {\"statistic\": \"lrt\"}"), 1},
    {ASK_WITH("profile", "\"equation\": \"sigma\", \"level\": 0.9, \"points\": 3, \"iteration_budget\": 40"), 1},
};

static void refused(const laplace_fitted* const* fits, int count, const char* request, const laplace_data* d, int code,
                    const char* part) {
  laplace_tables* t = NULL;
  CHECK_CODE(laplace_query(fits, count, request, d, NULL, NULL, &t), code);
  CHECK(t == NULL);
  CHECK_TEXT(laplace_last_error(), part);
}

static void simulate_refused(const char* description, const laplace_data* d, const char* request, int code, const char* part) {
  laplace_tables* t = NULL;
  CHECK_CODE(laplace_simulate(description, d, request, &t), code);
  CHECK(t == NULL);
  CHECK_TEXT(laplace_last_error(), part);
}

/* the numbers of two columns, bit by bit */
static void same_numbers(laplace_column a, const double* b, int64_t rows) {
  CHECK(a.numbers && b && memcmp(a.numbers, b, (size_t)rows * sizeof(double)) == 0);
}

#define BAND_ROWS 90
#define BAND_MODEL(columns)                                                                                      \
  RESPONSE("y", "gaussian1")                                                                                     \
  MU(LINEAR(columns) ", {\"kind\": \"break_point\", \"column\": \"t\", \"change\": \"slope\", \"count\": 1, " \
     "\"positions\": {\"all\": [{\"kind\": \"intercept\"}]}, \"changes\": {\"all\": [{\"kind\": \"intercept\"}]}}")
#define BAND(term, columns, kind)                                                                     \
  ASK_WITH("term_band", "\"equation\": \"mu\", \"terms\": [\"" term "\", \"break_point(t)\"], "       \
                        "\"grid\": {\"t\": [3, 9.5, 17], " columns "}, \"kind\": \"" kind "\"")

static void same_band(const laplace_fitted* a, const char* request_a, const laplace_fitted* b, const char* request_b,
                      const laplace_data* d) {
  static const char* const columns[] = {"estimate", "lower", "upper"};
  laplace_tables *t = ask(a, request_a, d), *u = ask(b, request_b, d);
  int k, i;
  CHECK(rows_of(t, "term_band") == 3 && rows_of(u, "term_band") == 3);
  if (rows_of(t, "term_band") == 3 && rows_of(u, "term_band") == 3)
    for (k = 0; k < 3; ++k)
      for (i = 0; i < 3; ++i) {
        const double x = column_of(t, "term_band", columns[k]).numbers[i], y = column_of(u, "term_band", columns[k]).numbers[i];
        CHECK(fabs(x - y) <= 1e-12 * (1 + fabs(y)));
      }
  laplace_tables_free(t);
  laplace_tables_free(u);
}

/* A factor with three levels beside a break-point: as a factor, as the matrix `g` of its two columns of zeros and ones, and
   as the two numeric columns `b` and `c`. The three models are one, and so are their bands. */
static void band_with_a_matrix(void) {
  static const char* const labels[] = {"a", "b", "c"};
  double y[BAND_ROWS], x[BAND_ROWS], g[BAND_ROWS][2];
  int32_t f[BAND_ROWS];
  laplace_data* d = NULL;
  laplace_array v = {NULL, LAPLACE_FLOAT64, BAND_ROWS, 8};
  laplace_matrix m = {NULL, LAPLACE_FLOAT64, BAND_ROWS, 2, 2 * sizeof(double), sizeof(double)};
  laplace_fitted *matrix, *numeric, *factor;
  const laplace_fitted* one[1];
  int i;
  for (i = 0; i < BAND_ROWS; ++i) {
    x[i] = 20.0 * (i + 0.5) / BAND_ROWS;
    f[i] = (i * 7) % 10 < 4 ? 0 : (i * 7) % 10 < 7 ? 1 : 2;
    g[i][0] = f[i] == 1, g[i][1] = f[i] == 2;
    y[i] = 1.0 + 0.5 * x[i] - 1.2 * (x[i] > 10.0 ? x[i] - 10.0 : 0.0) + 0.8 * g[i][0] - 0.5 * g[i][1] +
           0.25 * (((i * 37 + 13) % 19) - 9.0) / 9.0;
  }
  CHECK_CODE(laplace_data_create(&d), LAPLACE_OK);
  v.data = y;
  CHECK_CODE(laplace_data_add_column(d, "y", &v), LAPLACE_OK);
  v.data = x;
  CHECK_CODE(laplace_data_add_column(d, "t", &v), LAPLACE_OK);
  v.stride = 2 * sizeof(double), v.data = &g[0][0];
  CHECK_CODE(laplace_data_add_column(d, "b", &v), LAPLACE_OK);
  v.data = &g[0][1];
  CHECK_CODE(laplace_data_add_column(d, "c", &v), LAPLACE_OK);
  m.data = g;
  CHECK_CODE(laplace_data_add_matrix(d, "g", &m, NULL, 0), LAPLACE_OK);
  v.data = f, v.element = LAPLACE_INT32, v.stride = 4;
  CHECK_CODE(laplace_data_add_factor(d, "f", &v, 0, labels, 3), LAPLACE_OK);
  matrix = fit_of(BAND_MODEL("\"t\", \"g\""), d);
  numeric = fit_of(BAND_MODEL("\"t\", \"b\", \"c\""), d);
  factor = fit_of(BAND_MODEL("\"t\", \"f\""), d);
  if (matrix && numeric && factor) {
    /* at the means of the columns, where R asks for the curve, and at other values in each row */
    same_band(matrix, BAND("linear(t, g)", "\"g\": [[0.3, 0.3], [0.3, 0.3], [0.3, 0.3]]", "likelihood_ratio"), numeric,
              BAND("linear(t, b, c)", "\"b\": [0.3, 0.3, 0.3], \"c\": [0.3, 0.3, 0.3]", "likelihood_ratio"), d);
    same_band(matrix, BAND("linear(t, g)", "\"g\": [[0.5, -1], [0, 2.5], [1e-1, 3]]", "standard_errors"), numeric,
              BAND("linear(t, b, c)", "\"b\": [0.5, 0, 0.1], \"c\": [-1, 2.5, 3]", "standard_errors"), d);
    same_band(matrix, BAND("linear(t, g)", "\"g\": [[0, 0], [0, 1], [1, 0]]", "standard_errors"), factor,
              BAND("linear(t, f)", "\"f\": [\"a\", \"c\", \"b\"]", "standard_errors"), d);
    one[0] = matrix;
    refused(one, 1, BAND("linear(t, g)", "\"g\": [[0, 0], [0], [1, 0]]", "standard_errors"), d, LAPLACE_INVALID_TEXT,
            "`grid.g[1]`: the row has length 1, and the first has length 2");
    refused(one, 1, BAND("linear(t, g)", "\"g\": [[], [], []]", "standard_errors"), d, LAPLACE_INVALID_TEXT,
            "`grid.g[0]`: the row is empty");
    refused(one, 1, BAND("linear(t, g)", "\"g\": [[0, 0], [0, \"b\"], [1, 0]]", "standard_errors"), d, LAPLACE_INVALID_TEXT,
            "`grid.g[1][1]`: expected a number, found a text");
    refused(one, 1, BAND("linear(t, g)", "\"g\": [[0, 0], [null, 0], [1, 0]]", "standard_errors"), d, LAPLACE_INVALID_TEXT,
            "`grid.g[1][0]`: expected a number, found null");
    refused(one, 1, BAND("linear(t, g)", "\"g\": [[0, 0], 1, [1, 0]]", "standard_errors"), d, LAPLACE_INVALID_TEXT,
            "`grid.g[1]`: expected an array, found a number");
    refused(one, 1, BAND("linear(t, g)", "\"g\": [0, [0, 1], [1, 0]]", "standard_errors"), d, LAPLACE_INVALID_TEXT,
            "`grid.g[1]`: expected a number, found an array");
    refused(one, 1, BAND("linear(t, g)", "\"g\": [[0, 0], [0, 1]]", "standard_errors"), d, LAPLACE_LENGTH_MISMATCH,
            "`g` has 2 rows and `t` has 3");
    refused(one, 1, BAND("linear(t, g)", "\"g\": [[0], [1], [1]]", "standard_errors"), d, LAPLACE_LENGTH_MISMATCH,
            "matrix `g` has 1 columns, and in the data of the fit it had 2");
  }
  laplace_fitted_free(matrix);
  laplace_fitted_free(numeric);
  laplace_fitted_free(factor);
  laplace_data_free(d);
}

int main(void) {
  test_data values;
  laplace_data* d;
  laplace_fitted *groups, *regression, *counts, *regression_of_counts, *counts_by_ml;
  const laplace_fitted *one[1], *two[2], *other_way[2], *hole[2], *of_counts[2];
  laplace_tables *t, *u;
  size_t k;
  int64_t i, j, n;

  fill(&values);
  d = data_of(&values);
  CHECK_CODE(laplace_start(2), LAPLACE_OK);
  groups = fit_of(GROUPS, d);
  regression = fit_of(REGRESSION, d);
  counts = fit_of(COUNTS, d);
  if (!groups || !regression || !counts) return 1;
  one[0] = groups;
  two[0] = regression, two[1] = groups;
  other_way[0] = groups, other_way[1] = regression;
  hole[0] = regression, hole[1] = NULL;

  for (k = 0; k < sizeof requests / sizeof requests[0]; ++k) {
    t = ask(groups, requests[k].request, requests[k].reads_data ? d : NULL);
    CHECK(laplace_tables_count(t) >= 1);
    laplace_tables_free(t);
    refused(one, 1, requests[k].request, requests[k].reads_data ? NULL : d, LAPLACE_INVALID_ARGUMENT, "new_data");
  }

  /* a covariance is symmetric, with a column for each name */
  t = ask(groups, ASK("covariance"), NULL);
  n = rows_of(t, "names");
  CHECK(n >= 2 && rows_of(t, "values") == n);
  for (i = 0; i < n; ++i)
    for (j = 0; j <= i; ++j) {
      laplace_column a, b;
      const int at = find_table(t, "values");
      CHECK_CODE(laplace_table_column(t, at, i, &a), LAPLACE_OK);
      CHECK_CODE(laplace_table_column(t, at, j, &b), LAPLACE_OK);
      CHECK(a.numbers[j] == b.numbers[i]);
      if (i == j) CHECK(a.numbers[i] > 0);
    }
  laplace_tables_free(t);

  /* linear combinations: scaling a combination by 2 scales its estimate by 2 and its variance by 4 */
  t = ask(groups,
          ASK_WITH("linear_combinations",
                   "\"combinations\": [[{\"equation\": \"mu\", \"term\": \"linear(x)\", \"name\": \"x\", \"weight\": 1}], "
                   "[{\"equation\": \"mu\", \"term\": \"linear(x)\", \"name\": \"x\", \"weight\": 2}]], "
                   "\"covariance\": \"conditional\""),
          NULL);
  CHECK(rows_of(t, "estimates") == 2);
  CHECK(rows_of(t, "values") == 2);
  if (rows_of(t, "estimates") == 2 && rows_of(t, "values") == 2) {
    const double e1 = column_of(t, "estimates", "estimate").numbers[0];
    const double e2 = column_of(t, "estimates", "estimate").numbers[1];
    const double v11 = column_of(t, "values", "1").numbers[0];
    const double v22 = column_of(t, "values", "2").numbers[1];
    CHECK(fabs(e2 - 2.0 * e1) <= 1e-12 * fabs(2.0 * e1));
    CHECK(v11 > 0 && fabs(v22 - 4.0 * v11) <= 1e-12 * fabs(4.0 * v11));
  }
  laplace_tables_free(t);

  /* the prediction on the data of the fit is the fitted values */
  t = ask(counts, ASK("fitted_values"), NULL);
  u = ask(counts, ASK("prediction"), d);
  CHECK(rows_of(t, "fitted_values") == ROWS && rows_of(u, "prediction") == ROWS);
  same_numbers(column_of(t, "fitted_values", "mu"), column_of(u, "prediction", "mu").numbers, ROWS);
  laplace_tables_free(t);
  laplace_tables_free(u);

  /* the likelihood of a model with integrated coefficients, and of one without */
  t = ask(groups, ASK("likelihood"), NULL);
  CHECK(rows_of(t, "likelihood") == 2);
  if (rows_of(t, "likelihood") == 2) {
    CHECK(strcmp(column_of(t, "likelihood", "kind").texts[0], "marginal") == 0);
    CHECK(strcmp(column_of(t, "likelihood", "kind").texts[1], "conditional") == 0);
  }
  CHECK(strcmp(text_named(t, "criterion", "kind"), "laplace_marginal") == 0);
  laplace_tables_free(t);

  /* information criteria: one fit below the other */
  t = NULL;
  CHECK_CODE(laplace_query(two, 2, ASK("information_criteria"), NULL, NULL, NULL, &t), LAPLACE_OK);
  if ((n = rows_of(t, "information_criteria")) > 0) {
    int64_t at = 0;
    const laplace_column fit = column_of(t, "information_criteria", "fit");
    CHECK(fit.numbers[0] == 1 && fit.numbers[n - 1] == 2);
    for (k = 0; k < 2; ++k) {
      const int64_t rows = rows_of(u = ask(two[k], ASK("information_criteria"), NULL), "information_criteria");
      laplace_table_info info;
      CHECK(at + rows <= n);
      CHECK_CODE(laplace_table_describe(u, 0, &info), LAPLACE_OK);
      for (j = 1; at + rows <= n && j < info.columns; ++j) {
        laplace_column a, b;
        CHECK_CODE(laplace_table_column(t, 0, j, &a), LAPLACE_OK);
        CHECK_CODE(laplace_table_column(u, 0, j, &b), LAPLACE_OK);
        CHECK(strcmp(a.name, b.name) == 0);
        if (b.numbers) CHECK(memcmp(a.numbers + at, b.numbers, (size_t)rows * sizeof(double)) == 0);
        for (i = 0; b.texts && i < rows; ++i) CHECK(strcmp(a.texts[at + i], b.texts[i]) == 0);
      }
      at += rows;
      laplace_tables_free(u);
    }
    CHECK(at == n);
  } else {
    CHECK(n > 0);
  }
  laplace_tables_free(t);

  /* two fits in one table, and the test of the variance of the groups */
  t = NULL, u = NULL;
  CHECK_CODE(laplace_query(two, 2, ASK("information_criterion_comparison"), NULL, NULL, NULL, &t), LAPLACE_OK);
  CHECK(rows_of(t, "information_criterion_comparison") == 2);
  CHECK_CODE(laplace_query(two, 2, ASK("likelihood_ratio_test"), NULL, NULL, NULL, &u), LAPLACE_OK);
  CHECK(rows_of(u, "likelihood_ratio_test") == 1);
  if (rows_of(u, "likelihood_ratio_test") == 1) {
    CHECK(strcmp(column_of(u, "likelihood_ratio_test", "reference").texts[0], "0.5 chi-squared(0) + 0.5 chi-squared(1)") == 0);
    CHECK(column_of(u, "likelihood_ratio_test", "p_value").numbers[0] <= 1);
  }
  laplace_tables_free(t);
  laplace_tables_free(u);

  /* the same test for counts, whose regression has nothing to integrate */
  regression_of_counts = fit_of(RESPONSE("count", "poisson") MU(LINEAR("\"x\"")), d);
  counts_by_ml = fit_of(RESPONSE("count", "poisson") "\"parameters\": {\"mu\": {\"terms\": [{\"kind\": \"intercept\", \"role\": "
                        "\"on_criterion\"}, {\"kind\": \"linear\", \"columns\": [\"x\"], \"role\": \"on_criterion\"}, " BY_GROUP "]}}}", d);
  of_counts[0] = regression_of_counts, of_counts[1] = counts_by_ml;
  t = ask(regression_of_counts, ASK("likelihood"), NULL);
  CHECK(strcmp(text_named(t, "criterion", "kind"), "penalized_likelihood") == 0);
  laplace_tables_free(t);
  t = NULL;
  CHECK_CODE(laplace_query(of_counts, 2, ASK("likelihood_ratio_test"), NULL, NULL, NULL, &t), LAPLACE_OK);
  CHECK(rows_of(t, "likelihood_ratio_test") == 1);
  if (rows_of(t, "likelihood_ratio_test") == 1) {
    CHECK(strcmp(column_of(t, "likelihood_ratio_test", "estimation").texts[0], "ml") == 0);
    CHECK(strcmp(column_of(t, "likelihood_ratio_test", "reference").texts[0], "0.5 chi-squared(0) + 0.5 chi-squared(1)") == 0);
  }
  laplace_tables_free(t);
  /* its profile, without a marginal criterion: the ends are 1.96^2 / 2 above the minimum */
  t = ask(regression_of_counts, ASK_WITH("profile", "\"equation\": \"mu\", \"term\": \"linear(x)\", \"name\": \"x\", \"points\": 1"), d);
  CHECK(rows_of(t, "points") >= 3 && rows_of(t, "interval") == 1);
  if ((n = rows_of(t, "points")) >= 3) {
    CHECK(fabs(column_of(t, "points", "criterion_difference").numbers[0] - 1.9207294) <= 1e-6);
    CHECK(fabs(column_of(t, "points", "signed_root").numbers[n - 1] - 1.9599640) <= 1e-6);
  }
  laplace_tables_free(t);
  of_counts[1] = counts;
  refused(of_counts, 2, ASK("likelihood_ratio_test"), NULL, LAPLACE_NOT_APPLICABLE, "only one of the two integrates");
  laplace_fitted_free(regression_of_counts);
  laplace_fitted_free(counts_by_ml);

  /* the description of a fit is a description */
  t = ask(groups, ASK("description"), NULL);
  u = NULL;
  if (t) CHECK_CODE(laplace_check(column_of(t, "description", "text").texts[0], d, NULL, &u), LAPLACE_OK);
  laplace_tables_free(t);
  laplace_tables_free(u);

  /* the Wald interval of one coefficient is the same in the two questions */
  t = ask(regression, ASK("wald_intervals"), NULL);
  u = ask(regression, ASK_WITH("confidence_intervals", "\"of\": [{\"equation\": \"mu\", \"term\": \"linear(x)\", \"name\": \"x\"}]"), d);
  CHECK(rows_of(u, "intervals") == 1);
  n = rows_of(t, "intervals");
  for (i = 0, j = -1; i < n; ++i)
    if (strcmp(column_of(t, "intervals", "name").texts[i], "x") == 0) j = i;
  CHECK(j >= 0);
  if (j >= 0 && rows_of(u, "intervals") == 1) {
    const double lower = column_of(t, "intervals", "lower").numbers[j], other = column_of(u, "intervals", "lower").numbers[0];
    CHECK(fabs(lower - other) <= 1e-12 * fabs(lower));
  }
  laplace_tables_free(t);
  laplace_tables_free(u);

  /* a common break of slope: confidence_intervals without `interval` uses the likelihood ratio */
  {
    double bp_y[80], bp_t[80];
    laplace_data* bp_d = NULL;
    laplace_array v = {NULL, LAPLACE_FLOAT64, 80, 8};
    laplace_fitted* bp_fit = NULL;
    const char* const bp_model =
        RESPONSE("y", "gaussian1")
        MU(LINEAR("\"t\"") ", {\"kind\": \"break_point\", \"column\": \"t\", \"change\": \"slope\", \"count\": 1, "
           "\"positions\": {\"all\": [{\"kind\": \"intercept\"}]}, \"changes\": {\"all\": [{\"kind\": \"intercept\"}]}}");
    for (i = 0; i < 80; ++i) {
      const double tv = 20.0 * (i + 0.5) / 80.0;
      const double noise = 0.25 * (((i * 37 + 13) % 19) - 9.0) / 9.0;
      bp_t[i] = tv;
      bp_y[i] = 1.0 + 0.5 * tv - 1.2 * (tv > 10.0 ? tv - 10.0 : 0.0) + noise;
    }
    CHECK_CODE(laplace_data_create(&bp_d), LAPLACE_OK);
    v.data = bp_y;
    CHECK_CODE(laplace_data_add_column(bp_d, "y", &v), LAPLACE_OK);
    v.data = bp_t;
    CHECK_CODE(laplace_data_add_column(bp_d, "t", &v), LAPLACE_OK);
    bp_fit = fit_of(bp_model, bp_d);
    if (bp_fit) {
      const laplace_fitted* bp_one[1];
      bp_one[0] = bp_fit;
      t = NULL;
      CHECK_CODE(laplace_query(
                     bp_one, 1,
                     ASK_WITH("confidence_intervals",
                              "\"of\": [{\"equation\": \"mu.position[1]\", \"term\": \"intercept\", \"name\": \"intercept\"}]"),
                     bp_d, NULL, NULL, &t),
                 LAPLACE_OK);
      CHECK(rows_of(t, "intervals") == 1);
      if (rows_of(t, "intervals") == 1) {
        CHECK(strcmp(column_of(t, "intervals", "lower_state").texts[0], "found") == 0);
        CHECK(column_of(t, "intervals", "note").texts != NULL);
      }
      laplace_tables_free(t);
      t = NULL;
      CHECK_CODE(laplace_query(bp_one, 1, ASK_WITH("break_point_test", "\"equation\": \"mu\", \"column\": \"t\""),
                               bp_d, NULL, NULL, &t),
                 LAPLACE_OK);
      CHECK(rows_of(t, "break_point_test") == 1);
      if (rows_of(t, "break_point_test") == 1) {
        CHECK(column_of(t, "break_point_test", "break_points").numbers[0] == 1);
        CHECK(strcmp(column_of(t, "break_point_test", "method").texts[0], "score") == 0);
      }
      laplace_tables_free(t);
      refused(bp_one, 1, ASK_WITH("break_point_test", "\"equation\": \"mu\", \"column\": \"t\", "
                                                      "\"least_distinct_values_per_segment\": 60"),
              bp_d, LAPLACE_NOT_APPLICABLE, "at least 60 different values on each side");
      t = NULL;
      CHECK_CODE(laplace_query(bp_one, 1,
                               ASK_WITH("term_band", "\"equation\": \"mu\", \"terms\": [\"linear(t)\", \"break_point(t)\"], "
                                                     "\"grid\": {\"t\": [3, 9.5, 17]}, \"kind\": \"likelihood_ratio\""),
                               bp_d, NULL, NULL, &t),
                 LAPLACE_OK);
      CHECK(rows_of(t, "term_band") == 3);
      if (rows_of(t, "term_band") == 3)
        for (i = 0; i < 3; ++i) {
          const double estimate = column_of(t, "term_band", "estimate").numbers[i];
          CHECK(column_of(t, "term_band", "lower").numbers[i] < estimate);
          CHECK(column_of(t, "term_band", "upper").numbers[i] > estimate);
          CHECK(column_of(t, "term_band", "note").texts[i][0] == '\0');
        }
      laplace_tables_free(t);
      refused(bp_one, 1, ASK_WITH("term_band", "\"equation\": \"mu\", \"terms\": [\"break_point(t)\"]"), bp_d, LAPLACE_INVALID_TEXT,
              "grid");
      laplace_fitted_free(bp_fit);
    }
    laplace_data_free(bp_d);
  }

  band_with_a_matrix();

  /* refusals */
  refused(one, 1, ASK_WITH("fitted_values", "\"quantities\": [\"category_probabilities\"]"), NULL,
          LAPLACE_NOT_APPLICABLE, "`gaussian1` has no categories");
  refused(one, 1, ASK_WITH("fitted_values", "\"quantities\": [\"probabilities\"]"), NULL,
          LAPLACE_INVALID_TEXT, "category_probabilities");
  refused(one, 1, ASK_WITH("fitted_values", "\"quantities\": [\"quantile\"]"), NULL, LAPLACE_INVALID_TEXT, "`probability`");
  refused(one, 1, ASK_WITH("fitted_values", "\"quantities\": [{\"kind\": \"probability_at_most\"}]"), NULL, LAPLACE_INVALID_TEXT,
          "bound");
  refused(one, 1, ASK_WITH("prediction", "\"quantities\": [{\"kind\": \"mean\", \"bound\": 1}]"), d, LAPLACE_INVALID_TEXT, "bound");
  refused(one, 1, ASK_WITH("fitted_values", "\"quantities\": [{\"kind\": \"quantile\", \"probability\": 2}]"), NULL,
          LAPLACE_INVALID_NUMBER, "from 0 to 1");
  refused(one, 1, ASK_WITH("prediction", "\"quantities\": [\"predictive_quantile\"]"), d, LAPLACE_INVALID_TEXT, "`probability`");
  refused(one, 1, ASK_WITH("fitted_values", "\"quantities\": [{\"kind\": \"predictive_quantile\", \"probability\": 0.5}]"), NULL,
          LAPLACE_NOT_APPLICABLE, "explanatory variables");
  refused(one, 1, ASK_WITH("residuals", "\"kind\": \"deviance\""), NULL, LAPLACE_INVALID_TEXT, "pearson");
  refused(one, 1, ASK_WITH("residuals", "\"seed\": 9007199254740993"), NULL, LAPLACE_INVALID_TEXT, "seed");
  refused(one, 1, ASK_WITH("simulation", "\"seed\": 1"), d, LAPLACE_INVALID_TEXT, "draws");
  refused(one, 1, ASK_WITH("simulation", "\"draws\": 0, \"seed\": 1"), d, LAPLACE_INVALID_TEXT, "draws");
  refused(one, 1, ASK_WITH("simulation", "\"draws\": 1, \"seed\": 1, \"effects\": \"new\""), d, LAPLACE_INVALID_TEXT, "drawn");
  refused(one, 1, ASK_WITH("simulation", "\"draws\": 1, \"seed\": 1"), NULL, LAPLACE_INVALID_ARGUMENT, "reads data");
  refused(one, 1, ASK_WITH("confidence_intervals", "\"interval\": {}"), d, LAPLACE_INVALID_TEXT, "of");
  refused(one, 1, ASK_WITH("wald_intervals", "\"interval\": {\"statistic\": \"rao\"}"), NULL, LAPLACE_INVALID_TEXT, "score");
  refused(one, 1, ASK_WITH("wald_intervals", "\"interval\": {\"statistic\": \"lrt\"}"), NULL, LAPLACE_NOT_APPLICABLE, "");
  refused(one, 1, ASK_WITH("correlations", "\"interval\": {\"statistic\": \"lrt\"}"), NULL, LAPLACE_NOT_APPLICABLE, "Wald");
  refused(one, 1, ASK("coefficient"), NULL, LAPLACE_INVALID_TEXT, "coefficients");
  refused(one, 1, ASK_WITH("coefficients", "\"bogus\": 1"), NULL, LAPLACE_INVALID_TEXT, "bogus");
  refused(one, 1, "{\"format\": 1}", NULL, LAPLACE_INVALID_TEXT, "ask");
  refused(one, 1, "{\"ask\": \"rows\"}", NULL, LAPLACE_INVALID_TEXT, "format");
  refused(one, 1, "{\"format\": 99, \"ask\": \"rows\"}", NULL, LAPLACE_INVALID_TEXT, "format");
  refused(one, 1, "", NULL, LAPLACE_INVALID_TEXT, "");
  refused(one, 1, ASK_WITH("prediction", "\"effects\": \"none\""), d, LAPLACE_INVALID_TEXT, "at_zero");
  refused(one, 1, ASK_WITH("profile", "\"equation\": \"sigma\", \"level\": 2"), d, LAPLACE_INVALID_NUMBER, "");
  refused(one, 1, ASK_WITH("covariance", "\"kind\": \"with_uncertainty\""), NULL, LAPLACE_INVALID_TEXT, "conditional");
  refused(one, 1,
          ASK_WITH("linear_combinations",
                   "\"combinations\": [[{\"equation\": \"mu\", \"term\": \"linear(x)\", \"name\": \"x\"}]]"),
          NULL, LAPLACE_INVALID_TEXT, "weight");
  refused(one, 1,
          ASK_WITH("linear_combinations",
                   "\"combinations\": [[{\"equation\": \"mu\", \"term\": \"linear(x)\", \"name\": \"sd\", \"of_term\": \"intercept\", "
                   "\"label\": \"intercept\", \"weight\": 1}]]"),
          NULL, LAPLACE_UNKNOWN_NAME, "has an equation");
  refused(one, 1, ASK_WITH("covariance", "\"kind\": \"conditional\", \"hyper_equations\": true"), NULL, LAPLACE_NOT_APPLICABLE,
          "their equations");
  refused(one, 1, ASK_WITH("coefficients", "\"covariance\": \"joint\""), NULL, LAPLACE_INVALID_TEXT, "conditional");
  refused(one, 1, ASK("component_probabilities"), NULL, LAPLACE_NOT_APPLICABLE, "no components");
  refused(one, 1, ASK("state_probabilities"), NULL, LAPLACE_NOT_APPLICABLE, "no components");
  refused(one, 1, ASK_WITH("state_probabilities", "\"given\": \"later_rows\""), NULL, LAPLACE_INVALID_TEXT, "rows_so_far");
  refused(one, 1, ASK("transition_probabilities"), d, LAPLACE_NOT_APPLICABLE, "no hidden states");
  refused(two, 2, ASK("coefficients"), NULL, LAPLACE_INVALID_ARGUMENT, "takes 1");
  refused(two, 1, ASK("likelihood_ratio_test"), NULL, LAPLACE_NOT_APPLICABLE, "takes 2 fitted models");
  refused(other_way, 2, ASK("likelihood_ratio_test"), NULL, LAPLACE_NOT_APPLICABLE, "the larger one does not have");
  refused(two, 0, ASK("coefficients"), NULL, LAPLACE_INVALID_ARGUMENT, "`count` is 0");
  refused(hole, 2, ASK("information_criteria"), NULL, LAPLACE_INVALID_ARGUMENT, "fit 2 is null");

  /* simulation without a fit */
  t = NULL;
  CHECK_CODE(laplace_simulate(
                 REGRESSION, d,
                 "{\"format\": 1, \"draws\": 2, \"seed\": 1, \"values\": ["
                 "{\"parameter\": \"mu\", \"term\": \"intercept\", \"label\": \"intercept\", \"value\": 1}, "
                 "{\"parameter\": \"mu\", \"term\": \"linear(x)\", \"label\": \"x\", \"value\": 2}, "
                 "{\"parameter\": \"sigma\", \"term\": \"intercept\", \"label\": \"intercept\", \"value\": 0.5}]}",
                 &t),
             LAPLACE_OK);
  CHECK(rows_of(t, "simulation") == ROWS);
  CHECK(column_of(t, "simulation", "draw[2]").numbers != NULL);
  laplace_tables_free(t);
  simulate_refused(REGRESSION, d,
                   "{\"format\": 1, \"draws\": 2, \"seed\": 1, \"values\": ["
                   "{\"parameter\": \"mu\", \"term\": \"intercept\", \"label\": \"intercept\", \"value\": 1}, "
                   "{\"parameter\": \"mu\", \"term\": \"linear(x)\", \"label\": \"x\", \"value\": 2}]}",
                   LAPLACE_MISSING_STATEMENT, "sigma");
  simulate_refused(REGRESSION, d, "{\"format\": 1, \"draws\": 2, \"seed\": 1}", LAPLACE_INVALID_TEXT, "values");
  simulate_refused(REGRESSION, d,
                   "{\"format\": 1, \"draws\": 2, \"seed\": 1, \"new_levels\": \"at_zero\", \"values\": []}",
                   LAPLACE_INVALID_TEXT, "new_levels");
  simulate_refused(REGRESSION, NULL, "{\"format\": 1, \"draws\": 2, \"seed\": 1, \"values\": []}", LAPLACE_INVALID_ARGUMENT,
                   "data");

  /* effects joined by a Gaussian coupling */
  {
    laplace_fitted* joined = fit_of(JOINED, d);
    if (joined) {
      t = ask(joined, ASK("correlations"), NULL);
      CHECK(rows_of(t, "correlations") == 1);
      if (rows_of(t, "correlations") == 1) {
        const double r = column_of(t, "correlations", "estimate").numbers[0];
        CHECK(r > -1.0 && r < 1.0);
      }
      laplace_tables_free(t);
      laplace_fitted_free(joined);
    }
  }

  /* effects joined by a Student t coupling */
  {
    laplace_fitted* joined = fit_of(JOINED_T, d);
    if (joined) {
      t = ask(joined, ASK("correlations"), NULL);
      CHECK(rows_of(t, "correlations") == 1);
      if (rows_of(t, "correlations") == 1) {
        const double r = column_of(t, "correlations", "estimate").numbers[0];
        CHECK(r > -1.0 && r < 1.0);
      }
      laplace_tables_free(t);
      laplace_fitted_free(joined);
    }
  }

  laplace_fitted_free(groups);
  laplace_fitted_free(regression);
  laplace_fitted_free(counts);
  laplace_data_free(d);
  return TEST_RESULT;
}
