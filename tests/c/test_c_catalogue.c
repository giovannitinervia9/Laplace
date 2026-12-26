/* The catalogue as tables, and how tables are read. */
#include "check.h"

#include <math.h>
#include <stdlib.h>

/* The column of a table, both by name; fails the test when there is none. */
static laplace_column column(const laplace_tables* t, const char* table, const char* name, int64_t* rows) {
  laplace_table_info info;
  laplace_column c = {NULL, NULL, NULL};
  int i;
  int64_t j;
  for (i = 0; i < laplace_tables_count(t); ++i) {
    CHECK_CODE(laplace_table_describe(t, i, &info), LAPLACE_OK);
    if (strcmp(info.name, table) != 0) continue;
    *rows = info.rows;
    for (j = 0; j < info.columns; ++j) {
      CHECK_CODE(laplace_table_column(t, i, j, &c), LAPLACE_OK);
      CHECK((c.numbers == NULL) != (c.texts == NULL));
      if (strcmp(c.name, name) == 0) return c;
    }
  }
  printf("no column `%s` in a table `%s`\n", name, table);
  exit(1);
}

int main(void) {
  laplace_tables* t = NULL;
  laplace_table_info info;
  laplace_column names, lower, upper, link, law, start, unit, cpu;
  int64_t n = 0, i, found = 0, units = 0;
  const char* p;

  CHECK_CODE(laplace_catalogue(&t), LAPLACE_OK);
  CHECK(laplace_tables_count(t) == 4);
  CHECK_CODE(laplace_table_describe(t, 4, &info), LAPLACE_INVALID_ARGUMENT);
  CHECK_CODE(laplace_table_describe(t, -1, &info), LAPLACE_INVALID_ARGUMENT);
  CHECK_CODE(laplace_table_column(t, 0, 99, &names), LAPLACE_INVALID_ARGUMENT);
  CHECK_TEXT(laplace_last_error(), "`laws`");
  CHECK_CODE(laplace_table_column(t, 0, -1, &names), LAPLACE_INVALID_ARGUMENT);

  names = column(t, "laws", "name", &n);
  start = column(t, "laws", "has_start_value", &n);
  lower = column(t, "laws", "support_lower", &n);
  CHECK(n >= 32); /* the laws of one number alone are 32 */
  for (i = 0; i < n; ++i) {
    if (i) CHECK(strcmp(names.texts[i - 1], names.texts[i]) < 0);
    if (strcmp(names.texts[i], "gamma1") == 0) CHECK(lower.numbers[i] == 0 && start.numbers[i] == 1), ++found;
  }
  CHECK(found == 1);

  law = column(t, "parameters", "law", &n);
  names = column(t, "parameters", "name", &n);
  lower = column(t, "parameters", "lower", &n);
  upper = column(t, "parameters", "upper", &n);
  link = column(t, "parameters", "default_link", &n);
  for (i = found = 0; i < n; ++i)
    if (strcmp(law.texts[i], "gamma1") == 0) {
      CHECK(strcmp(names.texts[i], found ? "phi" : "mu") == 0);
      CHECK(lower.numbers[i] == 0 && upper.numbers[i] == HUGE_VAL && strcmp(link.texts[i], "log") == 0);
      ++found;
    }
  CHECK(found == 2);

  names = column(t, "data_fields", "meaning", &n);
  CHECK(n > 0);

  /* every unit that the build names has its form here */
  unit = column(t, "forms", "unit", &n);
  cpu = column(t, "forms", "cpu", &n);
  for (p = EXPECTED_UNITS; *p; p += strcspn(p, ","), p += *p == ',', ++units) {
    const size_t length = strcspn(p, ",");
    for (i = found = 0; i < n; ++i) found += strlen(unit.texts[i]) == length && strncmp(unit.texts[i], p, length) == 0;
    if (found != 1) printf("unit %.*s\n", (int)length, p);
    CHECK(found == 1);
  }
  CHECK(n == units);
  for (i = 0; i < n; ++i) CHECK(cpu.numbers[i] == (laplace_device() == LAPLACE_CPU));
  laplace_tables_free(t);
  return TEST_RESULT;
}
