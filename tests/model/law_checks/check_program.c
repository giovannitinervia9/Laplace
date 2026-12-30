/* Checks a compiled law library in its own process through the C interface. */
#include <laplace/c/laplace.h>

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void step(const char* check, void* user) {
  (void)user;
  printf("step: %s\n", check);
  fflush(stdout);
}

static laplace_column column(const laplace_tables* t, const char* table, const char* name, int64_t* rows) {
  laplace_table_info info;
  laplace_column c = {NULL, NULL, NULL};
  int i;
  int64_t j;
  for (i = 0; i < laplace_tables_count(t); ++i) {
    if (laplace_table_describe(t, i, &info) != LAPLACE_OK) continue;
    if (strcmp(info.name, table) != 0) continue;
    *rows = info.rows;
    for (j = 0; j < info.columns; ++j) {
      if (laplace_table_column(t, i, j, &c) != LAPLACE_OK) continue;
      if (strcmp(c.name, name) == 0) return c;
    }
  }
  printf("error: no column `%s` in table `%s`\n", name, table);
  exit(1);
}

int main(int argc, char** argv) {
  laplace_tables* t = NULL;
  laplace_column check, passed, reason;
  int64_t n = 0, i;
  int code;

  if (argc < 2) {
    fprintf(stderr, "usage: check_program <library>\n");
    return 1;
  }

  code = laplace_start(2);
  if (code != LAPLACE_OK) {
    printf("code: %d\nerror: %s\n", code, laplace_last_error());
    return 1;
  }

  code = laplace_check_law_library(argv[1], step, NULL, &t);
  if (code != LAPLACE_OK) {
    printf("code: %d\nerror: %s\n", code, laplace_last_error());
    laplace_tables_free(t);
    return 1;
  }

  check = column(t, "checks", "check", &n);
  passed = column(t, "checks", "passed", &n);
  reason = column(t, "checks", "reason", &n);
  for (i = 0; i < n; ++i) {
    if (passed.numbers[i] != 0.0)
      printf("passed: %s\n", check.texts[i]);
    else
      printf("not checked: %s: %s\n", check.texts[i], reason.texts[i]);
  }
  laplace_tables_free(t);
  return 0;
}
