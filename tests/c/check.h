/* The checks of the C programs: each failure is printed, and main() returns TEST_RESULT. */
#ifndef LAPLACE_TESTS_C_CHECK_H
#define LAPLACE_TESTS_C_CHECK_H

#include <laplace/c/laplace.h>

#include <stdio.h>
#include <string.h>

static int failures = 0;

#define CHECK(condition)                                                                                      \
  ((condition) ? (void)0                                                                                      \
               : (void)(++failures, printf("%s:%d: %s\n  last error: %s\n", __FILE__, __LINE__, #condition, \
                                           laplace_last_error())))
#define CHECK_CODE(call, expected)                                                                               \
  do {                                                                                                           \
    const int code_ = (call);                                                                                    \
    if (code_ != (expected))                                                                                     \
      ++failures, printf("%s:%d: %s\n  returned %d, not %d: %s\n", __FILE__, __LINE__, #call, code_, (expected), \
                         laplace_last_error());                                                                  \
  } while (0)
#define CHECK_TEXT(value, part)                                                                                       \
  do {                                                                                                                \
    const char* value_ = (value);                                                                                     \
    if (!strstr(value_, (part)))                                                                                      \
      ++failures, printf("%s:%d: %s\n  is `%s`, without `%s`\n", __FILE__, __LINE__, #value, value_, (part)); \
  } while (0)
#define TEST_RESULT (failures ? (printf("%d failed\n", failures), 1) : 0)

#endif
