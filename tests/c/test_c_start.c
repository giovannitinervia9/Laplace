/* The start: once, with one number of threads; the program ends without any other call. */
#include "check.h"

int main(void) {
  int n;
  CHECK(laplace_threads() == 0);
  CHECK_CODE(laplace_start(-1), LAPLACE_INVALID_ARGUMENT);
  CHECK_CODE(laplace_start(1025), LAPLACE_INVALID_ARGUMENT);
  CHECK_TEXT(laplace_last_error(), "1025");
  CHECK(laplace_threads() == 0);

  CHECK_CODE(laplace_start(4), LAPLACE_OK);
  n = laplace_threads();
  CHECK(n == 4 || n == 1); /* 1: a Kokkos without threads */
  CHECK_CODE(laplace_start(4), LAPLACE_OK);
  CHECK_CODE(laplace_start(0), LAPLACE_OK);
  CHECK_CODE(laplace_start(3), LAPLACE_OTHER_START);
  CHECK_TEXT(laplace_last_error(), "restart the process");
  CHECK(laplace_threads() == n);
  return TEST_RESULT;
}
