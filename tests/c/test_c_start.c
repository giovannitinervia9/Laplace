/* The start, and the change of the number of threads; the program ends without any other call. */
#include "check.h"

int main(void) {
  int n;
  CHECK(laplace_threads() == 0);
  CHECK_CODE(laplace_start(-1), LAPLACE_INVALID_ARGUMENT);
  CHECK_CODE(laplace_start(513), LAPLACE_INVALID_ARGUMENT);
  CHECK_TEXT(laplace_last_error(), "513");
  CHECK(laplace_threads() == 0);

  CHECK_CODE(laplace_start(4), LAPLACE_OK);
  n = laplace_threads();
  CHECK(n == 4 || n == 1); /* 1: a Kokkos without threads */
  CHECK_CODE(laplace_start(4), LAPLACE_OK);
  CHECK_CODE(laplace_start(0), LAPLACE_OK);
  if (n == 1) { /* it cannot change, and says so */
    CHECK_CODE(laplace_start(3), LAPLACE_OTHER_START);
    CHECK_TEXT(laplace_last_error(), "no OpenMP");
    CHECK(laplace_threads() == 1);
    return TEST_RESULT;
  }
  CHECK_CODE(laplace_start(3), LAPLACE_OK);
  CHECK(laplace_threads() == 3);
  CHECK_CODE(laplace_start(0), LAPLACE_OK);
  CHECK(laplace_threads() == 3);
  CHECK_CODE(laplace_start(513), LAPLACE_INVALID_ARGUMENT);
  CHECK(laplace_threads() == 3);
  CHECK_CODE(laplace_start(n), LAPLACE_OK);
  CHECK(laplace_threads() == n);
  return TEST_RESULT;
}
