/* Run with KOKKOS_NUM_THREADS=many, with which Kokkos would end the process. */
#include "check.h"

int main(void) {
  CHECK_CODE(laplace_start(2), LAPLACE_INVALID_ARGUMENT);
  CHECK_TEXT(laplace_last_error(), "KOKKOS_NUM_THREADS");
  CHECK_TEXT(laplace_last_error(), "`many`");
  CHECK(laplace_threads() == 0);
  return TEST_RESULT;
}
