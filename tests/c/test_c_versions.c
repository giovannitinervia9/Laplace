/* The versions, and what may be called before the start. */
#include "check.h"

int main(void) {
  CHECK(laplace_interface_version() == LAPLACE_INTERFACE_VERSION);
  CHECK(strcmp(laplace_library_version(), EXPECTED_VERSION) == 0);
  CHECK(laplace_description_format() == 1);
  CHECK(laplace_device() == EXPECTED_DEVICE);
  CHECK(laplace_threads() == 0);
  CHECK(strcmp(laplace_last_error(), "") == 0);
  CHECK(laplace_error_count() == 0);
  return TEST_RESULT;
}
