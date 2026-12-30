// Windowed form against constant truncation for student_t1 and student_t2.
#include "window_form_common.hpp"

#include <laplace/distrib/student_t1.hpp>
#include <laplace/distrib/student_t2.hpp>

using namespace window_form_test;

TEST_CASE("window form: student_t1") {
  constexpr double bound[3][6] = {{8, 9, 8, 8, 8, 8}, {8, 8, 10, 32, 55, 300}, {8, 8, 8, 8, 8, 8}};
  compare_window_form<ld::student_t1_distrib>("student_t1", {{0, 1, 5}, {2, 0.4, 1.5}, {-10, 3, 40}}, bound);
}

TEST_CASE("window form: student_t2") {
  constexpr double bound[3][6] = {{8, 8, 8, 8, 8, 8}, {8, 8, 14, 18, 71, 330}, {8, 8, 8, 8, 8, 8}};
  compare_window_form<ld::student_t2_distrib>("student_t2", {{0, 1, 5}, {2, 0.4, 2.5}, {-10, 3, 40}}, bound);
}
