// The row and outer passes of the Student t copula, compiled once: declared extern here, instantiated in
// test_student_copula_inst.cpp and test_student_copula_inst_<outer3|outer4>.cpp.
#pragma once

#include "copula_instances.hpp"

#include <laplace/distrib/mvstudent_t1.hpp>

namespace copula_test_inst {
using student_copula_law =
    laplace::distrib::elliptical_copula_distrib<laplace::distrib::mvstudent_t1_distrib<corr>,
                                                laplace::distrib::gaussian1_distrib, laplace::distrib::gamma1_distrib>;
}  // namespace copula_test_inst

LAPLACE_TEST_COPULA_ALL(extern, copula_test_inst::student_copula_law)
