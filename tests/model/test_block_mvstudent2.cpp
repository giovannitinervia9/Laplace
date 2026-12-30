// The penalties of the multivariate Student t over its inverse, one per matrix structure.
#include "block_elliptical_common.hpp"

TEST_CASE("block laws: mvstudent2 over every structure gives the penalty of the type built by hand") {
  block_test::check_structures<laplace::distrib::mvstudent_t2_distrib, true>("mvstudent2", "mvgaussian2", 4);
}
