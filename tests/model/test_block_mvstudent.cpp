// The penalties of the multivariate Student t over a scale matrix, one per matrix structure.
#include "block_elliptical_common.hpp"

TEST_CASE("block laws: mvstudent over every structure gives the penalty of the type built by hand") {
  block_test::check_structures<laplace::distrib::mvstudent_t1_distrib>("mvstudent", "mvgaussian", 4);
}
