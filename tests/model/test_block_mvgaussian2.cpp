// The penalties of the multivariate Gaussian over a precision, one per matrix structure.
#include "block_elliptical_common.hpp"

TEST_CASE("block laws: mvgaussian2 over every structure gives the penalty of the type built by hand") {
  block_test::check_structures<laplace::distrib::mvgaussian2_distrib, true>("mvgaussian2", "mvgaussian2", 4);
}
