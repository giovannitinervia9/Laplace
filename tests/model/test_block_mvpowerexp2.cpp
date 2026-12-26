// The penalties of the multivariate power exponential over its inverse, one per matrix structure.
#include "block_elliptical_common.hpp"

TEST_CASE("block laws: mvpowerexp2 over every structure gives the penalty of the type built by hand") {
  block_test::check_structures<laplace::distrib::mvpowerexp2_distrib, true>("mvpowerexp2", "mvgaussian2", 4);
}
