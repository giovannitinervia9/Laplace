// The penalties of the multivariate power exponential over a scale matrix, one per matrix structure.
#include "block_elliptical_common.hpp"

TEST_CASE("block laws: mvpowerexp over every structure gives the penalty of the type built by hand") {
  block_test::check_structures<laplace::distrib::mvpowerexp1_distrib>("mvpowerexp", "mvgaussian", 4);
}
