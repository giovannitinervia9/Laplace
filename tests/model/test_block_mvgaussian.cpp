// The penalties of the multivariate Gaussian over a covariance, one per matrix structure.
#include "block_elliptical_common.hpp"

TEST_CASE("block laws: mvgaussian over every structure gives the penalty of the type built by hand") {
  block_test::check_structures<laplace::distrib::mvgaussian1_distrib>("mvgaussian", "mvgaussian", 4);
}
