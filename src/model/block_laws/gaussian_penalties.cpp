// Independent Gaussian and logistic coefficients.
#include "mapped_penalty.hpp"

#include <laplace/distrib/gaussian3.hpp>
#include <laplace/distrib/logistic.hpp>

namespace laplace::model::detail_block {

penalty_pointer gaussian_penalty(const std::string& law, const shared_numbers& n) {
  if (law == "gaussian1") return repeated_law<distrib::gaussian1_distrib>(n);
  if (law == "gaussian2") return repeated_law<distrib::gaussian2_distrib>(n);
  if (law == "gaussian3") return repeated_law<distrib::gaussian3_distrib>(n);
  if (law == "logistic") return repeated_law<distrib::logistic_distrib>(n);
  return nullptr;
}

}  // namespace laplace::model::detail_block
