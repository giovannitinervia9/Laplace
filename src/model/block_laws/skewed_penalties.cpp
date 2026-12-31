// Independent coefficients with a smooth asymmetric law.
#include "mapped_penalty.hpp"
#include "positive_law_penalty.hpp"

#include <laplace/distrib/gumbel.hpp>
#include <laplace/distrib/log_gamma1.hpp>
#include <laplace/distrib/skewnormal.hpp>

namespace laplace::model::detail_block {

penalty_pointer skewed_penalty(const std::string& law, const shared_numbers& n) {
  if (law == "gumbel") return repeated_law<distrib::gumbel_distrib>(n);
  if (law == "log_gamma1") return positive_law<distrib::log_gamma1_distrib>(n);
  if (law == "skewnormal") return repeated_law<distrib::skewnormal_distrib>(n);
  return nullptr;
}

}  // namespace laplace::model::detail_block
