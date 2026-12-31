// Independent coefficients with a smooth asymmetric law, or with the law of the logarithm of a positive variable.
#include "mapped_penalty.hpp"
#include "positive_law_penalty.hpp"

#include <laplace/distrib/gaussian2.hpp>
#include <laplace/distrib/gumbel.hpp>
#include <laplace/distrib/log_gamma1.hpp>
#include <laplace/distrib/log_weibull.hpp>
#include <laplace/distrib/skewnormal.hpp>

namespace laplace::model::detail_block {

penalty_pointer skewed_penalty(const std::string& law, const shared_numbers& n) {
  if (law == "gaussian2" && n->free_location) return positive_law<distrib::gaussian2_distrib>(n);  // of a lognormal variable
  if (law == "gumbel") return repeated_law<distrib::gumbel_distrib>(n);
  if (law == "log_gamma1") return positive_law<distrib::log_gamma1_distrib>(n);
  if (law == "log_weibull") return positive_law<distrib::log_weibull_distrib>(n);
  if (law == "skewnormal") return repeated_law<distrib::skewnormal_distrib>(n);
  return nullptr;
}

}  // namespace laplace::model::detail_block
