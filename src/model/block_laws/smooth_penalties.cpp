// Independent coefficients with a smooth symmetric law of heavy tails.
#include "mapped_penalty.hpp"

#include <laplace/distrib/cauchy.hpp>

namespace laplace::model::detail_block {

penalty_pointer smooth_penalty(const std::string& law, const shared_numbers& n) {
  if (law == "cauchy") return repeated_law<distrib::cauchy_distrib>(n);
  if (law == "student_t1") return repeated_law<distrib::student_t1_distrib>(n);
  if (law == "student_t2") return repeated_law<distrib::student_t2_distrib>(n);
  if (law == "pseudohuber") return repeated_law<distrib::pseudohuber_distrib>(n);
  return nullptr;
}

}  // namespace laplace::model::detail_block
