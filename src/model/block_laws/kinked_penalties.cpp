// Independent coefficients whose log-density has a kink: the lasso, the elastic net and the power exponential.
#include "mapped_penalty.hpp"

namespace laplace::model::detail_block {

penalty_pointer kinked_penalty(const std::string& law, const shared_numbers& n) {
  if (law == "laplace1") return repeated_law<distrib::laplace1_distrib>(n);
  if (law == "laplace2") return repeated_law<distrib::laplace2_distrib>(n);
  if (law == "enet") return repeated_law<distrib::enet_distrib>(n);
  if (law == "powerexp") return repeated_law<distrib::powerexp_distrib>(n);
  return nullptr;
}

}  // namespace laplace::model::detail_block
