// The plain forms of bernoulli and binomial in the catalogue against their lists.
#include "catalogue_form_common.hpp"

#include <laplace/distrib/bernoulli.hpp>
#include <laplace/distrib/binomial.hpp>

namespace {
using namespace catalogue_form_test;

// a logit of the mean; `size` trials per row, read by the law from the first data column when `trials` is true
small_model share_model(bool trials) {
  small_model a = log_mean_model(200, 10, 41, [&](auto& r, double mu) {
    double y = 0.0;
    for (int t = 0; t < (trials ? 6 : 1); ++t) y += r.unif() < mu / (1.0 + mu);
    return y;
  });
  a.spec.nodes[0].link = laplace::bijector::scalar_bijector{laplace::bijector::scalar_bijector_map::logit};
  if (trials) a.spec.data_column = {std::vector<double>(200, 6.0)}, a.spec.distrib_data = {0};
  return a;
}
}  // namespace

TEST_CASE("compiled forms: bernoulli and binomial, plain") {
  check_plain<ld::bernoulli_distrib>("bernoulli", share_model(false));
  check_plain<ld::binomial_distrib>("binomial", share_model(true));
}
