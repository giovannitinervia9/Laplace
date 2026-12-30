// The quantiles of the response of a row when the parameters of its law are not known exactly. Private to src/model.
#pragma once

#include "row_laws.hpp"

#include <string>
#include <vector>

namespace laplace::model::detail_fit {

// The laws of the rows at the estimates, and how far from them their parameters may be.
struct uncertain_laws {
  const engine::unit_law_operations* operations = nullptr;
  engine::row_distrib_instance law;
  engine::unit_law_rows units;        // n rows of P parameters, at the estimates
  std::vector<map_description> link;  // by parameter: `value` is its image under this map; identity: the parameter as the law reads it
  numbers lower, upper;               // by parameter: the ends of its open domain, as the law reads it
  std::vector<numbers> value;         // by parameter and then by row: the centres of the Gaussian law
  numbers covariance;                 // of that law, n x P x P by rows
};

struct predictive_quantiles {
  numbers value;                     // by row; NaN where there is none
  std::vector<std::string> because;  // by row: why it is NaN; empty for a row with a NaN among its numbers
};

// By row, the smallest q with E[F(q)] >= `probability`: F is the distribution function of the law of the row, and the mean is
// over the Gaussian law of its parameters. The integral has a relative error of 1e-4 at most of the smaller tail, judged by a
// finer rule; a row where this is not reached has no value. The law must give quantiles and probabilities.
predictive_quantiles predictive_quantiles_of(const uncertain_laws& laws, double probability);

}  // namespace laplace::model::detail_fit
