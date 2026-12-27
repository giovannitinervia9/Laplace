// The probabilities of the categories of a discrete vector response. Private to src/model.
#pragma once

#include <laplace/model/plain_lowering.hpp>

#include <vector>

namespace laplace::model::detail_fit {

// The probabilities of the categories by category and row, from the parameters that the law reads (`read`, by
// parameter and row, on the scale of their links). Throws a model_error with `not_applicable` for a law without
// categories.
std::vector<std::vector<double>> category_probabilities(const lowered_model& fitted,
                                                        const std::vector<std::vector<double>>& read);

}  // namespace laplace::model::detail_fit
