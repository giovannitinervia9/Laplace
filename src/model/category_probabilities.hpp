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

// Their derivatives in the parameters on row i, given the probabilities: a row per category, a number per parameter.
std::vector<double> category_probability_derivatives(const lowered_model& fitted,
                                                     const std::vector<std::vector<double>>& read,
                                                     const std::vector<std::vector<double>>& probabilities, std::size_t i);

}  // namespace laplace::model::detail_fit
