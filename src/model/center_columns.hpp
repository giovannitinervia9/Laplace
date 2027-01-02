// Centering of penalized columns in a lowered model. Private to src/model.
#pragma once

#include "shared_rules.hpp"

#include <laplace/model/model_plan.hpp>
#include <laplace/model/plain_lowering.hpp>

#include <map>
#include <optional>
#include <utility>
#include <vector>

namespace laplace::model::detail_lowering {

// Subtracts the means in the design of `spec`. Where a row lacks one of the columns, as with a sparse matrix, the blocks of the term in that
// predictor become one block with an entry for every column.
void subtract_means(engine::row_model_spec& spec, const std::vector<lowered_term>& terms,
                    const std::vector<lowered_centered_columns>& centered);

// Finds the penalized columns whose origin changes the fit, records their means in `low.centered` and subtracts them. Returns, for each constant
// that takes the shift, the coefficients and minus their means.
std::map<int, std::vector<std::pair<int, double>>> center_penalized_columns(
    lowered_model& low, const std::vector<std::optional<coordinate_role>>& roles);

}  // namespace laplace::model::detail_lowering
