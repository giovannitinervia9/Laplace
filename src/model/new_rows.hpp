// What new rows must have before they are written in the coordinates of a fit. Private to src/model.
#pragma once

#include <laplace/model/plain_lowering.hpp>

#include <cstdint>
#include <vector>

namespace laplace::model::detail_lowering {

// Refuses the columns of `fitted.columns` that `data` does not have, has of another kind or width, or without a value or
// with an infinite one in one of `rows`.
void check_new_columns(const lowered_model& fitted, const data_table& data, const std::vector<std::int64_t>& rows);

}  // namespace laplace::model::detail_lowering
