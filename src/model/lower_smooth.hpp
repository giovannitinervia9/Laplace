// The basis, the constraint and the penalty of a smooth. Private to src/model.
#pragma once

#include <laplace/engine/row_design.hpp>
#include <laplace/model/plain_lowering.hpp>

#include <vector>

namespace laplace::model::detail_lowering {

// The rows and the matrices of one curve; `first`, `curves`, `by` and the names of `smooth` are left to the caller.
struct smooth_rows {
  lowered_smooth smooth;
  engine::design_entries rows;  // of predictor 0, the coefficients counted from zero
};

// `x` holds the values of each margin's column. `without_constant` takes the constant function out of the span.
// Throws std::invalid_argument, or a model_error without a place, when the basis cannot be built.
smooth_rows make_smooth_rows(const std::vector<smooth_margin>& margins, const std::vector<std::vector<double>>& x,
                             bool without_constant);

// The rows of the same curve at other values: the ends of the basis and the constraint are those of `smooth`.
engine::design_entries smooth_rows_at(const lowered_smooth& smooth, const std::vector<std::vector<double>>& x);

}  // namespace laplace::model::detail_lowering
