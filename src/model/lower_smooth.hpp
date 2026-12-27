// The basis, the constraint and the penalty of a smooth. Private to src/model.
#pragma once

#include <laplace/basis/bspline.hpp>
#include <laplace/engine/row_design.hpp>
#include <laplace/model/plain_lowering.hpp>

#include <vector>

namespace laplace::model::detail_lowering {

// The rows and the matrices of one curve; `first`, `curves`, `by` and the names of `smooth` are left to the caller.
struct smooth_rows {
  lowered_smooth smooth;
  engine::design_entries rows;  // of predictor 0, the coefficients counted from zero
};

// The splines of a margin that is not periodic. The differences of the coefficients leave polynomials free only when the
// knots past the ends are equally spaced too; the curves on the interval are the same.
basis::bspline_basis_owner spline_of(const lowered_margin& m);

// `x` holds the values of each margin's column. `without_constant` takes the constant function out of the span.
// `common_to_margins` sums the penalties of the margins into one matrix. `by_factor` says that the rows are divided among
// the curves of several levels: each then has mean zero over all the rows, those of the other levels too.
// Throws std::invalid_argument, or a model_error without a place, when the basis cannot be built.
smooth_rows make_smooth_rows(const std::vector<smooth_margin>& margins, const std::vector<std::vector<double>>& x,
                             bool without_constant, bool common_to_margins = false, bool by_factor = false);

// The rows of the same curve at other values: the ends of the basis and the constraint are those of `smooth`.
engine::design_entries smooth_rows_at(const lowered_smooth& smooth, const std::vector<std::vector<double>>& x);

// For each matrix S of `smooth.penalty`, a factor R by rows of `smooth.columns` numbers, R'R = S. It is made from the basis and the
// constraint, not from S, so that R b is zero up to rounding where the curve of b has no penalty.
std::vector<std::vector<double>> smooth_penalty_factors(const lowered_smooth& smooth);

}  // namespace laplace::model::detail_lowering
