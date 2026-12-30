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
// the curves of several levels: each then has mean zero over all the rows, those of the other levels too. It is also said of a smooth
// whose free part is on the criterion, because the constant on the criterion then stands for the mean of the curve.
// Throws std::invalid_argument, or a model_error without a place, when the basis cannot be built.
smooth_rows make_smooth_rows(const std::vector<smooth_margin>& margins, const std::vector<std::vector<double>>& x,
                             bool without_constant, bool common_to_margins = false, bool by_factor = false);

// The rows of the same curve at other values: the ends of the basis and the constraint are those of `smooth`. `curve` is the curve of
// each row, which matters where each has a transform of its own; empty: all are of the first one.
engine::design_entries smooth_rows_at(const lowered_smooth& smooth, const std::vector<std::vector<double>>& x,
                                      const std::vector<int>& curve = {});

// The smooth that a term of the model reads, by its equation and its term, a shared curve at any of its places; null: none.
const lowered_smooth* smooth_of(const lowered_model& low, const std::string& equation, const std::string& term);

// The columns that a term reads the smooth at, one for each margin.
std::vector<std::string> columns_of(const lowered_smooth& smooth, const std::string& equation, const std::string& term);

// For each matrix S of `smooth.penalty`, a factor R by rows of `smooth.columns` numbers, R'R = S. It is made from the basis and the
// constraint, not from S, so that R b is zero up to rounding where the curve of b has no penalty.
std::vector<std::vector<double>> smooth_penalty_factors(const lowered_smooth& smooth);

// Puts the coefficients that no penalty reaches first, as lowered_smooth::free_columns says, and makes the other functions orthogonal
// to them over the rows of their curve. The free functions are orthogonal there and have mean square one. `rows` are those of
// `smooth`, which has no dropped function, multiplied by the number of `by`; `curve` is the curve of each row, empty for one curve.
// smooth_rows_at() then gives the new rows.
// Returns a curve whose rows do not tell its free functions apart, and -1 when there is none.
int separate_free_part(lowered_smooth& smooth, const engine::design_entries& rows, const std::vector<int>& curve, int curves);

// How many functions of a curve no penalty reaches, such as its line.
int free_function_count(const lowered_smooth& smooth);

// The sum over the curves of 1/2 log det(F'F / n), F the free functions of `smooth` on the n rows of a curve: orthonormal in the
// coefficients of the basis. `rows` has the coefficients counted from zero over all the curves. What `lost` (by row; empty: nothing)
// gives with some multiple is taken out of the free functions first.
double free_part_constant(const lowered_smooth& smooth, const engine::design_entries& rows, const std::vector<double>& lost);

}  // namespace laplace::model::detail_lowering
