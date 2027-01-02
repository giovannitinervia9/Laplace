/// \file
/// The information of a few rows of a block added to the block's sum, on the host: a plain function, so that its loops are
/// compiled once and not with every law.
#pragma once

#include <cstddef>

namespace laplace::engine::detail_rows {

// How many rows of a block are added together.
inline constexpr int rows_summed_together = 4;

// The fewest slots of a block for which rows are added together. Measured against the loop over the pairs of entries of one
// row (gcc 14.2 -O3 without -march, one thread, blocks of 25 rows): at 4, 5, 6 and 8 slots it takes 1.6, 2.0, 2.3 and 4.1
// times less with one predictor, 1.3, 1.5, 1.8 and 2.2 with two, 0.6, 0.8, 1.4 and 1.7 with four; at 102 slots 8 to 11.
inline constexpr int fewest_slots_summed_together = 6;

// The numbers of `work` for rows of `slots` slots and `pairs` pairs of predictors: the values x, the values times the weights,
// and the informations.
constexpr std::size_t information_rows_doubles(int slots, int pairs) {
  return static_cast<std::size_t>(rows_summed_together) * static_cast<std::size_t>(2 * slots + pairs);
}

// Adds to H, the lower triangle by rows, the information of `rows` rows, 1 to rows_summed_together:
//   H(s, t) += sum_k x_k(s) w_k(r(s), r(t)) x_k(t),   t <= s < slots,
// with x_k(s) = x[k slots + s] the number by which row k multiplies the coefficient of slot s, r(s) = predictor[s] the linear
// predictor that it enters, of `predictors`, and w_k the information of row k in its predictors, packed on sorted pairs
// (packed_pair) from information[k pairs]. `weighted` holds rows times slots numbers.
void add_information_of_rows(int rows, int slots, int predictors, const int* predictor, const double* x,
                             const double* information, double* weighted, double* H);

}  // namespace laplace::engine::detail_rows
