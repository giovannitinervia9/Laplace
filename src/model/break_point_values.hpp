// The value of a break-point term, for the rows of a fit, for new rows and for its curve. Private to src/model.
#pragma once

#include <laplace/model/plain_lowering.hpp>

#include <vector>

namespace laplace::model::detail_fit {

// What one break-point adds at z, and its derivatives in the change, in the jump of `slope_and_jump` and in the position. The
// level that jumps has no derivative in the position: 0 here, the position taken as known.
struct break_point_value {
  double value = 0.0, in_change = 0.0, in_jump = 0.0, in_position = 0.0;
};
// `effects`: the change, the jump if the kind has both, the position
inline break_point_value break_point_value_at(break_point_change kind, const double* effects, double z) {
  const bool both = kind == break_point_change::slope_and_jump;
  const double beyond = z - effects[both ? 2 : 1];
  if (!(beyond > 0.0)) return {beyond * 0.0};  // NaN if a number is missing
  if (kind == break_point_change::jump) return {effects[0], 1.0};
  return {effects[0] * beyond + (both ? effects[1] : 0.0), beyond, both ? 1.0 : 0.0, -effects[0]};
}

// Adds the break-point terms of `low` to the offsets of its predictors, at the coordinates `x`, whose effects of the subjects
// are deviations. `new_rows`: `low` is of lower_new_rows(), whose shared coefficients have a value for each row.
// Break-points at places common to all the rows have columns in the design instead: write_change_columns() makes them.
void add_break_points(lowered_model& low, const std::vector<double>& x, bool new_rows);

bool has_common_break_points(const lowered_model& low);
// The coordinate of a place common to all the rows, `k` from zero; -1: it has none.
int working_coordinate(const lowered_break_point& b, int k);
// What is added to the coordinate `j` to have the number that it is: the place, for the coordinate of one; 0 for every other.
double place_of_coordinate(const lowered_model& low, int j);
// Turns the columns of the changes, which hold the values of their equations, into those at the places of `low`. The column
// of the place of a slope is its derivative at the coordinates `x`; that of a jump, whose coordinate is 0 in every fit, is
// written for the coordinates `counted`, and is the change of the predictor over one interval between values of the column.
void write_change_columns(lowered_model& low, const std::vector<double>& x, const std::vector<int>& counted = {});

}  // namespace laplace::model::detail_fit
