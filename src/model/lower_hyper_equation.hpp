// The equation of a hyperparameter: its columns at the levels of a grouping, and the penalty terms that read them.
#pragma once

#include <laplace/model/penalty_lowering.hpp>

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace laplace::model::detail_lowering {

// A column of an equation, with a number per level.
struct hyper_column {
  std::string value;           // the declared value that it belongs to; empty: the equation itself
  std::string term, label;     // of its coefficient; both empty for an offset
  std::optional<double> held;  // the value of the coefficient, 1 for an offset; not set: it is estimated
  std::vector<double> weights;
};

struct hyper_columns {
  std::vector<hyper_column> columns;
  std::vector<std::string> decisions;
  lowered_model model;
};

// The columns of an equation at these rows, one row per level. Throws model_error, whose sentence calls it `name`.
hyper_columns lower_hyper_equation(const model_content& model, const data_table& data, const term_sum& equation,
                                   const std::string& name, const std::vector<std::int64_t>& rows);

// The terms of a block with equations, from those that make_block_penalty_terms() makes without them. `first_outer` is the
// outer coordinate of the first of the `coordinates` of lowered_penalties, and `free_outer` one above all those in use.
std::vector<engine::penalty_term> terms_with_equations(const penalized_block& block, std::vector<engine::penalty_term> own,
                                                       int first_outer, int free_outer);

}  // namespace laplace::model::detail_lowering
