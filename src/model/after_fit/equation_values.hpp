// The hyperparameters of the law of a block at other rows. Private to src/model.
#pragma once

#include "../fit_setup.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace laplace::model::detail_fit {

struct rows_of_equations {
  std::vector<std::vector<numbers>> weights;  // [hyperparameter][column of its equation][row]; empty for one without an equation
};

bool has_equations(const penalized_block& b);
// the weights of the fit: a row for each copy of the block
rows_of_equations equations_of_fit(const penalized_block& b);
// the same at rows of new data
rows_of_equations equations_at(const fitted_model_data& f, const penalized_block& b, const data_table& data,
                               const std::vector<std::int64_t>& rows);
// the hyperparameters on their free scale in one of these rows; those without an equation have the value of the fit
numbers free_values(const fitted_model_data& f, const penalized_block& b, const rows_of_equations& at, std::size_t row);

}  // namespace laplace::model::detail_fit
