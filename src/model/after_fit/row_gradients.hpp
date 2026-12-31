// The first derivatives in the coefficients of what each row of new data has. Private to src/model.
#pragma once

#include "../fit_setup.hpp"

#include <cstddef>
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace laplace::model::detail_fit {

using coefficient_weights = std::map<int, double>;  // by coordinate, of one row

struct row_gradients {
  // by parameter of row_parameters() and then by row: of the parameter as the law reads it, and of its link value; `link` is
  // empty where link_values_of_rows() is
  std::vector<std::vector<coefficient_weights>> read, link;
  std::vector<std::string> no_error_because;  // by row: why a weight above is NaN
};

// `low` and `model` are those of new rows at `x`, `parameters` what their law reads, row after row, `link` their link values,
// and `subjects` the level of the first grouping of each row before add_break_points(), -1 for one that the fit does not have.
// With `effects_at_zero` the effects of the groupings are not estimates and have no weight. `beside`: more weights of the linear
// predictors, by predictor and row; may be empty.
row_gradients gradients_of_rows(const lowered_model& low, const engine::row_model& model, const numbers& x,
                                const numbers& parameters, const std::vector<numbers>& link,
                                const std::vector<int>& subjects, bool effects_at_zero,
                                const std::vector<std::vector<coefficient_weights>>& beside = {});

// The derivatives of `count` functions of the parameters of a row: `jacobian(i)` has, for row i, `count` rows of one number per
// parameter.
std::vector<std::vector<coefficient_weights>> chain_of_rows(const std::vector<std::vector<coefficient_weights>>& read,
                                                            std::size_t count,
                                                            const std::function<numbers(std::size_t)>& jacobian);

}  // namespace laplace::model::detail_fit
