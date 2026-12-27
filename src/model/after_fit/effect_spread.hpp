// What the effects of the groupings add to the linear predictors of new rows, when the effects have their estimated law.
// Private to src/model.
#pragma once

#include "../fit_setup.hpp"

#include <vector>

namespace laplace::model::detail_fit {

struct effect_spread {
  std::vector<numbers> covariance;  // by row: of the linear predictors, a square matrix by rows
  std::vector<char> reached;        // by linear predictor: whether its variance is above zero in some row
};

// `low` are new rows of the lowering of `f`. Refuses effects whose law is not Gaussian with mean zero, the same for every level.
effect_spread spread_of_effects(const fitted_model_data& f, const lowered_model& low, std::size_t rows);

// The linear predictors that a value of the model reads, itself or through nodes: 1 for each of them.
std::vector<char> predictors_of_value(const engine::row_model_spec& s, int value);


// The points of an integral over one Gaussian number: each linear predictor moves by its own standard deviation times that
// number, so the average of a function of one linear predictor is right, and that of a function of several is not.
std::vector<double> averaging_nodes(double largest_deviation, std::vector<double>& weights);

}  // namespace laplace::model::detail_fit
