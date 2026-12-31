// What the effects of the groupings add to the linear predictors of new rows, when the effects have their estimated law.
// Private to src/model.
#pragma once

#include "../fit_setup.hpp"

#include <cstddef>
#include <string>
#include <vector>

namespace laplace::model::detail_fit {

struct effect_spread {
  std::vector<numbers> covariance;  // by row: of the linear predictors, a square matrix by rows
  std::vector<char> reached;        // by linear predictor: whether its variance is above zero in some row
};

// `low` are new rows of the lowering of `f`. Refuses effects whose law is not Gaussian with mean zero, the same for every level.
effect_spread spread_of_effects(const fitted_model_data& f, const lowered_model& low, std::size_t rows);

// The covariance of the effects of one level, by rows, at the estimates. Refuses as spread_of_effects(), for effects that
// cannot be `asked` ("averaged over their law"), with a remedy.
numbers covariance_of_level(const fitted_model_data& f, const penalized_block& b, const std::string& asked, const std::string& remedy);

// The law of the effects of one level, ready to be drawn.
struct level_law {
  numbers root;  // by rows: the lower factor of the covariance of the effects or, with `laws`, of the correlation of their normal scores
  std::vector<std::string> laws{};  // by effect; empty: the effects are Gaussian with mean zero
  numbers location{};               // by effect, with `laws`
  std::vector<numbers> natural{};   // by effect, with `laws`: its parameters after the location
};

// As covariance_of_level(), for any law with effect_quantile().
level_law law_of_level(const fitted_model_data& f, const penalized_block& b, const std::string& asked, const std::string& remedy);

// The effects of a level from as many independent standard normal numbers.
void effects_of_level(const level_law& law, const numbers& z, numbers& effects);

// A factor of a covariance matrix by rows, below the diagonal: a direction without variance has a column of zeros.
numbers factor_of(numbers v, std::size_t n);

// Whether a coordinate is an effect of a level.
bool is_effect_of_level(const lowered_model& low, int coordinate);

// The linear predictors that a value of the model reads, itself or through nodes: 1 for each of them.
std::vector<char> predictors_of_value(const engine::row_model_spec& s, int value);

// The points of an integral over one Gaussian number: each linear predictor moves by its own standard deviation times that
// number, so the average of a function of one linear predictor is right, and that of a function of several is not.
std::vector<double> averaging_nodes(double largest_deviation, std::vector<double>& weights);

}  // namespace laplace::model::detail_fit
