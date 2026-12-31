// What the effects of the groupings add to the linear predictors of new rows, when the effects have their estimated law.
// Private to src/model.
#pragma once

#include "../fit_setup.hpp"

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace laplace::model::detail_fit {

// The law of the effects of one level, ready to be drawn.
struct level_law {
  numbers root;  // by rows: the lower factor of the covariance of the effects or, with `laws`, of the correlation of their normal scores
  std::vector<std::string> laws{};  // by effect; empty: the effects are Gaussian with mean zero
  numbers location{};               // by effect, with `laws`
  std::vector<numbers> natural{};   // by effect, with `laws`: its parameters after the location
  double nu = 0.0;                  // with `laws`: the degrees of freedom of a Student t copula, whose scores have `root`; 0: Gaussian
};

struct effect_spread {
  std::vector<numbers> covariance;  // by row: of the linear predictors over the Gaussian effects, a square matrix by rows
  std::vector<char> reached;        // by linear predictor: whether it reads effects that vary, in some row
  std::vector<char> by_draws;       // by linear predictor: whether some row reads an effect whose law is not Gaussian
  // of those effects: independent levels, as many as a row reads, each with one law for every row or with one for each
  std::vector<std::vector<level_law>> laws;
  // by row and then predictor: an effect, counted over `laws`, and its multiplier
  std::vector<std::vector<std::pair<std::size_t, double>>> reads;
};

// `low` are new rows of the lowering of `f`, those `rows` of `data`. Refuses as check_effect_law().
effect_spread spread_of_effects(const fitted_model_data& f, const lowered_model& low, const data_table& data,
                                const std::vector<std::int64_t>& rows);

// What the rows read of effects that are not those of the fit but at the mean of their law, where the mean is a hyperparameter.
struct mean_effects {
  std::vector<numbers> added;  // by linear predictor and row; empty: nothing
  // by linear predictor and row: its derivatives in the numbers on the criterion, at their places in standard_errors()
  std::vector<std::vector<std::map<int, double>>> weight;
};
// `low` are new rows of the lowering of `f`, those `rows` of `data`: the effects of the levels that the fit does not have, or
// with `all` those of every level.
mean_effects effects_at_mean(const fitted_model_data& f, const lowered_model& low, const data_table& data,
                             const std::vector<std::int64_t>& rows, bool all);
void add_offsets(engine::row_model_spec& s, const std::vector<numbers>& added);

// Refuses effects that cannot be `asked` ("averaged over their law"), with a remedy: those whose law has no effect_quantile(),
// and those whose law is not the same for every level but for its hyperparameters.
void check_effect_law(const penalized_block& b, const std::string& asked, const std::string& remedy);

// The covariance of the Gaussian effects of one level, by rows, when the hyperparameters have these free values.
numbers covariance_of_level(const penalized_block& b, const numbers& free);

// The law of the effects of one level, for any law that check_effect_law() takes.
level_law law_of_level(const penalized_block& b, const numbers& free);

// The coordinates of the effects of a block at every level of its grouping, whose place in `groupings` is written.
std::vector<std::vector<int>> effects_at_levels(const std::vector<lowered_grouping>& groupings, const penalized_block& b,
                                                std::size_t& grouping);

// The effects of a level whose normal scores (for Gaussian effects, the effects themselves) are given.
void effects_at_scores(const level_law& law, const numbers& scores, numbers& effects);

// The most likely normal scores of a level where the one of effect k is t.
numbers scores_through(const level_law& law, std::size_t k, double t);

// How many independent standard normal numbers effects_of_level() reads for n effects.
std::size_t numbers_of_level(const level_law& law, std::size_t n);

// The effects of a level from independent standard normal numbers.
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
