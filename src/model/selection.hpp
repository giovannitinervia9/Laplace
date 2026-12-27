// The choice among candidate values, private to src/model: the fits at every candidate, the rule that compares them, and
// the fit at the one chosen.
#pragma once

#include "fit_setup.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace laplace::model::detail_fit {

// The candidate values of one hyperparameter, once however many blocks read it.
struct candidate_axis {
  std::vector<std::pair<std::size_t, std::size_t>> readers;  // a block, and the number of the hyperparameter in its table
  std::string name;       // of the shared hyperparameter, or its equation, term and name
  int stronger = 0;       // 1 or -1: a larger or a smaller value is a stronger penalty; 0: neither, as for a shape
  std::size_t count = 0;  // how many values
  numbers values;         // strongest first, and increasing for a shape; empty: a grid from the data
};

// Of every hyperparameter with candidates. The last one is that of a strength, if there is any: along it runs a path.
std::vector<candidate_axis> candidate_axes(const lowered_penalties& penalties);

// Writes the strongest value of every one in its blocks; 1 for a grid from the data, which has no values yet.
void place_first_candidates(lowered_penalties& penalties);

// The part of the data, from zero, that each row used is in. The rows, or the levels of `rule.by`, are put in an order
// that depends on the seed alone and dealt out one at a time.
std::vector<int> data_parts(const selection_rule& rule, const data_table& data, const std::vector<std::int64_t>& rows,
                            std::uint64_t seed);

// Refuses a coefficient without a law that only the rows of one part read: without them nothing estimates it.
void check_parts(const lowered_model& lowered, const std::vector<std::optional<coordinate_role>>& roles,
                 const lowered_penalties& penalties, const std::vector<int>& part, const numbers& weight);

// The model with other weights of its units, given in the order of the data.
engine::row_model with_weights(const engine::row_model& model, const numbers& weight);

// Values of the marginal criterion are comparable when all of them have the same integral and the same correction for the
// kinks. `used` has the name of each candidate and the options of its fit.
void check_same_integral(const std::vector<std::pair<std::string, planned_options>>& used);

// One search from the starts of the setup, which also writes the options that it used.
using search_runner = std::function<fit_outcome(const fit_setup&, planned_options&)>;

struct selection_outcome {
  selection_summary summary;
  result_table candidates, coefficients;
  fit_outcome fit;       // at the value chosen, which is then in the penalties of the setup
  planned_options used;  // by that fit
};

selection_outcome choose_candidate(fit_setup& s, const data_table& data, const model_plan& plan, const fit_options& options,
                                   const search_runner& search);

}  // namespace laplace::model::detail_fit
