// The effects of the levels of the groupings of a fitted model, one row for each level and column.
#include "../fitted_model_data.hpp"

#include <cstddef>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace laplace::model {

result_table fitted_model::effect_table(std::optional<covariance_kind> kind) const {
  const fitted_model_data& f = *data_;
  const result_table coefficients = kind ? coefficient_table(*kind) : f.coefficients;
  using texts = std::vector<std::string>;
  using numbers = std::vector<double>;
  texts grouping, level, equation, term, column, covariance, state;
  numbers estimate, standard_error;
  const numbers& est = coefficients.numbers("estimate");
  const numbers& err = coefficients.numbers("standard_error");
  const texts& st = coefficients.text("state");
  const texts& used = coefficients.text("covariance");
  for (const lowered_grouping& g : f.lowered.groupings) {
    if (g.read_from >= 0) continue;
    for (std::size_t l = 0; l < g.levels.size(); ++l) {
      const std::string prefix = g.factor + "[" + g.levels[l] + "]";
      for (int p = 0; p < g.width; ++p) {
        const auto j = static_cast<std::size_t>(g.first_coordinate + static_cast<int>(l) * g.width + p);
        const lowered_coordinate& c = f.lowered.coordinates[j];
        grouping.push_back(g.factor);
        level.push_back(g.levels[l]);
        equation.push_back(c.equation);
        term.push_back(c.term);
        column.push_back(c.label.size() > prefix.size() + 2 ? c.label.substr(prefix.size() + 2) : "1");
        estimate.push_back(est[j]);
        standard_error.push_back(err[j]);
        covariance.push_back(used[j]);
        state.push_back(st[j]);
      }
    }
  }
  return result_table({{"grouping", std::move(grouping)},
                       {"level", std::move(level)},
                       {"equation", std::move(equation)},
                       {"term", std::move(term)},
                       {"column", std::move(column)},
                       {"estimate", std::move(estimate)},
                       {"standard_error", std::move(standard_error)},
                       {"covariance", std::move(covariance)},
                       {"state", std::move(state)}});
}

}  // namespace laplace::model
