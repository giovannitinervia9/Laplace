// The hyperparameters of the law of a block at other rows (equation_values.hpp).
#include "equation_values.hpp"

#include "../hyper_equation.hpp"
#include "../lower_hyper_equation.hpp"

#include <laplace/model/block_penalties.hpp>

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

namespace laplace::model::detail_fit {

bool has_equations(const penalized_block& b) {
  return std::ranges::any_of(b.sources, [](const hyperparameter_source& s) { return !s.equation.empty(); });
}

rows_of_equations equations_of_fit(const penalized_block& b) {
  rows_of_equations out;
  out.weights.resize(b.sources.size());
  for (std::size_t k = 0; k < b.sources.size(); ++k)
    for (const equation_column& col : b.sources[k].equation) out.weights[k].push_back(col.weights);
  return out;
}

rows_of_equations equations_at(const fitted_model_data& f, const penalized_block& b, const data_table& data,
                               const std::vector<std::int64_t>& rows) {
  rows_of_equations out;
  out.weights.resize(b.sources.size());
  if (!has_equations(b)) return out;
  const coefficient_block& c = f.description.content().blocks.at(b.term);
  block_description d{.laws = {}, .coordinates = b.table.coordinates};
  detail_hyper::give_laws(c, d);
  std::size_t model_index = 0;
  for (std::size_t k = 0; k < b.sources.size(); ++k) {
    if (b.sources[k].equation.empty()) continue;
    const term_sum* eq = detail_hyper::equation_of(c, d, b.table.hyperparameters[k]);
    if (!eq || model_index >= b.equation_models.size())
      throw std::invalid_argument("the equations of the block do not match its hyperparameters");
    std::vector<detail_lowering::hyper_column> cols = detail_lowering::hyper_columns_at(
        f.description.content(), data, *eq, b.table.hyperparameters[k].name, b.equation_models[model_index++], rows);
    if (cols.size() != b.sources[k].equation.size())
      throw std::invalid_argument("the columns of the equation at new rows do not match those of the fit");
    out.weights[k].reserve(cols.size());
    for (detail_lowering::hyper_column& col : cols) out.weights[k].push_back(std::move(col.weights));
  }
  return out;
}

numbers free_values(const fitted_model_data& f, const penalized_block& b, const rows_of_equations& at, std::size_t row) {
  const std::size_t nh = b.sources.size();
  numbers free(nh);
  for (std::size_t k = 0; k < nh; ++k) {
    const hyperparameter_source& src = b.sources[k];
    if (!src.equation.empty()) {
      double eta = 0.0;
      for (std::size_t c = 0; c < src.equation.size(); ++c) {
        const equation_column& col = src.equation[c];
        const double coef = col.coordinate >= 0 ? f.u[static_cast<std::size_t>(col.coordinate)] : col.value;
        eta += at.weights[k][c][row] * coef;
      }
      free[k] = eta;
    } else {
      free[k] = src.coordinate >= 0 ? f.u[static_cast<std::size_t>(src.coordinate)]
                                    : hyperparameter_free_value(b.table.hyperparameters[k], *src.value);
    }
  }
  return free;
}

}  // namespace laplace::model::detail_fit
