// The coefficients of a model, by name, before it is fitted: the coordinates of its lowering.
#include "coefficient_names.hpp"

#include "lower_plain.hpp"
#include "shared_rules.hpp"

#include <string>

namespace laplace::model::detail_tables {

result_table coefficient_names(const model_description& model, const data_table& data, const model_plan& plan) {
  detail_lowering::argument_ranges assumed;  // the interval of a smooth of a value changes no name
  const lowered_model low = detail_lowering::lower_with_ranges(model, data, plan.rows, {}, &assumed, detail_shared::free_parts_of(plan.terms));
  std::vector<std::string> equation, term, label;
  for (const lowered_coordinate& c : low.coordinates)
    equation.push_back(c.equation), term.push_back(c.term), label.push_back(c.label);
  return result_table({{"equation", equation}, {"term", term}, {"label", label}});
}

}  // namespace laplace::model::detail_tables
