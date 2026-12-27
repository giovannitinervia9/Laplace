// The plan and the certificate of a fit as tables of results. Private to the library.
#pragma once

#include <laplace/model/fitted_model.hpp>
#include <laplace/model/model_plan.hpp>
#include <laplace/model/result_table.hpp>

#include <optional>
#include <string>
#include <vector>

namespace laplace::model::detail_tables {

struct named_result_table {
  std::string name;
  result_table table;
};

std::vector<named_result_table> plan_tables(const model_plan& plan);
std::vector<named_result_table> certificate_tables(const fit_certificate& certificate);
// `conditional`: the log-likelihood given the coefficients at their estimates.
// `summary`, `candidates` and `coefficients`; without rows when the model has no candidate values.
std::vector<named_result_table> selection_tables(const std::optional<selection_summary>& selection,
                                                 const result_table& candidates, const result_table& coefficients);

std::vector<named_result_table> likelihood_tables(const fitted_likelihood& likelihood, double conditional,
                                                  const fitted_criterion& criterion);

}  // namespace laplace::model::detail_tables
