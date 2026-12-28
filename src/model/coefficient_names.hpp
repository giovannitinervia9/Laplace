// The coefficients of a model, by name, before it is fitted. Private to the library.
#pragma once

#include <laplace/model/data_table.hpp>
#include <laplace/model/description.hpp>
#include <laplace/model/model_plan.hpp>
#include <laplace/model/result_table.hpp>

#include <cstdint>
#include <vector>

namespace laplace::model::detail_tables {

// The columns `equation`, `term` and `label` of fitted_model::coefficient_table(), with the same rows in the same order, for a
// model that check() accepts; `rows` are those of its plan. It builds the engine's model, without searching for starts, and
// frees it. Kokkos must be initialized. Throws what lower_plain_model() throws.
result_table coefficient_names(const model_description& model, const data_table& data, const model_plan& plan);

}  // namespace laplace::model::detail_tables
