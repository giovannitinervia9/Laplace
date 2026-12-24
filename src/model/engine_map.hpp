// The scalar bijector of a map of the description. Private to src/model.
#pragma once

#include <laplace/bijector/scalar.hpp>
#include <laplace/model/distrib_description.hpp>

namespace laplace::model::detail_lowering {

// Throws a model_error for a name that is not that of a scalar map and for numbers that define none.
bijector::scalar_bijector engine_map(const map_description& m);

}  // namespace laplace::model::detail_lowering
