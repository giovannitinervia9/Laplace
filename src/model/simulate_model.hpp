// The response that simulate() makes up where no fit is there. Private to src/model.
#pragma once

#include <laplace/model/data_table.hpp>
#include <laplace/model/description.hpp>

namespace laplace::model::detail_fit {

// `data` with a response in the columns of the model that its law can have in every row, in place of what was there; the
// model has a response of the kind `columns` and a law. One number: inside its values and between the limits of the row. A
// vector: such a number for each column, equal shares, or counts that sum to the trials. Categories: in turn, so that each
// has a row; the data must have the factor whose labels they are.
data_table with_made_up_response(const model_content& model, const data_table& data);

}  // namespace laplace::model::detail_fit
