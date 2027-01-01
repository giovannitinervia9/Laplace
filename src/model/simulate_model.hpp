// The response that simulate() makes up where no fit is there. Private to src/model.
#pragma once

#include <laplace/model/data_table.hpp>
#include <laplace/model/description.hpp>

#include <cstdint>
#include <vector>

namespace laplace::model::detail_fit {

// `data` with a response in the columns of the model that its law can have in every row, in place of what was there; the
// model has a response of the kind `columns` and a law. One number: inside its values and between the limits of the row;
// where the column is in `data`, numeric and missing in a row, and the model passes through a row without a response, that
// row stays NaN. A vector: such a number for each column, equal shares, or counts that sum to the trials. Categories: in
// turn, so that each has a row; the data must have the factor whose labels they are.
data_table with_made_up_response(const model_content& model, const data_table& data);

// A model whose rows follow one another: what a simulation needs beside the lowering.
// Whether the model has a recursion or hidden states; both read from the description, which must be valid.
bool has_series(const model_content& model);
// Refuses such a model when its response is censored or limited by row.
void refuse_unobserved_series(const model_content& model);
// The rules of a fit on the order of the rows in each series, for the rows of a simulation; `rows` are those kept. Returns
// for each of them whether the series passes through it without a response: its response column is in `data` and missing
// there, and the model allows it. Empty: none.
std::vector<char> rows_without_draw(const model_content& model, const data_table& data,
                                    const std::vector<std::int64_t>& rows, missing_rule missing);

}  // namespace laplace::model::detail_fit
