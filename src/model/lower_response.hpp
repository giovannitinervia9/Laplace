// The forms of a response: censored rows, windows, the Box-Cox transform. Private to src/model.
#pragma once

#include <laplace/model/distrib_catalogue.hpp>
#include <laplace/model/plain_lowering.hpp>

#include <cstddef>
#include <functional>
#include <string>
#include <vector>

namespace laplace::model::detail_lowering {

// the values of a column in the rows used
using column_reader = std::function<const std::vector<double>&(const std::string&)>;

// Refuses what the law of a Box-Cox response cannot have.
void check_box_cox(const response_description& r, const distrib_description& law);

// The parameter that the transform adds after those of the law.
described_parameter box_cox_exponent();

// The nodes of the transform; its exponent is the last of `param_value`, which loses it.
void add_box_cox_nodes(engine::row_model_spec& s);

// From the first column of the response in `out.spec.y` to the interval and the window of each row.
void lower_observed_intervals(const response_description& r, const column_reader& column, lowered_model& out);

// The response of `rows` rows of which nothing was observed: the interval of the whole line, in a window that has only the
// constant bounds of the law.
void lower_unobserved_rows(std::size_t rows, lowered_model& out);

}  // namespace laplace::model::detail_lowering
