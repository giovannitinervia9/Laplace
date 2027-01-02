// The forms of a response: censored rows, windows, the Box-Cox or Yeo-Johnson transform. Private to src/model.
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

// The parameter that the transform adds after those of the law.
described_parameter transform_exponent(response_kind kind);

// The nodes of the transform; its exponent is the last of `param_value`, which loses it.
void add_transform_nodes(engine::row_model_spec& s, response_kind kind);

// From the first column of the response in `out.spec.y` to the interval and the window of each row.
void lower_observed_intervals(const response_description& r, const column_reader& column, lowered_model& out);

// The same for responses joined together: the lower ends of each row in `out.spec.y` and the upper ends in the data of the law.
void lower_joint_intervals(const response_description& r, const column_reader& column, lowered_model& out);

// The response of `rows` rows of which nothing was observed: the interval of the whole line, in a window that has only the
// constant bounds of the law. Of a vector, that of each of its numbers.
void lower_unobserved_rows(std::size_t rows, lowered_model& out);

}  // namespace laplace::model::detail_lowering
