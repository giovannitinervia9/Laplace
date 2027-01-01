// The lowering of a model whose smooths of a value may lack their interval. Private to src/model.
#pragma once

#include <laplace/model/plain_lowering.hpp>

#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace laplace::model::detail_lowering {

// The interval of the argument of a smooth of a value, by its equation and term as in lowered_smooth.
using argument_ranges = std::map<std::pair<std::string, std::string>, value_range>;

// As lower_plain_model(), with the intervals of `ranges` for the smooths of a value that the description leaves without one.
// A smooth without an interval in either place is refused, or has any interval with the end that its option gives, and that
// option is entered in `assumed`, if given. The smooths in `free_on_criterion` have the coefficients of their free part apart.
lowered_model lower_with_ranges(const model_description& model, const data_table& data, const std::vector<std::int64_t>& rows,
                                const argument_ranges& ranges, argument_ranges* assumed, const smooth_places& free_on_criterion = {});

// lower_new_rows() for rows of which only the law of the effects is read: a level that the fit does not have reads the
// coordinates of the first one, which have the same law.
lowered_model lower_rows_at_any_level(const model_description& model, const lowered_model& fitted, const data_table& data,
                                      const std::vector<std::int64_t>& rows);

// Whether the coordinate is the logarithm of an effect whose law is that of a positive variable: detail_shared::is_positive_law().
bool is_log_of_effect(const model_content& m, const lowered_model& low, int coordinate);

// lower_new_rows() for rows whose responses are drawn, also of a model with a recursion or hidden states, which
// lower_new_rows() refuses. `no_response`: the rows, by place in `rows`, that a series passes through without a response;
// empty: none.
lowered_model lower_drawn_series(const model_description& model, const lowered_model& fitted, const data_table& data,
                                 const std::vector<std::int64_t>& rows, new_level_rule new_levels,
                                 const std::vector<char>& no_response);

}  // namespace laplace::model::detail_lowering
