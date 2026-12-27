// The parameters of the law of each row, by parameter and then by row. Private to src/model.
#pragma once

#include "../fit_setup.hpp"

namespace laplace::model::detail_fit {

// What the law reads in each row, in its order: the parameters of the lowering, and in a chain of hidden states the
// probabilities of the states given the earlier rows of the series, `state_probability`, in place of the moves.
std::vector<lowered_parameter> row_parameters(const lowered_model& model);

// Its name in a table: `mu`, or `mu[2]` for the second component.
std::string column_name(const lowered_parameter& p);

// The values of the equations before the inverse of the link, from the parameters as the law reads them, row after row.
// Empty for a parameter that the law reads without a node, except the weights and the states of a law with components, which
// row_table() leaves out. The value of a linear predictor is summed again from its
// design; that of a formula, of a smooth of a value or of an equation in a recursion is the link of the parameter, which
// loses digits where the parameter is close to an end of its domain.
std::vector<numbers> link_values_of_rows(const lowered_model& model, const numbers& x, const numbers& parameters);

// The parameters on their natural scale, from what the law reads.
std::vector<numbers> natural_values(const std::vector<lowered_parameter>& parameters, std::vector<numbers> read);

// The derivatives of the natural parameters of row i, `natural`, in what the law reads, `read`: a square matrix by rows.
numbers natural_derivatives(const std::vector<lowered_parameter>& parameters, const std::vector<numbers>& read,
                            const std::vector<numbers>& natural, std::size_t i);

}  // namespace laplace::model::detail_fit
