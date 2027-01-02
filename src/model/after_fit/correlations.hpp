// The correlations of the response law and of the penalized blocks of a fitted model. Private to src/model.
#pragma once

#include "../fit_setup.hpp"

#include <laplace/model/block_laws.hpp>
#include <laplace/model/distrib_description.hpp>

#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace laplace::model::detail_fit {

// Whether the matrix of a law has correlations: at least two coordinates, and a structure other than `diagonal` and `scaled_identity`.
bool has_correlations(const block_law_table& table);

// Of effects joined by a coupling, the places in the table of the correlations of the effect with the given number, when no
// other pair reads them: with two effects, or with an unstructured correlation, by rows below the diagonal. Else none. With two
// effects the degrees of freedom of a Student t copula are among them.
std::vector<int> correlations_of_effect(const block_law_table& table, int effect);
// The matrix of the law of a response as the law of a block, whose hyperparameters are the parameters of the matrix, in their
// order and by the names that the law gives them; none if the law has no matrix. Of a copula, the correlation of the scores.
std::optional<block_law_table> response_scale_matrix(const distrib_description& law, const std::vector<std::string>& columns);
// The same, and none if the matrix has no correlations.
std::optional<block_law_table> response_matrix(const distrib_description& law, const std::vector<std::string>& columns);
// The place of a parameter of the model by its name; it must have it.
std::size_t parameter_index(const lowered_model& model, const std::string& name);
// The places of the parameters of a matrix of response_scale_matrix(), in the order of its hyperparameters.
std::vector<std::size_t> matrix_parameters(const lowered_model& model, const block_law_table& matrix);
// The names of the pairs, by rows of the lower triangle: `first` is the one with the smaller index.
std::vector<std::pair<std::string, std::string>> correlation_pairs(const block_law_table& table);
// The correlations of the response, by pair and then by row, from the parameters as the law reads them, by parameter and then by row.
std::vector<numbers> correlations_of_rows(const lowered_model& model, const block_law_table& matrix, const std::vector<numbers>& read);
// Their derivatives in the parameters on row i: a row per pair, a number per parameter.
numbers correlation_derivatives(const lowered_model& model, const block_law_table& matrix, const std::vector<numbers>& read,
                                std::size_t i);

}  // namespace laplace::model::detail_fit
