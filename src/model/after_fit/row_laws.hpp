// The parameters of the law of each row, by parameter and then by row. Private to src/model.
#pragma once

#include "../fit_setup.hpp"

#include <laplace/engine/unit_law_operations.hpp>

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

// The coefficients of a recursion that have a linear predictor, on their natural scale, a column for each with the name of
// its equation; none for a model without them.
std::vector<result_column> recursion_coefficients_of_rows(const lowered_model& model, const numbers& x);

// The parameters on their natural scale, from what the law reads.
std::vector<numbers> natural_values(const std::vector<lowered_parameter>& parameters, std::vector<numbers> read);

// The derivatives of the natural parameters of row i, `natural`, in what the law reads, `read`: a square matrix by rows.
numbers natural_derivatives(const std::vector<lowered_parameter>& parameters, const std::vector<numbers>& read,
                            const std::vector<numbers>& natural, std::size_t i);

// The data fields of the law on the rows of a lowering, by field; none for a vector law.
std::vector<numbers> law_data(const lowered_model& model);

// What the fit keeps of its rows; `transformed` is the response of a Box-Cox or Yeo-Johnson model, and empty in the others.
observed_rows observed_of(const lowered_model& model, const numbers& transformed);

// The parameters on the rows of the fit as the law reads them, by parameter.
std::vector<numbers> parameters_of_fit(const fitted_model_data& f);

// The names of the numbers of the response, in the order of the engine: the reference of the shares is the last. One
// number has the empty name.
std::vector<std::string> engine_coordinates(const lowered_model& model);

// The law of each row, before censoring, for the functions of engine::unit_law_operations.
struct unit_laws {
  const engine::unit_law_operations* operations = nullptr;
  engine::row_distrib_instance law;
  engine::unit_law_rows units;
};

// `read` as parameters_of_fit(), `data` as law_data(), or the trials of a multinomial. `window`: by rows, the bounds of the
// law included; not set: those bounds alone.
unit_laws laws_of_rows(const fitted_model_data& f, const std::vector<numbers>& read, const std::vector<numbers>& data,
                       const std::optional<numbers>& window = {});

// The law of one response of a copula in each row, which is that of its margin.
struct margin_laws {
  std::string column;     // of the response
  std::string name;       // of the law
  std::size_t first = 0;  // the place of its first parameter among those that the copula reads
  unit_laws laws;
};
// `read` as parameters_of_fit(); by column of the response, and none for another law.
std::vector<margin_laws> margins_of_rows(const fitted_model_data& f, const std::vector<numbers>& read);

// The means and then the variances of the numbers of the response, by rows; refused for a law without them.
numbers means_and_variances(const fitted_model_data& f, const unit_laws& laws, const std::string& law = {});

// A law of the counts of the categories, multinomial or ordinal, whose draws and moments read the trials of each row.
bool counts_categories(const distrib_description& law);

// The trials of such a law on new rows, which its lowering leaves out: the column of `size`, or one for a response that is
// a factor. Not set: no such column. Another law has none.
std::optional<std::vector<numbers>> trials_of(const fitted_model_data& f, const data_table& data,
                                              const std::vector<std::int64_t>& rows);

// The compiled kernels that new rows ask for, and the number of parameters of their law.
struct law_of_new_rows {
  compiled_form_choice form;
  int parameters = 0;
};
// Writes the law in `low`, of lower_new_rows(), for a row alone: engine::build_row_model() can then be called.
law_of_new_rows write_law_of_new_rows(const fitted_model_data& f, lowered_model& low);

}  // namespace laplace::model::detail_fit
