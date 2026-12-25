// The nodes of the engine's model that a term adds: formulas, named curves, sums that contain a node's value, and smooths
// of a value. Private to src/model.
#pragma once

#include <laplace/bijector/scalar.hpp>
#include <laplace/engine/row_model.hpp>
#include <laplace/model/plain_lowering.hpp>

#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace laplace::model::detail_lowering {

// The parameters of a curve in the engine's order, each with its own link.
std::vector<nonlinear_parameter> curve_parameters(const std::string& name);

// The functions below append nodes to `s` and return the index of the value. `values` has the value that feeds each
// parameter, and `column` gives the place of a data column in the model. They throw a model_error without a place, also
// when the library is built without the component for formulas.
int add_formula(engine::row_model_spec& s, const std::string& text, const std::vector<std::string>& parameters,
                const std::vector<int>& values, const std::function<int(const std::string&)>& column);
int add_curve(engine::row_model_spec& s, const std::string& name, const std::vector<int>& values,
              const std::vector<bijector::scalar_bijector>& links, const std::vector<int>& columns);
int add_sum(engine::row_model_spec& s, const std::vector<int>& values);

// The basis of a smooth of a value over `range`, which takes the place of that of the options. `first`, the names and `block.coefficient_first` are left to the caller.
struct value_smooth {
  lowered_smooth smooth;
  engine::smooth_of_value_block block;
  std::shared_ptr<const basis::bspline_basis_owner> knots;  // that `block` points at
};
value_smooth make_value_smooth(const smooth_of_term_options& options, const std::optional<value_range>& range);

}  // namespace laplace::model::detail_lowering
