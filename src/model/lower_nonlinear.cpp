// The nodes of a formula, of a named curve, of a sum and of a smooth of a value (lower_nonlinear.hpp).
#include "lower_nonlinear.hpp"
#include "shared_rules.hpp"

#include "lower_smooth.hpp"
#include "validate_checks.hpp"

#include <laplace/engine/nonlinear_models.hpp>

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace laplace::model::detail_lowering {

namespace {

const engine::nonlinear_model_entry& curve(const std::string& name) {
  return *std::ranges::find(engine::nonlinear_model_table(), name, &engine::nonlinear_model_entry::name);
}

// calls `add`, whose exceptions are about the text of the formula
template <class F>
int compiled([[maybe_unused]] F&& add) {
#ifdef LAPLACE_MODEL_HAS_FORMULA
  try {
    return add();
  } catch (const std::invalid_argument& e) {
    throw model_error(model_error_code::invalid_formula, {}, e.what());
  }
#else
  throw model_error(model_error_code::unsupported_combination, {},
                    "it needs the component for formulas, and this library was built without it",
                    "Build the library with SymEngine");
#endif
}

}  // namespace

std::vector<nonlinear_parameter> curve_parameters(const std::string& name) {
  std::vector<nonlinear_parameter> out;
  for (const engine::nonlinear_model_parameter& p : curve(name).parameters)
    out.push_back({p.name, intercept_term(), p.positive ? log_map() : identity_map()});
  return out;
}

int add_formula(engine::row_model_spec& s, const std::string& text, const std::vector<std::string>& parameters,
                const std::vector<int>& values, const std::function<int(const std::string&)>& column) {
  std::vector<std::pair<std::string, int>> read, data;
  for (std::size_t j = 0; j < parameters.size(); ++j) read.emplace_back(parameters[j], values[j]);
  for (const std::string& name : detail_validate::formula_names(text))
    if (name != "pi" && std::ranges::find(parameters, name) == parameters.end()) data.emplace_back(name, column(name));
  return compiled([&] { return engine::add_formula_node(s, text, read, data); });
}

int add_curve(engine::row_model_spec& s, const std::string& name, const std::vector<int>& values,
              const std::vector<bijector::scalar_bijector>& links, const std::vector<int>& columns) {
  return compiled([&] { return engine::add_nonlinear_model(s, curve(name).kind, values, columns, links); });
}

int add_sum(engine::row_model_spec& s, const std::vector<int>& values) {
  if (values.size() > static_cast<std::size_t>(engine::formula_node_input_capacity))
    throw model_error(model_error_code::capacity_exceeded,
                      {.capacity = exceeded_capacity("formula_inputs", values.size(),
                                                     engine::formula_node_input_capacity)},
                      "the sum has " + std::to_string(values.size()) + " parts that are not linear in the coefficients, "
                      "the linear ones together counting as one, and the engine holds " +
                          std::to_string(engine::formula_node_input_capacity));
  std::string text;
  std::vector<std::string> names;
  for (std::size_t j = 0; j < values.size(); ++j) {
    names.push_back("part" + std::to_string(j + 1));
    text += (j ? " + " : "") + names.back();
  }
  return add_formula(s, text, names, values, {});
}

value_smooth make_value_smooth(const smooth_of_term_options& o, const std::optional<value_range>& range) {
  const smooth_basis kind = detail_shared::choose_value_basis(o).basis;
  if (!range)
    throw model_error(model_error_code::missing_statement, {},
                      "the basis needs the interval of its argument, which is a value of the model and not a column",
                      "Give `range`");
  value_smooth out;
  // over the two ends of the range the basis of a column has that range
  const std::vector<double> ends = {range->from.value(), range->to.value()};
  out.smooth = make_smooth_rows({{o.basis, o.dimension, o.degree, o.penalty}}, {ends}, false).smooth;
  const lowered_margin& m = out.smooth.margins.front();
  if (kind == smooth_basis::legendre) {
    out.block.basis = engine::smooth_basis_kind::legendre;
    out.block.legendre = basis::make_legendre_basis(m.lower, m.upper, m.degree);
  } else {
    out.knots = std::make_shared<const basis::bspline_basis_owner>(spline_of(m));
    out.block.spline = out.knots->host();
  }
  return out;
}

}  // namespace laplace::model::detail_lowering
