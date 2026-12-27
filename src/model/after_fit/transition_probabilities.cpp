// The probabilities of the moves between the hidden states of a fitted model, on rows of data.
#include "coefficient_curvature.hpp"

#include "../fitted_model_data.hpp"
#include "../name_list.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iterator>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace laplace::model {

namespace {

using numbers = std::vector<double>;
using detail_names::quoted;

std::string move_name(int from, int to) { return "transition[" + std::to_string(from) + ", " + std::to_string(to) + "]"; }

// The terms of an equation with those of the values that it reads, as pairs of an equation and a term. All of them are sums
// over functions of explanatory variables.
void add_terms(const fitted_model_data& f, const std::string& equation, const term_sum& written,
               std::vector<std::pair<std::string, std::string>>& out) {
  bool own = false;
  for (const model_term& t : written.terms) {
    if (const auto* v = std::get_if<value_content>(&t.content)) {
      add_terms(f, v->value, f.description.content().values.at(v->value), out);
      continue;
    }
    own = true;
    const bool summed = std::holds_alternative<intercept_content>(t.content) || std::holds_alternative<linear_content>(t.content) ||
                        std::holds_alternative<penalized_content>(t.content) || std::holds_alternative<smooth_content>(t.content) ||
                        std::holds_alternative<tensor_smooth_content>(t.content);
    if (!summed)
      throw model_error(model_error_code::not_applicable, {.parameter = equation},
                        "the equation of " + quoted(equation) + " has a term that is not a sum over functions of explanatory variables, "
                        "and its probabilities on rows of data are not computed in this version");
  }
  if (!own) return;
  for (const lowered_term& t : f.lowered.terms)
    if (t.equation == equation && t.grouping < 0 && t.source) out.emplace_back(equation, t.term);
}

}  // namespace

result_table fitted_model::transition_probability_table(const data_table& data, std::optional<covariance_kind> kind) const {
  const std::optional<component_description>& chain = data_->lowered.law.components;
  if (!chain || chain->kind != component_kind::hidden_states)
    throw model_error(model_error_code::not_applicable, {}, "the law of the response has no hidden states");
  const auto rows = static_cast<std::size_t>(data.rows());
  const result_table constants = kind ? constant_parameter_table(*kind) : constant_parameter_table();
  const std::vector<std::string>& constant = constants.text("parameter");
  const auto& equations = data_->description.content().transitions;
  std::vector<result_column> values, errors;
  const auto add = [&](int from, int to, numbers value, numbers error) {
    values.push_back({move_name(from, to), std::move(value)});
    errors.push_back({"standard_error(" + move_name(from, to) + ")", std::move(error)});
  };
  for (int a = 1; a <= chain->count; ++a) {
    if (std::ranges::find(constant, move_name(a, a)) != constant.end()) {
      for (int b = 1; b <= chain->count; ++b) {
        const auto at = static_cast<std::size_t>(std::ranges::find(constant, move_name(a, b)) - constant.begin());
        add(a, b, numbers(rows, constants.numbers("estimate").at(at)), numbers(rows, constants.numbers("standard_error").at(at)));
      }
      continue;
    }
    // an equation: only with two states, where the probability p of the move is the logistic function of its value v, and
    // se(p) = p (1 - p) se(v) is also the standard error of staying
    std::vector<std::pair<std::string, std::string>> terms;
    add_terms(*data_, move_name(a, 3 - a), equations.at({a, 3 - a}), terms);
    const result_table sum = detail_fit::sum_of_terms(*data_, terms, data, kind, true);
    const numbers& v = sum.numbers("estimate");
    numbers move(rows), stay(rows), error = sum.numbers("standard_error");
    for (std::size_t i = 0; i < rows; ++i) {
      move[i] = 1.0 / (1.0 + std::exp(-v[i])), stay[i] = 1.0 / (1.0 + std::exp(v[i]));
      error[i] *= move[i] * stay[i];
    }
    add(a, 1, a == 1 ? stay : move, error);
    add(a, 2, a == 1 ? std::move(move) : std::move(stay), std::move(error));
  }
  values.insert(values.end(), std::make_move_iterator(errors.begin()), std::make_move_iterator(errors.end()));
  return result_table(std::move(values));
}

}  // namespace laplace::model
