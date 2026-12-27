// The probabilities of the moves between the hidden states of a fitted model, on rows of data.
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

// The terms of the equation of a move, all of which are sums over functions of explanatory variables.
std::vector<std::string> terms_of_move(const fitted_model_data& f, const std::string& equation, const term_sum& written) {
  for (const model_term& t : written.terms) {
    const bool summed = std::holds_alternative<intercept_content>(t.content) || std::holds_alternative<linear_content>(t.content) ||
                        std::holds_alternative<penalized_content>(t.content) || std::holds_alternative<smooth_content>(t.content) ||
                        std::holds_alternative<tensor_smooth_content>(t.content);
    if (!summed)
      throw model_error(model_error_code::not_applicable, {.parameter = equation},
                        "the equation of " + quoted(equation) + " has a term that is not a sum over functions of explanatory variables, "
                        "and its probabilities on rows of data are not computed in this version");
  }
  std::vector<std::string> names;
  for (const lowered_term& t : f.lowered.terms)
    if (t.equation == equation && t.grouping < 0 && t.source) names.push_back(t.term);
  return names;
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
    std::string name = move_name(a, 3 - a);
    const term_sum* written = &equations.at({a, 3 - a});
    // a declared value alone, which the two moves can share: its coefficients are under its own name
    while (written->terms.size() == 1 && std::holds_alternative<value_content>(written->terms.front().content)) {
      name = std::get<value_content>(written->terms.front().content).value;
      written = &data_->description.content().values.at(name);
    }
    const result_table sum = term_sum_table(name, terms_of_move(*data_, name, *written), data, kind);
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
