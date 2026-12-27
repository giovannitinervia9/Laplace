// The probabilities of the components and of the hidden states of a fitted model given the responses.
#include "../fitted_model_data.hpp"

#include <cstddef>
#include <string>

namespace laplace::model {

namespace {

// Refuses a model whose components are not of the kind that a table is about.
void require_kind(const fitted_model_data& f, bool of_states) {
  const auto& c = f.lowered.law.components;
  if (!c) throw model_error(model_error_code::not_applicable, {}, "the law of the response has no components");
  if ((c->kind == component_kind::hidden_states) == of_states) return;
  if (of_states)
    throw model_error(model_error_code::not_applicable, {}, "the law of the response has no hidden states",
                      "Ask for the probabilities of the components");
  throw model_error(model_error_code::not_applicable, {}, "the components of the response are hidden states",
                    "Ask for the probabilities of the states");
}

}  // namespace

result_table fitted_model::component_probability_table() const {
  require_kind(*data_, false);
  return data_->probabilities.at(0);
}

result_table fitted_model::state_probability_table(state_information given) const {
  require_kind(*data_, true);
  return data_->probabilities.at(static_cast<std::size_t>(given));
}

}  // namespace laplace::model
