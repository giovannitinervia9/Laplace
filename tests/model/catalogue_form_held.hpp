// Shared by the tests of a held parameter: the type fixed_distrib of the law against the compiled form of the law whose
// second parameter reads a predictor that has only an offset.
#pragma once

#include "catalogue_form_common.hpp"

#include <laplace/distrib/fixed.hpp>

namespace catalogue_form_test {

// `a` is the model of a law that holds its second parameter; returned is that of the law with all its parameters: one more
// predictor at the end, log(held) in every row, and its exponential as the second parameter
inline small_model held_by_offset(small_model a, double held) {
  auto& s = a.spec;
  const int R = s.n_predictors;
  const auto shifted = [&](int value) { return value >= R ? value + 1 : value; };  // the values of the nodes follow
  for (auto& node : s.nodes)
    for (int& input : node.input) input = shifted(input);
  for (int& value : s.param_value) value = shifted(value);
  s.n_predictors = R + 1;
  s.offset.resize(R + 1);
  s.offset[R] = std::vector<double>(s.y.size(), std::log(held));
  s.nodes.push_back(engine_test::link_node(R));
  s.param_value.insert(s.param_value.begin() + 1, R + static_cast<int>(s.nodes.size()));
  return a;
}

template <class T>
void check_held(const T& law_held, const lm::distrib_description& law, const lm::compiled_form_request& request,
                const small_model& a, const std::string& name, double held) {
  lm::compiled_form_choice choice;
  const law_case c = catalogue_case(law, request, held_by_offset(a, held), &choice);
  CHECK(choice.held_by_offset == std::vector<std::string>{name});
  CHECK(choice.cost == "one linear predictor for each held parameter");
  compare_laws<le::distrib_list<T>>(list_case(law_held, a), c);
}

}  // namespace catalogue_form_test
