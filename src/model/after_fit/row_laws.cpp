// The scales of the parameters of each row (row_laws.hpp).
#include "row_laws.hpp"

#include "../engine_map.hpp"

#include <laplace/model/link_value.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <map>
#include <string>
#include <utility>

namespace laplace::model::detail_fit {

namespace {

numbers linear_predictor(const engine::row_model_spec& s, int predictor, const numbers& x) {
  numbers eta(s.y.size() / static_cast<std::size_t>(s.response_dimension), 0.0);
  const auto r = static_cast<std::size_t>(predictor);
  if (r < s.offset.size() && !s.offset[r].empty()) eta = s.offset[r];
  for (const engine::design_entries& d : s.design) {
    if (d.predictor != predictor) continue;
    const auto width = static_cast<std::size_t>(d.width);
    for (std::size_t e = 0; e < d.value.size(); ++e)
      if (d.coefficient[e] >= 0) eta[e / width] += d.value[e] * x[static_cast<std::size_t>(d.coefficient[e])];
  }
  return eta;
}

// a share of the components, and not a parameter of one of them
bool of_components(const lowered_parameter& p) { return p.name == "component_weight" || p.name == "state_probability"; }

}  // namespace

std::vector<lowered_parameter> row_parameters(const lowered_model& model) {
  std::vector<lowered_parameter> out = model.parameters;
  if (!model.law.components || model.law.components->kind != component_kind::hidden_states) return out;
  std::erase_if(out, [](const lowered_parameter& p) { return p.name == "transition" || p.name == "initial_state"; });
  for (int k = 1; k < model.law.components->count; ++k) out.push_back({"state_probability", {"alr", {}}, {}, k, 0, true});
  return out;
}

std::string column_name(const lowered_parameter& p) {
  return p.component > 0 ? p.name + "[" + std::to_string(p.component) + "]" : p.name;
}

std::vector<numbers> link_values_of_rows(const lowered_model& model, const numbers& x, const numbers& parameters) {
  const engine::row_model_spec& s = model.spec;
  const std::size_t count = s.param_value.size();
  const std::vector<lowered_parameter> read = row_parameters(model);
  std::vector<numbers> out(count);
  for (std::size_t p = 0; p < count; ++p) {
    const lowered_parameter& parameter = read[p];
    if (of_components(parameter))
      for (std::size_t i = p; i < parameters.size(); i += count) out[p].push_back(parameters[i]);
    if (parameter.free_scale || parameter.link == identity_map()) continue;
    const int input = s.nodes.at(static_cast<std::size_t>(s.param_value[p] - s.n_predictors)).input[0];
    if (input < s.n_predictors && !model.recursion) {
      out[p] = linear_predictor(s, input, x);
      continue;
    }
    const bijector::scalar_bijector link = detail_lowering::engine_map(parameter.link);
    for (std::size_t i = p; i < parameters.size(); i += count) out[p].push_back(link.forward(parameters[i]));
  }
  return out;
}

std::vector<numbers> natural_values(const std::vector<lowered_parameter>& parameters, std::vector<numbers> read) {
  // the shares that sum to one with their reference: the weights or the states, and the points of mass of each component
  std::map<std::pair<bool, int>, std::vector<std::size_t>> sets;
  for (std::size_t p = 0; p < read.size(); ++p) {
    const lowered_parameter& parameter = parameters[p];
    if (!parameter.free_scale) continue;
    if (parameter.link.name == "alr") {
      const bool whole = of_components(parameter);
      sets[{whole, whole ? 0 : parameter.component}].push_back(p);
      continue;
    }
    for (double& v : read[p]) v = link_value(parameter.link, v).value;
  }
  for (const auto& [which, shares] : sets)
    for (std::size_t i = 0; i < read[shares.front()].size(); ++i) {
      double largest = 0.0;  // that of the last share, the reference
      for (const std::size_t p : shares) largest = std::max(largest, read[p][i]);
      double sum = std::exp(-largest);
      for (const std::size_t p : shares) sum += read[p][i] = std::exp(read[p][i] - largest);
      for (const std::size_t p : shares) read[p][i] /= sum;
    }
  return read;
}

numbers natural_derivatives(const std::vector<lowered_parameter>& parameters, const std::vector<numbers>& read,
                            const std::vector<numbers>& natural, std::size_t i) {
  const std::size_t n = read.size();
  const auto of_one_set = [&](const lowered_parameter& a, const lowered_parameter& b) {
    return a.free_scale && b.free_scale && a.link.name == "alr" && b.link.name == "alr" &&
           of_components(a) == of_components(b) && (of_components(a) || a.component == b.component);
  };
  numbers d(n * n, 0.0);
  for (std::size_t p = 0; p < n; ++p) {
    d[p * n + p] = !parameters[p].free_scale             ? 1.0
                   : parameters[p].link.name == "alr" ? natural[p][i]
                                                      : link_value(parameters[p].link, read[p][i]).derivative;
    for (std::size_t q = 0; q < n; ++q)
      if (of_one_set(parameters[p], parameters[q])) d[p * n + q] -= natural[p][i] * natural[q][i];
  }
  return d;
}

}  // namespace laplace::model::detail_fit
