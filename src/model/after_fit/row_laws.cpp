// The scales of the parameters of each row (row_laws.hpp).
#include "row_laws.hpp"

#include "../engine_map.hpp"
#include "../name_list.hpp"
#include "../shared_rules.hpp"

#include <laplace/model/compiled_forms.hpp>
#include <laplace/model/distrib_catalogue.hpp>
#include <laplace/model/link_value.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <map>
#include <string>
#include <tuple>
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

[[noreturn]] void refuse_unit_operations(const std::string& law) {
  throw model_error(model_error_code::not_applicable, {},
                    "the kernels compiled for " + detail_names::quoted(law) +
                        " do not give the moments, the quantiles and the probabilities of the response",
                    "Ask for the parameters");
}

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
    const bijector::scalar_bijector link = detail_lowering::engine_map(detail_lowering::map_from_law(parameter));
    for (std::size_t i = p; i < parameters.size(); i += count) out[p].push_back(link.forward(parameters[i]));
  }
  return out;
}

std::vector<result_column> recursion_coefficients_of_rows(const lowered_model& model, const numbers& x) {
  std::vector<result_column> out;
  if (!model.recursion) return out;
  std::vector<std::size_t> column_of(model.recursion->coefficients.size(), model.recursion->coefficients.size());
  for (std::size_t e = 0; e < model.recursion->coefficients.size(); ++e) {
    const lowered_recursion_coefficient& c = model.recursion->coefficients[e];
    if (c.predictor < 0) continue;
    column_of[e] = out.size();
    out.push_back({c.equation, linear_predictor(model.spec, c.predictor, x)});
  }
  for (const lowered_recursion_level& level : model.recursion->levels) {
    if (!level.stationary) continue;
    std::vector<numbers*> own;
    for (std::size_t e = 0; e < model.recursion->coefficients.size(); ++e) {
      const lowered_recursion_coefficient& c = model.recursion->coefficients[e];
      if (c.predictor >= 0 && c.of_level && c.source == c.parameter && c.parameter == level.parameter)
        own.push_back(&std::get<numbers>(out[column_of[e]].values));
    }
    if (own.empty()) continue;
    const std::size_t rows = own.front()->size();
    const std::size_t q = own.size();
    numbers r(q), phi(q), next(q);
    for (std::size_t i = 0; i < rows; ++i) {
      for (std::size_t j = 0; j < q; ++j) r[j] = std::tanh((*own[j])[i]);
      for (std::size_t k = 0; k < q; ++k) {
        for (std::size_t j = 0; j < k; ++j) next[j] = phi[j] - r[k] * phi[k - 1 - j];
        next[k] = r[k];
        for (std::size_t j = 0; j <= k; ++j) phi[j] = next[j];
      }
      for (std::size_t j = 0; j < q; ++j) (*own[j])[i] = phi[j];
    }
  }
  return out;
}

std::vector<numbers> natural_values(const std::vector<lowered_parameter>& parameters, std::vector<numbers> read) {
  // the shares that sum to one with their reference: the weights or the states, and the points of mass of each component
  // or of each margin of a copula
  std::map<std::tuple<bool, int, std::string>, std::vector<std::size_t>> sets;
  for (std::size_t p = 0; p < read.size(); ++p) {
    const lowered_parameter& parameter = parameters[p];
    const bool log_odds = detail_lowering::reads_log_odds(parameter);
    if (!parameter.free_scale && !log_odds) continue;
    if (parameter.link.name == "alr") {
      const bool whole = of_components(parameter);
      sets[{whole, whole ? 0 : parameter.component,
            detail_lowering::owner_of_mass(parameter.name).value_or("")}]
          .push_back(p);
      continue;
    }
    for (double& v : read[p]) v = link_value(log_odds ? logit_map() : parameter.link, v).value;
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
           of_components(a) == of_components(b) &&
           (of_components(a) || (a.component == b.component &&
                                          detail_lowering::owner_of_mass(a.name) == detail_lowering::owner_of_mass(b.name)));
  };
  numbers d(n * n, 0.0);
  for (std::size_t p = 0; p < n; ++p) {
    d[p * n + p] = detail_lowering::reads_log_odds(parameters[p]) ? link_value(logit_map(), read[p][i]).derivative
                   : !parameters[p].free_scale                    ? 1.0
                   : parameters[p].link.name == "alr"             ? natural[p][i]
                                                                  : link_value(parameters[p].link, read[p][i]).derivative;
    for (std::size_t q = 0; q < n; ++q)
      if (of_one_set(parameters[p], parameters[q])) d[p * n + q] -= natural[p][i] * natural[q][i];
  }
  return d;
}

std::vector<numbers> law_data(const lowered_model& model) {
  const engine::row_model_spec& s = model.spec;
  std::vector<numbers> out;
  // the window is the last three, and of a vector the upper end of each number
  const std::size_t last = !model.windowed ? 0 : s.response_dimension == 1 ? 3 : static_cast<std::size_t>(s.response_dimension);
  for (std::size_t q = 0; q + last < s.distrib_data.size(); ++q)
    out.push_back(s.data_column[static_cast<std::size_t>(s.distrib_data[q])]);
  return out;
}

observed_rows observed_of(const lowered_model& model, const numbers& transformed) {
  const engine::row_model_spec& s = model.spec;
  observed_rows out;
  out.response = transformed.empty() ? s.y : transformed;
  out.data = law_data(model);
  if (model.windowed && s.response_dimension != 1) {
    const std::size_t d = static_cast<std::size_t>(s.response_dimension), first = s.distrib_data.size() - d;
    for (std::size_t j = 0; j < s.y.size(); ++j)
      out.upper.push_back(s.data_column[static_cast<std::size_t>(s.distrib_data[first + j % d])][j / d]);
  } else if (model.windowed) {
    const auto last = [&](std::size_t k) -> const numbers& {
      return s.data_column[static_cast<std::size_t>(s.distrib_data[s.distrib_data.size() - k])];
    };
    const numbers &entry = last(3), &exit = last(2), &upper = last(1);
    if (upper != s.y) out.upper = upper;
    const auto finite = [](double v) { return std::isfinite(v); };
    if (std::ranges::any_of(entry, finite) || std::ranges::any_of(exit, finite))
      for (std::size_t i = 0; i < entry.size(); ++i) out.window.push_back(entry[i]), out.window.push_back(exit[i]);
  }
  if (counts_categories(model.law)) {
    const auto d = static_cast<std::size_t>(s.response_dimension);
    out.data.assign(1, numbers(s.y.size() / d, 0.0));
    for (std::size_t j = 0; j < s.y.size(); ++j) out.data[0][j / d] += s.y[j];
  }
  return out;
}

std::vector<numbers> parameters_of_fit(const fitted_model_data& f) {
  std::vector<numbers> read;
  const std::vector<lowered_parameter> parameters = row_parameters(f.lowered);
  for (std::size_t p = 0; p < f.link_values.size(); ++p) {
    const std::string name = column_name(parameters[p]);
    const bool there = std::ranges::find(f.rows.columns(), name, &result_column::name) != f.rows.columns().end();
    read.push_back(there ? f.rows.numbers(name) : f.link_values[p]);
  }
  return read;
}

std::vector<std::string> engine_coordinates(const lowered_model& model) {
  std::vector<std::string> names = model.response_coordinates;
  if (names.empty()) return {""};
  if (!model.law.reference.empty())
    std::ranges::stable_partition(names, [&](const std::string& name) { return name != model.law.reference; });
  return names;
}

unit_laws laws_of_rows(const fitted_model_data& f, const std::vector<numbers>& read, const std::vector<numbers>& data,
                       const std::optional<numbers>& window) {
  const lowered_model& low = f.lowered;
  const compiled_form_choice choice =
      find_compiled_form(low.law, {.capabilities = f.form_request.capabilities, .windowed = low.windowed});
  if (!choice.form.unit_operations) refuse_unit_operations(low.law.name);
  unit_laws out{.operations = choice.form.unit_operations,
                .law = choice.form.unit_instance(low.law, f.response_dimension),
                .units = {}};
  const std::size_t n = read.empty() ? 0 : read.front().size();
  out.units.n_units = static_cast<int>(n);
  const auto by_rows = [n](const std::vector<numbers>& columns) {
    numbers all;
    all.reserve(n * columns.size());
    for (std::size_t i = 0; i < n; ++i)
      for (const numbers& c : columns) all.push_back(c.at(i));
    return all;
  };
  out.units.parameters = by_rows(read), out.units.data = by_rows(data);
  if (window) {
    out.units.window = *window;
  } else if (const auto& bounds = f.description.content().distrib->truncation; bounds && !low.law.truncation) {
    const constant_window w = truncation_window(*bounds);  // the fit moved them into the window of each row
    for (std::size_t i = 0; i < n; ++i) out.units.window.push_back(w.after), out.units.window.push_back(w.up_to);
  }
  return out;
}

std::vector<margin_laws> margins_of_rows(const fitted_model_data& f, const std::vector<numbers>& read) {
  const lowered_model& low = f.lowered;
  if (low.law.margins.empty()) return {};
  const compiled_form_choice choice =
      find_compiled_form(low.law, {.capabilities = f.form_request.capabilities, .windowed = low.windowed});
  const std::vector<std::string>& compiled = choice.form.form.margins;
  if (choice.form.margin_operations.size() != compiled.size()) refuse_unit_operations(low.law.name);
  const std::size_t n = read.empty() ? 0 : read.front().size();
  std::vector<margin_laws> out;
  out.reserve(low.law.margins.size());
  std::size_t first = 0;
  for (std::size_t k = 0; k < low.law.margins.size(); ++k) {
    const std::string& name = low.law.margins[k].name;
    const auto j = static_cast<std::size_t>(std::ranges::find(compiled, margin_text(low.law.margins[k])) - compiled.begin());
    if (j == compiled.size() || !choice.form.margin_operations[j]) refuse_unit_operations(low.law.name);
    const std::vector<atom_description>& atoms = low.law.margins[k].atoms;
    const std::size_t own = distrib_catalogue().entry(name).parameters.size() + atoms.size();
    margin_laws one{.column = low.response_coordinates[k], .name = name, .first = first, .laws = {}};
    one.laws.operations = choice.form.margin_operations[j];
    if (!atoms.empty()) one.laws.law = choice.form.margin_instance(low.law.margins[k]);
    one.laws.units.n_units = static_cast<int>(n);
    one.laws.units.parameters.reserve(n * own);
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t p = 0; p < own; ++p) one.laws.units.parameters.push_back(read[first + p].at(i));
    out.push_back(std::move(one));
    first += own;
  }
  return out;
}

numbers means_and_variances(const fitted_model_data& f, const unit_laws& laws, const std::string& law) {
  if (const char* const name = detail_shared::transform_name(f.description.content().response->kind))
    throw model_error(model_error_code::not_applicable, {},
                      std::string("a response with a ") + name + " transform has no mean and no variance in this version",
                      "Ask for the parameters, which are those of the transformed response");
  if (!laws.operations->abilities().means_and_variances)
    throw model_error(model_error_code::not_applicable, {},
                      (law.empty() ? detail_names::quoted(f.lowered.law.name) : law) +
                          " has no mean and no variance in this version",
                      "Ask for the parameters");
  return laws.operations->unit_means_and_variances(laws.law, laws.units);
}

bool counts_categories(const distrib_description& law) { return law.name == "multinomial" || law.name == "ordinal"; }

std::optional<std::vector<numbers>> trials_of(const fitted_model_data& f, const data_table& data,
                                              const std::vector<std::int64_t>& rows) {
  if (!counts_categories(f.lowered.law)) return std::vector<numbers>{};
  const response_description& r = *f.description.content().response;
  const auto field = r.fields.find("size");
  if (field == r.fields.end()) return std::vector<numbers>{numbers(rows.size(), 1.0)};
  if (!data.has_column(field->second)) return {};
  numbers all(static_cast<std::size_t>(data.rows())), out;
  data.read_column(field->second, all);
  for (const std::int64_t i : rows) out.push_back(all[static_cast<std::size_t>(i)]);
  return std::vector<numbers>{std::move(out)};
}

law_of_new_rows write_law_of_new_rows(const fitted_model_data& f, lowered_model& low) {
  // the fit may have written its response in the windowed form, which is then the one to ask for
  const compiled_form_choice form =
      find_compiled_form(low.law, {.capabilities = f.form_request.capabilities, .windowed = low.windowed});
  // the law of a row alone: a class is drawn for each level, but its probabilities are those of the row's own weights
  if (low.spec.reduction.kind != engine::row_reduction_kind::recursion) low.spec.reduction = {}, low.spec.latent_classes = 0;
  if (low.spec.group_width == 0) low.spec.group.clear(), low.spec.n_groups = 0;  // levels without effects
  const int parameters = form.form.write_instance(low.law, low.spec.response_dimension, low.spec);
  low.spec.distrib_instance.check_records = nullptr;  // these rows have no response: what stands in its place is not read
  return {form, parameters};
}

}  // namespace laplace::model::detail_fit
