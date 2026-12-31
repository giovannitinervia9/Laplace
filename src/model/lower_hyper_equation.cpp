// An equation of a hyperparameter is lowered as that of the mean of a small Gaussian model with one row per level, so that
// its columns, its coding of factors and its names are those of every other equation.
#include "lower_hyper_equation.hpp"

#include <laplace/engine/penalty_design.hpp>

#include "name_list.hpp"

#include <algorithm>
#include <cstddef>
#include <iterator>
#include <utility>

namespace laplace::model::detail_lowering {

using detail_names::quoted;
using code = model_error_code;

namespace {

bool reads(const model_content& model, const term_sum& sum, const std::string& value) {
  return std::ranges::any_of(sum.terms, [&](const model_term& t) {
    const auto* v = std::get_if<value_content>(&t.content);
    return v && (v->value == value || reads(model, model.values.at(v->value), value));
  });
}

template <class Lower>
lowered_model run_small_model(const model_content& model, const data_table& data, const term_sum& equation,
                              const std::string& name, Lower&& lower) {
  if (reads(model, equation, "mu"))  // its coefficients would have the name of the equation below
    throw model_error(code::unsupported_combination, {},
                      "the equation of " + quoted(name) + " reads a value named `mu`, a name that is not free here",
                      "Give the value another name");
  data_table table = data;  // the columns are shared, not copied
  std::string zeros = "response";
  while (table.has_column(zeros)) zeros += "_";
  table.add_column(zeros, std::vector<double>(static_cast<std::size_t>(data.rows()), 0.0));
  model_description m;
  m.content().values = model.values;
  m.response(zeros, named_distrib("gaussian1").hold("sigma", 1.0));
  m.parameter("mu") = equation;
  try {
    return lower(m, table);
  } catch (const model_error& e) {
    const std::string of_mean = "equation of `mu`";
    std::string sentence = e.sentence();
    sentence = sentence.starts_with(of_mean) ? sentence.substr(of_mean.size()) : ": " + sentence;
    throw model_error(e.code(),
                      {.column = e.place().column, .level = e.place().level, .row = e.place().row, .capacity = e.place().capacity},
                      "the equation of " + quoted(name) + sentence, e.remedy());
  }
}

lowered_model lower_small_model(const model_content& model, const data_table& data, const term_sum& equation,
                                const std::string& name, const std::vector<std::int64_t>& rows) {
  return run_small_model(model, data, equation, name, [&](const model_description& m, const data_table& table) {
    return lower_plain_model(m, table, rows);
  });
}

std::vector<hyper_column> columns_of(const lowered_model& low, std::size_t rows) {
  std::vector<hyper_column> out;
  for (const lowered_coordinate& c : low.coordinates)
    out.push_back({c.equation == "mu" ? "" : c.equation, c.term, c.label, {}, std::vector<double>(rows, 0.0)});
  const int predictor = low.spec.param_value.front();
  for (const engine::design_entries& d : low.spec.design) {
    if (d.predictor != predictor) continue;
    for (std::size_t e = 0; e < d.value.size(); ++e)
      if (d.coefficient[e] >= 0)
        out[static_cast<std::size_t>(d.coefficient[e])].weights[e / static_cast<std::size_t>(d.width)] += d.value[e];
  }
  for (const held_coordinate& h : low.held) out[static_cast<std::size_t>(h.coordinate)].held = h.value;
  if (const auto p = static_cast<std::size_t>(predictor); p < low.spec.offset.size() && !low.spec.offset[p].empty())
    out.push_back({{}, {}, {}, 1.0, low.spec.offset[p]});
  return out;
}

}  // namespace

hyper_columns lower_hyper_equation(const model_content& model, const data_table& data, const term_sum& equation,
                                   const std::string& name, const std::vector<std::int64_t>& rows) {
  lowered_model low = lower_small_model(model, data, equation, name, rows);
  for (const lowered_term& t : low.terms)
    if (t.source && (t.source->assigned_role == integrated ||
                     std::ranges::any_of(t.source->coefficient_roles, [](const auto& r) { return r.second == integrated; })))
      throw model_error(code::not_applicable, {},
                        "the equation of " + quoted(name) + ", term " + quoted(t.term) +
                            ": its coefficients are on the criterion and cannot be integrated");
  hyper_columns out;
  out.columns = columns_of(low, rows.size());
  for (const lowering_decision& d : low.decisions)
    if (!d.equation.empty()) out.decisions.push_back("In the equation of " + quoted(name) + ": " + d.text);
  engine::row_model_spec empty;
  empty.response_dimension = 1;
  empty.y = {0.0};
  low.spec = std::move(empty);
  low.value_bases.clear();
  out.model = std::move(low);
  return out;
}

std::vector<hyper_column> hyper_columns_at(const model_content& model, const data_table& data, const term_sum& equation,
                                           const std::string& name, const lowered_model& fitted,
                                           const std::vector<std::int64_t>& rows) {
  const lowered_model low = run_small_model(model, data, equation, name, [&](const model_description& m, const data_table& table) {
    return lower_new_rows(m, fitted, table, rows, new_level_rule::refuse);
  });
  return columns_of(low, rows.size());
}

std::vector<engine::penalty_term> terms_with_equations(const penalized_block& block, std::vector<engine::penalty_term> own,
                                                       int first_outer, int free_outer) {
  std::vector<engine::penalty_term> all;
  const std::vector<std::vector<int>> places = detail_block::places_in_terms(block.table);
  for (std::size_t l = 0; l < own.size(); ++l) {
    engine::penalty_term& term = own[l];
    const std::vector<int>& mine = places[l];
    const bool with_equation = std::ranges::any_of(
        mine, [&](int k) { return k >= 0 && !block.sources[static_cast<std::size_t>(k)].equation.empty(); });
    if (!with_equation) {
      all.push_back(std::move(term));
      continue;
    }
    const std::size_t levels = term.replicates.size();
    std::vector<double> fixed;  // the coefficients that are held; for the engine they are outer coordinates from free_outer
    std::vector<engine::hyperparameter_design> design;
    for (std::size_t j = 0; j < term.theta_source.size(); ++j) {
      engine::hyperparameter_design d;
      const hyperparameter_source none, &s = mine[j] >= 0 ? block.sources[static_cast<std::size_t>(mine[j])] : none;
      if (!s.equation.empty()) {
        d.map = engine_hyperparameter(block.table.hyperparameters[static_cast<std::size_t>(mine[j])]).map;
        for (const equation_column& c : s.equation) {
          d.outer.push_back(c.coordinate >= 0 ? first_outer + c.coordinate : free_outer + static_cast<int>(fixed.size()));
          if (c.coordinate < 0) fixed.push_back(c.value);
        }
        for (std::size_t g = 0; g < levels; ++g)
          for (const equation_column& c : s.equation) d.rows.push_back(c.weights[g]);
      } else if (term.theta_source[j] >= 0) {
        // the criterion applies the map of this coordinate, so the design has the identity
        d.outer = {term.theta_source[j]};
        d.rows.assign(levels, 1.0);
      } else {
        d.value = term.theta_value[j];
      }
      design.push_back(std::move(d));
    }
    for (engine::penalty_term& t : engine::make_design_penalty_terms(*term.penalty, term.replicates, design)) {
      for (std::size_t j = 0; j < t.theta_source.size(); ++j)
        if (t.theta_source[j] >= free_outer) {
          t.theta_value[j] = fixed[static_cast<std::size_t>(t.theta_source[j] - free_outer)];
          t.theta_source[j] = -1;
        }
      all.push_back(std::move(t));
    }
  }
  return all;
}

}  // namespace laplace::model::detail_lowering
