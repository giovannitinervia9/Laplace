// The correlations that a fitted model estimates as constants, and those of the response on each row.
#include "correlations.hpp"

#include "coefficient_curvature.hpp"
#include "../engine_map.hpp"
#include "../lower_latent.hpp"

#include <laplace/model/block_penalties.hpp>
#include <laplace/model/distrib_catalogue.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace laplace::model {

namespace {

using detail_fit::nan;
using detail_fit::numbers;
using texts = std::vector<std::string>;

std::size_t parameter_index(const lowered_model& model, const std::string& name) {
  for (std::size_t p = 0; p < model.parameters.size(); ++p)
    if (model.parameters[p].name == name) return p;
  throw std::logic_error("correlations: parameter " + name + " is not in the lowered model");
}

// The state of a matrix looks only at the hyperparameters that its correlations read: not scales, not the shape `beta`.
std::string matrix_state(const block_law_table& table, const texts& states) {
  const std::string& structure = table.laws.front().structure.name;
  const std::size_t first = structure == "scaled" ? table.coordinates.size() : structure == "common_scale" ? 1 : 0;
  bool all_held = true, any_boundary = false;
  for (std::size_t k = first; k < table.hyperparameters.size(); ++k) {
    if (table.hyperparameters[k].name == "beta") continue;
    if (states[k] == "boundary") any_boundary = true;
    if (states[k] != "held") all_held = false;
  }
  if (all_held) return "held";
  if (any_boundary) return "boundary";
  return "estimated";
}

}  // namespace

namespace detail_fit {

bool has_correlations(const block_law_table& table) {
  if (table.coordinates.size() < 2 || table.laws.size() != 1 || table.laws.front().form != block_law_form::elliptical)
    return false;
  const std::string& name = table.laws.front().structure.name;
  return name != "diagonal" && name != "scaled_identity";
}

std::optional<block_law_table> response_matrix(const distrib_description& law, const std::vector<std::string>& columns) {
  const auto& entry = distrib_catalogue().entry(law.name);
  if (!entry.vector || law.components) return std::nullopt;
  structure_description structure;
  if (law.coupling) structure = law.coupling->correlation;
  else if (entry.takes_structure) structure = law.structure.value_or(scaled_structure(unstructured_correlation()));
  else return std::nullopt;
  distrib_description bare = law;  // a held number of the matrix keeps its place
  bare.parameters.clear();
  std::vector<described_parameter> list = described_parameters(bare, columns);
  std::erase_if(list, [](const described_parameter& p) { return !p.of_matrix; });
  const bool precision = entry.matrix_is_precision || structure.name == "correlation_inverse";
  // Do not call describe_block_law(): it replaces the structure of two coordinates by another one, and here the matrix
  // must be the one that the compiled law has.
  block_law_table table;
  table.coordinates = columns;
  table.laws.push_back(block_law_entry{.form = block_law_form::elliptical,
                                       .law = precision ? "mvgaussian2" : "mvgaussian1",
                                       .structure = std::move(structure)});
  for (const described_parameter& p : list) {
    block_hyperparameter h;
    static_cast<described_parameter&>(h) = p;
    table.hyperparameters.push_back(std::move(h));
  }
  if (!has_correlations(table)) return std::nullopt;
  return table;
}

std::vector<std::pair<std::string, std::string>> correlation_pairs(const block_law_table& table) {
  std::vector<std::pair<std::string, std::string>> pairs;
  const std::size_t d = table.coordinates.size();
  for (std::size_t i = 1; i < d; ++i)
    for (std::size_t j = 0; j < i; ++j) pairs.emplace_back(table.coordinates[j], table.coordinates[i]);
  return pairs;
}

std::vector<numbers> correlations_of_rows(const lowered_model& model, const block_law_table& matrix,
                                          const std::vector<numbers>& read) {
  std::vector<std::size_t> place;
  place.reserve(matrix.hyperparameters.size());
  for (const block_hyperparameter& h : matrix.hyperparameters) place.push_back(parameter_index(model, h.name));
  const std::size_t d = matrix.coordinates.size();
  const std::size_t n_pairs = d * (d - 1) / 2;
  const std::size_t n_rows = read.empty() ? 0 : read.front().size();
  std::vector<numbers> out(n_pairs, numbers(n_rows));
  numbers free(place.size());
  for (std::size_t row = 0; row < n_rows; ++row) {
    for (std::size_t k = 0; k < place.size(); ++k) free[k] = read[place[k]][row];
    const numbers corr = covariance_of_block(matrix, free).correlation;
    std::size_t pair = 0;
    for (std::size_t i = 1; i < d; ++i)
      for (std::size_t j = 0; j < i; ++j) out[pair++][row] = corr[i * d + j];
  }
  return out;
}

numbers correlation_derivatives(const lowered_model& model, const block_law_table& matrix, const std::vector<numbers>& read,
                                std::size_t i) {
  const std::size_t d = matrix.coordinates.size(), n = read.size();
  std::vector<std::size_t> place;
  numbers free;
  for (const block_hyperparameter& h : matrix.hyperparameters)
    place.push_back(parameter_index(model, h.name)), free.push_back(read[place.back()][i]);
  numbers out(d * (d - 1) / 2 * n, 0.0);
  for (std::size_t k = 0; k < place.size(); ++k) {
    const numbers dr = correlation_d1_of_block(matrix, free, static_cast<int>(k));
    std::size_t pair = 0;
    for (std::size_t r = 1; r < d; ++r)
      for (std::size_t c = 0; c < r; ++c) out[pair++ * n + place[k]] += dr[r * d + c];
  }
  return out;
}

}  // namespace detail_fit

result_table fitted_model::correlation_table() const {
  const fitted_model_data& f = *data_;
  const model_content& content = f.description.content();
  texts equation, term, part, first, second, state;
  numbers estimate, standard_error;

  const auto append = [&](const std::string& eq, const std::string& tm, const std::string& pt,
                          const block_law_table& table, const numbers& corr, const numbers& se,
                          const std::string& mat_state) {
    const auto pairs = detail_fit::correlation_pairs(table);
    const std::size_t d = table.coordinates.size();
    std::size_t pair = 0;
    for (std::size_t i = 1; i < d; ++i)
      for (std::size_t j = 0; j < i; ++j, ++pair) {
        equation.push_back(eq);
        term.push_back(tm);
        part.push_back(pt);
        first.push_back(pairs[pair].first);
        second.push_back(pairs[pair].second);
        estimate.push_back(corr[i * d + j]);
        standard_error.push_back(se[pair]);
        state.push_back(mat_state);
      }
  };

  if (const auto matrix = detail_fit::response_matrix(*content.distrib, content.response->columns)) {
    const block_law_table& m = *matrix;
    const std::size_t nh = m.hyperparameters.size();
    numbers free(nh);
    std::vector<int> coord(nh, -1);
    texts states(nh);
    bool constant = true;
    for (std::size_t k = 0; k < nh; ++k) {
      const block_hyperparameter& h = m.hyperparameters[k];
      const std::size_t p = parameter_index(f.lowered, h.name);
      const lowered_parameter& parameter = f.lowered.parameters[p];
      if (parameter.held) {
        free[k] = detail_lowering::engine_map(parameter.link).forward(*parameter.held);
        states[k] = "held";
        continue;
      }
      const detail_lowering::parameter_source src = detail_lowering::source_of(content, h);
      if (src.terms && src.terms->terms.size() > 1) {
        constant = false;
        break;
      }
      std::vector<int> readers;
      for (std::size_t j = 0; j < f.lowered.coordinates.size(); ++j)
        if (std::ranges::find(f.lowered.coordinates[j].parameters, static_cast<int>(p)) !=
            f.lowered.coordinates[j].parameters.end())
          readers.push_back(static_cast<int>(j));
      if (readers.size() != 1) {
        constant = false;
        break;
      }
      const int j = readers.front();
      const auto found = std::ranges::find_if(f.lowered.terms, [&](const lowered_term& t) {
        return t.grouping < 0 && t.first == j && t.source &&
               std::holds_alternative<intercept_content>(t.source->content);
      });
      if (found == f.lowered.terms.end()) {
        constant = false;
        break;
      }
      free[k] = f.x[static_cast<std::size_t>(j)];
      coord[k] = j;
      states[k] = f.coefficients.text("state")[static_cast<std::size_t>(j)];
    }
    if (constant) {
      const std::string mat_state = matrix_state(m, states);
      const numbers corr = covariance_of_block(m, free).correlation;
      const std::size_t d = m.coordinates.size();
      const std::size_t n_pairs = d * (d - 1) / 2;
      numbers se(n_pairs, nan);
      if (mat_state == "estimated") {
        std::vector<std::map<int, double>> rows(n_pairs);
        for (std::size_t k = 0; k < nh; ++k) {
          if (coord[k] < 0) continue;
          const numbers dr = correlation_d1_of_block(m, free, static_cast<int>(k));
          std::size_t pair = 0;
          for (std::size_t i = 1; i < d; ++i)
            for (std::size_t j = 0; j < i; ++j, ++pair)
              if (const double v = dr[i * d + j]; v != 0.0) rows[pair][coord[k]] += v;
        }
        se = detail_fit::standard_errors(f, rows, covariance_kind::with_criterion_uncertainty);
      }
      append("", "", "", m, corr, se, mat_state);
    }
  }

  const std::size_t n = f.u.size();
  for (const penalized_block& b : f.penalties.blocks) {
    if (b.table.laws.size() != 1 || b.table.laws.front().form != block_law_form::elliptical ||
        b.table.difference_order != 0 || !detail_fit::has_correlations(b.table))
      continue;
    if (std::ranges::any_of(b.sources, [](const hyperparameter_source& s) { return !s.equation.empty(); })) continue;
    if (b.owner == block_owner_kind::block && content.blocks.at(b.term).across_levels) continue;
    const std::size_t nh = b.table.hyperparameters.size();
    numbers free(nh);
    texts states(nh);
    for (std::size_t k = 0; k < nh; ++k) {
      const int a = b.sources[k].coordinate;
      if (a >= 0) {
        free[k] = f.u[static_cast<std::size_t>(a)];
        const bool at_boundary =
            !f.criterion_covariance.empty() && f.criterion_covariance[static_cast<std::size_t>(a) * (n + 1)] == 0.0;
        states[k] = at_boundary ? "boundary" : "estimated";
      } else {
        free[k] = hyperparameter_free_value(b.table.hyperparameters[k], *b.sources[k].value);
        states[k] = "held";
      }
    }
    const std::string mat_state = matrix_state(b.table, states);
    const numbers corr = covariance_of_block(b.table, free).correlation;
    const std::size_t d = b.table.coordinates.size();
    const std::size_t n_pairs = d * (d - 1) / 2;
    numbers se(n_pairs, nan);
    if (mat_state == "estimated" && !f.criterion_covariance.empty() &&
        f.certificate.state != certificate_state::not_converged) {
      std::vector<numbers> deriv(nh);
      for (std::size_t k = 0; k < nh; ++k)
        if (b.sources[k].coordinate >= 0) deriv[k] = correlation_d1_of_block(b.table, free, static_cast<int>(k));
      std::size_t pair = 0;
      for (std::size_t i = 1; i < d; ++i)
        for (std::size_t j = 0; j < i; ++j, ++pair) {
          numbers g(n, 0.0);
          for (std::size_t k = 0; k < nh; ++k)
            if (const int a = b.sources[k].coordinate; a >= 0) g[static_cast<std::size_t>(a)] += deriv[k][i * d + j];
          double var = 0.0;
          for (std::size_t col = 0; col < n; ++col)
            for (std::size_t row = 0; row < n; ++row) var += g[row] * g[col] * f.criterion_covariance[col * n + row];
          se[pair] = var >= 0.0 ? std::sqrt(var) : (std::isnan(var) ? nan : 0.0);
        }
    }
    append(b.equation, b.term, b.part, b.table, corr, se, mat_state);
  }

  return result_table({{"equation", std::move(equation)},
                       {"term", std::move(term)},
                       {"part", std::move(part)},
                       {"first", std::move(first)},
                       {"second", std::move(second)},
                       {"estimate", std::move(estimate)},
                       {"standard_error", std::move(standard_error)},
                       {"state", std::move(state)}});
}

}  // namespace laplace::model
