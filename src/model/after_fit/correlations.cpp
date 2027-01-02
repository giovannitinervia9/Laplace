// The correlations that a fitted model estimates as constants, and those of the response on each row.
#include "correlations.hpp"

#include "coefficient_curvature.hpp"
#include "../engine_map.hpp"
#include "../lower_latent.hpp"

#include <laplace/math/normal.hpp>
#include <laplace/model/block_penalties.hpp>
#include <laplace/model/distrib_catalogue.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <map>
#include <stdexcept>
#include <span>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace laplace::model {

namespace {

using detail_fit::nan;
using detail_fit::numbers;
using detail_fit::parameter_index;
using code = model_error_code;
using texts = std::vector<std::string>;

// The numbers of the matrix that each value reads, and the state of the value.
// A value reads a number when its derivative in it is above rounding at a point inside the domain; at the end itself it can
// round to zero.
constexpr double reads_above = 1e-10;
struct value_reads {
  std::vector<numbers> correlation, sd;  // [k][i * d + j] and [k][i]: the derivatives at the probe
};

value_reads reads_of(const block_law_table& table, bool need_sd, bool need_corr = true) {
  const std::size_t nh = table.hyperparameters.size();
  numbers free(nh);
  for (std::size_t k = 0; k < nh; ++k) {
    const block_hyperparameter& h = table.hyperparameters[k];
    free[k] = h.name == "nu" ? hyperparameter_free_value(h, 6.0) : 0.3 + 0.07 * static_cast<double>(k);
  }
  value_reads out;
  if (need_corr) {
    out.correlation.resize(nh);
    for (std::size_t k = 0; k < nh; ++k) out.correlation[k] = correlation_d1_of_block(table, free, static_cast<int>(k));
  }
  if (need_sd) {
    out.sd.resize(nh);
    for (std::size_t k = 0; k < nh; ++k) out.sd[k] = standard_deviation_d1_of_block(table, free, static_cast<int>(k));
  }
  return out;
}

std::string state_of(const texts& states, const std::function<bool(std::size_t)>& reads, bool at_end) {
  bool all_held = true, any_boundary = false, any_estimated = false;
  for (std::size_t k = 0; k < states.size(); ++k) {
    if (!reads(k) || states[k] == "held") continue;
    all_held = false;
    if (states[k] == "boundary") any_boundary = true;
    else any_estimated = true;
  }
  if (all_held) return "held";
  if (!any_boundary) return "estimated";
  if (any_estimated && !at_end) return "given_boundary";
  return "boundary";
}

// The correlations when each number at its end goes on to it: 30 further on the free scale, on the side where they move less.
numbers correlations_at_ends(const block_law_table& table, numbers free, const texts& states) {
  numbers current = covariance_of_block(table, free).correlation;
  const auto distance = [&](const numbers& other) {
    double sum = 0.0;
    for (std::size_t q = 0; q < current.size(); ++q) sum += std::fabs(other[q] - current[q]);
    return sum;
  };
  for (std::size_t k = 0; k < free.size(); ++k) {
    if (states[k] != "boundary") continue;
    const double base = free[k];
    free[k] = base - 30.0;
    const numbers minus_corr = covariance_of_block(table, free).correlation;
    const double minus_sum = distance(minus_corr);
    free[k] = base + 30.0;
    const numbers plus_corr = covariance_of_block(table, free).correlation;
    const double plus_sum = distance(plus_corr);
    if (std::isnan(minus_sum) && std::isnan(plus_sum)) {
      free[k] = base;
    } else if (std::isnan(plus_sum) || (!std::isnan(minus_sum) && minus_sum <= plus_sum)) {
      free[k] = base - 30.0;
      current = minus_corr;
    } else {
      free[k] = base + 30.0;
      current = plus_corr;
    }
  }
  return current;
}

bool has_error(const std::string& state) { return state == "estimated" || state == "given_boundary"; }

// The state of each correlation, over the rows of the lower triangle.
texts pair_states(const block_law_table& table, const numbers& free, const texts& states) {
  const value_reads reads = reads_of(table, false);
  const bool any_boundary = std::ranges::find(states, "boundary") != states.end();
  const numbers end = any_boundary ? correlations_at_ends(table, free, states) : numbers{};
  const std::size_t d = table.coordinates.size();
  texts out;
  for (std::size_t i = 1; i < d; ++i)
    for (std::size_t j = 0; j < i; ++j) {
      const std::size_t e = i * d + j;
      out.push_back(state_of(states, [&](std::size_t k) { return std::fabs(reads.correlation[k][e]) > reads_above; },
                             any_boundary && 1.0 - std::fabs(end[e]) < 1e-10));
    }
  return out;
}

struct spread_row {
  std::string quantity, equation, term, part, first, second;
  double estimate = nan, standard_error = nan;
  std::string state, note;
};

// The rows of the correlations and, when asked, of the standard deviations of the coefficients; with `varying`, also rows
// for the matrix of a response that has an equation. A matrix of effects has none: the fit refuses it.
std::vector<spread_row> spread_rows(const fitted_model_data& f, covariance_kind kind, bool standard_deviations, bool varying) {
  const model_content& content = f.description.content();
  std::vector<spread_row> out;

  const auto append_correlations = [&](const std::string& eq, const std::string& tm, const std::string& pt,
                                       const block_law_table& table, const numbers& corr, const numbers& se,
                                       const texts& row_states, const std::string& note = {}) {
    const auto pairs = detail_fit::correlation_pairs(table);
    const std::size_t d = table.coordinates.size();
    std::size_t pair = 0;
    for (std::size_t i = 1; i < d; ++i)
      for (std::size_t j = 0; j < i; ++j, ++pair)
        out.push_back({"correlation", eq, tm, pt, pairs[pair].first, pairs[pair].second, corr[i * d + j], se[pair],
                       row_states[pair], note});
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
      const numbers corr = covariance_of_block(m, free).correlation;
      const std::size_t d = m.coordinates.size();
      const std::size_t n_pairs = d * (d - 1) / 2;
      const texts row_states = pair_states(m, free, states);
      numbers se(n_pairs, nan);
      if (std::ranges::any_of(row_states, has_error)) {
        std::vector<std::map<int, double>> rows(n_pairs);
        for (std::size_t k = 0; k < nh; ++k) {
          if (coord[k] < 0 || states[k] == "held" || states[k] == "boundary") continue;
          const numbers dr = correlation_d1_of_block(m, free, static_cast<int>(k));
          std::size_t pair = 0;
          for (std::size_t i = 1; i < d; ++i)
            for (std::size_t j = 0; j < i; ++j, ++pair) {
              if (!has_error(row_states[pair])) continue;
              if (const double v = dr[i * d + j]; v != 0.0) rows[pair][coord[k]] += v;
            }
        }
        se = detail_fit::standard_errors(f, rows, kind);
        for (std::size_t pair = 0; pair < n_pairs; ++pair)
          if (!has_error(row_states[pair])) se[pair] = nan;
      }
      append_correlations("", "", "", m, corr, se, row_states);
    } else if (varying) {
      for (const auto& [first_name, second_name] : detail_fit::correlation_pairs(m))
        out.push_back({"correlation", "", "", "", first_name, second_name, nan, nan, "varies",
                       "a number of the matrix has an equation, so the correlations differ between the rows; a prediction gives them"});
    }
  }

  const std::size_t n = f.u.size();
  const auto error_of = [&](const numbers& g) {
    double var = 0.0;
    for (std::size_t col = 0; col < n; ++col) {
      if (g[col] == 0.0) continue;
      for (std::size_t row = 0; row < n; ++row)
        if (g[row] != 0.0) var += g[row] * g[col] * f.criterion_covariance[col * n + row];
    }
    return var >= 0.0 ? std::sqrt(var) : (std::isnan(var) ? nan : 0.0);
  };
  const bool can_error = !f.criterion_covariance.empty() && f.certificate.state != certificate_state::not_converged;

  for (const penalized_block& b : f.penalties.blocks) {
    // of joined laws, the table of the normal scores, whose hyperparameters are the last ones of the block
    const bool joined = b.table.score_correlation.has_value();
    const block_law_table table = joined ? score_law_of_block(b.table) : b.table;
    if (table.laws.size() != 1 || table.laws.front().form != block_law_form::elliptical || table.difference_order != 0)
      continue;
    if (b.owner == block_owner_kind::block && content.blocks.at(b.term).across_levels) continue;
    const bool want_sd = standard_deviations && !joined;
    const bool want_corr = detail_fit::has_correlations(table);
    if (!want_sd && !want_corr) continue;

    const std::size_t nh = table.hyperparameters.size();
    const std::span<const hyperparameter_source> sources = std::span(b.sources).last(nh);
    if (std::ranges::any_of(sources, [](const hyperparameter_source& one) { return !one.equation.empty(); })) continue;
    numbers free(nh);
    texts states(nh);
    for (std::size_t k = 0; k < nh; ++k) {
      const int a = sources[k].coordinate;
      if (a >= 0) {
        free[k] = f.u[static_cast<std::size_t>(a)];
        const bool at_boundary =
            !f.criterion_covariance.empty() && f.criterion_covariance[static_cast<std::size_t>(a) * (n + 1)] == 0.0;
        states[k] = at_boundary ? "boundary" : "estimated";
      } else {
        free[k] = hyperparameter_free_value(table.hyperparameters[k], *sources[k].value);
        states[k] = "held";
      }
    }
    const block_covariance cov = covariance_of_block(table, free);
    const std::size_t d = table.coordinates.size();

    if (want_sd) {
      const value_reads reads = reads_of(table, true, false);
      texts sd_states(d);
      bool any_sd_error = false;
      for (std::size_t i = 0; i < d; ++i) {
        sd_states[i] = state_of(states, [&](std::size_t k) { return std::fabs(reads.sd[k][i]) > reads_above; }, false);
        any_sd_error = any_sd_error || (has_error(sd_states[i]) && std::isfinite(cov.sd[i]));
      }
      std::vector<numbers> sd_deriv(nh);
      if (can_error && any_sd_error)
        for (std::size_t k = 0; k < nh; ++k)
          if (sources[k].coordinate >= 0 && states[k] != "held" && states[k] != "boundary")
            sd_deriv[k] = standard_deviation_d1_of_block(table, free, static_cast<int>(k));
      for (std::size_t i = 0; i < d; ++i) {
        double se = nan;
        std::string note;
        if (!std::isfinite(cov.sd[i])) {
          note = "a Student t with `nu` of 2 or less has no finite standard deviation";
        } else if (has_error(sd_states[i]) && can_error) {
          numbers g(n, 0.0);
          for (std::size_t k = 0; k < nh; ++k)
            if (const int a = sources[k].coordinate; a >= 0 && states[k] != "held" && states[k] != "boundary")
              g[static_cast<std::size_t>(a)] += sd_deriv[k][i];
          se = error_of(g);
        }
        out.push_back({"standard_deviation", b.equation, b.term, b.part, table.coordinates[i], "", cov.sd[i], se,
                       sd_states[i], std::move(note)});
      }
    }

    if (want_corr) {
      const std::size_t n_pairs = d * (d - 1) / 2;
      // a joined effect whose scale is at its end has no correlations; those left at 0 say nothing of the other pairs
      std::vector<char> gone(d, 0);
      if (joined)
        for (std::size_t k = 0; k < b.sources.size(); ++k) {
          const std::vector<block_hyperparameter>& all = b.table.hyperparameters;
          const int law = all[k].law, a = b.sources[k].coordinate;
          if (law < 0 || a < 0 || all[k].location || (k > 0 && all[k - 1].law == law && !all[k - 1].location)) continue;  // the scale is the first after the mean
          if (f.criterion_covariance.empty() || f.criterion_covariance[static_cast<std::size_t>(a) * (n + 1)] != 0.0) continue;
          gone[static_cast<std::size_t>(law)] = 1;
          for (const int q : detail_fit::correlations_of_effect(b.table, law)) {
            const std::size_t at = static_cast<std::size_t>(q) + nh - b.sources.size();
            if (free[at] == 0.0) states[at] = "held";
          }
        }
      texts corr_states = pair_states(table, free, states);
      for (std::size_t i = 1, pair = 0; i < d; ++i)
        for (std::size_t j = 0; j < i; ++j, ++pair)
          if (gone[i] || gone[j]) corr_states[pair] = "boundary";
      numbers se(n_pairs, nan);
      if (can_error && std::ranges::any_of(corr_states, has_error)) {
        std::vector<numbers> deriv(nh);
        for (std::size_t k = 0; k < nh; ++k)
          if (sources[k].coordinate >= 0 && states[k] != "held" && states[k] != "boundary")
            deriv[k] = correlation_d1_of_block(table, free, static_cast<int>(k));
        std::size_t pair = 0;
        for (std::size_t i = 1; i < d; ++i)
          for (std::size_t j = 0; j < i; ++j, ++pair) {
            if (!has_error(corr_states[pair])) continue;
            numbers g(n, 0.0);
            for (std::size_t k = 0; k < nh; ++k)
              if (const int a = sources[k].coordinate; a >= 0 && states[k] != "held" && states[k] != "boundary")
                g[static_cast<std::size_t>(a)] += deriv[k][i * d + j];
            se[pair] = error_of(g);
          }
      }
      append_correlations(b.equation, b.term, b.part, table, cov.correlation, se, corr_states,
                          !joined                         ? ""
                          : has_student_coupling(b.table) ? "between the Student t scores of the coefficients, not between the coefficients"
                                                          : "between the normal scores of the coefficients, not between the coefficients");
    }
  }

  return out;
}

}  // namespace

namespace detail_fit {

std::vector<int> correlations_of_effect(const block_law_table& table, int effect) {
  std::vector<int> out;
  if (!table.score_correlation) return out;
  const int d = static_cast<int>(table.coordinates.size()), size = static_cast<int>(table.hyperparameters.size());
  int q = 0;
  while (q < size && table.hyperparameters[static_cast<std::size_t>(q)].law >= 0) ++q;
  if (d == 2) {
    for (; q < size; ++q) out.push_back(q);
  } else if (table.score_correlation->name == "unstructured_correlation") {
    for (int i = 1; i < d; ++i)
      for (int j = 0; j < i; ++j, ++q)
        if (i == effect || j == effect) out.push_back(q);
  }
  return out;
}

std::size_t parameter_index(const lowered_model& model, const std::string& name) {
  for (std::size_t p = 0; p < model.parameters.size(); ++p)
    if (model.parameters[p].name == name) return p;
  throw std::logic_error("correlations: parameter " + name + " is not in the lowered model");
}

std::vector<std::size_t> matrix_parameters(const lowered_model& model, const block_law_table& matrix) {
  std::vector<std::size_t> place;
  place.reserve(matrix.hyperparameters.size());
  for (const block_hyperparameter& h : matrix.hyperparameters) place.push_back(parameter_index(model, h.name));
  return place;
}

bool has_correlations(const block_law_table& table) {
  if (table.coordinates.size() < 2 || table.laws.size() != 1 || table.laws.front().form != block_law_form::elliptical)
    return false;
  const std::string& name = table.laws.front().structure.name;
  return name != "diagonal" && name != "scaled_identity";
}

std::optional<block_law_table> response_scale_matrix(const distrib_description& law, const std::vector<std::string>& columns) {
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
  return table;
}

std::optional<block_law_table> response_matrix(const distrib_description& law, const std::vector<std::string>& columns) {
  std::optional<block_law_table> table = response_scale_matrix(law, columns);
  if (table && !has_correlations(*table)) table.reset();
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
  const std::vector<std::size_t> place = matrix_parameters(model, matrix);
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
  const std::vector<spread_row> rows = spread_rows(*data_, covariance_kind::with_criterion_uncertainty, false, false);
  texts equation, term, part, first, second, state;
  numbers estimate, standard_error;
  for (const spread_row& r : rows) {
    equation.push_back(r.equation);
    term.push_back(r.term);
    part.push_back(r.part);
    first.push_back(r.first);
    second.push_back(r.second);
    estimate.push_back(r.estimate);
    standard_error.push_back(r.standard_error);
    state.push_back(r.state);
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

result_table fitted_model::correlation_table(const correlation_request& request) const {
  if (!(request.interval.level > 0.0 && request.interval.level < 1.0))
    throw model_error(code::invalid_number, {}, "the level of an interval is between 0 and 1");
  const auto* wald = std::get_if<engine::wald_statistic>(&request.interval.statistic);
  if (!wald || wald->reference != engine::wald_reference::chi_squared)
    throw model_error(code::not_applicable, {},
                      "the intervals of the correlations of a matrix are Wald intervals with a chi-squared reference",
                      "Ask for the profile of the hyperparameter for the correlation of two columns");

  const fitted_model_data& f = *data_;
  const covariance_kind kind = wald->covariance.value_or(
      f.plan.route == fit_route::break_points ? covariance_kind::conditional : covariance_kind::with_criterion_uncertainty);
  const double z = math::Phi_inv(0.5 * (1.0 + request.interval.level));
  const std::string cov_label = covariance_name(kind);
  const std::vector<spread_row> rows = spread_rows(f, kind, request.standard_deviations, true);

  texts quantity, equation, term, part, first, second, state, covariance, note;
  numbers estimate, standard_error, lower, upper;
  for (const spread_row& r : rows) {
    double lo = nan, hi = nan;
    if (r.standard_error > 0.0 && std::isfinite(r.standard_error)) {
      if (r.quantity == "correlation") {
        if (std::fabs(r.estimate) < 1.0) {
          const double at = std::atanh(r.estimate);
          const double step = z * r.standard_error / (1.0 - r.estimate * r.estimate);
          lo = std::tanh(at - step);
          hi = std::tanh(at + step);
        }
      } else if (r.estimate > 0.0 && std::isfinite(r.estimate)) {
        const double step = z * r.standard_error / r.estimate;
        lo = r.estimate * std::exp(-step);
        hi = r.estimate * std::exp(step);
      }
    }
    std::string row_note = r.note;
    if (row_note.empty()) {
      if (f.certificate.state == certificate_state::not_converged &&
          has_error(r.state))
        row_note = "the fit did not converge";
      else if (r.state == "given_boundary")
        row_note = "a number of the matrix is at the end of its domain, and the standard error takes it as known";
    }

    quantity.push_back(r.quantity);
    equation.push_back(r.equation);
    term.push_back(r.term);
    part.push_back(r.part);
    first.push_back(r.first);
    second.push_back(r.second);
    estimate.push_back(r.estimate);
    standard_error.push_back(r.standard_error);
    lower.push_back(lo);
    upper.push_back(hi);
    state.push_back(r.state);
    covariance.push_back(cov_label);
    note.push_back(std::move(row_note));
  }
  return result_table({{"quantity", std::move(quantity)},
                       {"equation", std::move(equation)},
                       {"term", std::move(term)},
                       {"part", std::move(part)},
                       {"first", std::move(first)},
                       {"second", std::move(second)},
                       {"estimate", std::move(estimate)},
                       {"standard_error", std::move(standard_error)},
                       {"lower", std::move(lower)},
                       {"upper", std::move(upper)},
                       {"state", std::move(state)},
                       {"covariance", std::move(covariance)},
                       {"note", std::move(note)}});
}

}  // namespace laplace::model
