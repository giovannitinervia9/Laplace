// Hyperparameters with equations, evaluated at the levels of the fit or at the rows of new data.
#include "correlations.hpp"
#include "equation_values.hpp"

#include <laplace/math/normal.hpp>
#include <laplace/model/block_penalties.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <set>
#include <ranges>
#include <string>
#include <utility>
#include <vector>

namespace laplace::model {

namespace {

using detail_fit::nan;
using detail_fit::numbers;
using texts = std::vector<std::string>;

double standard_error_of(const fitted_model_data& f, const numbers& v) {
  const std::size_t n = f.u.size();
  double var = 0.0;
  for (std::size_t col = 0; col < n; ++col) {
    if (v[col] == 0.0) continue;
    for (std::size_t row = 0; row < n; ++row)
      if (v[row] != 0.0) var += v[row] * v[col] * f.criterion_covariance[col * n + row];
  }
  return var >= 0.0 ? std::sqrt(var) : (std::isnan(var) ? nan : 0.0);
}

struct hyper_value_columns {
  texts equation, term, part, name, quantity, level, same_as, state;
  numbers row, estimate, standard_error, lower, upper;

  void add_meta(const penalized_block& b, const std::string& nm, const std::string& qty) {
    equation.push_back(b.equation);
    term.push_back(b.term);
    part.push_back(b.part);
    name.push_back(nm);
    quantity.push_back(qty);
  }

  void add_values(double est, double se, double lo, double hi, std::string st) {
    estimate.push_back(est);
    standard_error.push_back(se);
    lower.push_back(lo);
    upper.push_back(hi);
    state.push_back(std::move(st));
  }

  result_table finish(bool for_levels) {
    if (for_levels)
      return result_table({{"equation", std::move(equation)},
                           {"term", std::move(term)},
                           {"part", std::move(part)},
                           {"name", std::move(name)},
                           {"quantity", std::move(quantity)},
                           {"level", std::move(level)},
                           {"same_as", std::move(same_as)},
                           {"estimate", std::move(estimate)},
                           {"standard_error", std::move(standard_error)},
                           {"lower", std::move(lower)},
                           {"upper", std::move(upper)},
                           {"state", std::move(state)}});
    return result_table({{"equation", std::move(equation)},
                         {"term", std::move(term)},
                         {"part", std::move(part)},
                         {"name", std::move(name)},
                         {"quantity", std::move(quantity)},
                         {"row", std::move(row)},
                         {"estimate", std::move(estimate)},
                         {"standard_error", std::move(standard_error)},
                         {"lower", std::move(lower)},
                         {"upper", std::move(upper)},
                         {"state", std::move(state)}});
  }
};

void append_hyper_row(const fitted_model_data& f, const penalized_block& b, std::size_t k,
                      const detail_fit::rows_of_equations& at, std::size_t idx, double z, bool can_error,
                      hyper_value_columns& out) {
  const block_hyperparameter& h = b.table.hyperparameters[k];
  const hyperparameter_source& src = b.sources[k];
  const std::size_t n = f.u.size();
  double eta = 0.0;
  numbers v(n, 0.0);
  bool any_estimated = false;
  for (std::size_t c = 0; c < src.equation.size(); ++c) {
    const equation_column& col = src.equation[c];
    const double w = at.weights[k][c][idx];
    if (col.coordinate >= 0) {
      const auto a = static_cast<std::size_t>(col.coordinate);
      eta += w * f.u[a];
      v[a] += w;
      any_estimated = true;
    } else {
      eta += w * col.value;
    }
  }
  const double est = hyperparameter_natural_value(h, eta);
  std::string st = !any_estimated ? "held" : detail_fit::reaches_end(f.equation_ends, v) ? "boundary" : "estimated";
  // the equation of a correlation that is held at 0 because the scale of an effect went to 0
  const auto known = [&](std::size_t a) { return v[a] == 0.0 || f.criterion_covariance[a * (n + 1)] == 0.0; };
  if (st == "estimated" && can_error && std::ranges::any_of(v, [](double w) { return w != 0.0; }) &&
      std::ranges::all_of(std::views::iota(std::size_t{0}, n), known))
    st = "boundary";
  double se = nan, lo = nan, hi = nan;
  if (st == "estimated" && can_error) {
    const double s = standard_error_of(f, v);
    if (std::isfinite(s)) {
      se = std::abs(hyperparameter_natural_derivative(h, eta)) * s;
      const double a = hyperparameter_natural_value(h, eta - z * s);
      const double c = hyperparameter_natural_value(h, eta + z * s);
      lo = std::min(a, c);
      hi = std::max(a, c);
    }
  }
  out.add_values(est, se, lo, hi, std::move(st));
}

struct block_correlation_data {
  numbers corr;
  std::vector<numbers> deriv;  // [k][i * d + j]
};

// The table of the correlations of a block: its own, or that of the normal scores when its laws are joined, whose
// hyperparameters are the last ones of the block.
block_law_table correlated_table(const penalized_block& b) {
  return b.table.score_correlation ? score_law_of_block(b.table) : b.table;
}

std::vector<block_correlation_data> precompute_correlations(const fitted_model_data& f, const penalized_block& b,
                                                            const detail_fit::rows_of_equations& at, std::size_t count) {
  const std::size_t nh = b.sources.size();
  const block_law_table table = correlated_table(b);
  const std::size_t own = table.hyperparameters.size(), first = nh - own, d = b.table.coordinates.size();
  std::vector<block_correlation_data> data(count);
  for (std::size_t idx = 0; idx < count; ++idx) {
    const numbers all = detail_fit::free_values(f, b, at, idx);
    const numbers free(all.begin() + static_cast<std::ptrdiff_t>(first), all.end());
    data[idx].corr = covariance_of_block(table, free).correlation;
    data[idx].deriv.assign(nh, numbers(d * d, 0.0));
    for (std::size_t k = 0; k < own; ++k)
      data[idx].deriv[first + k] = correlation_d1_of_block(table, free, static_cast<int>(k));
  }
  return data;
}

void append_correlation_row(const fitted_model_data& f, const penalized_block& b,
                            const detail_fit::rows_of_equations& at, const block_correlation_data& cd,
                            std::size_t idx, std::size_t entry, double z, bool can_error, hyper_value_columns& out) {
  const std::size_t n = f.u.size();
  const std::size_t nh = b.sources.size();
  numbers v(n, 0.0);
  bool any_estimated = false;
  for (std::size_t k = 0; k < nh; ++k) {
    const double g_k = cd.deriv[k][entry];
    if (g_k == 0.0) continue;
    const hyperparameter_source& src = b.sources[k];
    if (!src.equation.empty()) {
      for (std::size_t c = 0; c < src.equation.size(); ++c) {
        if (src.equation[c].coordinate >= 0) {
          v[static_cast<std::size_t>(src.equation[c].coordinate)] += g_k * at.weights[k][c][idx];
          any_estimated = true;
        }
      }
    } else if (src.coordinate >= 0) {
      v[static_cast<std::size_t>(src.coordinate)] += g_k;
      any_estimated = true;
    }
  }
  const double r = cd.corr[entry];
  std::string st = !any_estimated ? "held" : detail_fit::reaches_end(f.equation_ends, v) ? "boundary" : "estimated";
  // a number of the matrix without an equation can be at the end of its domain: the error takes it as known
  bool known = false, varies = false;
  for (std::size_t a = 0; a < n && st == "estimated" && can_error; ++a)
    if (v[a] != 0.0) (f.criterion_covariance[a * (n + 1)] == 0.0 ? known : varies) = true;
  if (known) st = varies ? "given_boundary" : "boundary";
  double se = nan, lo = nan, hi = nan;
  if ((st == "estimated" || st == "given_boundary") && can_error) {
    se = standard_error_of(f, v);
    if (std::isfinite(se) && std::fabs(r) < 1.0) {
      const double at_r = std::atanh(r);
      const double step = z * se / (1.0 - r * r);
      lo = std::tanh(at_r - step);
      hi = std::tanh(at_r + step);
    }
  }
  out.add_values(r, se, lo, hi, std::move(st));
}

}  // namespace

result_table fitted_model::hyper_value_table(double level) const {
  if (!(level > 0.0 && level < 1.0))
    throw model_error(model_error_code::invalid_number, {}, "the level of an interval is between 0 and 1");
  const fitted_model_data& f = *data_;
  const double z = math::Phi_inv(0.5 * (1.0 + level));
  const bool can_error = !f.criterion_covariance.empty() && f.certificate.state != certificate_state::not_converged;
  hyper_value_columns out;
  for (const penalized_block& b : f.penalties.blocks) {
    if (!detail_fit::has_equations(b)) continue;
    const detail_fit::rows_of_equations at = detail_fit::equations_of_fit(b);
    const std::size_t n_levels = b.replicates.size();
    texts same(n_levels);
    std::map<numbers, std::size_t> first_with;  // by the weights of all the equations
    for (std::size_t g = 0; g < n_levels; ++g) {
      numbers key;
      for (const std::vector<numbers>& of_one : at.weights)
        for (const numbers& w : of_one) key.push_back(w[g]);
      same[g] = b.replicate_labels[first_with.try_emplace(std::move(key), g).first->second];
    }
    for (std::size_t k = 0; k < b.sources.size(); ++k) {
      if (b.sources[k].equation.empty()) continue;
      const std::string& h_name = b.table.hyperparameters[k].name;
      for (std::size_t g = 0; g < n_levels; ++g) {
        out.add_meta(b, h_name, "hyperparameter");
        out.level.push_back(b.replicate_labels[g]);
        out.same_as.push_back(same[g]);
        append_hyper_row(f, b, k, at, g, z, can_error, out);
      }
    }
    if (b.table.coordinates.size() >= 3 && detail_fit::has_correlations(correlated_table(b))) {
      const auto pairs = detail_fit::correlation_pairs(correlated_table(b));
      const std::size_t d = b.table.coordinates.size();
      const std::vector<block_correlation_data> cd = precompute_correlations(f, b, at, n_levels);
      std::size_t p_idx = 0;
      for (std::size_t i = 1; i < d; ++i)
        for (std::size_t j = 0; j < i; ++j, ++p_idx) {
          const std::string p_name = "correlation(" + pairs[p_idx].first + ", " + pairs[p_idx].second + ")";
          for (std::size_t g = 0; g < n_levels; ++g) {
            out.add_meta(b, p_name, "correlation");
            out.level.push_back(b.replicate_labels[g]);
            out.same_as.push_back(same[g]);
            append_correlation_row(f, b, at, cd[g], g, i * d + j, z, can_error, out);
          }
        }
    }
  }
  return out.finish(true);
}

result_table fitted_model::hyper_value_table(const data_table& data, double level) const {
  if (!(level > 0.0 && level < 1.0))
    throw model_error(model_error_code::invalid_number, {}, "the level of an interval is between 0 and 1");
  const fitted_model_data& f = *data_;
  const double z = math::Phi_inv(0.5 * (1.0 + level));
  const bool can_error = !f.criterion_covariance.empty() && f.certificate.state != certificate_state::not_converged;
  const auto n_rows = static_cast<std::size_t>(data.rows());
  hyper_value_columns out;
  for (const penalized_block& b : f.penalties.blocks) {
    if (!detail_fit::has_equations(b)) continue;
    std::vector<std::string> col_names;
    std::set<std::string> seen;
    for (const lowered_model& m : b.equation_models)
      for (const lowered_column& col : m.columns)
        if (seen.insert(col.name).second) col_names.push_back(col.name);
    const std::vector<std::int64_t> complete = data.complete_rows(col_names);
    std::vector<std::int64_t> row_pos(n_rows, -1);
    for (std::size_t idx = 0; idx < complete.size(); ++idx)
      row_pos[static_cast<std::size_t>(complete[idx])] = static_cast<std::int64_t>(idx);
    const detail_fit::rows_of_equations at =
        complete.empty() ? detail_fit::rows_of_equations{} : detail_fit::equations_at(f, b, data, complete);

    for (std::size_t k = 0; k < b.sources.size(); ++k) {
      if (b.sources[k].equation.empty()) continue;
      const std::string& h_name = b.table.hyperparameters[k].name;
      for (std::size_t r = 0; r < n_rows; ++r) {
        out.add_meta(b, h_name, "hyperparameter");
        out.row.push_back(static_cast<double>(r + 1));
        if (row_pos[r] < 0) {
          out.add_values(nan, nan, nan, nan, "missing");
        } else {
          append_hyper_row(f, b, k, at, static_cast<std::size_t>(row_pos[r]), z, can_error, out);
        }
      }
    }
    if (b.table.coordinates.size() >= 3 && detail_fit::has_correlations(correlated_table(b))) {
      const auto pairs = detail_fit::correlation_pairs(correlated_table(b));
      const std::size_t d = b.table.coordinates.size();
      const std::vector<block_correlation_data> cd =
          complete.empty() ? std::vector<block_correlation_data>{} : precompute_correlations(f, b, at, complete.size());
      std::size_t p_idx = 0;
      for (std::size_t i = 1; i < d; ++i)
        for (std::size_t j = 0; j < i; ++j, ++p_idx) {
          const std::string p_name = "correlation(" + pairs[p_idx].first + ", " + pairs[p_idx].second + ")";
          for (std::size_t r = 0; r < n_rows; ++r) {
            out.add_meta(b, p_name, "correlation");
            out.row.push_back(static_cast<double>(r + 1));
            if (row_pos[r] < 0) {
              out.add_values(nan, nan, nan, nan, "missing");
            } else {
              const auto idx = static_cast<std::size_t>(row_pos[r]);
              append_correlation_row(f, b, at, cd[idx], idx, i * d + j, z, can_error, out);
            }
          }
        }
    }
  }
  return out.finish(false);
}

}  // namespace laplace::model
