// Centering of penalized columns in a lowered model: subtracting column means and shifting the constant.
#include "center_columns.hpp"

#include <algorithm>
#include <cstddef>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace laplace::model::detail_lowering {

namespace {

std::size_t row_count(const engine::row_model_spec& spec) {
  if (!spec.y.empty()) return spec.y.size() / static_cast<std::size_t>(std::max(spec.response_dimension, 1));
  for (const engine::design_entries& d : spec.design)
    if (d.width > 0) return d.value.size() / static_cast<std::size_t>(d.width);
  if (!spec.group.empty()) return spec.group.size();
  if (!spec.weight.empty()) return spec.weight.size();
  for (const std::vector<double>& o : spec.offset)
    if (!o.empty()) return o.size();
  for (const std::vector<double>& c : spec.data_column)
    if (!c.empty()) return c.size();
  return 0;
}

std::vector<std::size_t> term_blocks(const engine::row_model_spec& spec, int predictor, int first, int last) {
  std::vector<std::size_t> indices;
  for (std::size_t b = 0; b < spec.design.size(); ++b) {
    const engine::design_entries& d = spec.design[b];
    if (d.predictor != predictor) continue;
    if (std::ranges::any_of(d.coefficient, [&](int c) { return c >= first && c < last; })) indices.push_back(b);
  }
  return indices;
}

bool blocks_are_complete(const engine::row_model_spec& spec, const std::vector<std::size_t>& block_indices,
                         const std::vector<int>& coordinates) {
  if (block_indices.empty()) return false;
  std::size_t total_width = 0;
  std::set<int> found;
  for (const std::size_t idx : block_indices) {
    const engine::design_entries& d = spec.design[idx];
    total_width += static_cast<std::size_t>(d.width);
    for (const int c : d.coefficient) {
      if (c < 0) return false;
      found.insert(c);
    }
  }
  if (found.size() != total_width) return false;
  return std::ranges::all_of(coordinates, [&](int c) { return found.contains(c); });
}

std::optional<std::set<int>> constant_block_coordinates(const engine::design_entries& d, std::size_t n) {
  if (n == 0 || d.width <= 0 || d.value.size() != n * static_cast<std::size_t>(d.width) ||
      d.coefficient.size() != d.value.size())
    return std::nullopt;
  const auto w = static_cast<std::size_t>(d.width);
  std::set<int> coords;
  for (std::size_t i = 0; i < n; ++i) {
    int active = 0;
    for (std::size_t e = i * w; e < (i + 1) * w; ++e) {
      if (d.coefficient[e] < 0) continue;
      if (d.value[e] != 1.0) return std::nullopt;
      ++active;
      coords.insert(d.coefficient[e]);
    }
    if (active != 1) return std::nullopt;
  }
  if (coords.empty()) return std::nullopt;
  return coords;
}

std::set<int> predictors_of_coordinates(const engine::row_model_spec& spec, const std::set<int>& coords) {
  std::set<int> out;
  for (const engine::design_entries& d : spec.design)
    if (std::ranges::any_of(d.coefficient, [&](int c) { return coords.contains(c); })) out.insert(d.predictor);
  return out;
}

}  // namespace

void subtract_means(engine::row_model_spec& spec, const std::vector<lowered_term>& terms,
                    const std::vector<lowered_centered_columns>& centered) {
  for (const lowered_centered_columns& r : centered) {
    if (r.coordinates.empty()) continue;
    const lowered_term& T = terms[static_cast<std::size_t>(r.term)];
    const int first = T.first, last = T.first + T.count;
    std::map<int, double> mean_of;
    for (std::size_t i = 0; i < r.coordinates.size(); ++i) mean_of.emplace(r.coordinates[i], r.mean[i]);

    const std::vector<std::size_t> block_indices = term_blocks(spec, r.predictor, first, last);
    if (blocks_are_complete(spec, block_indices, r.coordinates)) {
      for (const std::size_t idx : block_indices) {
        engine::design_entries& d = spec.design[idx];
        for (std::size_t e = 0; e < d.value.size(); ++e)
          if (const auto it = mean_of.find(d.coefficient[e]); it != mean_of.end()) d.value[e] -= it->second;
      }
      continue;
    }

    std::set<int> union_coords(r.coordinates.begin(), r.coordinates.end());
    std::size_t n = 0;
    for (const std::size_t idx : block_indices) {
      const engine::design_entries& d = spec.design[idx];
      if (d.width > 0 && n == 0) n = d.value.size() / static_cast<std::size_t>(d.width);
      for (const int c : d.coefficient)
        if (c >= 0) union_coords.insert(c);
    }
    if (n == 0) n = row_count(spec);

    const std::vector<int> cols(union_coords.begin(), union_coords.end());
    const std::size_t W = cols.size();
    std::map<int, std::size_t> col_pos;
    for (std::size_t k = 0; k < W; ++k) col_pos.emplace(cols[k], k);

    engine::design_entries merged;
    merged.predictor = r.predictor;
    merged.width = static_cast<int>(W);
    merged.value.resize(n * W);
    merged.coefficient.resize(n * W);
    for (std::size_t k = 0; k < W; ++k) {
      const auto it = mean_of.find(cols[k]);
      const double neg_mean = it == mean_of.end() ? 0.0 : -it->second;
      for (std::size_t i = 0; i < n; ++i) {
        merged.value[i * W + k] = neg_mean;
        merged.coefficient[i * W + k] = cols[k];
      }
    }
    for (const std::size_t idx : block_indices) {
      const engine::design_entries& d = spec.design[idx];
      if (d.width <= 0) continue;
      const auto dw = static_cast<std::size_t>(d.width);
      for (std::size_t e = 0; e < d.value.size(); ++e) {
        const int c = d.coefficient[e];
        if (c < 0) continue;
        merged.value[(e / dw) * W + col_pos.at(c)] += d.value[e];
      }
    }

    if (block_indices.empty()) {
      spec.design.push_back(std::move(merged));
    } else {
      spec.design[block_indices.front()] = std::move(merged);
      for (std::size_t i = block_indices.size(); i-- > 1;)
        spec.design.erase(spec.design.begin() + static_cast<std::ptrdiff_t>(block_indices[i]));
    }
  }
}

std::map<int, std::vector<std::pair<int, double>>> center_penalized_columns(
    lowered_model& low, const std::vector<std::optional<coordinate_role>>& roles) {
  std::map<int, std::vector<std::pair<int, double>>> shift;
  const std::size_t n = row_count(low.spec);

  const auto has_constant_block = [&](int q, const std::set<int>& K) {
    for (const engine::design_entries& d : low.spec.design) {
      if (d.predictor != q) continue;
      const auto own = constant_block_coordinates(d, n);
      if (own && *own == K) return true;
    }
    return false;
  };

  const auto compute_means = [&](int q, const std::vector<int>& J, int first, int last) {
    std::vector<double> means(J.size(), 0.0);
    if (n == 0) return means;
    std::map<int, std::size_t> pos;
    for (std::size_t i = 0; i < J.size(); ++i) pos.emplace(J[i], i);
    for (const engine::design_entries& d : low.spec.design) {
      if (d.predictor != q) continue;
      if (std::ranges::none_of(d.coefficient, [&](int c) { return c >= first && c < last; })) continue;
      for (std::size_t e = 0; e < d.value.size(); ++e)
        if (const auto it = pos.find(d.coefficient[e]); it != pos.end()) means[it->second] += d.value[e];
    }
    const auto denom = static_cast<double>(n);
    for (double& m : means) m /= denom;
    return means;
  };

  for (std::size_t ti = 0; ti < low.terms.size(); ++ti) {
    const lowered_term& T = low.terms[ti];
    if (T.grouping >= 0 || !T.source) continue;
    const auto* pen = std::get_if<penalized_content>(&T.source->content);
    if (!pen || !pen->options.centered) continue;

    const int first = T.first, last = T.first + T.count;
    std::vector<int> J;
    for (int c = first; c < last; ++c)
      if (roles[static_cast<std::size_t>(c)] == coordinate_role::integrated &&
          !low.coordinates[static_cast<std::size_t>(c)].negated)
        J.push_back(c);
    if (J.empty()) continue;

    std::set<int> P;
    for (const engine::design_entries& d : low.spec.design)
      if (std::ranges::any_of(d.coefficient, [&](int c) { return c >= first && c < last; })) P.insert(d.predictor);

    std::set<int> done;
    bool any_centered = false, any_incomplete = false;

    for (const int p : P) {
      if (done.contains(p)) continue;

      std::vector<std::set<int>> const_blocks;
      for (const engine::design_entries& d : low.spec.design) {
        if (d.predictor != p) continue;
        auto K = constant_block_coordinates(d, n);
        if (!K) continue;
        if (std::ranges::any_of(*K, [&](int k) { return k >= first && k < last; })) continue;
        const_blocks.push_back(std::move(*K));
      }

      for (const std::set<int>& K : const_blocks) {
        const bool eligible = std::ranges::all_of(K, [&](int k) {
          return roles[static_cast<std::size_t>(k)] == coordinate_role::on_criterion &&
                 !low.coordinates[static_cast<std::size_t>(k)].negated;
        });
        if (!eligible) continue;
        const std::set<int> preds = predictors_of_coordinates(low.spec, K);
        const bool subset = std::ranges::all_of(preds, [&](int q) { return P.contains(q); });
        if (!subset) continue;
        const bool none_done = std::ranges::none_of(preds, [&](int q) { return done.contains(q); });
        const bool all_const = none_done && std::ranges::all_of(preds, [&](int q) { return has_constant_block(q, K); });
        if (!all_const) continue;

        bool recorded_shift = false;
        for (const int q : preds) {
          const std::vector<std::size_t> t_blocks = term_blocks(low.spec, q, first, last);
          if (!blocks_are_complete(low.spec, t_blocks, J)) any_incomplete = true;
          const std::vector<double> means = compute_means(q, J, first, last);
          low.centered.push_back({static_cast<int>(ti), q, J, means});
          done.insert(q);
          if (!recorded_shift) {
            for (const int k : K) {
              auto& vec = shift[k];
              for (std::size_t i = 0; i < J.size(); ++i) vec.emplace_back(J[i], -means[i]);
            }
            recorded_shift = true;
          }
        }
        any_centered = true;
        break;
      }
    }

    if (any_centered) {
      std::string text =
          "The mean of each column is subtracted inside the fit, and the constant is given back on the origin of the data.";
      if (any_incomplete) text += " Every row then reads all its columns, also where the matrix has no entry.";
      low.decisions.push_back({T.equation, T.term, std::move(text), {}});
    }
  }

  if (!low.centered.empty()) subtract_means(low.spec, low.terms, low.centered);
  return shift;
}

}  // namespace laplace::model::detail_lowering
