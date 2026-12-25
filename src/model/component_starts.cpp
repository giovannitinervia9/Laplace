// Starting values from the data and canonical component ordering for laws with components.
#include "fit_setup.hpp"

#include "engine_map.hpp"
#include "name_list.hpp"

#include <laplace/model/compiled_forms.hpp>
#include <laplace/model/distrib_catalogue.hpp>
#include <laplace/model/link_value.hpp>
#include <laplace/model/plain_lowering.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <map>
#include <numbers>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace laplace::model::detail_fit {

namespace {

using code = model_error_code;
using detail_names::quoted;
using coordinate_key = std::tuple<std::string, std::string, std::string>;  // equation, term, label

struct start_unit {
  double size = 0.0;
  std::vector<std::int64_t> rows;
};

// The constant coordinate of parameter p: an intercept coordinate that feeds p, choosing the one with fewest parameters.
std::optional<std::size_t> constant_of(const lowered_model& low, int p) {
  std::optional<std::size_t> best;
  for (const lowered_term& t : low.terms) {
    if (t.grouping >= 0 || !t.source || !std::holds_alternative<intercept_content>(t.source->content)) continue;
    const auto j = static_cast<std::size_t>(t.first);
    const auto& params = low.coordinates[j].parameters;
    if (std::ranges::find(params, p) == params.end()) continue;
    if (!best || params.size() < low.coordinates[*best].parameters.size()) best = j;
  }
  return best;
}

// The mean over the rows of the offset of the linear predictor that feeds parameter p; 0 when there is none.
double offset_mean_of(const lowered_model& low, std::size_t p) {
  if (p >= low.spec.param_value.size()) return 0.0;
  int v = low.spec.param_value[p];
  if (v >= low.spec.n_predictors) {
    const auto node = static_cast<std::size_t>(v - low.spec.n_predictors);
    if (node >= low.spec.nodes.size()) return 0.0;
    v = low.spec.nodes[node].input[0];
  }
  if (v < 0 || v >= low.spec.n_predictors) return 0.0;
  const auto pred = static_cast<std::size_t>(v);
  if (pred >= low.spec.offset.size() || low.spec.offset[pred].empty()) return 0.0;
  const numbers& off = low.spec.offset[pred];
  return std::accumulate(off.begin(), off.end(), 0.0) / static_cast<double>(off.size());
}

// Parses a positive integer in [1, K] from `s`; returns none otherwise.
std::optional<int> parse_component_index(std::string_view s, int K) {
  if (s.empty() || !std::ranges::all_of(s, [](unsigned char ch) { return std::isdigit(ch) != 0; })) return std::nullopt;
  const int k = std::stoi(std::string(s));
  if (k < 1 || k > K) return std::nullopt;
  return k;
}

// Replaces `[k]` with `[order[k - 1]]` when `e` contains a bracketed component number.
std::optional<std::string> permuted_equation(const std::string& e, const std::vector<int>& order, int K) {
  for (std::size_t pos = e.find('['); pos != std::string::npos; pos = e.find('[', pos + 1)) {
    const std::size_t close = e.find(']', pos + 1);
    if (close == std::string::npos) break;
    const auto k = parse_component_index(std::string_view(e).substr(pos + 1, close - pos - 1), K);
    if (!k) continue;
    return e.substr(0, pos + 1) + std::to_string(order[static_cast<std::size_t>(*k - 1)]) + e.substr(close);
  }
  return std::nullopt;
}

}  // namespace

std::vector<numbers> component_start_values(const model_description& model, const data_table& data,
                                            const lowered_model& low, const fit_options& options) {
  const int K = low.law.components->count;
  const bool latent = low.law.components->kind == component_kind::latent_classes;
  const auto d = static_cast<std::size_t>(low.spec.response_dimension);
  const std::size_t n = low.rows.size();

  // 1. Units, sorted by size.
  std::vector<start_unit> units;
  if (!latent) {
    units.reserve(n);
    for (std::size_t i = 0; i < n; ++i) units.push_back({low.spec.y[i * d], {low.rows[i]}});
  } else {
    std::vector<std::int32_t> codes(static_cast<std::size_t>(data.rows()));
    data.read_codes(low.law.components->by, codes);
    std::map<std::int32_t, std::pair<numbers, std::vector<std::int64_t>>> by_level;
    for (std::size_t i = 0; i < n; ++i) {
      const std::int64_t row = low.rows[i];
      auto& entry = by_level[codes[static_cast<std::size_t>(row)]];
      entry.first.push_back(low.spec.y[i * d]);
      entry.second.push_back(row);
    }
    units.reserve(by_level.size());
    for (auto& [level, entry] : by_level) {
      numbers& vals = entry.first;
      std::ranges::sort(vals);
      const std::size_t m = vals.size();
      const double med = m % 2 == 1 ? vals[m / 2] : 0.5 * (vals[m / 2 - 1] + vals[m / 2]);
      units.push_back({med, std::move(entry.second)});
    }
  }
  std::ranges::stable_sort(units, {}, &start_unit::size);
  const std::size_t N = units.size();
  const int least = latent ? 1 : 2;
  if (static_cast<std::int64_t>(N) < static_cast<std::int64_t>(least) * K)
    throw model_error(code::missing_statement, {},
                      "the data have " + std::to_string(N) + (latent ? " levels" : " rows") + ", too few to start " +
                          std::to_string(K) + " components");

  const int count = options.restarts.value_or(1);
  const std::uint64_t seed = options.seed.value_or(100);
  distrib_description base_law = *model.content().distrib;
  base_law.components.reset();
  model_description base_model;
  base_model.response(*model.content().response, base_law);

  std::vector<numbers> out;
  for (int t = 0; t < count; ++t) {
    // 2. Shares.
    std::mt19937_64 g(seed + static_cast<std::uint64_t>(t));
    const auto uniform = [&] { return (static_cast<double>(g() >> 11) + 0.5) * 0x1p-53; };
    const auto normal = [&] {
      const double u1 = uniform();
      const double u2 = uniform();
      return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * std::numbers::pi * u2);
    };
    numbers shares(static_cast<std::size_t>(K), 1.0 / static_cast<double>(K));
    if (t >= 1) {
      numbers z(static_cast<std::size_t>(K));
      for (double& v : z) v = 0.7 * normal();
      const double peak = *std::ranges::max_element(z);
      double total = 0.0;
      for (std::size_t k = 0; k < z.size(); ++k) shares[k] = std::exp(z[k] - peak), total += shares[k];
      for (double& v : shares) v /= total;
    }

    // 3. Slices.
    std::vector<std::size_t> b(static_cast<std::size_t>(K + 1), 0);
    b[static_cast<std::size_t>(K)] = N;
    double cumulative = 0.0;
    for (int k = 1; k < K; ++k) {
      cumulative += shares[static_cast<std::size_t>(k - 1)];
      const auto lo = static_cast<std::int64_t>(b[static_cast<std::size_t>(k - 1)]) + least;
      const auto hi = static_cast<std::int64_t>(N) - static_cast<std::int64_t>(least) * (K - k);
      const auto target = static_cast<std::int64_t>(std::llround(static_cast<double>(N) * cumulative));
      b[static_cast<std::size_t>(k)] = static_cast<std::size_t>(std::clamp(target, lo, hi));
    }

    // 4. The start of each slice.
    std::vector<std::map<std::string, double>> slice_values(static_cast<std::size_t>(K));
    std::string why;
    bool ok = true;
    for (int k = 1; k <= K && ok; ++k) {
      std::vector<std::int64_t> rows;
      for (std::size_t u = b[static_cast<std::size_t>(k - 1)]; u < b[static_cast<std::size_t>(k)]; ++u)
        rows.insert(rows.end(), units[u].rows.begin(), units[u].rows.end());
      std::ranges::sort(rows);
      try {
        lowered_model part = lower_plain_model(base_model, data, rows);
        const compiled_form_choice form =
            find_compiled_form(part.law, {.capabilities = {.rows = true}, .windowed = part.windowed});
        if (form.form.form.windowed && !part.windowed) window_exact_response(part);
        const int n_params = form.form.write_instance(part.law, part.spec.response_dimension, part.spec);
        engine::row_model m = engine::build_row_model(part.spec, n_params);
        engine::attach_law(m, *form.form.operations);
        const numbers x = engine::row_model_start_value<engine::law_table>(m);
        for (std::size_t p = 0; p < part.parameters.size(); ++p) {
          if (part.parameters[p].held) continue;
          const auto at = std::ranges::find_if(part.coordinates, [&](const lowered_coordinate& c) {
            return std::ranges::find(c.parameters, static_cast<int>(p)) != c.parameters.end();
          });
          if (at == part.coordinates.end()) continue;
          const auto j = static_cast<std::size_t>(at - part.coordinates.begin());
          const double v = link_value(part.parameters[p].link, x[j]).value;
          if (!std::isfinite(v)) {
            why = "the start of component " + std::to_string(k) + " is not finite";
            ok = false;
            break;
          }
          slice_values[static_cast<std::size_t>(k - 1)][part.parameters[p].name] = v;
        }
      } catch (const model_error& e) {
        why = e.sentence();
        ok = false;
      } catch (const std::invalid_argument& e) {
        why = e.what();
        ok = false;
      }
    }

    // 5. Into the coordinates of `low`.
    numbers x(low.coordinates.size(), 0.0);
    if (ok) {
      numbers sum(low.coordinates.size(), 0.0);
      std::vector<int> hits(low.coordinates.size(), 0);
      for (std::size_t p = 0; p < low.parameters.size(); ++p) {
        const lowered_parameter& param = low.parameters[p];
        if (param.held || param.component <= 0) continue;
        if (param.name == "component_weight" || param.name == "transition" || param.name == "initial_state") continue;
        const auto j = constant_of(low, static_cast<int>(p));
        if (!j) continue;
        const auto& vals = slice_values[static_cast<std::size_t>(param.component - 1)];
        const auto found = vals.find(param.name);
        if (found == vals.end()) continue;
        const double mapped = detail_lowering::engine_map(param.link).forward(found->second) - offset_mean_of(low, p);
        if (!std::isfinite(mapped)) {
          why = "the start of component " + std::to_string(param.component) + " is not finite";
          ok = false;
          break;
        }
        sum[*j] += mapped;
        ++hits[*j];
      }
      for (std::size_t j = 0; j < x.size(); ++j)
        if (hits[j] > 0) x[j] = sum[j] / static_cast<double>(hits[j]);
    }

    if (!ok) {
      if (t == 0)
        throw model_error(code::missing_statement, {},
                          "the data give no starting values for the components of the law " + quoted(low.law.name) + " (" +
                              why + ")",
                          "Give a start for the constant of each component, in the option `starts`");
      continue;
    }

    // 6. Weights and moves.
    for (std::size_t p = 0; p < low.parameters.size(); ++p) {
      const lowered_parameter& param = low.parameters[p];
      if (param.held) continue;
      if (param.name == "component_weight" && param.component > 0 && param.component < K) {
        if (const auto j = constant_of(low, static_cast<int>(p)))
          x[*j] = std::log(shares[static_cast<std::size_t>(param.component - 1)] / shares[static_cast<std::size_t>(K - 1)]);
      } else if (t >= 1 && param.name == "transition") {
        if (const auto j = constant_of(low, static_cast<int>(p))) x[*j] = 2.0 * normal();
      }
    }
    out.push_back(std::move(x));
  }
  return out;
}

std::optional<numbers> reorder_components(const lowered_model& low, const lowered_penalties& penalties, const numbers& x,
                                          const std::vector<int>& order) {
  const int K = static_cast<int>(order.size());
  const std::size_t n = low.coordinates.size();
  std::vector<char> forbidden(n, 0);
  for (const held_coordinate& h : low.held) forbidden[static_cast<std::size_t>(h.coordinate)] = 1;
  for (const held_coordinate& h : penalties.held) forbidden[static_cast<std::size_t>(h.coordinate)] = 1;
  for (const penalized_block& b : penalties.blocks)
    for (const std::vector<int>& r : b.replicates)
      for (const int c : r) forbidden[static_cast<std::size_t>(c)] = 1;
  for (std::size_t j = 0; j < n; ++j)
    if (forbidden[j] && low.coordinates[j].equation.find('[') != std::string::npos) return std::nullopt;

  std::map<coordinate_key, double> at;
  for (std::size_t j = 0; j < n; ++j) {
    const lowered_coordinate& c = low.coordinates[j];
    at.emplace(coordinate_key{c.equation, c.term, c.label}, x[j]);
  }
  const auto lookup = [&](const std::string& equation, const lowered_coordinate& c) -> std::optional<double> {
    const auto found = at.find({equation, c.term, c.label});
    if (found == at.end()) return std::nullopt;
    return found->second;
  };

  numbers out(n, 0.0);
  for (std::size_t j = 0; j < n; ++j) {
    const lowered_coordinate& c = low.coordinates[j];
    const std::string& e = c.equation;
    const auto shift_ratio = [&](std::string_view prefix) -> std::optional<double> {
      const std::size_t open = prefix.size() + 1;
      const std::size_t close = e.find(']', open);
      if (close == std::string::npos) return std::nullopt;
      const auto k = parse_component_index(std::string_view(e).substr(open, close - open), K);
      if (!k) return std::nullopt;
      const std::string tail = e.substr(close + 1);
      const auto value_at = [&](int comp) -> std::optional<double> {
        if (comp == K) return 0.0;
        return lookup(std::string(prefix) + "[" + std::to_string(comp) + "]" + tail, c);
      };
      const auto a = value_at(order[static_cast<std::size_t>(*k - 1)]);
      const auto ref = value_at(order[static_cast<std::size_t>(K - 1)]);
      if (!a || !ref) return std::nullopt;
      return *a - *ref;
    };

    if (e.starts_with("component_weight[")) {
      const auto v = shift_ratio("component_weight");
      if (!v) return std::nullopt;
      out[j] = *v;
    } else if (e.starts_with("initial_state[")) {
      const auto v = shift_ratio("initial_state");
      if (!v) return std::nullopt;
      out[j] = *v;
    } else if (e.starts_with("transition[")) {
      const std::size_t comma = e.find(", ", 11);
      const std::size_t close = comma == std::string::npos ? std::string::npos : e.find(']', comma + 2);
      if (close == std::string::npos) return std::nullopt;
      const auto from = parse_component_index(std::string_view(e).substr(11, comma - 11), K);
      const auto to = parse_component_index(std::string_view(e).substr(comma + 2, close - (comma + 2)), K);
      if (!from || !to) return std::nullopt;
      const std::string target = "transition[" + std::to_string(order[static_cast<std::size_t>(*from - 1)]) + ", " +
                                 std::to_string(order[static_cast<std::size_t>(*to - 1)]) + "]" + e.substr(close + 1);
      const auto v = lookup(target, c);
      if (!v) return std::nullopt;
      out[j] = *v;
    } else if (const auto target = permuted_equation(e, order, K)) {
      const auto v = lookup(*target, c);
      if (!v) return std::nullopt;
      out[j] = *v;
    } else {
      out[j] = x[j];
    }
  }
  return out;
}

std::vector<int> components_by_location(const model_description& model, const lowered_model& low, const numbers& parameters,
                                        std::size_t n_params) {
  const std::vector<described_parameter> described = described_parameters(*model.content().distrib, {});
  const auto loc = std::ranges::find(described, true, &described_parameter::location);
  const std::string& name = (loc != described.end() ? *loc : described.front()).name;
  const int K = low.law.components->count;
  const std::size_t n_rows = n_params == 0 ? 0 : parameters.size() / n_params;

  numbers mean(static_cast<std::size_t>(K), 0.0);
  for (int k = 1; k <= K; ++k) {
    const auto at = std::ranges::find_if(low.parameters, [&](const lowered_parameter& p) {
      return p.name == name && p.component == k;
    });
    if (at == low.parameters.end()) continue;
    const auto p = static_cast<std::size_t>(at - low.parameters.begin());
    if (p >= n_params || n_rows == 0) continue;
    double sum = 0.0;
    for (std::size_t i = 0; i < n_rows; ++i) sum += parameters[i * n_params + p];
    mean[static_cast<std::size_t>(k - 1)] = sum / static_cast<double>(n_rows);
  }
  std::vector<int> order(static_cast<std::size_t>(K));
  std::iota(order.begin(), order.end(), 1);
  std::ranges::stable_sort(order, [&](int a, int b) {
    return mean[static_cast<std::size_t>(a - 1)] < mean[static_cast<std::size_t>(b - 1)];
  });
  return order;
}

}  // namespace laplace::model::detail_fit
