// Starting values from the data and canonical component ordering for laws with components.
#include "fit_setup.hpp"

#include "engine_map.hpp"
#include "name_list.hpp"

#include <laplace/model/compiled_forms.hpp>
#include <laplace/model/distrib_catalogue.hpp>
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
  std::vector<std::size_t> rows;  // by place in the model
};

// The constants that feed parameter p, in the order of the terms: several where a constant is added to a value that other
// parameters read too.
std::vector<std::size_t> constants_of(const lowered_model& low, int p) {
  std::vector<std::size_t> out;
  for (const lowered_term& t : low.terms) {
    if (t.grouping >= 0 || !t.source || !std::holds_alternative<intercept_content>(t.source->content)) continue;
    const auto j = static_cast<std::size_t>(t.first);
    const std::vector<int>& fed = low.coordinates[j].parameters;
    if (std::ranges::find(fed, p) != fed.end() && std::ranges::find(out, j) == out.end()) out.push_back(j);
  }
  return out;
}

std::optional<std::size_t> constant_of(const lowered_model& low, int p) {
  const auto all = constants_of(low, p);
  return all.empty() ? std::nullopt : std::optional(all.front());
}

// The parameter that orders the components: the location, or the first one of a law without it.
std::string ordering_parameter(const lowered_model& low) {
  const std::vector<described_parameter> described = described_parameters(low.law, {});
  const auto loc = std::ranges::find(described, true, &described_parameter::location);
  return (loc != described.end() ? *loc : described.front()).name;
}

// Whether a component has a location of its own.
bool own_locations(const lowered_model& low) {
  const std::string name = ordering_parameter(low);
  for (std::size_t p = 0; p < low.parameters.size(); ++p) {
    if (low.parameters[p].name != name || low.parameters[p].component <= 0) continue;
    for (const std::size_t j : constants_of(low, static_cast<int>(p)))
      if (low.coordinates[j].parameters.size() == 1) return true;
  }
  return false;
}

double median_of_sorted(const numbers& v) {
  const std::size_t m = v.size();
  return m % 2 == 1 ? v[m / 2] : 0.5 * (v[m / 2 - 1] + v[m / 2]);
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

// What the constants of a component's parameter have to add up to.
struct start_target {
  std::vector<std::size_t> constants;
  double value = 0.0;
};

// Gives the constants of `targets` their least squares values: with `mu[1]` = a and `mu[2]` = a + d, a is the first target
// and d the difference. A held constant keeps its value; one that the earlier ones determine takes zero.
void solve_constants(const lowered_model& low, const std::vector<start_target>& targets, numbers& x) {
  std::map<std::size_t, double> held;
  for (const held_coordinate& h : low.held) held.emplace(static_cast<std::size_t>(h.coordinate), h.value);
  std::map<std::size_t, std::size_t> place;  // of a free constant, in the system
  for (const start_target& t : targets)
    for (const std::size_t j : t.constants)
      if (!held.contains(j)) place.emplace(j, place.size());

  // The normal equations. Their matrix counts the parameters that two constants feed together.
  const std::size_t m = place.size();
  std::vector<numbers> a(m, numbers(m + 1, 0.0));
  for (const start_target& t : targets) {
    double value = t.value;
    for (const std::size_t j : t.constants)
      if (const auto h = held.find(j); h != held.end()) value -= h->second;
    for (const std::size_t j : t.constants) {
      if (held.contains(j)) continue;
      for (const std::size_t k : t.constants)
        if (!held.contains(k)) a[place[j]][place[k]] += 1.0;
      a[place[j]][m] += value;
    }
  }
  // Elimination without exchanges, since the matrix is positive semidefinite.
  std::vector<char> used(m, 0);
  for (std::size_t c = 0; c < m; ++c) {
    if (a[c][c] < 1e-9) continue;
    used[c] = 1;
    for (std::size_t i = 0; i < m; ++i) {
      if (i == c) continue;
      const double f = a[i][c] / a[c][c];
      for (std::size_t k = c; k <= m; ++k) a[i][k] -= f * a[c][k];
    }
  }
  for (const auto& [j, c] : place) x[j] = used[c] ? a[c][m] / a[c][c] : 0.0;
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

std::vector<numbers> component_start_values(const data_table& data, const lowered_model& low,
                                            const distrib_compiled_form& form, const fit_options& options) {
  const int K = low.law.components->count;
  const bool latent = low.law.components->kind == component_kind::latent_classes;
  const auto d = static_cast<std::size_t>(low.spec.response_dimension);
  const std::size_t n = low.rows.size();

  // 1. Units, sorted by size.
  std::vector<start_unit> units;
  if (!latent) {
    units.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
      if (std::isnan(low.spec.y[i * d])) continue;  // a row without a response starts nothing
      units.push_back({low.spec.y[i * d], {i}});
    }
  } else {
    std::vector<std::int32_t> codes(static_cast<std::size_t>(data.rows()));
    data.read_codes(low.law.components->by, codes);
    std::map<std::int32_t, std::pair<numbers, std::vector<std::size_t>>> by_level;
    for (std::size_t i = 0; i < n; ++i) {
      const std::int64_t row = low.rows[i];
      auto& entry = by_level[codes[static_cast<std::size_t>(row)]];
      entry.first.push_back(low.spec.y[i * d]);
      entry.second.push_back(i);
    }
    units.reserve(by_level.size());
    for (auto& [level, entry] : by_level) {
      numbers& vals = entry.first;
      std::ranges::sort(vals);
      units.push_back({median_of_sorted(vals), std::move(entry.second)});
    }
  }
  std::ranges::stable_sort(units, {}, &start_unit::size);
  const std::size_t N = units.size();
  const int least = latent ? 1 : 2;
  if (static_cast<std::int64_t>(N) < static_cast<std::int64_t>(least) * K)
    throw model_error(code::missing_statement, {},
                      "the data have " + std::to_string(N) + (latent ? " levels" : " rows") + ", too few to start " +
                          std::to_string(K) + " components");
  if (!own_locations(low)) {
    // Components with one location differ in what is around it: by distance from the median.
    numbers sizes;
    for (const start_unit& u : units) sizes.push_back(u.size);
    const double center = median_of_sorted(sizes);
    for (start_unit& u : units) u.size = std::abs(u.size - center);
    std::ranges::stable_sort(units, {}, &start_unit::size);
  }

  const int count = options.restarts.value_or(1);
  const std::uint64_t seed = options.seed.value_or(100);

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
    std::vector<numbers> slice_values(static_cast<std::size_t>(K));  // the parameters of each component, in the order of the law
    std::string why;
    bool ok = static_cast<bool>(form.component_start);
    if (!ok) why = "the law computes no starting values";
    for (int k = 1; k <= K && ok; ++k) {
      std::vector<std::size_t> rows;
      for (std::size_t u = b[static_cast<std::size_t>(k - 1)]; u < b[static_cast<std::size_t>(k)]; ++u)
        rows.insert(rows.end(), units[u].rows.begin(), units[u].rows.end());
      std::ranges::sort(rows);
      numbers y, fields;
      for (const std::size_t i : rows) {
        y.push_back(low.spec.y[i * d]);
        for (const int c : low.spec.distrib_data) fields.push_back(low.spec.data_column[static_cast<std::size_t>(c)][i]);
      }
      try {
        slice_values[static_cast<std::size_t>(k - 1)] = form.component_start(low.law, y, fields);
      } catch (const std::invalid_argument& e) {
        why = e.what();
        ok = false;
      }
    }

    // 5. Into the coordinates of `low`.
    numbers x(low.coordinates.size(), 0.0);
    if (ok) {
      std::vector<start_target> targets;
      for (std::size_t p = 0; p < low.parameters.size(); ++p) {
        const lowered_parameter& param = low.parameters[p];
        if (param.held || param.component <= 0) continue;
        if (param.name == "component_weight" || param.name == "transition" || param.name == "initial_state") continue;
        std::vector<std::size_t> constants = constants_of(low, static_cast<int>(p));
        if (constants.empty()) continue;
        const auto& vals = slice_values[static_cast<std::size_t>(param.component - 1)];
        const double value = vals.at(p % vals.size());  // the parameters of the components follow one another
        const double mapped =
            (param.free_scale ? value : detail_lowering::engine_map(detail_lowering::map_from_law(param)).forward(value)) -
            offset_mean_of(low, p);
        if (!std::isfinite(mapped)) {
          why = "the start of component " + std::to_string(param.component) + " is not finite";
          ok = false;
          break;
        }
        targets.push_back({std::move(constants), mapped});
      }
      // The constants that some parameter adds together, and those that they meet in another one, are solved together.
      std::vector<char> joint(low.coordinates.size(), 0);
      const auto is_joint = [&](const start_target& v) {
        return v.constants.size() > 1 || joint[v.constants.front()];
      };
      for (std::size_t before = 1, now = 0; before != now;) {
        before = now;
        for (const start_target& v : targets)
          if (is_joint(v))
            for (const std::size_t j : v.constants) joint[j] = 1;
        now = static_cast<std::size_t>(std::ranges::count(joint, 1));
      }
      // Any other constant takes the mean of the starts of the components that share it.
      std::vector<int> hits(low.coordinates.size(), 0);
      for (const start_target& v : targets)
        if (!is_joint(v)) x[v.constants.front()] += v.value, ++hits[v.constants.front()];
      for (std::size_t j = 0; j < x.size(); ++j)
        if (hits[j] > 0) x[j] /= static_cast<double>(hits[j]);
      std::erase_if(targets, [&](const start_target& v) { return !is_joint(v); });
      solve_constants(low, targets, x);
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

std::vector<int> components_by_location(const lowered_model& low, const numbers& parameters, std::size_t n_params) {
  const std::string name = ordering_parameter(low);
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
