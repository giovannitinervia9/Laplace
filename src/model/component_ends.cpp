// The components that have closed at the end of a search.
#include "fit_setup.hpp"

#include "after_fit/row_laws.hpp"

#include <laplace/model/distrib_catalogue.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

namespace laplace::model::detail_fit {

namespace {

constexpr double least_units = 0.05;       // of a component, and of the moves expected from a state to another
constexpr double least_spread = 1e-6;      // of a component, relative to the standard deviation of the response
constexpr double one_value_spread = 0.05;  // the same, when the rows of the component have one value

}  // namespace

std::vector<closed_component> closed_components(const fit_setup& s, const numbers& x) {
  const lowered_model& low = s.lowered;
  if (!low.law.components || x.empty() || low.spec.response_dimension != 1) return {};
  const int K = low.law.components->count;
  const engine::unit_law_values v = engine::row_model_unit_law_values<engine::law_table>(s.model, x);
  if (v.n_components != K) return {};
  const auto n = static_cast<std::size_t>(v.n_units), P = static_cast<std::size_t>(v.n_params),
             uk = static_cast<std::size_t>(K);
  const std::vector<lowered_parameter> read = row_parameters(low);
  const bool latent = low.law.components->kind == component_kind::latent_classes;

  numbers share(n * uk, 0.0), units(uk, 0.0);
  if (latent) {
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t k = 0; k < uk; ++k) share[i * uk + k] = v.class_probability[static_cast<std::size_t>(low.spec.group[i]) * uk + k];
    for (std::size_t g = 0; g < static_cast<std::size_t>(v.n_groups); ++g)
      for (std::size_t k = 0; k < uk; ++k)
        if (const double p = v.class_probability[g * uk + k]; !std::isnan(p)) units[k] += p;
  } else {
    std::vector<std::size_t> weight_col(uk, P);
    for (std::size_t p = 0; p < read.size(); ++p)
      if ((read[p].name == "component_weight" || read[p].name == "state_probability") && read[p].component >= 1 && read[p].component < K)
        weight_col[static_cast<std::size_t>(read[p].component - 1)] = p;
    numbers t(uk, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
      bool has_nan = false;
      double m = -std::numeric_limits<double>::infinity();
      for (std::size_t k = 0; k < uk; ++k) {
        t[k] = (weight_col[k] < P ? v.parameters[i * P + weight_col[k]] : 0.0) + v.component_log_density[i * uk + k];
        if (std::isnan(t[k])) has_nan = true;
        else if (t[k] > m) m = t[k];
      }
      if (!has_nan && m == std::numeric_limits<double>::infinity()) {
        const auto hits = static_cast<double>(std::ranges::count(t, m));
        for (std::size_t k = 0; k < uk; ++k) share[i * uk + k] = t[k] == m ? 1.0 / hits : 0.0;
      } else if (!has_nan && std::isfinite(m)) {
        double sum = 0.0;
        for (std::size_t k = 0; k < uk; ++k) sum += share[i * uk + k] = std::exp(t[k] - m);
        for (std::size_t k = 0; k < uk; ++k) share[i * uk + k] /= sum;
      }
      for (std::size_t k = 0; k < uk; ++k) units[k] += v.weight[i] * share[i * uk + k];
    }
  }

  const auto coordinates_of = [&](int component) {
    std::vector<int> coords;
    for (std::size_t j = 0; j < low.coordinates.size(); ++j)
      if (s.roles[j] && !low.coordinates[j].parameters.empty() &&
          std::ranges::all_of(low.coordinates[j].parameters,
                              [&](int p) { return low.parameters[static_cast<std::size_t>(p)].component == component; }))
        coords.push_back(static_cast<int>(j));
    return coords;
  };

  using enum closed_component::how;
  std::vector<closed_component> out;
  std::vector<char> is_empty(uk, 0);
  for (std::size_t k = 0; k < uk; ++k)
    if (units[k] < least_units)
      is_empty[k] = 1, out.push_back({empty, static_cast<int>(k + 1), 0, units[k], false, coordinates_of(static_cast<int>(k + 1))});

  if (low.law.components->kind == component_kind::hidden_states) {
    for (int a = 1; a <= K; ++a) {
      if (is_empty[static_cast<std::size_t>(a - 1)]) continue;
      std::vector<int> targets, coords;
      numbers ratios;
      bool complete = true;
      for (int b = 1; b <= K && complete; ++b) {
        if (b == a) continue;
        const auto p_it = std::ranges::find_if(low.parameters, [&](const lowered_parameter& param) {
          return param.name == "transition" && param.component == a && param.to == b;
        });
        int found = -1;
        if (p_it != low.parameters.end()) {
          const int p = static_cast<int>(p_it - low.parameters.begin());
          for (std::size_t j = 0; j < low.coordinates.size(); ++j) {
            if (std::ranges::find(low.coordinates[j].parameters, p) == low.coordinates[j].parameters.end()) continue;
            if (found >= 0 || low.coordinates[j].parameters.size() != 1 || !s.roles[j]) { found = -2; break; }
            found = static_cast<int>(j);
          }
        }
        if (found < 0) { complete = false; break; }
        const auto j = static_cast<std::size_t>(found);
        targets.push_back(b), coords.push_back(found), ratios.push_back(low.coordinates[j].negated ? -x[j] : x[j]);
      }
      if (!complete) continue;
      const numbers prob = probabilities_of_ratios(ratios, {}).value;
      for (std::size_t idx = 0; idx < targets.size(); ++idx)
        if (!is_empty[static_cast<std::size_t>(targets[idx] - 1)] && prob[idx] * units[static_cast<std::size_t>(a - 1)] < least_units)
          out.push_back({move_at_zero, a, targets[idx], prob[idx], false, {coords[idx]}});
    }
  }

  // The spread of a component is the exponential of minus its mean log-density, in the unit of the response, for a
  // Gaussian sigma sqrt(2 pi e); the smaller threshold is for components that fit several values exactly.
  if (distrib_catalogue().entry(low.law.name).kind == distrib_value_kind::continuous && low.law.atoms.empty() && !low.windowed && n > 0) {
    double mean = 0.0, var = 0.0, seen = 0.0;
    for (std::size_t i = 0; i < n; ++i)
      if (!std::isnan(low.spec.y[i])) mean += low.spec.y[i], seen += 1.0;
    if (seen > 0.0) mean /= seen;
    for (std::size_t i = 0; i < n; ++i)
      if (!std::isnan(low.spec.y[i])) var += (low.spec.y[i] - mean) * (low.spec.y[i] - mean);
    if (const double sd = seen > 0.0 ? std::sqrt(var / seen) : 0.0; sd > 0.0 && std::isfinite(sd)) {
      for (std::size_t k = 0; k < uk; ++k) {
        if (is_empty[k]) continue;
        double num = 0.0, den = 0.0, first_y = 0.0;
        bool has_major = false, one = true;
        for (std::size_t i = 0; i < n; ++i) {
          const double sh = share[i * uk + k];
          if (sh > 0.0) num += v.weight[i] * sh * v.component_log_density[i * uk + k], den += v.weight[i] * sh;
          if (sh > 0.5) {
            if (!has_major) has_major = true, first_y = low.spec.y[i];
            else if (low.spec.y[i] != first_y) one = false;
          }
        }
        if (den <= 0.0) continue;
        const double A = num / den;
        if (std::isnan(A)) continue;
        const double spread = std::isinf(A) && A > 0.0 ? 0.0 : std::exp(-A);
        if (spread < least_spread * sd || (has_major && one && spread < one_value_spread * sd))
          out.push_back({one_value, static_cast<int>(k + 1), 0, spread, true, coordinates_of(static_cast<int>(k + 1))});
      }
    }
  }
  return out;
}

}  // namespace laplace::model::detail_fit
