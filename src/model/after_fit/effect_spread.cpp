// The covariance of the linear predictors of a row over the law of the effects (effect_spread.hpp).
#include "effect_spread.hpp"

#include "../name_list.hpp"

#include <laplace/model/block_penalties.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <map>
#include <string>
#include <utility>

namespace laplace::model::detail_fit {

namespace {

struct refusal {
  const penalized_block& b;
  const std::string& asked;
  const std::string& remedy;
  [[noreturn]] void operator()(const std::string& why) const {
    throw model_error(model_error_code::not_applicable, {.parameter = b.equation, .term = b.term},
                      "the effects cannot be " + asked + ", because " + why + ", which is not in this version", remedy);
  }
};

void check_level_law(const penalized_block& b, const refusal& refuse) {
  const block_law_table& t = b.table;
  if (t.matrices > 0 || t.difference_order > 0) refuse("the effects of different levels depend on each other");
  if (!t.weights.empty()) refuse("the law is that of the effects times given numbers");
  if (std::ranges::any_of(b.sources, [](const hyperparameter_source& s) { return !s.equation.empty(); }))
    refuse("the law has explanatory variables");
}

numbers free_values(const fitted_model_data& f, const penalized_block& b) {
  const block_law_table& t = b.table;
  numbers free;
  for (std::size_t k = 0; k < t.hyperparameters.size(); ++k)
    free.push_back(b.sources[k].coordinate >= 0 ? f.u[static_cast<std::size_t>(b.sources[k].coordinate)]
                                                : hyperparameter_free_value(t.hyperparameters[k], *b.sources[k].value));
  return free;
}

}  // namespace

numbers factor_of(numbers v, std::size_t n) {
  for (std::size_t j = 0; j < n; ++j) {
    const double before = v[j * n + j];
    for (std::size_t k = 0; k < j; ++k) v[j * n + j] -= v[j * n + k] * v[j * n + k];
    v[j * n + j] = v[j * n + j] > 1e-12 * before ? std::sqrt(v[j * n + j]) : 0.0;
    for (std::size_t i = j + 1; i < n; ++i) {
      for (std::size_t k = 0; k < j; ++k) v[i * n + j] -= v[i * n + k] * v[j * n + k];
      v[i * n + j] = v[j * n + j] > 0.0 ? v[i * n + j] / v[j * n + j] : 0.0;
    }
  }
  return v;
}

bool is_effect_of_level(const lowered_model& low, int coordinate) {
  return std::ranges::any_of(low.groupings, [&](const lowered_grouping& g) {
    return coordinate >= g.first_coordinate && coordinate < g.first_coordinate + static_cast<int>(g.levels.size()) * g.width;
  });
}

numbers covariance_of_level(const fitted_model_data& f, const penalized_block& b, const std::string& asked, const std::string& remedy) {
  const block_law_table& t = b.table;
  const refusal refuse{b, asked, remedy};
  check_level_law(b, refuse);
  const std::size_t d = t.coordinates.size();
  const bool matrix = t.laws.size() == 1 && t.laws.front().form == block_law_form::elliptical &&
                      (t.laws.front().law == "mvgaussian1" || t.laws.front().law == "mvgaussian2");
  const bool apart = t.laws.size() == d && t.hyperparameters.size() == d && std::ranges::all_of(t.laws, [](const block_law_entry& e) {
                       return e.form == block_law_form::independent && e.law == "gaussian1" && e.constants.empty();
                     });
  if (!matrix && !apart) refuse("the law is not Gaussian");
  for (const block_law_entry& e : t.laws)
    if (std::ranges::any_of(e.location, [](double m) { return m != 0.0; })) refuse("the law has a mean other than zero");

  const numbers free = free_values(f, b);
  numbers v(d * d, 0.0);
  if (apart) {
    for (std::size_t i = 0; i < d; ++i) {
      const double sd = hyperparameter_natural_value(t.hyperparameters[i], free[i]);
      v[i * d + i] = sd * sd;
    }
    return v;
  }
  const block_covariance c = covariance_of_block(t, free);
  for (std::size_t i = 0; i < d; ++i)
    for (std::size_t j = 0; j < d; ++j) v[i * d + j] = c.sd[i] * c.sd[j] * c.correlation[i * d + j];
  return v;
}

level_law law_of_level(const fitted_model_data& f, const penalized_block& b, const std::string& asked, const std::string& remedy) {
  const block_law_table& t = b.table;
  const refusal refuse{b, asked, remedy};
  const std::size_t d = t.coordinates.size(), L = t.laws.size();
  const bool quantile = (L == 1 || L == d) && std::ranges::all_of(t.laws, [](const block_law_entry& e) {
                          return e.form == block_law_form::independent && e.constants.empty() && has_effect_quantile(e.law);
                        });
  const bool gaussian_zero = L == d && t.hyperparameters.size() == d && std::ranges::all_of(t.laws, [](const block_law_entry& e) {
                               return e.law == "gaussian1" && std::ranges::all_of(e.location, [](double m) { return m == 0.0; });
                             });
  if (!quantile || gaussian_zero) {
    check_level_law(b, refuse);
    for (const block_law_entry& e : t.laws)
      if (e.law != "mvgaussian1" && e.law != "mvgaussian2" && !has_effect_quantile(e.law))
        refuse("their law is " + detail_names::quoted(e.law));
    return {factor_of(covariance_of_level(f, b, asked, remedy), d)};
  }
  check_level_law(b, refuse);
  const numbers free = free_values(f, b);
  std::vector<numbers> natural_of_law(L);
  for (std::size_t k = 0; k < t.hyperparameters.size(); ++k) {
    const block_hyperparameter& h = t.hyperparameters[k];
    if (h.law >= 0 && static_cast<std::size_t>(h.law) < L)  // the others are those of the correlations
      natural_of_law[static_cast<std::size_t>(h.law)].push_back(hyperparameter_natural_value(h, free[k]));
  }
  level_law out{factor_of(score_correlation_of_block(t, free), d)};
  for (std::size_t i = 0; i < d; ++i) {
    const std::size_t l = L == 1 ? 0 : i;
    const block_law_entry& e = t.laws[l];
    out.laws.push_back(e.law);
    out.location.push_back(e.location.empty() ? 0.0 : e.location[L == 1 ? i : 0]);
    out.natural.push_back(natural_of_law[l]);
  }
  return out;
}

void effects_at_scores(const level_law& law, const numbers& scores, numbers& effects) {
  if (law.laws.empty()) {
    effects = scores;
    return;
  }
  const std::size_t n = scores.size();
  effects.resize(n);
  for (std::size_t i = 0; i < n; ++i) effects[i] = effect_quantile(law.laws[i], law.location[i], law.natural[i], scores[i]);
}

void effects_of_level(const level_law& law, const numbers& z, numbers& effects) {
  const std::size_t n = z.size();
  numbers scores(n, 0.0);
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j <= i; ++j) scores[i] += law.root[i * n + j] * z[j];
  effects_at_scores(law, scores, effects);
}

effect_spread spread_of_effects(const fitted_model_data& f, const lowered_model& low, std::size_t rows) {
  for (const lowered_break_point& b : low.break_points)
    if (std::ranges::any_of(b.group_effect, [](int e) { return e >= 0; }))
      throw model_error(model_error_code::not_applicable, {.parameter = b.equation, .term = b.term},
                        "the effects of the subjects on their break-points cannot be averaged over their law in this version",
                        "Use `effects = at_zero` for the average subject");
  struct place {
    std::size_t copy = 0, position = 0;  // of all the copies of all the blocks
    const numbers* covariance = nullptr;
    std::size_t size = 0;
    std::size_t block = 0;
  };
  const auto is_effect = [&](int j) { return is_effect_of_level(low, j); };
  std::map<int, place> places;
  std::vector<numbers> covariances(f.penalties.blocks.size());
  std::vector<level_law> block_laws(f.penalties.blocks.size());
  std::size_t copies = 0;
  for (std::size_t k = 0; k < covariances.size(); ++k) {
    const penalized_block& b = f.penalties.blocks[k];
    if (b.replicates.empty() || b.replicates.front().empty() || !is_effect(b.replicates.front().front())) continue;
    level_law law = law_of_level(f, b, "averaged over their law", "Use `effects = at_zero` for the centre of the law");
    const numbers* covariance = nullptr;
    if (law.laws.empty()) {
      covariances[k] = covariance_of_level(f, b, "averaged over their law", "Use `effects = at_zero` for the centre of the law");
      covariance = &covariances[k];
    } else {
      block_laws[k] = std::move(law);
    }
    for (const std::vector<int>& copy : b.replicates) {
      for (std::size_t i = 0; i < copy.size(); ++i) places[copy[i]] = {copies, i, covariance, copy.size(), k};
      ++copies;
    }
  }

  const engine::row_model_spec& s = low.spec;
  const auto R = static_cast<std::size_t>(s.n_predictors);
  std::vector<std::vector<std::map<int, double>>> read(rows, std::vector<std::map<int, double>>(R));  // by row and predictor
  for (const engine::design_entries& d : s.design)
    for (std::size_t e = 0; e < d.value.size(); ++e)
      if (d.value[e] != 0.0 && d.coefficient[e] >= 0 && is_effect(d.coefficient[e])) {
        if (!places.contains(d.coefficient[e]))
          throw model_error(model_error_code::not_applicable, {}, "the model has effects of a grouping without a law",
                            "Use `effects = at_zero`");
        read[e / static_cast<std::size_t>(d.width)][static_cast<std::size_t>(d.predictor)][d.coefficient[e]] += d.value[e];
      }
  effect_spread out{std::vector<numbers>(rows, numbers(R * R, 0.0)), std::vector<char>(R, 0), std::vector<char>(R, 0), {},
                    std::vector<std::vector<std::pair<std::size_t, double>>>(rows * R)};
  for (std::size_t i = 0; i < rows; ++i)
    for (std::size_t p = 0; p < R; ++p)
      for (std::size_t q = 0; q < R; ++q) {
        double& v = out.covariance[i][p * R + q];
        for (const auto& [a, w] : read[i][p])
          for (const auto& [b, z] : read[i][q]) {
            const place &one = places.at(a), &other = places.at(b);
            if (one.covariance != nullptr && other.covariance != nullptr && one.copy == other.copy)
              v += w * z * (*one.covariance)[one.position * one.size + other.position];
          }
        if (p == q && v > 0.0) out.reached[p] = 1;
      }
  std::map<std::pair<std::size_t, std::size_t>, std::size_t> first_of;  // (block, copy in row) -> first effect in out.laws
  std::size_t total_effects = 0;
  for (std::size_t i = 0; i < rows; ++i) {
    std::map<std::size_t, std::size_t> seen_copy;        // place.copy -> copy number in this row for its block
    std::map<std::size_t, std::size_t> copies_of_block;  // block -> count of distinct copies seen in this row
    for (std::size_t p = 0; p < R; ++p)
      for (const auto& [a, w] : read[i][p]) {
        if (w == 0.0) continue;
        const place& one = places.at(a);
        if (one.covariance != nullptr) continue;
        auto [it, inserted] = seen_copy.try_emplace(one.copy, 0);
        if (inserted) it->second = copies_of_block[one.block]++;
        const std::pair<std::size_t, std::size_t> key{one.block, it->second};
        auto [entry, added] = first_of.try_emplace(key, total_effects);
        if (added) {
          out.laws.push_back(block_laws[one.block]);
          total_effects += block_laws[one.block].location.size();
        }
        out.reads[i * R + p].emplace_back(entry->second + one.position, w);
        out.by_draws[p] = out.reached[p] = 1;
      }
  }
  return out;
}

std::vector<char> predictors_of_value(const engine::row_model_spec& s, int value) {
  std::vector<char> out(static_cast<std::size_t>(s.n_predictors), 0);
  if (value < 0) return out;
  if (value < s.n_predictors) {
    out[static_cast<std::size_t>(value)] = 1;
    return out;
  }
  const engine::pointwise_node& node = s.nodes[static_cast<std::size_t>(value - s.n_predictors)];
  std::vector<int> inputs(node.input, node.input + node.n_inputs());
  if (node.kind == engine::pointwise_node_kind::formula) inputs = s.formulas[static_cast<std::size_t>(node.formula)].input;
  for (const int input : inputs) {
    const std::vector<char> of_input = predictors_of_value(s, input);
    for (std::size_t r = 0; r < out.size(); ++r) out[r] = out[r] || of_input[r];
  }
  return out;
}

// The trapezoidal rule on the whole line. For a function of s z that is analytic within a distance r of the real line its
// error falls as exp(-2 pi r / (s h)), with r = pi for a logit and h the step, and the density itself needs h below 1.
std::vector<double> averaging_nodes(double largest_deviation, std::vector<double>& weights) {
  const double reach = 9.0 + std::min(largest_deviation, 30.0);  // exp(s z) times the density has its centre at z = s
  // ponytail: at most 4001 points, exact to rounding up to a deviation of 20 or so of a logit; panels if larger ones matter
  const int half = std::clamp(static_cast<int>(std::ceil(reach * 2.0 * std::max(1.0, largest_deviation))), 1, 2000);
  std::vector<double> z;
  double sum = 0.0;
  weights.clear();
  for (int k = -half; k <= half; ++k) {
    z.push_back(reach * k / half);
    weights.push_back(std::exp(-0.5 * z.back() * z.back()));
    sum += weights.back();
  }
  for (double& w : weights) w /= sum;
  return z;
}

}  // namespace laplace::model::detail_fit
