// The covariance of the linear predictors of a row over the law of the effects (effect_spread.hpp).
#include "effect_spread.hpp"

#include "equation_values.hpp"
#include "../lower_plain.hpp"
#include "../name_list.hpp"

#include <laplace/distrib/chisq.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/generic_normal_score.hpp>
#include <laplace/distrib/generic_quantile.hpp>
#include <laplace/distrib/generic_student_score.hpp>
#include <laplace/distrib/student_t1.hpp>
#include <laplace/math/normal.hpp>
#include <laplace/model/block_penalties.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <map>
#include <optional>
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
}

// Whether the effects are Gaussian with mean zero and one standard deviation each, or not: with a covariance matrix.
bool gaussian_apart(const block_law_table& t) {
  return t.laws.size() == t.coordinates.size() && t.hyperparameters.size() == t.coordinates.size() &&
         std::ranges::all_of(t.laws, [](const block_law_entry& e) {
           return e.form == block_law_form::independent && e.law == "gaussian1" && e.constants.empty() &&
                  std::ranges::all_of(e.location, [](double m) { return m == 0.0; });
         });
}

// Whether each effect has a law with effect_quantile(), alone or joined with the others by their normal scores.
bool by_quantiles(const block_law_table& t) {
  return (t.laws.size() == 1 || t.laws.size() == t.coordinates.size()) && !gaussian_apart(t) &&
         std::ranges::all_of(t.laws, [](const block_law_entry& e) {
           return e.form == block_law_form::independent && (e.constants.empty() || e.law == "log_gamma1") &&
                  has_effect_quantile(e.law);
         });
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

void check_effect_law(const penalized_block& b, const std::string& asked, const std::string& remedy) {
  const block_law_table& t = b.table;
  const refusal refuse{b, asked, remedy};
  check_level_law(b, refuse);
  if (by_quantiles(t) || gaussian_apart(t)) return;
  for (const block_law_entry& e : t.laws)
    if (e.law != "mvgaussian1" && e.law != "mvgaussian2" && !has_effect_quantile(e.law))
      refuse("their law is " + detail_names::quoted(e.law));
  if (t.laws.size() != 1 || t.laws.front().form != block_law_form::elliptical) refuse("the law is not Gaussian");
  if (std::ranges::any_of(t.laws.front().location, [](double m) { return m != 0.0; })) refuse("the law has a mean other than zero");
}

numbers covariance_of_level(const penalized_block& b, const numbers& free) {
  const block_law_table& t = b.table;
  const std::size_t d = t.coordinates.size();
  numbers v(d * d, 0.0);
  if (gaussian_apart(t)) {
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

level_law law_of_level(const penalized_block& b, const numbers& free) {
  const block_law_table& t = b.table;
  const std::size_t d = t.coordinates.size(), L = t.laws.size();
  if (!by_quantiles(t)) return {factor_of(covariance_of_level(b, free), d)};
  std::vector<numbers> natural_of_law(L);
  std::vector<std::optional<double>> location(L);  // where it is a hyperparameter
  for (std::size_t k = 0; k < t.hyperparameters.size(); ++k) {
    const block_hyperparameter& h = t.hyperparameters[k];
    if (h.law < 0 || static_cast<std::size_t>(h.law) >= L) continue;  // of the correlations
    if (h.location) location[static_cast<std::size_t>(h.law)] = hyperparameter_engine_value(h, hyperparameter_natural_value(h, free[k]));
    else natural_of_law[static_cast<std::size_t>(h.law)].push_back(hyperparameter_natural_value(h, free[k]));
  }
  level_law out{factor_of(score_correlation_of_block(t, free), d)};
  if (has_student_coupling(t)) out.nu = hyperparameter_natural_value(t.hyperparameters.back(), free.back());
  for (std::size_t i = 0; i < d; ++i) {
    const std::size_t l = L == 1 ? 0 : i;
    const block_law_entry& e = t.laws[l];
    out.laws.push_back(e.law);
    out.location.push_back(location[l] ? *location[l] : e.location.empty() ? 0.0 : e.location[L == 1 ? i : 0]);
    out.natural.push_back(natural_of_law[l]);
    out.natural.back().insert(out.natural.back().end(), e.constants.begin(), e.constants.end());
  }
  return out;
}

std::vector<std::vector<int>> effects_at_levels(const std::vector<lowered_grouping>& groupings, const penalized_block& b,
                                                std::size_t& grouping) {
  const std::vector<int>& first = b.replicates.front();
  const auto g = std::ranges::find_if(groupings, [&](const lowered_grouping& one) {
    return one.read_from < 0 && first.front() >= one.first_coordinate &&
           first.front() < one.first_coordinate + static_cast<int>(one.levels.size()) * one.width;
  });
  grouping = static_cast<std::size_t>(g - groupings.begin());
  const int level = (first.front() - g->first_coordinate) / g->width;
  std::vector<std::vector<int>> out(g->levels.size(), first);
  for (std::size_t l = 0; l < out.size(); ++l)
    for (int& c : out[l]) c += (static_cast<int>(l) - level) * g->width;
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

namespace {

double normal_from_student(double score, double nu) {
  return distrib::distrib_normal_score(distrib::student_t1_distrib{0.0, 1.0, nu}, score);
}

}  // namespace

numbers scores_through(const level_law& law, std::size_t k, double t) {
  const std::size_t n = law.location.size();
  const double finite = 1e300;  // the score of a law with very heavy tails can be beyond the largest double
  const double at_k = law.nu > 0.0
                          ? std::clamp(distrib::distrib_student_score(distrib::gaussian1_distrib{0.0, 1.0}, t, law.nu), -finite, finite)
                          : t;
  numbers scores(n, t);
  for (std::size_t j = 0; j < n; ++j) {
    if (law.nu > 0.0 && j == k) continue;
    double corr = 0.0;
    for (std::size_t m = 0; m <= std::min(j, k); ++m) corr += law.root[j * n + m] * law.root[k * n + m];
    scores[j] = law.nu > 0.0 ? normal_from_student(at_k * corr, law.nu) : at_k * corr;
  }
  return scores;
}

std::size_t numbers_of_level(const level_law& law, std::size_t n) { return n + (law.nu > 0.0 ? 1 : 0); }

void effects_of_level(const level_law& law, const numbers& z, numbers& effects) {
  const std::size_t n = z.size() - (law.nu > 0.0 ? 1 : 0);
  numbers scores(n, 0.0);
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j <= i; ++j) scores[i] += law.root[i * n + j] * z[j];
  if (law.nu > 0.0) {  // Student t scores: Gaussian ones over the root of a chi-squared variable divided by nu, the same for all
    const distrib::chisq_distrib chi{law.nu};
    const double w = z[n] <= 0.0 ? distrib::distrib_quantile_from_log(chi, math::log_Phi(z[n]))
                                 : distrib::distrib_quantile_from_log_upper(chi, math::log_Phi(-z[n]));
    const double scale = std::sqrt(w / law.nu);
    for (double& score : scores) score = normal_from_student(score / scale, law.nu);
  }
  effects_at_scores(law, scores, effects);
}

effect_spread spread_of_effects(const fitted_model_data& f, const lowered_model& low, const data_table& data,
                                const std::vector<std::int64_t>& rows) {
  for (const lowered_break_point& b : low.break_points)
    if (std::ranges::any_of(b.group_effect, [](int e) { return e >= 0; }))
      throw model_error(model_error_code::not_applicable, {.parameter = b.equation, .term = b.term},
                        "the effects of the subjects on their break-points cannot be averaged over their law in this version",
                        "Use `effects = at_zero` for the average subject");
  struct place {
    std::size_t copy = 0, position = 0;  // of all the copies of all the blocks
    std::size_t block = 0, size = 0;
  };
  const auto is_effect = [&](int j) { return is_effect_of_level(low, j); };
  std::map<int, place> places;
  // by block, one for every row or one for each: the covariance of Gaussian effects, or the law of the others
  std::vector<std::vector<numbers>> covariances(f.penalties.blocks.size());
  std::vector<std::vector<level_law>> block_laws(f.penalties.blocks.size());
  std::size_t copies = 0;
  for (std::size_t k = 0; k < covariances.size(); ++k) {
    const penalized_block& b = f.penalties.blocks[k];
    if (b.replicates.empty() || b.replicates.front().empty() || !is_effect(b.replicates.front().front())) continue;
    check_effect_law(b, "averaged over their law", "Use `effects = at_zero` for the centre of the law");
    const bool by_row = has_equations(b);
    const rows_of_equations at = by_row ? equations_at(f, b, data, rows) : rows_of_equations{};
    for (std::size_t i = 0; i < (by_row ? rows.size() : 1); ++i) {
      const numbers free = free_values(f, b, at, i);
      level_law law = law_of_level(b, free);
      if (law.laws.empty())
        covariances[k].push_back(covariance_of_level(b, free));
      else
        block_laws[k].push_back(std::move(law));
    }
    std::size_t grouping = 0;
    for (const std::vector<int>& copy : by_row ? effects_at_levels(low.groupings, b, grouping) : b.replicates) {
      for (std::size_t i = 0; i < copy.size(); ++i) places[copy[i]] = {copies, i, k, copy.size()};
      ++copies;
    }
  }

  const engine::row_model_spec& s = low.spec;
  const auto R = static_cast<std::size_t>(s.n_predictors);
  const std::size_t n_rows = rows.size();
  std::vector<std::vector<std::map<int, double>>> read(n_rows, std::vector<std::map<int, double>>(R));  // by row and predictor
  for (const engine::design_entries& d : s.design)
    for (std::size_t e = 0; e < d.value.size(); ++e)
      if (d.value[e] != 0.0 && d.coefficient[e] >= 0 && is_effect(d.coefficient[e])) {
        if (!places.contains(d.coefficient[e]))
          throw model_error(model_error_code::not_applicable, {}, "the model has effects of a grouping without a law",
                            "Use `effects = at_zero`");
        read[e / static_cast<std::size_t>(d.width)][static_cast<std::size_t>(d.predictor)][d.coefficient[e]] += d.value[e];
      }
  effect_spread out{std::vector<numbers>(n_rows, numbers(R * R, 0.0)), std::vector<char>(R, 0), std::vector<char>(R, 0), {},
                    std::vector<std::vector<std::pair<std::size_t, double>>>(n_rows * R)};
  for (std::size_t i = 0; i < n_rows; ++i)
    for (std::size_t p = 0; p < R; ++p)
      for (std::size_t q = 0; q < R; ++q) {
        double& v = out.covariance[i][p * R + q];
        for (const auto& [a, w] : read[i][p])
          for (const auto& [b, z] : read[i][q]) {
            const place &one = places.at(a), &other = places.at(b);
            const std::vector<numbers>& of_block = covariances[one.block];
            if (one.copy == other.copy && !of_block.empty())
              v += w * z * of_block[of_block.size() == 1 ? 0 : i][one.position * one.size + other.position];
          }
        if (p == q && v > 0.0) out.reached[p] = 1;
      }
  std::map<std::pair<std::size_t, std::size_t>, std::size_t> first_of;  // (block, copy in row) -> first effect in out.laws
  std::size_t total_effects = 0;
  for (std::size_t i = 0; i < n_rows; ++i) {
    std::map<std::size_t, std::size_t> seen_copy;        // place.copy -> copy number in this row for its block
    std::map<std::size_t, std::size_t> copies_of_block;  // block -> count of distinct copies seen in this row
    for (std::size_t p = 0; p < R; ++p)
      for (const auto& [a, w] : read[i][p]) {
        if (w == 0.0) continue;
        const place& one = places.at(a);
        if (block_laws[one.block].empty()) continue;
        auto [it, inserted] = seen_copy.try_emplace(one.copy, 0);
        if (inserted) it->second = copies_of_block[one.block]++;
        const std::pair<std::size_t, std::size_t> key{one.block, it->second};
        auto [entry, added] = first_of.try_emplace(key, total_effects);
        if (added) {
          out.laws.push_back(block_laws[one.block]);
          total_effects += one.size;
        }
        out.reads[i * R + p].emplace_back(entry->second + one.position, w);
        out.by_draws[p] = out.reached[p] = 1;
      }
  }
  return out;
}

mean_effects effects_at_mean(const fitted_model_data& f, const lowered_model& low, const data_table& data,
                             const std::vector<std::int64_t>& rows, bool all) {
  struct mean_of_block {
    const penalized_block* block;
    std::size_t hyperparameter;
    bool of_logarithm;  // the mean of the logarithm of a positive effect with a lognormal law, whose variance comes next
    rows_of_equations at;
  };
  std::vector<mean_of_block> means;
  std::map<int, std::size_t> mean_of;  // by coordinate
  for (const penalized_block& b : f.penalties.blocks) {
    if (b.replicates.empty() || b.replicates.front().empty() || !is_effect_of_level(f.lowered, b.replicates.front().front())) continue;
    for (std::size_t k = 0; k < b.table.hyperparameters.size(); ++k) {
      const block_hyperparameter& h = b.table.hyperparameters[k];
      if (!h.location) continue;
      for (const std::vector<int>& copy : b.replicates)
        for (std::size_t j = 0; j < copy.size(); ++j)
          if (b.table.laws.size() == 1 || static_cast<std::size_t>(h.law) == j) mean_of[copy[j]] = means.size();
      const bool lognormal = b.table.laws[static_cast<std::size_t>(h.law)].law == "gaussian2" &&
                             detail_lowering::is_log_of_effect(f.description.content(), f.lowered,
                                                               b.replicates.front()[b.table.laws.size() == 1 ? 0 : static_cast<std::size_t>(h.law)]);
      means.push_back({&b, k, lognormal, {}});
    }
  }
  const auto new_level = [&](const engine::design_entries& d, std::size_t e) { return d.coefficient[e] < 0 && d.value[e] != 0.0; };
  if (means.empty()) return {};
  if (!all && std::ranges::none_of(low.spec.design, [&](const engine::design_entries& d) {
        for (std::size_t e = 0; e < d.value.size(); ++e)
          if (new_level(d, e)) return true;
        return false;
      }))
    return {};
  for (mean_of_block& m : means)
    if (has_equations(*m.block)) m.at = equations_at(f, *m.block, data, rows);

  // the same rows with a level of the fit in the place of a new one: the entries of the design are the same
  const lowered_model known = detail_lowering::lower_rows_at_any_level(f.description, f.lowered, data, rows);
  const auto R = static_cast<std::size_t>(low.spec.n_predictors);
  mean_effects out{std::vector<numbers>(R, numbers(rows.size(), 0.0)),
                   std::vector<std::vector<std::map<int, double>>>(R, std::vector<std::map<int, double>>(rows.size()))};
  const int first_outer = static_cast<int>(f.x.size());
  for (std::size_t q = 0; q < known.spec.design.size(); ++q) {
    const engine::design_entries& d = known.spec.design[q];
    for (std::size_t e = 0; e < d.value.size(); ++e) {
      const auto at = mean_of.find(d.coefficient[e]);
      if (at == mean_of.end() || !(all || new_level(low.spec.design[q], e))) continue;
      const mean_of_block& m = means[at->second];
      const std::size_t row = e / static_cast<std::size_t>(d.width), p = static_cast<std::size_t>(d.predictor);
      const numbers free = free_values(f, *m.block, m.at, row);
      const auto add = [&](std::size_t k, double value, double slope) {
        out.added[p][row] += d.value[e] * value;
        const hyperparameter_source& s = m.block->sources[k];
        if (s.coordinate >= 0) out.weight[p][row][first_outer + s.coordinate] += d.value[e] * slope;
        for (std::size_t c = 0; c < s.equation.size(); ++c)
          if (s.equation[c].coordinate >= 0)
            out.weight[p][row][first_outer + s.equation[c].coordinate] += d.value[e] * slope * m.at.weights[k][c][row];
      };
      add(m.hyperparameter, free[m.hyperparameter], 1.0);  // the free value of the mean is the value of the effect there
      if (m.of_logarithm) {  // the logarithm of the mean of the effect is mu + v / 2, and log v is the free number
        const double half = 0.5 * hyperparameter_natural_value(m.block->table.hyperparameters[m.hyperparameter + 1], free[m.hyperparameter + 1]);
        add(m.hyperparameter + 1, half, half);
      }
    }
  }
  return out;
}

void add_offsets(engine::row_model_spec& s, const std::vector<numbers>& added) {
  if (added.empty()) return;
  s.offset.resize(static_cast<std::size_t>(s.n_predictors));
  for (std::size_t r = 0; r < added.size(); ++r) {
    s.offset[r].resize(added[r].size(), 0.0);
    for (std::size_t i = 0; i < added[r].size(); ++i) s.offset[r][i] += added[r][i];
  }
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
