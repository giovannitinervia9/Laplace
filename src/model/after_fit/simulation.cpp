// Draws of the response from a fitted model, with new effects of the groupings or with those of the fit.
#include "effect_spread.hpp"
#include "equation_values.hpp"
#include "response_transform.hpp"
#include "row_laws.hpp"

#include "../break_point_values.hpp"
#include "../lower_plain.hpp"
#include "../name_list.hpp"
#include "../shared_rules.hpp"
#include "../simulate_model.hpp"

#include <laplace/distrib/generic_rng.hpp>
#include <laplace/math/normal.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>

namespace laplace::model {

namespace {

using namespace detail_fit;
using code = model_error_code;
using detail_names::quoted;

// Two streams of a seed beside that of the rows.
constexpr std::uint64_t of_effects = 0xa0761d6478bd642fULL, of_classes = 0xe7037ed1a0b428dbULL;

// The law of the effects of a block, ready to be drawn.
struct effect_law {
  std::vector<std::vector<int>> copies;
  std::vector<level_law> laws;  // one for all the copies, or one for each
};

// Writes new effects in `x`; draw `s` reads the uniform numbers of its own indices.
void draw_effects(const std::vector<effect_law>& laws, std::uint64_t seed, std::uint64_t s, numbers& x) {
  std::uint64_t copies = 0;
  for (const effect_law& l : laws) copies += l.copies.size();
  std::uint64_t index = s * copies;
  numbers z, effects;
  for (const effect_law& l : laws)
    for (std::size_t c = 0; c < l.copies.size(); ++c) {
      const std::vector<int>& r = l.copies[c];
      const level_law& law = l.laws[l.laws.size() == 1 ? 0 : c];
      distrib::counter_uniform_source source{seed ^ of_effects, index++};
      z.resize(numbers_of_level(law, r.size()));
      for (double& v : z) v = math::Phi_inv(distrib::open_unit_uniform(source));
      effects_of_level(law, z, effects);
      for (std::size_t i = 0; i < r.size(); ++i) x[static_cast<std::size_t>(r[i])] = effects[i];
    }
}

// The levels of the new data that the fit does not have take the places of levels that the new data do not have: with new
// effects a place says nothing of a level.
void place_new_levels(lowered_model& fitted, const data_table& data) {
  std::map<std::string, std::set<std::string>> present;  // by factor, over the columns that give its levels
  for (const lowered_grouping& g : fitted.groupings) {
    if (!data.has_column(g.column) || data.kind(g.column) != column_kind::factor) continue;  // refused by the lowering
    std::vector<std::int32_t> codes(static_cast<std::size_t>(data.rows()));
    data.read_codes(g.column, codes);
    for (const std::int32_t c : codes)
      if (c >= 0) present[g.factor].insert(data.labels(g.column)[static_cast<std::size_t>(c)]);
  }
  for (lowered_grouping& g : fitted.groupings) {
    const std::set<std::string>& here = present[g.factor];
    std::vector<std::string> added;
    for (const std::string& l : here)
      if (std::ranges::find(g.levels, l) == g.levels.end()) added.push_back(l);
    std::size_t next = 0;
    for (std::size_t k = 0; k < g.levels.size() && next < added.size(); ++k) {
      std::string& l = g.levels[k];
      if (here.contains(l)) continue;
      if (g.read_from < 0)  // the names of its coordinates begin with it
        for (int c = 0; c < g.width; ++c) {
          std::string& label = fitted.coordinates[static_cast<std::size_t>(g.first_coordinate + static_cast<int>(k) * g.width + c)].label;
          label.replace(0, g.factor.size() + l.size() + 2, g.factor + "[" + added[next] + "]");
        }
      l = added[next++];
    }
    // ponytail: as many levels as the fit has; more need coordinates of their own
    if (next < added.size())
      throw model_error(code::unsupported_combination, {.column = g.column},
                        "the new data have " + std::to_string(here.size()) + " levels of " + quoted(g.factor) + " and the fit has " +
                            std::to_string(g.levels.size()) + ": a simulation has no more levels than the fit in this version",
                        "Simulate the levels in parts");
  }
}

// The window of each row: the bounds of the law and the limits of the row, where the new data have their columns. Not set:
// no limits, and laws_of_rows() reads the bounds.
std::optional<numbers> windows_of(const fitted_model_data& f, const data_table& data, const std::vector<std::int64_t>& rows) {
  const response_description& r = *f.description.content().response;
  const bool entry = !r.entry_column.empty() && data.has_column(r.entry_column);
  const bool exit = !r.exit_column.empty() && data.has_column(r.exit_column);
  if (!entry && !exit) return {};
  const auto& bounds = f.description.content().distrib->truncation;
  const constant_window w = truncation_window(bounds && !f.lowered.law.truncation ? *bounds : truncation_bounds{});
  numbers out, all(static_cast<std::size_t>(data.rows()));
  for (std::size_t i = 0; i < rows.size(); ++i) out.push_back(w.after), out.push_back(w.up_to);
  if (entry) {
    data.read_column(r.entry_column, all);
    for (std::size_t i = 0; i < rows.size(); ++i) out[2 * i] = std::max(out[2 * i], all[static_cast<std::size_t>(rows[i])]);
  }
  if (exit) {
    data.read_column(r.exit_column, all);
    for (std::size_t i = 0; i < rows.size(); ++i) out[2 * i + 1] = std::min(out[2 * i + 1], all[static_cast<std::size_t>(rows[i])]);
  }
  return out;
}

// One class for each level: the weights of its rows, on the scale of `alr`, become those of a law with that class alone.
void draw_classes(const lowered_model& low, const std::vector<std::int32_t>& level, int levels, std::uint64_t seed,
                  std::uint64_t s, std::vector<numbers>& read) {
  constexpr double alone = 800.0;  // e^-800 is 0
  const auto K = static_cast<std::size_t>(low.law.components->count), first = read.size() - (K - 1);
  for (std::size_t i = 0; i < level.size(); ++i) {
    distrib::counter_uniform_source source{seed ^ of_classes,
                                           s * static_cast<std::uint64_t>(levels) + static_cast<std::uint64_t>(level[i])};
    double largest = 0.0;
    for (std::size_t k = 0; k + 1 < K; ++k) largest = std::max(largest, read[first + k][i]);
    double total = std::exp(-largest);
    for (std::size_t k = 0; k + 1 < K; ++k) total += std::exp(read[first + k][i] - largest);
    double u = distrib::open_unit_uniform(source) * total;
    bool found = false;
    for (std::size_t k = 0; k + 1 < K; ++k) {
      double& eta = read[first + k][i];
      u -= std::exp(eta - largest);
      const bool this_one = !found && u < 0.0;
      eta = this_one ? alone : -alone;
      found = found || this_one;
    }
  }
}

}  // namespace

result_table fitted_model::simulate(const data_table& data, int draws, std::uint64_t seed,
                                    const simulation_request& request) const {
  const fitted_model_data& f = *data_;
  const response_description& response = *f.description.content().response;
  if (draws < 1) throw model_error(code::invalid_number, {}, "a simulation needs at least one draw, and this asks for " + std::to_string(draws));
  const bool series = f.lowered.recursion.has_value() ||
                      (f.lowered.law.components && f.lowered.law.components->kind == component_kind::hidden_states);
  if (series) refuse_unobserved_series(f.description.content());
  std::vector<std::string> names;
  for (const lowered_column& c : f.lowered.columns) names.push_back(c.name);
  for (const std::string& limit : {response.entry_column, response.exit_column})
    if (!limit.empty() && data.has_column(limit)) names.push_back(limit);
  const std::vector<std::int64_t> rows = data.complete_rows(request.missing == missing_rule::drop_rows ? names : std::vector<std::string>{});
  if (static_cast<std::uint64_t>(draws) * std::max<std::uint64_t>(rows.size(), 1) > (std::uint64_t{1} << 32))
    throw model_error(
        code::capacity_exceeded,
        {.capacity = exceeded_capacity("simulated_values",
                                       static_cast<double>(draws) *
                                           std::max<double>(static_cast<double>(rows.size()), 1.0),
                                       4294967296.0)},
        "the draws times the rows are more than 2^32, the numbers of a seed",
        "Ask for fewer draws, and for the others with another seed");

  const std::vector<std::string> engine = engine_coordinates(f.lowered);
  const std::vector<std::string>& shown = f.lowered.response_coordinates.empty() ? engine : f.lowered.response_coordinates;
  std::vector<result_column> columns;
  for (int s = 1; s <= draws; ++s)
    for (const std::string& name : shown)
      columns.push_back({"draw[" + std::to_string(s) + "]" + (name.empty() ? "" : "(" + name + ")"),
                         numbers(static_cast<std::size_t>(data.rows()), nan)});
  if (rows.empty()) return result_table(std::move(columns));

  std::vector<effect_law> effects;
  lowered_model fitted = f.lowered;
  if (request.effects == simulated_effects::drawn) {
    struct block_with_equations {
      std::size_t effect_index;
      const penalized_block* block;
      std::size_t grouping;
    };
    std::vector<block_with_equations> eq_blocks;
    for (const penalized_block& b : f.penalties.blocks) {
      if (b.replicates.empty() || b.replicates.front().empty() || !is_effect_of_level(f.lowered, b.replicates.front().front()))
        continue;
      check_effect_law(b, "drawn from their law", "Simulate with the effects of the fit");
      if (!has_equations(b)) {
        effects.push_back({b.replicates, {law_of_level(b, free_values(f, b, {}, 0))}});
        continue;
      }
      std::size_t grouping = 0;
      std::vector<std::vector<int>> copies = effects_at_levels(f.lowered.groupings, b, grouping);
      eq_blocks.push_back({effects.size(), &b, grouping});
      effects.push_back({std::move(copies), {}});
    }
    std::size_t with_law = 0, all = 0;
    for (const effect_law& l : effects) with_law += l.copies.size() * l.copies.front().size();
    for (const lowered_grouping& g : f.lowered.groupings)
      if (g.read_from < 0) all += g.levels.size() * static_cast<std::size_t>(g.width);
    if (with_law != all)
      throw model_error(code::not_applicable, {}, "the model has effects of a grouping without a law", "Simulate with the effects of the fit");
    if (!effects.empty()) place_new_levels(fitted, data);
    for (const block_with_equations& w : eq_blocks) {
      const lowered_grouping& g = fitted.groupings[w.grouping];
      const penalized_block& b = *w.block;
      const rows_of_equations at = equations_at(f, b, data, rows);
      std::vector<std::int32_t> codes(static_cast<std::size_t>(data.rows()));
      data.read_codes(g.column, codes);
      const std::vector<std::string>& data_labels = data.labels(g.column);
      std::map<std::string, std::size_t> level_index;
      for (std::size_t L = 0; L < g.levels.size(); ++L) level_index[g.levels[L]] = L;
      std::vector<std::optional<std::size_t>> first_row(g.levels.size());
      for (std::size_t i = 0; i < rows.size(); ++i) {
        const std::int32_t c = codes[static_cast<std::size_t>(rows[i])];
        if (c < 0) continue;
        const std::string& label = data_labels[static_cast<std::size_t>(c)];
        const auto found = level_index.find(label);
        if (found == level_index.end()) continue;
        const std::size_t L = found->second;
        if (!first_row[L]) {
          first_row[L] = i;
          continue;
        }
        const std::size_t prev = *first_row[L];
        for (std::size_t k = 0; k < at.weights.size(); ++k)
          for (std::size_t col = 0; col < at.weights[k].size(); ++col)
            if (at.weights[k][col][i] != at.weights[k][col][prev])
              throw model_error(code::not_constant_in_level, {.parameter = b.equation, .term = b.term},
                                "the hyperparameters of the effects change within the level " + quoted(label) + " of " +
                                    quoted(g.factor) + ", because a variable of their equation does",
                                "Give the variable one value for each level");
      }
      const std::size_t d = b.replicates.front().size();
      effect_law& law = effects[w.effect_index];
      law.laws.reserve(g.levels.size());
      for (std::size_t L = 0; L < g.levels.size(); ++L)
        law.laws.push_back(first_row[L] ? law_of_level(b, free_values(f, b, at, *first_row[L])) : level_law{numbers(d * d, 0.0)});
    }
  }
  const std::optional<numbers> window = windows_of(f, data, rows);
  const std::optional<std::vector<numbers>> trials = trials_of(f, data, rows);
  if (!trials)
    throw model_error(code::missing_statement, {}, "the counts need the number of trials of each row, the data field `size` of the law",
                      "Add its column to the new data");
  std::vector<std::int32_t> level;
  int levels = 0;
  if (f.lowered.law.components && f.lowered.law.components->kind == component_kind::latent_classes) {
    const std::string& by = f.lowered.law.components->by;
    std::vector<std::int32_t> all(static_cast<std::size_t>(data.rows()));
    data.read_codes(by, all);
    for (const std::int64_t i : rows) level.push_back(all[static_cast<std::size_t>(i)]);
    levels = static_cast<int>(data.labels(by).size());
  }

  const std::vector<char> silent =
      series ? rows_without_draw(f.description.content(), data, rows, request.missing) : std::vector<char>{};

  try {
    lowered_model low =
        series ? detail_lowering::lower_drawn_series(f.description, fitted, data, rows, request.new_levels, silent)
               : lower_new_rows(f.description, fitted, data, rows, request.new_levels);
    if (effects.empty()) add_offsets(low.spec, effects_at_mean(f, low, data, rows, false).added);
    const std::vector<numbers> of_law = series ? std::vector<numbers>{} : (counts_categories(f.lowered.law) ? *trials : law_data(low));
    const std::size_t n = rows.size(), d = engine.size();
    std::vector<numbers> read;
    std::optional<engine::row_model> model;
    std::optional<transform_exponent_rows> exponents;  // of a transformed response
    numbers exponent;
    numbers x = f.x;
    for (int s = 0; s < draws; ++s) {
      if (!effects.empty()) draw_effects(effects, seed, static_cast<std::uint64_t>(s), x);
      if (s == 0 || !effects.empty()) {
        if (!model || !low.break_points.empty()) {  // the terms with break-points are offsets of the engine's model
          lowered_model now = low;
          add_break_points(now, x, true);
          const law_of_new_rows law = write_law_of_new_rows(f, now);
          if (series && law.form.form.form.windowed)
            throw model_error(code::not_applicable, {},
                              quoted(f.lowered.law.name) +
                                  " is compiled only for a response censored or limited by row, and a series cannot be drawn from that form",
                              "Compile the form `recursion` of the law");
          model = engine::build_row_model(now.spec, law.parameters);
          engine::attach_law(*model, *law.form.form.operations);
          if (now.spec.response_value >= 0) exponents.emplace(now);
        }
        if (exponents) exponent = exponents->at(x);
        if (!series) {
          const numbers v = engine::row_model_unit_law_values<engine::law_table>(*model, x).parameters;
          const std::size_t count = v.size() / n;
          read.assign(count, numbers(n));
          for (std::size_t i = 0; i < v.size(); ++i) read[i % count][i / count] = v[i];
        }
      }
      numbers y;
      if (series) {
        y = engine::row_model_simulated_responses<engine::law_table>(*model, x, seed, static_cast<std::uint64_t>(s) * n);
      } else {
        std::vector<numbers> with_class;
        if (levels > 0) draw_classes(low, level, levels, seed, static_cast<std::uint64_t>(s), with_class = read);
        const unit_laws laws = laws_of_rows(f, levels > 0 ? with_class : read, of_law, window);
        if (!laws.operations->abilities().draws)
          throw model_error(code::not_applicable, {}, quoted(f.lowered.law.name) + " has no draws in this version");
        y = laws.operations->unit_draws(laws.law, laws.units, seed, static_cast<std::uint64_t>(s) * n);
      }
      for (std::size_t i = 0; i < exponent.size(); ++i) y[i] = response_of_transform(response.kind, y[i], exponent[i]);
      for (std::size_t k = 0; k < d; ++k) {
        const auto at = static_cast<std::size_t>(std::ranges::find(engine, shown[k]) - engine.begin());
        numbers& out = std::get<numbers>(columns[static_cast<std::size_t>(s) * d + k].values);
        for (std::size_t i = 0; i < n; ++i) out[static_cast<std::size_t>(rows[i])] = y[d * i + at];
      }
    }
  } catch (const std::logic_error& e) {
    throw_engine_refusal(e.what(), &f.lowered, rows);
  }
  return result_table(std::move(columns));
}

}  // namespace laplace::model
