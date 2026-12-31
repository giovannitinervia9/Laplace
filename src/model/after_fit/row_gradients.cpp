// The first derivatives of the parameters of each row in the coefficients (row_gradients.hpp).
#include "row_gradients.hpp"

#include "../break_point_values.hpp"
#include "../engine_map.hpp"
#include "row_laws.hpp"

#include <laplace/engine/unit_value_derivatives.hpp>
#include <laplace/model/link_value.hpp>

#include <algorithm>
#include <utility>

namespace laplace::model::detail_fit {

namespace {

using row_weights = std::vector<coefficient_weights>;  // by row

void add(coefficient_weights& to, const coefficient_weights& from, double by) {
  if (by != 0.0)
    for (const auto& [j, v] : from) to[j] += by * v;
}

// of every linear predictor
std::vector<row_weights> predictor_weights(const engine::row_model_spec& s, std::size_t rows) {
  std::vector<row_weights> out(static_cast<std::size_t>(s.n_predictors), row_weights(rows));
  for (const engine::design_entries& d : s.design)
    for (std::size_t e = 0; e < d.value.size(); ++e)
      if (d.coefficient[e] >= 0)
        out[static_cast<std::size_t>(d.predictor)][e / static_cast<std::size_t>(d.width)][d.coefficient[e]] += d.value[e];
  return out;
}

// The break-points at places of each subject, which `low` has in its offsets: the weights of the shared coefficients and,
// for a row of a known subject, of its deviations.
void add_break_point_weights(const lowered_model& low, const numbers& x, const std::vector<int>& subjects,
                             bool effects_at_zero, std::vector<row_weights>& of_predictor) {
  if (has_common_break_points(low) || low.break_points.empty()) return;  // common places are columns of the design
  const lowered_grouping& grouping = low.groupings.front();
  for (const lowered_break_point& b : low.break_points) {
    const std::size_t count = b.group_effect.size(), block = count / static_cast<std::size_t>(b.count);
    for (std::size_t i = 0; i < b.z.size(); ++i) {
      std::vector<coefficient_weights> shared(count);
      numbers effects(count, 0.0);
      for (const lowered_break_point_constant& c : b.constants) {
        const double v = c.value.empty() ? 1.0 : c.value[i];
        shared[static_cast<std::size_t>(c.effect)][c.coordinate] += v;
        effects[static_cast<std::size_t>(c.effect)] += v * x[static_cast<std::size_t>(c.coordinate)];
      }
      if (!effects_at_zero && subjects[i] >= 0) {
        for (std::size_t e = 0; e < count; ++e) {
          if (b.group_effect[e] < 0) continue;
          const int j = grouping.first_coordinate + subjects[i] * grouping.width + b.group_effect[e];
          shared[e][j] += 1.0;
          effects[e] += x[static_cast<std::size_t>(j)];
        }
      }
      coefficient_weights& to = of_predictor[static_cast<std::size_t>(b.predictor)][i];
      for (std::size_t e = 0; e < count; e += block) {
        const break_point_value at = break_point_value_at(b.kind, &effects[e], b.z[i]);
        add(to, shared[e], at.in_change);
        if (block == 3) add(to, shared[e + 1], at.in_jump);
        add(to, shared[e + block - 1], at.in_position);
      }
    }
  }
}

}  // namespace

row_gradients gradients_of_rows(const lowered_model& low, const engine::row_model& model, const numbers& x,
                                const numbers& parameters, const std::vector<numbers>& link,
                                const std::vector<int>& subjects, bool effects_at_zero,
                                const std::vector<std::vector<coefficient_weights>>& beside) {
  const engine::row_model_spec& s = low.spec;
  const std::size_t count = link.size(), rows = parameters.size() / count;
  const std::vector<lowered_parameter> law = row_parameters(low);
  std::vector<row_weights> of_predictor = predictor_weights(s, rows);
  row_gradients out{std::vector<row_weights>(count, row_weights(rows)), std::vector<row_weights>(count),
                    std::vector<std::string>(rows)};
  add_break_point_weights(low, x, subjects, effects_at_zero, of_predictor);
  if (effects_at_zero)
    for (row_weights& of_rows : of_predictor)
      for (coefficient_weights& w : of_rows)
        for (const lowered_grouping& g : low.groupings)
          w.erase(w.lower_bound(g.first_coordinate),
                  w.lower_bound(g.first_coordinate + static_cast<int>(g.levels.size()) * g.width));
  for (std::size_t r = 0; r < beside.size(); ++r)
    for (std::size_t i = 0; i < rows; ++i) add(of_predictor[r][i], beside[r][i], 1.0);

  std::optional<engine::unit_value_derivatives> d;  // of the nodes other than a link of a predictor
  for (std::size_t p = 0; p < count; ++p) {
    const int value = s.param_value[p];
    if (value < s.n_predictors) {
      out.read[p] = of_predictor[static_cast<std::size_t>(value)];
      if (!link[p].empty()) out.link[p] = out.read[p];
      continue;
    }
    const engine::pointwise_node& node = s.nodes[static_cast<std::size_t>(value - s.n_predictors)];
    const bool linked = !link[p].empty();
    if (linked && node.kind == engine::pointwise_node_kind::link && node.input[0] < s.n_predictors) {
      out.link[p] = of_predictor[static_cast<std::size_t>(node.input[0])];
      const map_description map = detail_lowering::map_from_law(law[p]);
      for (std::size_t i = 0; i < rows; ++i)
        add(out.read[p][i], out.link[p][i], link_value(map, link[p][i]).derivative);
      continue;
    }
    if (model.view.has_wide_layer) {
      for (std::size_t i = 0; i < rows; ++i) {
        out.read[p][i][0] = nan;
        out.no_error_because[i] = "a formula or a smooth of a value of a response with so many parameters has no derivatives in this version";
      }
      if (linked) out.link[p] = out.read[p];
      continue;
    }
    if (!d) d = engine::row_model_value_derivatives(model, x);
    const auto R = static_cast<std::size_t>(d->n_predictors), S = static_cast<std::size_t>(d->n_smooths),
               w = static_cast<std::size_t>(d->row_width);
    for (std::size_t i = 0; i < rows; ++i) {
      coefficient_weights& to = out.read[p][i];
      for (std::size_t r = 0; r < R; ++r) add(to, of_predictor[r][i], d->in_predictor[(i * count + p) * R + r]);
      for (std::size_t k = 0; k < S; ++k)
        if (const double slope = d->in_smooth[(i * count + p) * S + k]; slope != 0.0)
          for (std::size_t c = 0; c < w; ++c)
            if (const double v = d->basis_row[(i * S + k) * w + c]; v != 0.0)
              to[d->first_coordinate[i * S + k] + static_cast<int>(c)] += slope * v;
    }
    if (!linked) continue;
    out.link[p].resize(rows);
    const map_description map = detail_lowering::map_from_law(law[p]);
    for (std::size_t i = 0; i < rows; ++i)
      add(out.link[p][i], out.read[p][i], law[p].free_scale ? 1.0 : 1.0 / link_value(map, link[p][i]).derivative);
  }
  return out;
}

std::vector<row_weights> chain_of_rows(const std::vector<row_weights>& read, std::size_t count,
                                       const std::function<numbers(std::size_t)>& jacobian) {
  const std::size_t params = read.size(), rows = read.empty() ? 0 : read.front().size();
  std::vector<row_weights> out(count, row_weights(rows));
  for (std::size_t i = 0; i < rows; ++i) {
    const numbers d = jacobian(i);
    for (std::size_t q = 0; q < count; ++q)
      for (std::size_t p = 0; p < params; ++p) add(out[q][i], read[p][i], d[q * params + p]);
  }
  return out;
}

}  // namespace laplace::model::detail_fit
