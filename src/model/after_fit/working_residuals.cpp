// Working residuals of the rows of a fit on the scale of one linear predictor.
#include <laplace/model/working_residuals.hpp>

#include "common_places.hpp"

#include "../name_list.hpp"

#include <laplace/engine/break_point_scan.hpp>
#include <laplace/engine/common_break_points.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace laplace::model {

namespace {

using namespace detail_fit;
using code = model_error_code;
using detail_names::listed_names;
using detail_names::quoted;
using texts = std::vector<std::string>;

texts coordinate_equations(const lowered_model& low) {
  texts out;
  for (const lowered_coordinate& c : low.coordinates)
    if (!c.equation.empty() && std::ranges::find(out, c.equation) == out.end()) out.push_back(c.equation);
  return out;
}

// whether the log-density is not a sum over the rows
bool joins_rows(const lowered_model& low) {
  return low.recursion || (low.law.components && (low.law.components->kind == component_kind::latent_classes ||
                                                  low.law.components->kind == component_kind::hidden_states));
}

}  // namespace

result_table working_residuals(const fitted_model& fit, const data_table& data, const std::string& equation) {
  const fitted_model_data& d = fit.data();

  if (d.certificate.state != certificate_state::converged && d.certificate.state != certificate_state::boundary)
    throw model_error(code::not_applicable, {}, "the fit did not reach an estimate: " + d.certificate.reason);

  if (d.plan.route == fit_route::break_points)
    throw model_error(code::not_applicable, {.parameter = equation},
                      "the working residuals of a model with break-points of each subject are not computed");

  if (joins_rows(d.lowered))
    throw model_error(code::not_applicable, {.parameter = equation},
                      "the rows share a state or a class that is not observed, or depend on the rows before, so a row "
                      "has no information of its own in an equation");

  const texts equations = coordinate_equations(d.lowered);
  if (std::ranges::find(equations, equation) == equations.end())
    throw model_error(code::unknown_name, {.parameter = equation},
                      "the fit has no equation " + quoted(equation) + " with coefficients; it has " +
                          listed_names(equations, equation));

  for (const lowered_break_point& b : d.lowered.break_points)
    if (equation.starts_with(b.equation + "."))
      throw model_error(code::not_applicable, {.parameter = equation},
                        "the equation " + quoted(equation) + " belongs to a break-point and has no residual of its own",
                        "Ask for the equation " + quoted(b.equation));

  const std::unique_ptr<opened_places> opened = open_common_places(fit, data);
  const lowered_model& lowered = opened->setup.lowered;

  engine::predictor_row_derivatives derivs;
  bool expected_info = true;
  try {
    const engine::common_break_point_problem& p = opened->search.problem;
    const engine::common_break_points& found = opened->found;
    const numbers& x = found.x;
    const engine::row_model_spec spec = engine::with_break_point_columns(p, found.place, found.share, x);

    int predictor = -1;
    for (const engine::design_entries& entry : spec.design) {
      for (const int c : entry.coefficient) {
        if (c >= 0 && lowered.coordinates[static_cast<std::size_t>(c)].equation == equation) {
          predictor = entry.predictor;
          break;
        }
      }
      if (predictor >= 0) break;
    }
    if (predictor < 0)
      throw model_error(code::not_applicable, {.parameter = equation},
                        "the equation " + quoted(equation) + " has no linear predictor");

    if (!spec.group.empty() && 1 + static_cast<int>(spec.crossed.size()) >= engine::row_grouping_capacity)
      throw model_error(code::not_applicable, {.parameter = equation},
                        "working residuals are not computed for a model with " +
                            std::to_string(engine::row_grouping_capacity) + " groupings");

    const engine::row_model rows = p.build(engine::with_row_effects(spec, predictor));
    try {
      derivs = engine::row_derivatives_of_predictor<engine::law_table>(rows, x, engine::row_quantity::expected_information);
    } catch (const std::invalid_argument&) {
      expected_info = false;
      derivs = engine::row_derivatives_of_predictor<engine::law_table>(rows, x, engine::row_quantity::observed_information);
    }
  } catch (const std::logic_error& e) {
    throw_engine_refusal(e.what(), &opened->setup.lowered, d.plan.rows);
  }

  const auto n_data = static_cast<std::size_t>(d.data_rows);
  const std::string info_kind = expected_info ? "expected" : "observed";
  numbers residual(n_data, nan);
  numbers weight(n_data, nan);
  texts information(n_data, info_kind);
  texts reason(n_data, "the row is not in the fit");

  for (std::size_t i = 0; i < d.plan.rows.size(); ++i) {
    const auto row = static_cast<std::size_t>(d.plan.rows[i]);
    const double s = derivs.score[i];
    const double w = derivs.curvature[i];
    weight[row] = w;
    if (s == 0.0 && w == 0.0) {
      reason[row] = "the row says nothing about the equation";
    } else if (!(w > 0.0) || !std::isfinite(s)) {
      reason[row] = "the " + info_kind + " information of the row is not positive";
    } else {
      residual[row] = s / w;
      reason[row].clear();
    }
  }

  return result_table({{"residual", std::move(residual)},
                       {"weight", std::move(weight)},
                       {"information", std::move(information)},
                       {"no_residual_because", std::move(reason)}});
}

}  // namespace laplace::model
