// Confidence sets of the places of break-points common to all the rows: preparing the search again from a fit and
// translating the engine's pieces into rows and notes.
#include "common_places.hpp"

#include "../break_point_values.hpp"

#include <laplace/engine/common_break_point_interval.hpp>

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>

namespace laplace::model::detail_fit {

using code = model_error_code;

std::unique_ptr<opened_places> open_common_places(const fitted_model& fit, const data_table& data, common_place_trace trace) {
  const fitted_model_data& d = fit.data();
  if (!Kokkos::is_initialized())
    throw model_error(code::missing_statement, {}, "the library is not started", "Start it before the first fit");
  const auto other_data = [] {
    return model_error(code::not_applicable, {}, "these are not the data of the fit",
                       "Give the data that the model was fitted to");
  };
  if (data.rows() != d.data_rows) throw other_data();

  std::unique_ptr<opened_places> out;
  try {
    out = std::make_unique<opened_places>();
    out->setup = prepare_fit(d.description, data, d.plan, {.starts = start_from(fit)});
    const lowered_model& low = out->setup.lowered;
    if (low.coordinates != d.lowered.coordinates || low.held != d.lowered.held ||
        low.break_points.size() != d.lowered.break_points.size() ||
        mark_of({&low.spec.y, &low.spec.weight}) != d.response_mark)
      throw other_data();
    out->setup.penalties = d.penalties;
    fit_options options{.inner_tolerance = d.certificate.coefficient_search.tolerance};
    if (d.certificate.criterion_search) options.outer_tolerance = d.certificate.criterion_search->tolerance;
    out->search = common_place_problem_of(out->setup, d.plan, options, std::move(trace));

    engine::common_break_points& found = out->found;
    found.status = engine::common_break_point_status::converged;
    found.x = d.x;
    const std::size_t terms = d.lowered.break_points.size();
    found.place.resize(terms);
    found.share.resize(terms);
    found.at_limit.resize(terms);
    found.located.resize(terms);
    for (std::size_t t = 0; t < terms; ++t) {
      const lowered_break_point& b = d.lowered.break_points[t];
      found.place[t] = b.places;
      found.share[t] = b.shares;
      found.at_limit[t].assign(static_cast<std::size_t>(b.count), 0);
      found.located[t].assign(static_cast<std::size_t>(b.count), 1);
      for (int k = 0; k < b.count; ++k) {
        const int j = working_coordinate(b, k);
        if (b.kind == break_point_change::slope && j >= 0 && !d.roles[static_cast<std::size_t>(j)])
          found.at_limit[t][static_cast<std::size_t>(k)] = 1;
        if (j >= 0) found.x[static_cast<std::size_t>(j)] = 0.0;
      }
    }
    const std::size_t hypers = out->search.problem.hyperparameters.size();
    found.hyperparameter.assign(d.u.begin(), d.u.begin() + static_cast<std::ptrdiff_t>(hypers));

    const engine::row_model_spec spec =
        engine::with_break_point_columns(out->search.problem, found.place, found.share, found.x);
    const double again = conditional_log_likelihood(out->search.problem.build(spec), found.x);
    if (!(std::abs(again - d.conditional_log_likelihood) <= 1e-6 * (1.0 + std::abs(again)))) throw other_data();
    return out;
  } catch (const std::logic_error& e) {
    throw_engine_refusal(e.what(), out ? &out->setup.lowered : nullptr, d.plan.rows);
  }
}

std::optional<place_of_break_point> find_place(const fitted_model_data& d, const fitted_quantity& q) {
  if (!has_common_break_points(d.lowered)) return std::nullopt;
  for (std::size_t t = 0; t < d.lowered.break_points.size(); ++t) {
    const lowered_break_point& b = d.lowered.break_points[t];
    for (int k = 0; k < b.count; ++k) {
      const int j = working_coordinate(b, k);
      if (j >= 0) {
        const lowered_coordinate& c = d.lowered.coordinates[static_cast<std::size_t>(j)];
        if (c.equation == q.equation && c.term == q.term && c.label == q.name)
          return place_of_break_point{static_cast<int>(t), k};
      } else if (q.equation == b.equation + ".position[" + std::to_string(k + 1) + "]") {
        return place_of_break_point{static_cast<int>(t), k};
      }
    }
  }
  return std::nullopt;
}

void check_place_request(const fitted_model_data& d, const place_of_break_point& at, const fitted_quantity& q,
                         const engine::interval_request& request) {
  const lowered_break_point& b = d.lowered.break_points[static_cast<std::size_t>(at.term)];
  if (b.kind != break_point_change::slope && !std::holds_alternative<engine::lrt_statistic>(request.statistic))
    throw model_error(code::not_applicable, {.parameter = q.equation, .term = q.term},
                      "the likelihood changes by steps with the place of a jump and has no derivative there, so the place "
                      "has no Wald, score or gradient interval",
                      "Use the likelihood ratio");
}

place_set confidence_set_of(const opened_places& opened, const place_of_break_point& at,
                            const engine::interval_request& request) {
  const engine::common_break_point_interval r = engine::common_break_point_interval_of<engine::law_table>(
      opened.search.problem, opened.search.options, opened.found, at.term, at.change, request);
  place_set out{.estimate = r.estimate};
  using status = engine::common_break_point_interval_status;
  if (r.piece.empty()) {
    const char* const st = r.status == status::stopped      ? "stopped"
                           : r.status == status::fit_failed ? "not_found"
                                                            : "no_estimate";
    out.pieces.push_back({nan, nan, st, st});
  } else {
    for (const engine::break_point_set_piece& p : r.piece)
      out.pieces.push_back({p.lower, p.upper, p.lower_found ? "found" : "domain_end",
                            p.upper_found ? "found" : "domain_end"});
  }

  const auto add = [&](const std::string& sentence) {
    if (!out.note.empty()) out.note += ' ';
    out.note += sentence;
  };
  const bool has_pieces = !r.piece.empty();
  const lowered_break_point& b = opened.setup.lowered.break_points[static_cast<std::size_t>(at.term)];
  if (!r.law_is_known)
    add("The law of the statistic is not known for a slope and a jump together: the limit of a jump alone is used.");
  if (r.law == engine::likelihood_ratio_law::hansen && has_pieces) {
    char buffer[32];
    std::snprintf(buffer, sizeof buffer, "%.4g", r.limit);
    add(std::string("The limit is ") + buffer + ", that of the place of a small jump.");
  }
  if (r.status == status::lower_place)
    add("A place in the set has a higher likelihood than the estimate: the search of the fit did not end at the best one.");
  if (r.status == status::fit_failed && has_pieces)
    add("The fits at some places failed, and those places were left out.");
  if (!has_pieces) {
    if (r.status == status::stopped) add("The search was stopped.");
    else if (r.status == status::fit_failed) add("Every fit with the place held failed.");
    else if (r.status == status::no_variance) add("The place has no positive variance at the estimate.");
    else if (r.status == status::no_estimate) add("The fit at the places found cannot be repeated.");
  }
  if (has_pieces && b.kind != break_point_change::slope && r.places_possible > r.places_tried)
    add(std::to_string(r.places_tried) + " of the " + std::to_string(r.places_possible) +
        " places were tried first: a narrow piece may be missing.");
  return out;
}

}  // namespace laplace::model::detail_fit
