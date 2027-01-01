// Confidence band of a centred curve with a break-point at places common to all the rows.
#include <laplace/model/term_band.hpp>

#include "coefficient_curvature.hpp"
#include "common_places.hpp"

#include "../break_point_values.hpp"
#include "../name_list.hpp"

#include <laplace/engine/common_break_point_fits.hpp>
#include <laplace/math/normal.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace laplace::model {

namespace {

using namespace detail_fit;
using code = model_error_code;
using detail_names::quoted;
using texts = std::vector<std::string>;
using weights = std::map<int, double>;

// The columns that the predictors read, at the rows of the fit: a row that the fit dropped can have missing values in them.
data_table rows_of_fit(const fitted_model_data& d, const data_table& data) {
  const std::vector<std::int64_t>& rows = d.plan.rows;
  const auto kept = static_cast<std::int64_t>(rows.size()), n = data.rows();
  if (kept == n) return data;
  const auto pick = [&](const auto& all, std::size_t width) {
    std::remove_cvref_t<decltype(all)> out;
    for (const std::int64_t row : rows) {
      const auto from = all.begin() + static_cast<std::ptrdiff_t>(row) * static_cast<std::ptrdiff_t>(width);
      out.insert(out.end(), from, from + static_cast<std::ptrdiff_t>(width));
    }
    return out;
  };
  data_table out;
  for (const lowered_column& c : d.lowered.columns) {
    const auto width = static_cast<std::size_t>(data.width(c.name));
    switch (data.kind(c.name)) {
      case column_kind::numeric: {
        numbers v(static_cast<std::size_t>(n));
        data.read_column(c.name, v);
        out.add_column(c.name, pick(v, 1));
        break;
      }
      case column_kind::factor: {
        std::vector<std::int32_t> v(static_cast<std::size_t>(n));
        data.read_codes(c.name, v);
        out.add_factor(c.name, pick(v, 1), data.labels(c.name));
        break;
      }
      case column_kind::dense_matrix: {
        numbers v(static_cast<std::size_t>(n) * width);
        data.read_matrix(c.name, v, matrix_order::row_major);
        out.add_matrix(c.name, numeric_array(pick(v, width)), kept, data.width(c.name), matrix_order::row_major,
                       data.matrix_column_names(c.name));
        break;
      }
      case column_kind::sparse_matrix: {
        const sparse_rows all = data.read_sparse_rows(c.name);
        std::vector<std::int64_t> offsets{0}, indices;
        numbers values;
        for (const std::int64_t row : rows) {
          for (std::int64_t e = all.offsets[static_cast<std::size_t>(row)]; e < all.offsets[static_cast<std::size_t>(row) + 1]; ++e) {
            indices.push_back(all.indices[static_cast<std::size_t>(e)]);
            values.push_back(all.values[static_cast<std::size_t>(e)]);
          }
          offsets.push_back(static_cast<std::int64_t>(indices.size()));
        }
        out.add_sparse_matrix(c.name,
                              {sparse_format::compressed_rows, kept, all.columns, std::move(offsets), std::move(indices), std::move(values)},
                              data.matrix_column_names(c.name));
        break;
      }
    }
  }
  return out;
}

result_table make_band_table(numbers estimate, numbers lower, numbers upper, texts note) {
  return result_table({{"estimate", std::move(estimate)},
                       {"lower", std::move(lower)},
                       {"upper", std::move(upper)},
                       {"note", std::move(note)}});
}

result_table nan_band_table(numbers estimate, const std::string& note) {
  const std::size_t n = estimate.size();
  return make_band_table(std::move(estimate), numbers(n, nan), numbers(n, nan), texts(n, note));
}

bool set_has_pieces(const place_set& ps) {
  return !ps.pieces.empty() && std::isfinite(ps.pieces.front().lower) && std::isfinite(ps.pieces.front().upper);
}

std::string place_problem_note(const fitted_model_data& d, const lowered_break_point& bp) {
  const texts& eq = d.break_points.text("equation");
  const texts& tm = d.break_points.text("term");
  const texts& note = d.break_points.text("note");
  for (std::size_t r = 0; r < eq.size(); ++r) {
    if (eq[r] != bp.equation || tm[r] != bp.term) continue;
    if (note[r] == "The search ended at the last place that it may reach." ||
        note[r] == "The data do not locate this place.")
      return note[r];
  }
  return {};
}

}  // namespace

result_table term_band(const fitted_model& fit, const data_table& data, const data_table& grid,
                       const term_band_request& request) {
  const fitted_model_data& d = fit.data();
  if (request.terms.empty())
    throw model_error(code::missing_statement, {.parameter = request.equation}, "the sum has no terms",
                      "Name at least one term");
  for (std::size_t i = 0; i < request.terms.size(); ++i) {
    if (std::ranges::find(request.terms.begin(), request.terms.begin() + static_cast<std::ptrdiff_t>(i),
                          request.terms[i]) != request.terms.begin() + static_cast<std::ptrdiff_t>(i))
      throw model_error(code::duplicate_name, {.parameter = request.equation, .term = request.terms[i]},
                        "the term " + quoted(request.terms[i]) + " is in the sum twice", "Name each term once");
  }
  if (!(request.level > 0.0 && request.level < 1.0))
    throw model_error(code::invalid_number, {}, "the level of a band is between 0 and 1");
  if (d.certificate.state != certificate_state::converged && d.certificate.state != certificate_state::boundary)
    throw model_error(code::not_applicable, {}, "the fit did not reach an estimate: " + d.certificate.reason);

  int bp_term = -1;
  int bp_count = 0;
  for (const std::string& term : request.terms) {
    for (std::size_t t = 0; t < d.lowered.break_points.size(); ++t) {
      const lowered_break_point& b = d.lowered.break_points[t];
      if (b.equation == request.equation && b.term == term && b.common) {
        bp_term = static_cast<int>(t);
        ++bp_count;
      }
    }
  }
  if (bp_count == 0)
    throw model_error(code::not_applicable, {.parameter = request.equation},
                      "the terms do not include a break-point term with common places");
  if (bp_count > 1)
    throw model_error(code::not_applicable, {.parameter = request.equation},
                      "the terms include more than one break-point term with common places");

  const lowered_break_point& bp = d.lowered.break_points[static_cast<std::size_t>(bp_term)];
  if (request.kind == band_kind::likelihood_ratio && bp.kind != break_point_change::slope)
    throw model_error(code::not_applicable, {.parameter = request.equation, .term = bp.term},
                      "a likelihood-ratio band applies only to a change of slope",
                      "Use `both_sides` or `standard_errors`");
  if (request.kind == band_kind::both_sides && bp.kind == break_point_change::slope)
    throw model_error(code::not_applicable, {.parameter = request.equation, .term = bp.term},
                      "a `both_sides` band applies only to a break-point with a jump",
                      "Use `likelihood_ratio` or `standard_errors`");

  const std::unique_ptr<opened_places> opened = open_common_places(fit, data);
  const sum_weights on_data = weights_of_terms(d, request.equation, request.terms, rows_of_fit(d, data));
  const sum_weights on_grid = weights_of_terms(d, request.equation, request.terms, grid);

  const std::size_t n_fit = d.plan.rows.size();
  double m = 0.0;
  for (const double v : on_data.estimate) m += v;
  m /= static_cast<double>(n_fit);

  const std::size_t n_grid = on_grid.estimate.size();
  numbers estimate(n_grid);
  for (std::size_t i = 0; i < n_grid; ++i) estimate[i] = on_grid.estimate[i] - m;

  const std::string problem_note = place_problem_note(d, bp);
  if (!problem_note.empty()) return nan_band_table(std::move(estimate), problem_note);

  // Mean design values of the other non-grouping coordinates in the same linear predictor.
  std::set<int> excluded;
  for (const weights& row : on_data.rows)
    for (const auto& [j, v] : row) {
      (void)v;
      excluded.insert(j);
    }
  for (int k = 0; k < bp.count; ++k)
    if (const int j = working_coordinate(bp, k); j >= 0) excluded.insert(j);

  weights other_weights;
  try {
    const engine::row_model_spec spec = engine::with_break_point_columns(
        opened->search.problem, opened->found.place, opened->found.share, opened->found.x);
    for (const engine::design_entries& entry : spec.design) {
      if (entry.predictor != bp.predictor) continue;
      for (std::size_t q = 0; q < entry.value.size(); ++q) {
        const int j = entry.coefficient[q];
        if (j < 0 || j >= spec.n_global || excluded.contains(j)) continue;
        other_weights[j] += entry.value[q];
      }
    }
  } catch (const std::logic_error& e) {
    throw_engine_refusal(e.what(), &opened->setup.lowered, d.plan.rows);
  }
  for (auto& [j, v] : other_weights) v /= static_cast<double>(n_fit);

  double o = 0.0;
  for (const auto& [j, w] : other_weights) o += w * d.x[static_cast<std::size_t>(j)];
  const double shift = o + m;
  const double z = math::Phi_inv(0.5 * (1.0 + request.level));

  if (request.kind == band_kind::standard_errors) {
    std::vector<weights> q_rows = on_grid.rows;
    for (weights& row : q_rows)
      for (const auto& [j, w] : other_weights) row[j] += w;
    const numbers se = standard_errors(d, q_rows, error_kind(d, std::nullopt));
    numbers lower(n_grid, nan), upper(n_grid, nan);
    for (std::size_t i = 0; i < n_grid; ++i) {
      if (!std::isfinite(se[i])) continue;
      lower[i] = estimate[i] - z * se[i];
      upper[i] = estimate[i] + z * se[i];
    }
    return make_band_table(std::move(estimate), std::move(lower), std::move(upper), texts(n_grid));
  }

  if (request.kind == band_kind::both_sides) {
    const auto K = static_cast<std::size_t>(bp.count);
    numbers hull_lower(K, nan), hull_upper(K, nan);
    try {
      for (int k = 0; k < bp.count; ++k) {
        const place_set ps = confidence_set_of(*opened, {bp_term, k}, {engine::lrt_statistic{}, request.level});
        if (!set_has_pieces(ps))
          return nan_band_table(std::move(estimate),
                                ps.note.empty() ? "The confidence set of a place has no pieces." : ps.note);
        double lo = ps.pieces.front().lower, hi = ps.pieces.front().upper;
        for (const place_piece& p : ps.pieces) {
          lo = std::min(lo, p.lower);
          hi = std::max(hi, p.upper);
        }
        hull_lower[static_cast<std::size_t>(k)] = lo;
        hull_upper[static_cast<std::size_t>(k)] = hi;
      }
    } catch (const std::logic_error& e) {
      throw_engine_refusal(e.what(), &opened->setup.lowered, d.plan.rows);
    }

    numbers grid_z(n_grid);
    grid.read_column(bp.column, grid_z);

    std::map<std::vector<int>, sum_weights> by_side;
    struct candidate_entry {
      std::size_t row = 0;
      double centered = 0.0;
    };
    std::vector<candidate_entry> entries;
    std::vector<weights> all_q_rows;

    for (std::size_t i = 0; i < n_grid; ++i) {
      const double zv = grid_z[i];
      std::vector<std::size_t> open;
      std::vector<int> base_side(K, -1);
      for (std::size_t k = 0; k < K; ++k) {
        if (hull_lower[k] < zv && zv <= hull_upper[k]) open.push_back(k);
        else base_side[k] = zv > bp.places[k] ? 1 : -1;
      }
      const std::size_t combos = std::size_t{1} << open.size();
      for (std::size_t mask = 0; mask < combos; ++mask) {
        std::vector<int> side = base_side;
        for (std::size_t b = 0; b < open.size(); ++b) side[open[b]] = (mask & (std::size_t{1} << b)) ? 1 : -1;
        auto it = by_side.find(side);
        if (it == by_side.end())
          it = by_side.emplace(side, weights_of_terms(d, request.equation, request.terms, grid, nullptr, nullptr, &side)).first;
        weights q = it->second.rows[i];
        for (const auto& [j, w] : other_weights) q[j] += w;
        all_q_rows.push_back(std::move(q));
        entries.push_back({i, it->second.estimate[i] - m});
      }
    }

    const numbers se = standard_errors(d, all_q_rows, error_kind(d, std::nullopt));
    numbers lower = estimate, upper = estimate;
    std::vector<char> has_nan(n_grid, 0);
    for (std::size_t idx = 0; idx < entries.size(); ++idx) {
      const std::size_t i = entries[idx].row;
      if (!std::isfinite(se[idx])) {
        has_nan[i] = 1;
        continue;
      }
      lower[i] = std::min(lower[i], entries[idx].centered - z * se[idx]);
      upper[i] = std::max(upper[i], entries[idx].centered + z * se[idx]);
    }
    for (std::size_t i = 0; i < n_grid; ++i)
      if (has_nan[i]) lower[i] = upper[i] = nan;
    return make_band_table(std::move(estimate), std::move(lower), std::move(upper), texts(n_grid));
  }

  // band_kind::likelihood_ratio
  constexpr int places_per_piece = 15;
  const double limit = z * z;
  std::vector<engine::held_place_fit> all_fits;
  try {
    for (int k = 0; k < bp.count; ++k) {
      const place_set ps = confidence_set_of(*opened, {bp_term, k}, {engine::lrt_statistic{}, request.level});
      if (!set_has_pieces(ps))
        return nan_band_table(std::move(estimate),
                              ps.note.empty() ? "The confidence set of a place has no pieces." : ps.note);

      numbers cand;
      for (const place_piece& piece : ps.pieces) {
        for (int j = 0; j < places_per_piece; ++j) {
          const double p = j == 0 ? piece.lower
                         : j == places_per_piece - 1
                             ? piece.upper
                             : piece.lower + (piece.upper - piece.lower) *
                                                 (static_cast<double>(j) / static_cast<double>(places_per_piece - 1));
          cand.push_back(p);
        }
        if (ps.estimate >= piece.lower && ps.estimate <= piece.upper) cand.push_back(ps.estimate);
      }
      cand.push_back(bp.places[static_cast<std::size_t>(k)]);
      std::ranges::sort(cand);
      cand.erase(std::ranges::unique(cand).begin(), cand.end());

      const auto sums = [&](const engine::held_place_fit& hf) -> std::vector<weights> {
        const sum_weights sw =
            weights_of_terms(d, request.equation, request.terms, grid, &hf.places[static_cast<std::size_t>(bp_term)], &hf.x);
        std::vector<weights> q_rows = sw.rows;
        for (weights& row : q_rows)
          for (const auto& [j, w] : other_weights) row[j] += w;
        return q_rows;
      };
      std::vector<engine::held_place_fit> fits = engine::fits_with_place_held<engine::law_table>(
          opened->search.problem, opened->search.options, opened->found, bp_term, k, cand, sums);
      for (engine::held_place_fit& hf : fits) all_fits.push_back(std::move(hf));
    }
  } catch (const std::logic_error& e) {
    throw_engine_refusal(e.what(), &opened->setup.lowered, d.plan.rows);
  }

  double base = std::numeric_limits<double>::infinity();
  for (const engine::held_place_fit& hf : all_fits)
    if (hf.ok && std::isfinite(hf.value)) base = std::min(base, hf.value);
  if (!std::isfinite(base)) return nan_band_table(std::move(estimate), "Every fit with a place held failed.");

  numbers lower = estimate, upper = estimate;
  std::vector<char> has_band(n_grid, 0);
  for (const engine::held_place_fit& hf : all_fits) {
    if (!hf.ok || !std::isfinite(hf.value)) continue;
    const double D = 2.0 * (hf.value - base);
    if (!(D < limit)) continue;
    const sum_weights sw =
        weights_of_terms(d, request.equation, request.terms, grid, &hf.places[static_cast<std::size_t>(bp_term)], &hf.x);
    double o_p = 0.0;
    for (const auto& [j, w] : other_weights) o_p += w * hf.x[static_cast<std::size_t>(j)];
    const double factor = std::sqrt(limit - D);
    for (std::size_t i = 0; i < n_grid; ++i) {
      const double v = hf.variance[i];
      if (!std::isfinite(v)) continue;
      const double h = std::sqrt(v) * factor;
      const double q_centered = o_p + sw.estimate[i] - shift;
      lower[i] = std::min(lower[i], q_centered - h);
      upper[i] = std::max(upper[i], q_centered + h);
      has_band[i] = 1;
    }
  }

  texts note(n_grid);
  for (std::size_t i = 0; i < n_grid; ++i) {
    if (!has_band[i]) {
      lower[i] = upper[i] = nan;
      note[i] = "No fit with the place held has a variance for the curve.";
    }
  }
  return make_band_table(std::move(estimate), std::move(lower), std::move(upper), std::move(note));
}

}  // namespace laplace::model
