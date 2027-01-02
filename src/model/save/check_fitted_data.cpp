// What the functions after a fit rely on without checking, checked on a fitted model that was read from bytes: the lengths
// of lists that are read together, and the indices. A name, a map or a matrix that is wrong is refused by who reads it.
#include "file_archive.hpp"

#include "../after_fit/row_laws.hpp"
#include "../lower_smooth.hpp"
#include "../shared_rules.hpp"
#include "../validate_checks.hpp"

#include <laplace/model/block_laws.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <variant>

namespace laplace::model::detail_save {
namespace {

void need(bool holds, const std::string& what) {
  if (!holds) throw model_error(model_error_code::invalid_file, {}, "its parts contradict each other: " + what);
}

template <class T>
bool all_within(const std::vector<T>& indices, std::size_t count) {
  return std::ranges::all_of(indices, [&](T i) { return i >= 0 && static_cast<std::size_t>(i) < count; });
}

// `count` places from `first` are within 0 to `size` - 1
bool fits(std::int64_t first, std::int64_t count, std::size_t size) {
  return first >= 0 && count >= 0 && first <= static_cast<std::int64_t>(size) && count <= static_cast<std::int64_t>(size) - first;
}

// Without entries where the fit has no curvature with a factor: with break-points, at a radial kink, or after a search that failed.
void check_matrix(const engine::symmetric_entries& a, std::size_t n, const std::string& name) {
  if (a.n == 0 && a.row.empty() && a.column.empty() && a.value.empty()) return;
  need(a.n >= 0 && static_cast<std::size_t>(a.n) == n && a.row.size() == a.value.size() && a.column.size() == a.value.size() &&
           all_within(a.row, n) && all_within(a.column, n),
       name);
  for (std::size_t q = 0; q < a.row.size(); ++q) need(a.row[q] >= a.column[q], name);
}

void check_smooth(const lowered_smooth& s, std::size_t n) {
  const std::string what = "the smooth " + s.term;
  need(s.columns > 0 && s.curves > 0 && fits(s.first, std::int64_t{s.columns} * s.curves, n), what);
  need(!s.margins.empty() && (s.levels.empty() || s.levels.size() == static_cast<std::size_t>(s.curves)), what);
  std::int64_t functions = 1;
  for (const lowered_margin& m : s.margins) {
    need(m.dimension > 0 && m.degree >= 0 && m.degree < m.dimension && functions * m.dimension <= 1'000'000, what);
    need(m.basis == smooth_basis::legendre ? m.dimension == m.degree + 1 : m.degree <= detail_validate::spline_degree_limit, what);
    functions *= m.dimension;
  }
  need(s.free_columns >= -1 && s.free_columns < s.columns, what);
  if (s.transform.empty()) {
    need(s.free_columns <= 0, what);
    need(s.dropped_column >= -1 && s.dropped_column < functions && s.columns == functions - (s.dropped_column >= 0), what);
    // the functions after the one left out keep their numbers
    need(s.dropped_column == -1 || s.dropped_column == functions - 1, what);
  } else {
    const auto one = static_cast<std::size_t>(functions) * static_cast<std::size_t>(s.columns);
    need(s.dropped_column == -1 && s.transform.size() == (s.free_columns > 0 ? static_cast<std::size_t>(s.curves) : 1) * one, what);
  }
}

// The columns of a term of an equation, as term_table() goes through them.
void check_term_columns(const lowered_model& low, const lowered_term& t, const std::vector<std::string>& names) {
  const std::string what = "the columns of the term " + t.term;
  // with a shared coefficient, `coordinates` has them all and `count` only those that are of this term
  const std::int64_t size = t.coordinates.empty() ? t.count : static_cast<std::int64_t>(t.coordinates.size());
  std::int64_t count = 0;
  for (const std::string& name : names) {
    const auto column = std::ranges::find(low.columns, name, &lowered_column::name);
    need(column != low.columns.end() && column->width > 0 && column->width <= size, what);
    if (column->kind != column_kind::factor) {
      count += column->width;
      continue;
    }
    const auto factor = std::ranges::find_if(low.factors, [&](const lowered_factor& f) {
      return f.equation == t.equation && f.term == t.term && f.column == name;
    });
    need(factor != low.factors.end() && !factor->levels.empty(), what);
    count += static_cast<std::int64_t>(factor->levels.size()) - (factor->coding != factor_coding::full);
  }
  need(count == size, what);
}

void check_terms(const lowered_model& low, std::size_t n) {
  for (const lowered_grouping& g : low.groupings) {
    need(g.width >= 0 && g.read_from >= -1 && g.read_from < static_cast<int>(low.groupings.size()), "the grouping " + g.factor);
    const auto levels = static_cast<std::int64_t>(g.levels.size());
    need(fits(g.first_coordinate, levels * g.width, n), "the grouping " + g.factor);
  }
  for (const lowered_term& t : low.terms) {
    const std::string what = "the term " + t.term;
    need(t.grouping >= -1 && t.grouping < static_cast<int>(low.groupings.size()), what);
    need(all_within(t.coordinates, n) && (t.coordinates.empty() || (t.grouping < 0 && t.source && t.count <= static_cast<std::int64_t>(t.coordinates.size()))), what);
    if (t.grouping >= 0) {
      need(fits(t.first, t.count, static_cast<std::size_t>(low.groupings[static_cast<std::size_t>(t.grouping)].width)), what);
      continue;
    }
    need(fits(t.first, t.count, n), what);
    if (!t.source) continue;
    const term_content& c = t.source->content;
    need(t.coordinates.empty() || std::holds_alternative<linear_content>(c) || (std::holds_alternative<intercept_content>(c) && t.coordinates.size() == 1) ||
             !detail_shared::shared_curve_of(*t.source).empty(), what);
    if (const auto* linear = std::get_if<linear_content>(&c)) check_term_columns(low, t, linear->columns);
    if (const auto* penalized = std::get_if<penalized_content>(&c)) check_term_columns(low, t, penalized->columns);
    if (std::holds_alternative<smooth_content>(c) || std::holds_alternative<tensor_smooth_content>(c) ||
        std::holds_alternative<smooth_of_content>(c)) {
      const lowered_smooth* s = detail_lowering::smooth_of(low, t.equation, t.term);
      const auto count = s ? std::int64_t{s->columns} * s->curves : 0;
      const bool own = t.coordinates.empty();  // the other places of a shared curve have its coefficients, and none of their own
      need(s && s->first == t.first && (own ? t.count == count : t.count == 0 && std::ssize(t.coordinates) == count), what);
    }
  }
}

// The effects of the break-points, as term_table() reads them.
void check_break_points(const lowered_model& low, std::size_t n) {
  for (const lowered_break_point& b : low.break_points) {
    const std::string what = "the break-point term " + b.term;
    const std::int64_t block = b.kind == break_point_change::slope_and_jump ? 3 : 2;
    if (b.common) {
      const auto count = static_cast<std::size_t>(std::max(b.count, 0));
      need(count > 0 && b.places.size() == count && b.shares.size() == count &&
               std::ranges::all_of(b.group_effect, [](int e) { return e == -1; }), what);
    }
    need((b.common || !low.groupings.empty()) && b.count > 0 && static_cast<std::int64_t>(b.group_effect.size()) == block * b.count, what);
    for (const int e : b.group_effect) need(b.common || e >= -1 && e < low.groupings.front().width, what);
    for (const lowered_break_point_constant& c : b.constants)
      need(c.effect >= 0 && c.effect < block * b.count && fits(c.coordinate, 1, n), what);
  }
}

void check_penalties(const lowered_penalties& p, std::size_t n) {
  const std::size_t outer = p.coordinates.size();
  const auto coordinate = [&](int c) { return c >= -1 && c < static_cast<int>(outer); };
  for (const penalized_block& b : p.blocks) {
    const std::string what = "the law of " + b.term;
    const block_law_table& t = b.table;
    need(b.sources.size() == t.hyperparameters.size() && (t.laws.size() == 1 || t.laws.size() == t.coordinates.size()), what);
    for (const block_hyperparameter& h : t.hyperparameters)
      need(h.law < static_cast<int>(t.laws.size()) && h.law >= (t.score_correlation ? -1 : 0), what);
    if (t.score_correlation) {
      need(t.laws.size() == t.coordinates.size() && t.laws.size() > 1, what);
      block_description joined{.laws = std::vector(t.laws.size(), named_distrib("gaussian1")), .coordinates = t.coordinates};
      joined.score_correlation = t.score_correlation;
      joined.student_coupling = has_student_coupling(t);
      const block_law_table again = describe_block_law(joined);
      need(again.score_correlation == t.score_correlation &&
               score_law_of_block(again).hyperparameters.size() == score_law_of_block(t).hyperparameters.size(),
           what);
    }
    for (const std::vector<int>& copy : b.replicates) need(copy.size() == t.coordinates.size() && all_within(copy, n), what);
    std::size_t equation_index = 0;
    for (const hyperparameter_source& s : b.sources) {
      need(coordinate(s.coordinate) && (s.coordinate >= 0 || s.value || !s.equation.empty()), what);
      for (const equation_column& e : s.equation) {
        need(coordinate(e.coordinate), what);
        need(e.weights.size() == b.replicates.size(), what);
      }
      if (!s.equation.empty()) {
        need(equation_index < b.equation_models.size(), what);
        need(b.equation_models[equation_index].coordinates.size() <= s.equation.size(), what);
        ++equation_index;
      }
    }
    need(equation_index == b.equation_models.size(), what);
    for (const block_matrix& m : b.matrices)
      need(m.size >= 0 && m.entries.size() == static_cast<std::size_t>(m.size) * static_cast<std::size_t>(m.size) &&
               (m.factor.empty() || (m.size > 0 && m.factor.size() % static_cast<std::size_t>(m.size) == 0)),
           what);
    if (t.laws.size() == 1 && t.laws.front().form == block_law_form::elliptical) {
      // the function that lowers a law says which structures there are, and lowers one that is lowered to itself
      const block_law_entry& law = t.laws.front();
      distrib_description gaussian = named_distrib(law.law.ends_with('2') ? "mvgaussian2" : "mvgaussian");
      gaussian.structure = law.structure;
      const block_law_table again = describe_block_law({{std::move(gaussian)}, t.coordinates});
      need(again.laws.front().structure == law.structure && again.hyperparameters.size() <= t.hyperparameters.size(), what);
    }
  }
  for (const penalty_coordinate& c : p.coordinates)
    need(c.block >= 0 && c.block < static_cast<int>(p.blocks.size()) && c.hyperparameter >= 0 &&
             c.hyperparameter < static_cast<int>(p.blocks[static_cast<std::size_t>(c.block)].table.hyperparameters.size()),
         "the hyperparameter " + c.name);
  for (const held_coordinate& h : p.held) need(fits(h.coordinate, 1, n), "the held coefficients");
}

// The values of the parameters on the rows, as fitted_value_table() reads them.
void check_rows(const fitted_model_data& d) {
  const std::vector<std::int64_t>& rows = d.plan.rows;
  need(d.data_rows >= 0 && all_within(rows, static_cast<std::size_t>(d.data_rows)) &&
           std::ranges::adjacent_find(rows, std::greater_equal<>()) == rows.end(),
       "the rows");
  need(d.rows.row_count() == rows.size(), "the table of the rows");
  const std::optional<component_description>& components = d.lowered.law.components;
  need(!components || (components->count > 0 && static_cast<std::size_t>(components->count) <= d.x.size() + 1'000), "the components");
  const bool chain = components && components->kind == component_kind::hidden_states;
  const bool classes = components && components->kind == component_kind::latent_classes;
  need(classes ? (d.probabilities.size() == 1u || d.probabilities.size() == 2u)
               : d.probabilities.size() == (!components ? 0u : chain ? 3u : 1u),
       "the probabilities of the components");
  if (classes && d.probabilities.size() == 2u) {
    need(d.probabilities[1].row_count() == rows.size(), "the weights of the classes");
    for (int k = 1; k <= components->count; ++k) d.probabilities[1].numbers("log_weight[" + std::to_string(k) + "]");
  }
  const std::vector<lowered_parameter> parameters = detail_fit::row_parameters(d.lowered);
  // the exponent of a Box-Cox or Yeo-Johnson transform is the last parameter, and no parameter of the law
  const std::size_t count = parameters.size() - (!parameters.empty() && parameters.back().name == "exponent");
  need(!d.link_values.empty() && d.link_values.size() == count, "the parameters of the rows");
  for (std::size_t p = 0; p < count; ++p) {
    const bool shown = std::ranges::find(d.rows.columns(), detail_fit::column_name(parameters[p]), &result_column::name) != d.rows.columns().end();
    need(d.link_values[p].size() == rows.size() || (shown && d.link_values[p].empty()), "the parameters of the rows");
  }
  const observed_rows& o = d.observed;
  need(o.response.size() == rows.size() * static_cast<std::size_t>(d.response_dimension), "the response of the rows");
  need(o.upper.empty() || o.upper.size() == o.response.size(), "the censored rows");
  need(o.window.empty() || o.window.size() == 2 * rows.size(), "the windows of the rows");
  for (const std::vector<double>& field : o.data) need(field.size() == rows.size(), "the data of the law");
}

}  // namespace

void check_fitted_data(const fitted_model_data& d) {
  const std::size_t n = d.x.size(), outer = d.u.size();
  const lowered_model& low = d.lowered;
  need(d.roles.size() == n && d.at_kink.size() == n && d.closed.size() == n && low.coordinates.size() == n, "the coefficients");
  need(d.coefficients.row_count() == n, "the table of the coefficients");
  for (const char* name : {"estimate", "standard_error"}) d.coefficients.numbers(name);
  for (const char* name : {"equation", "term", "label", "state", "covariance"}) d.coefficients.text(name);
  for (const char* name : {"parameter", "state", "covariance"}) d.constants.text(name);
  for (const char* name : {"estimate", "standard_error"}) d.constants.numbers(name);
  need(d.conditional_errors.size() == n && d.constant_conditional_errors.size() == d.constants.row_count(), "the standard errors");
  for (const lowered_coordinate& c : low.coordinates) need(all_within(c.parameters, low.parameters.size()), "the coefficient " + c.label);

  need(outer == d.penalties.coordinates.size() + d.on_criterion.size() && all_within(d.on_criterion, n), "the numbers on the criterion");
  for (const std::vector<double>& end : d.equation_ends) need(end.size() == outer, "the ends of equations");
  for (const std::vector<double>* matrix : {&d.criterion_hessian, &d.criterion_covariance})
    need(matrix->empty() || matrix->size() == outer * outer, "the matrices of the criterion");
  need(d.mode_derivative.empty() || d.mode_derivative.size() == n * outer, "the derivative of the coefficients");
  check_matrix(d.information, n, "the information");
  check_matrix(d.penalty_curvature, n, "the curvature of the penalties");

  need(d.description.content().distrib && d.description.content().response, "the description has no law or no response");
  need(d.response_dimension > 0 && low.spec.response_dimension == d.response_dimension &&
           low.spec.y.size() == static_cast<std::size_t>(d.response_dimension),
       "the response");
  for (const held_coordinate& h : low.held) need(fits(h.coordinate, 1, n), "the held coefficients");
  for (const lowered_centered_columns& c : low.centered) {
    const std::string what = "the means of the penalized columns";
    need(c.term >= 0 && static_cast<std::size_t>(c.term) < low.terms.size(), what);
    const lowered_term& t = low.terms[static_cast<std::size_t>(c.term)];
    need(t.grouping < 0 && t.source && std::holds_alternative<penalized_content>(t.source->content), what);
    need(c.predictor >= 0 && c.mean.size() == c.coordinates.size(), what);
    need(std::ranges::adjacent_find(c.coordinates, std::greater_equal<>()) == c.coordinates.end(), what);
    for (const int coord : c.coordinates) need(coord >= t.first && coord < t.first + t.count, what);
    for (const double m : c.mean) need(std::isfinite(m), what);
  }
  for (const centred_intercept& c : d.centred) {
    need(fits(c.coordinate, 1, n), "the centred constants");
    for (const auto& [j, mean] : c.means) need(fits(j, 1, n), "the centred constants");
  }
  for (const lowered_smooth& s : low.smooths) check_smooth(s, n);
  need(d.smooth_products.size() == low.smooths.size(), "the products of the smooths");
  for (std::size_t s = 0; s < low.smooths.size(); ++s) {
    const lowered_smooth& m = low.smooths[s];
    const auto k = static_cast<std::size_t>(m.columns);
    need(d.smooth_products[s].empty() || d.smooth_products[s].size() == static_cast<std::size_t>(m.curves) * k * k, "the products of the smooths");
  }
  need(!d.selection || fits(d.selection->chosen_row, 1, d.candidates.row_count()), "the chosen candidate");
  check_terms(low, n);
  check_break_points(low, n);
  check_penalties(d.penalties, n);
  check_rows(d);
}

}  // namespace laplace::model::detail_save
