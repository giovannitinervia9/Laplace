// What one term adds to the value of its equation, on a grid of its explanatory variables.
#include "coefficient_curvature.hpp"

#include "../break_point_values.hpp"
#include "../fit_setup.hpp"
#include "../lower_smooth.hpp"
#include "../name_list.hpp"
#include "../new_rows.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <numeric>
#include <optional>
#include <set>
#include <string>
#include <utility>

namespace laplace::model {

namespace {

using detail_fit::nan;
using detail_fit::numbers;
using detail_names::quoted;
using texts = std::vector<std::string>;
using weights = std::map<int, double>;  // of a row: a coordinate, and what multiplies it

// the grid column of the value that a smooth of a value is a function of
const char* const argument_column = "argument";

const lowered_term& find_term(const lowered_model& low, const std::string& equation, const std::string& term) {
  std::set<std::string> equations, terms;
  const lowered_term* found = nullptr;
  bool nonlinear = false;
  const auto meet = [&](const std::string& e, const std::string& t) {
    equations.insert(e);
    if (e == equation) terms.insert(t);
    return e == equation && t == term;
  };
  for (const lowered_term& t : low.terms)
    if (meet(t.equation, t.term) && !found) found = &t;
  for (const lowered_nonlinear_term& t : low.nonlinear_terms) nonlinear |= meet(t.equation, t.term);
  for (const lowered_break_point& b : low.break_points) meet(b.equation, b.term);
  const auto unknown = [&](const char* what, const std::string& name, const std::set<std::string>& known) {
    throw model_error(model_error_code::unknown_name, {.parameter = equation, .term = term},
                      std::string("there is no ") + what + " " + quoted(name) + " with coefficients; the " + what + "s are " +
                          detail_names::listed_names({known.begin(), known.end()}, name));
  };
  if (terms.empty()) unknown("equation", equation, equations);
  if (!found && !nonlinear) unknown("term", term, terms);
  if (found && found->grouping < 0 && found->source) {
    const term_content& c = found->source->content;
    if (std::holds_alternative<linear_content>(c) || std::holds_alternative<penalized_content>(c) ||
        std::holds_alternative<smooth_content>(c) || std::holds_alternative<tensor_smooth_content>(c) ||
        std::holds_alternative<smooth_of_content>(c))
      return *found;
  }
  throw model_error(model_error_code::not_applicable, {.parameter = equation, .term = term},
                    "the term " + quoted(term) + " of " + quoted(equation) +
                        (nonlinear ? " has equations of its own and no coefficients"
                                   : " is not a sum over functions of explanatory variables"),
                    nonlinear ? "The predictions have the values of the parameter, and the terms of its equations have tables "
                                "of their own"
                              : "Its coefficients are in the table of the coefficients");
}

struct term_rows_builder {
  const lowered_model& low;
  const lowered_term& term;
  const data_table& grid;
  std::vector<std::int64_t> all{};
  numbers multiplier = numbers(count(), 1.0);  // of a curve, by row

  std::size_t count() const { return static_cast<std::size_t>(grid.rows()); }

  // the columns are those of the fit, and every row has a value
  void check(const texts& names) {
    all.resize(count());
    std::iota(all.begin(), all.end(), std::int64_t{0});
    lowered_model read;
    for (const lowered_column& c : low.columns)
      if (std::ranges::find(names, c.name) != names.end()) read.columns.push_back(c);
    if (std::holds_alternative<smooth_of_content>(term.source->content)) {
      std::erase_if(read.columns, [](const lowered_column& c) { return c.name == argument_column; });
      read.columns.push_back({argument_column});
    }
    for (const lowered_column& c : read.columns)
      if (c.kind != column_kind::numeric && c.kind != column_kind::factor)
        throw model_error(model_error_code::not_applicable, {.parameter = term.equation, .term = term.term, .column = c.name},
                          "the column " + quoted(c.name) + " of the term " + quoted(term.term) + " is a matrix, along which there is no curve",
                          "Its coefficients are in the table of the coefficients");
    detail_lowering::check_new_columns(read, grid, all);
  }

  numbers column(const std::string& name) const {
    numbers v(count());
    grid.read_column(name, v);
    return v;
  }

  // the place of the level of each row among those that have coefficients
  std::vector<int> places(const std::string& name, const texts& levels) const {
    std::vector<std::int32_t> code(count());
    grid.read_codes(name, code);
    const texts& labels = grid.labels(name);
    std::vector<int> out;
    for (std::size_t i = 0; i < code.size(); ++i) {
      const std::string& level = labels[static_cast<std::size_t>(code[i])];
      const auto at = std::ranges::find(levels, level);
      if (at == levels.end())
        throw model_error(model_error_code::unknown_label,
                          {.parameter = term.equation, .term = term.term, .column = name, .level = level,
                           .row = static_cast<std::int64_t>(i) + 1},
                          "the level " + quoted(level) + " of " + quoted(name) + " in row " + std::to_string(i + 1) +
                              " has no coefficients, because no row of the fit had it");
      out.push_back(static_cast<int>(at - levels.begin()));
    }
    return out;
  }

  std::vector<weights> columns(const texts& names) {
    check(names);
    std::vector<weights> out(count());
    int first = 0;
    const auto at = [&](int k) { return term.coordinates.empty() ? term.first + k : term.coordinates[static_cast<std::size_t>(k)]; };
    for (const std::string& name : names) {
      if (grid.kind(name) == column_kind::numeric) {
        const numbers v = column(name);
        for (std::size_t i = 0; i < v.size(); ++i) out[i][at(first)] += v[i];
        ++first;
        continue;
      }
      const lowered_factor& f = *std::ranges::find_if(low.factors, [&](const lowered_factor& one) {
        return one.equation == term.equation && one.term == term.term && one.column == name;
      });
      const int levels = static_cast<int>(f.levels.size());
      const bool treatment = f.coding == factor_coding::treatment, sum = f.coding == factor_coding::sum;
      const std::vector<int> place = places(name, f.levels);
      for (std::size_t i = 0; i < place.size(); ++i) {
        const int l = place[i] - treatment;  // the first level is the reference of a treatment coding, the last of a sum
        if (sum && l == levels - 1)
          for (int k = 0; k < l; ++k) out[i][at(first + k)] -= 1.0;
        else if (l >= 0)
          out[i][at(first + l)] += 1.0;
      }
      first += levels - (treatment || sum);
    }
    return out;
  }

  std::vector<weights> smooth(const lowered_smooth& s) {
    texts names;
    for (const lowered_margin& m : s.margins) names.push_back(m.column.empty() ? argument_column : m.column);
    const std::size_t margins = names.size();
    if (!s.by.empty()) names.push_back(s.by);
    check(names);
    std::vector<numbers> x;
    for (std::size_t m = 0; m < margins; ++m) x.push_back(column(names[m]));
    const engine::design_entries d = detail_lowering::smooth_rows_at(s, x);
    std::vector<int> curve(count(), 0);
    if (!s.levels.empty()) curve = places(s.by, s.levels);
    else if (!s.by.empty()) multiplier = column(s.by);
    std::vector<weights> out(count());
    const auto width = static_cast<std::size_t>(d.width);
    for (std::size_t e = 0; e < d.value.size(); ++e)
      if (const std::size_t i = e / width; d.coefficient[e] >= 0)
        out[i][s.first + curve[i] * s.columns + d.coefficient[e]] += multiplier[i] * d.value[e];
    return out;
  }

  std::vector<weights> rows() {
    const term_content& c = term.source->content;
    if (const auto* linear = std::get_if<linear_content>(&c)) return columns(linear->columns);
    if (const auto* penalized = std::get_if<penalized_content>(&c)) return columns(penalized->columns);
    return smooth(*std::ranges::find_if(
        low.smooths, [&](const lowered_smooth& s) { return s.equation == term.equation && s.term == term.term; }));
  }
};

// Why the standard error of a smooth, with the numbers on the criterion taken as known, would have no meaning; empty: it has
// one. With the constant known, it depends on which function of the basis was left out for it.
std::string curve_part_on_criterion(const fitted_model_data& f, const lowered_term& term) {
  const auto s = std::ranges::find_if(f.lowered.smooths, [&](const lowered_smooth& one) {
    return one.equation == term.equation && one.term == term.term;
  });
  if (s == f.lowered.smooths.end()) return {};
  const auto read_by_smooth = [&](const std::string& column) {
    return column == s->by || std::ranges::any_of(s->margins, [&](const lowered_margin& m) { return m.column == column; });
  };
  for (const lowered_term& other : f.lowered.terms) {
    if (other.equation != term.equation || other.grouping >= 0 || !other.source) continue;
    const auto* linear = std::get_if<linear_content>(&other.source->content);
    const bool constant = s->dropped_column >= 0 && std::holds_alternative<intercept_content>(other.source->content);
    if (!constant && !(linear && std::ranges::any_of(linear->columns, read_by_smooth))) continue;
    std::vector<int> coordinates = other.coordinates;
    if (coordinates.empty())
      for (int k = 0; k < other.count; ++k) coordinates.push_back(other.first + k);
    for (const int j : coordinates)
      if (f.roles[static_cast<std::size_t>(j)] == coordinate_role::on_criterion)
        return "the curve and the term " + quoted(other.term) + " share a part, and the coefficient of that term is on the criterion";
  }
  return {};
}

}  // namespace

namespace detail_fit {

const numbers& coefficient_errors(const fitted_model_data& f, covariance_kind kind) {
  return kind == covariance_kind::conditional ? f.conditional_errors : f.coefficients.numbers("standard_error");
}

bool has_criterion_uncertainty(const fitted_model_data& f) {
  return f.u.empty() || (!f.mode_derivative.empty() && !f.criterion_covariance.empty());
}

numbers standard_errors(const fitted_model_data& f, const std::vector<weights>& rows, covariance_kind kind) {
  numbers out(rows.size(), nan);
  if (f.certificate.state == certificate_state::not_converged) return out;
  const bool joint = kind == covariance_kind::with_criterion_uncertainty && !f.u.empty();
  if (joint && !has_criterion_uncertainty(f)) return out;
  std::set<int> read;
  for (const weights& w : rows)
    for (const auto& [j, v] : w)
      if (v != 0.0 && f.roles[static_cast<std::size_t>(j)]) read.insert(j);
  const numbers& error = f.conditional_errors;  // NaN: the coefficient has no variance of either kind

  std::map<int, numbers> covariance;  // a column of P for each integrated coefficient that the rows read
  const auto integrated = [&](int j) { return f.roles[static_cast<std::size_t>(j)] == coordinate_role::integrated; };
  try {
    std::optional<detail_fit::coefficient_curvature> curvature;
    for (const int j : read) {
      if (!integrated(j) || std::isnan(error[static_cast<std::size_t>(j)])) continue;
      if (!curvature) curvature.emplace(f);
      numbers one(f.x.size(), 0.0);
      one[static_cast<std::size_t>(j)] = 1.0;
      const numbers p = curvature->inverse_times(std::move(one));
      for (const int k : read) covariance[j].push_back(p[static_cast<std::size_t>(k)]);
    }
  } catch (const model_error&) {
    return out;  // no factor, or a sum of coefficients at its kink
  }

  const std::size_t outer = f.u.size();
  for (std::size_t i = 0; i < rows.size(); ++i) {
    double v = 0.0;
    bool exists = true, with_u = joint;
    for (const auto& [j, a] : rows[i]) {
      if (a == 0.0 || !f.roles[static_cast<std::size_t>(j)]) continue;
      exists = exists && !std::isnan(error[static_cast<std::size_t>(j)]);
      if (!exists) break;
      if (!integrated(j)) {
        with_u = true;
        continue;
      }
      for (std::size_t k = 0; const int other : read) {
        const auto b = rows[i].find(other);
        if (b != rows[i].end()) v += a * b->second * covariance[j][k];
        ++k;
      }
    }
    if (!exists || (with_u && f.mode_derivative.empty())) continue;
    if (with_u) {
      numbers slope(outer, 0.0);
      for (std::size_t a = 0; a < outer; ++a)
        for (const auto& [j, w] : rows[i]) slope[a] += w * f.mode_derivative[a * f.x.size() + static_cast<std::size_t>(j)];
      for (std::size_t a = 0; a < outer; ++a)
        for (std::size_t b = 0; b < outer; ++b) v += slope[a] * f.criterion_covariance[b * outer + a] * slope[b];
    }
    out[i] = std::sqrt(v);
  }
  return out;
}

}  // namespace detail_fit

namespace {

// The curve of a break-point term: of the subject that each row names if the grid has their column, otherwise of the average
// subject, whose effects are zero. Only the latter has standard errors: those of a subject would need the covariance of its
// effects with the shared coefficients.
result_table break_point_curve(const fitted_model_data& f, const lowered_break_point& b, const data_table& grid) {
  const lowered_model& low = f.lowered;
  const lowered_term named{.equation = b.equation, .term = b.term};
  term_rows_builder own{low, named, grid};
  const lowered_grouping& subjects = low.groupings.front();
  const bool of_subjects = grid.has_column(subjects.column);
  texts names{b.column};
  if (of_subjects) names.push_back(subjects.column);
  own.check(names);
  const numbers z = own.column(b.column);
  const std::size_t rows = z.size(), count = b.group_effect.size(), block = count / static_cast<std::size_t>(b.count);

  std::vector<std::vector<weights>> shared(count, std::vector<weights>(rows));  // by effect and row
  for (const lowered_term& t : low.terms) {
    if (t.grouping >= 0 || !t.source) continue;
    std::set<int> effects;
    for (const lowered_break_point_constant& c : b.constants)
      if (c.coordinate >= t.first && c.coordinate < t.first + t.count) effects.insert(c.effect);
    if (effects.empty()) continue;
    const std::vector<weights> read = std::holds_alternative<intercept_content>(t.source->content)
                                          ? std::vector<weights>(rows, weights{{t.first, 1.0}})
                                          : term_rows_builder{low, t, grid}.rows();
    for (const int e : effects)
      for (std::size_t i = 0; i < rows; ++i)
        for (const auto& [j, v] : read[i]) shared[static_cast<std::size_t>(e)][i][j] += v;
  }
  std::vector<int> subject;
  if (of_subjects) subject = own.places(subjects.column, subjects.levels);

  numbers estimate(rows, 0.0), effects(count);
  std::vector<weights> slope(rows);  // of the estimate in the shared coefficients
  for (std::size_t i = 0; i < rows; ++i) {
    for (std::size_t e = 0; e < count; ++e) {
      effects[e] = !of_subjects || b.group_effect[e] < 0
                       ? 0.0
                       : f.x[static_cast<std::size_t>(subjects.first_coordinate + subject[i] * subjects.width + b.group_effect[e])];
      for (const auto& [j, v] : shared[e][i]) effects[e] += v * f.x[static_cast<std::size_t>(j)];
    }
    for (std::size_t e = 0; e < count; e += block) {
      const detail_fit::break_point_value at = detail_fit::break_point_value_at(b.kind, &effects[e], z[i]);
      estimate[i] += at.value;
      const auto add = [&](std::size_t effect, double derivative) {
        for (const auto& [j, v] : shared[effect][i]) slope[i][j] += derivative * v;
      };
      add(e, at.in_change);
      if (block == 3) add(e + 1, at.in_jump);
      add(e + block - 1, at.in_position);
    }
  }
  numbers error = of_subjects ? numbers(rows, nan) : detail_fit::standard_errors(f, slope, covariance_kind::conditional);
  texts because(rows, of_subjects ? "the curve of one subject has no standard error in this version" : "");
  return result_table({{"estimate", std::move(estimate)},
                       {"standard_error", std::move(error)},
                       {"covariance", texts(rows, covariance_name(covariance_kind::conditional))},
                       {"no_error_because", std::move(because)}});
}

}  // namespace

result_table fitted_model::term_table(const std::string& equation, const std::string& term, const data_table& grid,
                                      std::optional<covariance_kind> asked) const {
  const fitted_model_data& f = *data_;
  if (asked == covariance_kind::with_criterion_uncertainty)
    refuse_break_points(f, "a standard error with the uncertainty of the numbers on the criterion",
                        "Ask for the covariance of kind `conditional`");
  const covariance_kind kind = asked.value_or(f.lowered.break_points.empty() ? covariance_kind::with_criterion_uncertainty
                                                                             : covariance_kind::conditional);
  for (const lowered_break_point& b : f.lowered.break_points)
    if (b.equation == equation && b.term == term) return break_point_curve(f, b, grid);
  const lowered_term& t = find_term(f.lowered, equation, term);
  term_rows_builder builder{f.lowered, t, grid};
  std::vector<weights> rows = builder.rows();
  // the curve beside the constant, or the coefficient of its multiplier, that coefficient_table() shows; the term of that
  // coefficient has what the curve gives up
  for (const centred_intercept& c : f.centred)
    for (std::size_t i = 0; i < rows.size(); ++i) {
      const auto at = rows[i].find(c.coordinate);
      const double number = at == rows[i].end() ? 0.0 : at->second;
      for (const auto& [j, mean] : c.means)
        if (j >= t.first && j < t.first + t.count) rows[i][j] -= mean * builder.multiplier[i];
        else if (number != 0.0) rows[i][j] += mean * number;
    }
  numbers estimate;
  for (const weights& w : rows) {
    double v = 0.0;
    for (const auto& [j, a] : w) v += a * f.x[static_cast<std::size_t>(j)];
    estimate.push_back(v);
  }
  numbers error = detail_fit::standard_errors(f, rows, kind);
  std::string why;
  if (kind == covariance_kind::conditional) why = curve_part_on_criterion(f, t);
  else if (!detail_fit::has_criterion_uncertainty(f)) why = "the fit lacks the uncertainty of the numbers on the criterion";
  if (!why.empty()) std::ranges::fill(error, nan);
  texts because(error.size(), why), used(error.size(), covariance_name(kind));
  return result_table({{"estimate", std::move(estimate)},
                       {"standard_error", std::move(error)},
                       {"covariance", std::move(used)},
                       {"no_error_because", std::move(because)}});
}

}  // namespace laplace::model
