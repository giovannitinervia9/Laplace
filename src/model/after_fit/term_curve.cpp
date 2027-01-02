// What one term adds to the value of its equation, on a grid of its explanatory variables.
#include "coefficient_curvature.hpp"

#include "../break_point_values.hpp"
#include "../fit_setup.hpp"
#include "../lower_smooth.hpp"
#include "../name_list.hpp"
#include "../new_rows.hpp"
#include "../shared_rules.hpp"
#include "../validate_checks.hpp"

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

// `in_sum`: the constant of the equation is a term too
const lowered_term& find_term(const lowered_model& low, const std::string& equation, const std::string& term, bool in_sum) {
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
        std::holds_alternative<smooth_of_content>(c) || (in_sum && std::holds_alternative<intercept_content>(c)))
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
      if (grid.kind(name) != column_kind::factor) {  // a matrix: a coefficient for each of its columns
        const auto width = static_cast<std::size_t>(grid.width(name));
        numbers v(count() * width);
        grid.read_matrix(name, v, matrix_order::row_major);
        for (std::size_t e = 0; e < v.size(); ++e) out[e / width][at(first + static_cast<int>(e % width))] += v[e];
        first += static_cast<int>(width);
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
    texts names = detail_lowering::columns_of(s, term.equation, term.term);
    for (std::string& name : names)
      if (name.empty()) name = argument_column;
    const std::size_t margins = names.size();
    if (!s.by.empty()) names.push_back(s.by);
    check(names);
    std::vector<numbers> x;
    for (std::size_t m = 0; m < margins; ++m) x.push_back(column(names[m]));
    std::vector<int> curve(count(), 0);
    if (!s.levels.empty()) curve = places(s.by, s.levels);
    else if (!s.by.empty()) multiplier = column(s.by);
    const engine::design_entries d = detail_lowering::smooth_rows_at(s, x, curve);
    std::vector<weights> out(count());
    const auto width = static_cast<std::size_t>(d.width);
    for (std::size_t e = 0; e < d.value.size(); ++e)
      if (const std::size_t i = e / width; d.coefficient[e] >= 0)
        out[i][s.first + curve[i] * s.columns + d.coefficient[e]] += multiplier[i] * d.value[e];
    return out;
  }

  std::vector<weights> rows() {
    const term_content& c = term.source->content;
    if (std::holds_alternative<intercept_content>(c)) return std::vector<weights>(count(), weights{{term.coordinates.empty() ? term.first : term.coordinates.front(), 1.0}});
    if (const auto* linear = std::get_if<linear_content>(&c)) return columns(linear->columns);
    if (const auto* penalized = std::get_if<penalized_content>(&c)) return columns(penalized->columns);
    return smooth(*detail_lowering::smooth_of(low, term.equation, term.term));
  }
};

// whether the means of the smooth are added to this coefficient
bool has_means_of(const centred_intercept& c, const lowered_term& smooth) {
  return std::ranges::any_of(c.means, [&](const auto& m) { return m.first >= smooth.first && m.first < smooth.first + smooth.count; });
}

// Whether a term and the smooth are added in one equation of the model, wherever that equation stands, directly or through named
// values. It says yes too for two values that feed one parameter, as those that enter one formula apart.
bool stands_beside(const fitted_model_data& f, const lowered_term& other, const lowered_term& smooth) {
  if (other.equation == smooth.equation) return true;
  const model_content& m = f.description.content();
  const bool of_value = m.values.contains(other.equation), smooth_of_value = m.values.contains(smooth.equation);
  if (other.grouping >= 0 || !(of_value || smooth_of_value)) return false;
  bool both = false;
  detail_validate::for_each_sum(m, [&](const term_sum& sum) {
    if (both) return;
    const std::vector<detail_shared::placed_term> terms = detail_shared::placed_terms(m, sum, {});
    const auto has = [&](const lowered_term& t, bool value) {
      return std::ranges::any_of(terms, [&](const detail_shared::placed_term& one) {
        return value ? one.equation == t.equation : one.equation.empty() && *one.term == *t.source;
      });
    };
    both = has(other, of_value) && has(smooth, smooth_of_value);
  });
  const int first = other.coordinates.empty() ? other.first : other.coordinates.front();
  if (both || !of_value || !smooth_of_value || first >= std::ssize(f.lowered.coordinates)) return both;
  const std::vector<int>& read = f.lowered.coordinates[static_cast<std::size_t>(smooth.first)].parameters;
  return std::ranges::any_of(f.lowered.coordinates[static_cast<std::size_t>(first)].parameters,
                             [&](int p) { return std::ranges::find(read, p) != read.end(); });
}

// Why the standard error of a smooth, with the numbers on the criterion taken as known, would have no meaning; empty: it has
// one. With the constant known, it depends on which function of the basis was left out for it. The terms of `added`, which the
// sum has too, take nothing away.
std::string curve_part_on_criterion(const fitted_model_data& f, const lowered_term& term, const texts& added) {
  const lowered_smooth* s = detail_lowering::smooth_of(f.lowered, term.equation, term.term);
  if (!s) return {};
  const texts read = detail_lowering::columns_of(*s, term.equation, term.term);
  const auto read_by_smooth = [&](const std::string& column) { return column == s->by || std::ranges::find(read, column) != read.end(); };
  for (const lowered_term& other : f.lowered.terms) {
    if (!other.source || other.grouping >= 0) continue;
    if (other.equation == term.equation && std::ranges::find(added, other.term) != added.end()) continue;
    const auto* linear = std::get_if<linear_content>(&other.source->content);
    const bool constant = (s->dropped_column >= 0 || s->margins.front().column.empty()) &&
                          std::holds_alternative<intercept_content>(other.source->content);
    if (!constant && !(linear && std::ranges::any_of(linear->columns, read_by_smooth))) continue;
    if (!stands_beside(f, other, term)) continue;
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

const char* const no_effect_covariance =
    "the effects of the subject on its break-points have no covariance matrix with an inverse, or the fit was saved by a "
    "version that did not keep it";

const numbers& coefficient_errors(const fitted_model_data& f, covariance_kind kind) {
  return kind == covariance_kind::conditional ? f.conditional_errors : f.coefficients.numbers("standard_error");
}

bool has_criterion_uncertainty(const fitted_model_data& f) {
  return f.u.empty() || (!f.mode_derivative.empty() && !f.criterion_covariance.empty());
}

bool goes_to_infinity(const fitted_model_data& f, std::size_t j) {
  const std::string& state = f.coefficients.text("state")[j];
  return state == "to_plus_infinity" || state == "to_minus_infinity";
}

// Coefficients that go to infinity together can have a finite sum, as the constant and the effect of a level when the first
// level has only zeros: their large variances cancel. The part left was at most 1.1e-7 in finite sums, and 1 in the others
// (docs/numerics.md). Below 1e-13 it has no correct digits.
constexpr double largest_part_of_finite_sum = 1e-4, smallest_part_with_digits = 1e-13;

namespace {

// The variances of sums of coordinates, a row of weights each, and the covariances of two sums. A place above those of the
// coordinates is a number on the criterion, u[place - x.size()]: a coefficient of an equation of a hyperparameter.
class variances_of_sums {
 public:
  struct sum_variance {
    double value = nan;  // NaN: the sum has none
    bool integrated = false, with_u = false;  // it reads P; it reads J W J'
  };

  variances_of_sums(const fitted_model_data& f, covariance_kind kind)
      : f_(f), joint_(kind == covariance_kind::with_criterion_uncertainty && !f.u.empty()),
        exists_(f.certificate.state != certificate_state::not_converged && (!joint_ || has_criterion_uncertainty(f))) {}

  sum_variance of(const weights& row) {
    if (!exists_) return {};
    const numbers& error = f_.conditional_errors;  // NaN: the coefficient has no variance of either kind
    std::vector<std::pair<int, double>> infinite;
    bool exists = true;
    sum_variance out{.with_u = joint_};
    const std::size_t N = f_.x.size();
    numbers in_u;  // the part in the numbers on the criterion themselves
    for (const auto& [j, a] : row) {
      if (static_cast<std::size_t>(j) >= N) {
        if (in_u.empty()) in_u.resize(f_.u.size(), 0.0);
        const std::size_t r = static_cast<std::size_t>(j) - N;
        in_u[r] = a;
        // left at the end of its domain, and not on the way of a sum that can be finite
        if (a != 0.0 && f_.criterion_covariance[r * (f_.u.size() + 1)] == 0.0 && !reaches_end(f_.equation_ends, r)) exists = false;
        continue;
      }
      const auto& role = f_.roles[static_cast<std::size_t>(j)];
      const bool in_u = std::ranges::binary_search(f_.on_criterion, j);
      if (in_u) out.with_u = true;  // where its weight is zero too: one kind for all the rows
      if (a == 0.0 || !role) continue;
      if (goes_to_infinity(f_, static_cast<std::size_t>(j))) infinite.emplace_back(j, a);
      else exists = exists && !std::isnan(error[static_cast<std::size_t>(j)]);
      if (!in_u) out.integrated = true;
    }
    if (reaches_end(f_.equation_ends, in_u)) exists = false;
    if (!exists || (out.with_u && f_.mode_derivative.empty())) return out;
    if (out.integrated && !curvature_ && !no_curvature_) try {
        curvature_.emplace(f_);
      } catch (const model_error&) {  // no factor, or a sum of coefficients at its kink
        no_curvature_ = true;
      }
    if (out.integrated && no_curvature_) return out;
    const double v = quadratic_form(row, out.integrated, out.with_u);
    if (!infinite.empty()) {
      double apart = 0.0;
      for (const auto& [j, a] : infinite) {
        const auto [own, first] = variance_of_infinite_.try_emplace(j);
        if (first) own->second = quadratic_form({{j, 1.0}}, !std::ranges::binary_search(f_.on_criterion, j), out.with_u);
        if (!(own->second > 0.0)) exists = false;  // left out of the covariance
        apart += a * a * own->second;
      }
      if (!exists || !(v < largest_part_of_finite_sum * apart) || !(v > smallest_part_with_digits * apart)) return out;
    }
    out.value = std::max(v, 0.0);  // below zero by rounding only
    return out;
  }

  // P w, zero in the places of the numbers on the criterion
  numbers inverse_times(const weights& row) const {
    const std::size_t N = f_.x.size();
    numbers w(N, 0.0);
    for (const auto& [j, a] : row)
      if (static_cast<std::size_t>(j) < N) w[static_cast<std::size_t>(j)] = a;
    w = curvature_->inverse_times(std::move(w));
    w.resize(N + f_.u.size(), 0.0);
    return w;
  }

  // J' w, plus the weights of the numbers on the criterion
  numbers slope(const weights& row) const {
    const std::size_t N = f_.x.size();
    numbers out(f_.u.size(), 0.0);
    for (const auto& [place, w] : row) {
      const auto j = static_cast<std::size_t>(place);
      if (j >= N) out[j - N] += w;
      else
        for (std::size_t a = 0; a < out.size(); ++a) out[a] += w * f_.mode_derivative[a * N + j];
    }
    return out;
  }

  double form_of_u(const numbers& v, const numbers& z) const {  // v' W z
    double sum = 0.0;
    for (std::size_t a = 0; a < v.size(); ++a)
      for (std::size_t b = 0; b < z.size(); ++b) sum += v[a] * f_.criterion_covariance[b * z.size() + a] * z[b];
    return sum;
  }

 private:
  double quadratic_form(const weights& row, bool integrated, bool with_u) {
    double v = integrated ? curvature_->quadratic_form(row) : 0.0;
    if (!with_u) return v;
    const numbers s = slope(row);
    return v + form_of_u(s, s);
  }

  const fitted_model_data& f_;
  bool joint_, exists_, no_curvature_ = false;
  std::optional<coefficient_curvature> curvature_;
  std::map<int, double> variance_of_infinite_;
};

}  // namespace

numbers standard_errors(const fitted_model_data& f, const std::vector<weights>& rows, covariance_kind kind) {
  variances_of_sums variances(f, kind);
  numbers out;
  for (const weights& row : rows) out.push_back(std::sqrt(variances.of(row).value));
  return out;
}

void covariance_of_sums(const fitted_model_data& f, const std::vector<weights>& rows, covariance_kind kind, numbers& out) {
  variances_of_sums variances(f, kind);
  const std::size_t n = rows.size();
  std::vector<variances_of_sums::sum_variance> own;
  for (const weights& row : rows) own.push_back(variances.of(row));
  std::vector<numbers> slopes(n);
  for (std::size_t a = 0; a < n; ++a) {
    if (std::isnan(own[a].value)) continue;
    out[a * n + a] = own[a].value;
    if (own[a].with_u) slopes[a] = variances.slope(rows[a]);
    const numbers p = own[a].integrated ? variances.inverse_times(rows[a]) : numbers{};
    for (std::size_t b = 0; b < a; ++b) {
      if (std::isnan(own[b].value)) continue;
      double c = 0.0;
      if (own[a].integrated)
        for (const auto& [j, w] : rows[b]) c += w * p[static_cast<std::size_t>(j)];
      if (own[a].with_u && own[b].with_u) c += variances.form_of_u(slopes[a], slopes[b]);
      out[a * n + b] = out[b * n + a] = c;
    }
  }
}

covariance_kind error_kind(const fitted_model_data& f, std::optional<covariance_kind> asked) {
  if (asked == covariance_kind::with_criterion_uncertainty)
    refuse_break_points(f, "a standard error with the uncertainty of the numbers on the criterion",
                        "Ask for the covariance of kind `conditional`");
  return asked.value_or(f.plan.route == fit_route::break_points ? covariance_kind::conditional
                                                                : covariance_kind::with_criterion_uncertainty);
}

}  // namespace detail_fit

namespace {

// What some terms add to an equation on each row of a grid, and its derivatives in the coefficients.
struct term_values {
  numbers estimate;
  std::vector<weights> rows;
  std::string no_error_because;  // of all the rows
};

// A break-point term. With places common to all the rows it is the shared part of the changes: the coordinate of the place
// of a slope is a step from it, and that of a jump is taken as known. Otherwise it is the curve of the subject that each row
// names if the grid has their column, or of the average subject, whose effects are zero; the curve of a subject reads its
// deviations too.
term_values break_point_values(const fitted_model_data& f, const lowered_break_point& b, const data_table& grid,
                               const numbers* x = nullptr, const std::vector<int>* side = nullptr) {
  const numbers& coords = x ? *x : f.x;
  const lowered_model& low = f.lowered;
  const lowered_term named{.equation = b.equation, .term = b.term};
  term_rows_builder own{low, named, grid};
  const lowered_grouping subjects = b.common ? lowered_grouping{} : low.groupings.front();
  const bool of_subjects = !b.common && grid.has_column(subjects.column);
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
    const std::vector<weights> read = term_rows_builder{low, t, grid}.rows();
    for (const int e : effects)
      for (std::size_t i = 0; i < rows; ++i)
        for (const auto& [j, v] : read[i]) shared[static_cast<std::size_t>(e)][i][j] += v;
  }
  std::vector<int> subject;
  if (of_subjects) subject = own.places(subjects.column, subjects.levels);

  numbers estimate(rows, 0.0), effects(count);
  std::vector<weights> slope(rows);  // of the estimate in the shared coefficients and the subject's deviations
  for (std::size_t i = 0; i < rows; ++i) {
    const auto coordinate = [&](std::size_t effect) {
      return subjects.first_coordinate + subject[i] * subjects.width + b.group_effect[effect];
    };
    for (std::size_t e = 0; e < count; ++e) {
      effects[e] = b.common && (e + 1) % block == 0 ? b.places[e / block]
                   : !of_subjects || b.group_effect[e] < 0 ? 0.0
                                                           : coords[static_cast<std::size_t>(coordinate(e))];
      for (const auto& [j, v] : shared[e][i]) effects[e] += v * coords[static_cast<std::size_t>(j)];
    }
    for (std::size_t e = 0; e < count; e += block) {
      const int s = side ? (*side)[e / block] : 0;
      detail_fit::break_point_value at;
      if (s == 0) {
        at = detail_fit::break_point_value_at(b.kind, &effects[e], z[i]);
      } else if (s > 0) {
        if (b.kind == break_point_change::jump) {
          at = {effects[e], 1.0, 0.0, 0.0};
        } else if (b.kind == break_point_change::slope_and_jump) {
          const double beyond = z[i] - effects[e + 2];
          at = {effects[e + 1] + effects[e] * beyond, beyond, 1.0, 0.0};
        } else {
          const double beyond = z[i] - effects[e + 1];
          at = {effects[e] * beyond, beyond, 0.0, -effects[e]};
        }
      }
      estimate[i] += at.value;
      const auto add = [&](std::size_t effect, double derivative) {
        for (const auto& [j, v] : shared[effect][i]) slope[i][j] += derivative * v;
        if (of_subjects && b.group_effect[effect] >= 0) slope[i][coordinate(effect)] += derivative;
      };
      add(e, at.in_change);
      if (block == 3) add(e + 1, at.in_jump);
      add(e + block - 1, at.in_position);
    }
  }
  return {std::move(estimate), std::move(slope), {}};
}

term_values coefficient_term_values(const fitted_model_data& f, const lowered_term& t, const data_table& grid,
                                    covariance_kind kind, const texts& added, const numbers* x = nullptr) {
  term_rows_builder builder{f.lowered, t, grid};
  term_values out{{}, builder.rows(), {}};
  // the curve beside the constant, or the coefficient of its multiplier, that coefficient_table() shows; the term of that
  // coefficient has what the curve gives up
  const auto beside = detail_lowering::smooth_of(f.lowered, t.equation, t.term)
                          ? std::ranges::find_if(f.centred, [&](const centred_intercept& c) { return has_means_of(c, t); })
                          : f.centred.end();
  for (std::size_t i = 0; i < out.rows.size(); ++i) {
    if (beside != f.centred.end())  // every constant beside the curve has the same means
      for (const auto& [j, mean] : beside->means)
        if (j >= t.first && j < t.first + t.count) out.rows[i][j] -= mean * builder.multiplier[i];
    for (const centred_intercept& c : f.centred)
      if (const auto at = out.rows[i].find(c.coordinate); at != out.rows[i].end()) {
        const double number = at->second;
        for (const auto& [j, mean] : c.means) out.rows[i][j] += mean * number;
      }
  }
  const numbers& coords = x ? *x : f.x;
  for (const weights& w : out.rows) {
    double v = 0.0;
    for (const auto& [j, a] : w) v += a * coords[static_cast<std::size_t>(j)];
    out.estimate.push_back(v);
  }
  if (kind == covariance_kind::conditional) out.no_error_because = curve_part_on_criterion(f, t, added);
  return out;
}

using term_place = std::pair<std::string, std::string>;  // the equation and the term

}  // namespace

detail_fit::sum_weights detail_fit::weights_of_terms(const fitted_model_data& fit, const std::string& equation,
                                                     const std::vector<std::string>& terms, const data_table& grid,
                                                     const std::vector<double>* places, const std::vector<double>* x,
                                                     const std::vector<int>* side) {
  sum_weights sum;
  for (std::size_t k = 0; k < terms.size(); ++k) {
    const std::string& term = terms[k];
    const auto b = std::ranges::find_if(fit.lowered.break_points, [&](const lowered_break_point& one) {
      return one.equation == equation && one.term == term;
    });
    term_values one;
    if (b != fit.lowered.break_points.end()) {
      if (b->common && places) {
        lowered_break_point moved = *b;
        moved.places = *places;
        one = break_point_values(fit, moved, grid, x, side);
      } else {
        one = break_point_values(fit, *b, grid, x, side);
      }
    } else {
      one = coefficient_term_values(fit, find_term(fit.lowered, equation, term, terms.size() > 1), grid,
                                    covariance_kind::with_criterion_uncertainty, terms, x);
    }
    if (k == 0) {
      sum.estimate = std::move(one.estimate);
      sum.rows = std::move(one.rows);
      continue;
    }
    for (std::size_t i = 0; i < one.rows.size(); ++i) {
      sum.estimate[i] += one.estimate[i];
      for (const auto& [j, v] : one.rows[i]) sum.rows[i][j] += v;
    }
  }
  return sum;
}

result_table detail_fit::sum_of_terms(const fitted_model_data& f, const std::vector<term_place>& terms, const data_table& grid,
                                      std::optional<covariance_kind> asked, bool whole_equation) {
  const covariance_kind kind = detail_fit::error_kind(f, asked);
  texts names;
  for (const term_place& t : terms) names.push_back(t.second);
  term_values sum;
  for (std::size_t k = 0; k < terms.size(); ++k) {
    const auto& [equation, term] = terms[k];
    const auto b = std::ranges::find_if(f.lowered.break_points, [&](const lowered_break_point& one) {
      return one.equation == equation && one.term == term;
    });
    term_values one = b != f.lowered.break_points.end()
                          ? break_point_values(f, *b, grid)
                          : coefficient_term_values(f, find_term(f.lowered, equation, term, whole_equation || terms.size() > 1), grid, kind, names);
    if (whole_equation) one.no_error_because.clear();
    if (k == 0) {
      sum = std::move(one);
      continue;
    }
    for (std::size_t i = 0; i < one.rows.size(); ++i) {
      sum.estimate[i] += one.estimate[i];
      for (const auto& [j, v] : one.rows[i]) sum.rows[i][j] += v;
    }
    if (sum.no_error_because.empty()) sum.no_error_because = std::move(one.no_error_because);
  }
  numbers error = detail_fit::standard_errors(f, sum.rows, kind);
  if (kind == covariance_kind::with_criterion_uncertainty && !detail_fit::has_criterion_uncertainty(f))
    sum.no_error_because = "the fit lacks the uncertainty of the numbers on the criterion";
  if (!sum.no_error_because.empty()) std::ranges::fill(error, nan);
  texts because(error.size(), sum.no_error_because), used(error.size(), covariance_name(kind));
  if (f.plan.route == fit_route::break_points) {
    const char* const missing = f.certificate.state == certificate_state::not_converged ? "the fit has not converged"
                                                                                        : detail_fit::no_effect_covariance;
    for (std::size_t i = 0; i < error.size(); ++i)
      if (because[i].empty() && std::isnan(error[i]) && !std::isnan(sum.estimate[i])) because[i] = missing;
  }
  return result_table({{"estimate", std::move(sum.estimate)},
                       {"standard_error", std::move(error)},
                       {"covariance", std::move(used)},
                       {"no_error_because", std::move(because)}});
}

result_table fitted_model::term_sum_table(const std::string& equation, const std::vector<std::string>& terms,
                                          const data_table& grid, std::optional<covariance_kind> asked) const {
  detail_fit::error_kind(*data_, asked);
  if (terms.empty())
    throw model_error(model_error_code::missing_statement, {.parameter = equation}, "the sum has no terms", "Name at least one term");
  std::vector<term_place> places;
  for (const std::string& term : terms) {
    if (std::ranges::find(places, term_place{equation, term}) != places.end())
      throw model_error(model_error_code::duplicate_name, {.parameter = equation, .term = term},
                        "the term " + quoted(term) + " is in the sum twice", "Name each term once");
    places.emplace_back(equation, term);
  }
  return detail_fit::sum_of_terms(*data_, places, grid, asked, false);
}

result_table fitted_model::term_table(const std::string& equation, const std::string& term, const data_table& grid,
                                      std::optional<covariance_kind> asked) const {
  return term_sum_table(equation, {term}, grid, asked);
}

}  // namespace laplace::model
