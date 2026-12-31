// The covariance of the coefficients given the numbers on the criterion, and that of these numbers.
#include "coefficient_curvature.hpp"

#include "../fit_setup.hpp"
#include "../lower_plain.hpp"
#include "../name_list.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <new>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>

namespace laplace::model {

namespace {

using detail_fit::nan;
using detail_fit::numbers;
using detail_names::quoted;
using texts = std::vector<std::string>;

[[noreturn]] void refuse(const std::string& sentence, const std::string& remedy = {}) {
  throw model_error(model_error_code::not_applicable, {}, sentence, remedy);
}

const char* const known_hyperparameters =
    "the covariance of kind `conditional` takes the hyperparameters as known, and with them the coefficients of their equations";
const char* const other_kind = "Ask for the covariance of kind `with_criterion_uncertainty`";

void check_converged(const fitted_model_data& f) {
  if (f.certificate.state == certificate_state::not_converged)
    refuse("the fit has not converged, so its estimates have no covariance", "The certificate of the fit says where it ended");
}

numbers square(std::size_t n) {
  try {
    return numbers(n * n, nan);
  } catch (const std::bad_alloc&) {
    throw model_error(model_error_code::capacity_exceeded,
                      {.capacity = exceeded_capacity("memory_bytes",
                                                     8.0 * static_cast<double>(n) * static_cast<double>(n), nan)},
                      "the covariance of " + std::to_string(n) + " coefficients takes " + std::to_string(8 * n * n) +
                          " bytes, more than there are",
                      "Name the terms that you want");
  }
}

}  // namespace

namespace detail_fit {

coefficient_curvature::coefficient_curvature(const fitted_model_data& f) : left_out_(f.x.size(), 0) {
  if (static_cast<std::ptrdiff_t>(f.certificate.coefficients_at_kink.size()) != std::ranges::count(f.at_kink, 1))
    refuse("a sum of coefficients is at the kink of its penalty: their covariance is not computed in this version");
  const int n = static_cast<int>(f.x.size());
  for (std::size_t j = 0; j < left_out_.size(); ++j)
    left_out_[j] = f.roles[j] != coordinate_role::integrated || f.at_kink[j] || f.closed[j];
  engine::symmetric_entries diagonal{.n = n, .row = {}, .column = {}, .value = {}};  // every column starts with its own
  for (int j = 0; j < n; ++j) diagonal.row.push_back(j), diagonal.column.push_back(j), diagonal.value.push_back(0.0);
  using engine::detail_inner_curvature::sum;
  engine::symmetric_entries a = sum(sum(diagonal, f.information), f.penalty_curvature);
  if (f.plan.route == fit_route::break_points)
    for (std::size_t q = 0; q < a.value.size(); ++q)
      if (a.row[q] == a.column[q] && a.value[q] == 0.0) left_out_[static_cast<std::size_t>(a.row[q])] = 1;
  std::vector<int> start(static_cast<std::size_t>(n) + 1, 0);
  for (std::size_t q = 0; q < a.value.size(); ++q) {
    const auto r = static_cast<std::size_t>(a.row[q]), c = static_cast<std::size_t>(a.column[q]);
    ++start[c + 1];
    if (left_out_[r] || left_out_[c]) a.value[q] = r == c ? 1.0 : 0.0;
  }
  for (std::size_t c = 0; c + 1 < start.size(); ++c) start[c + 1] += start[c];
  if (factor_.factorize(n, start.data(), a.row.data(), a.value.data()) != sparse::sparse_ldlt_outcome::positive_definite)
    refuse("the curvature in the coefficients is not positive definite at the estimate, so they have no covariance");
}

std::vector<double> coefficient_curvature::inverse_times(std::vector<double> w) const {
  const auto clear = [&] {
    for (std::size_t j = 0; j < w.size(); ++j)
      if (left_out_[j]) w[j] = 0.0;
  };
  clear();
  factor_.solve(w.data());
  clear();
  return w;
}

double coefficient_curvature::quadratic_form(const std::map<int, double>& w) {
  if (!has_selected_inverse_) has_selected_inverse_ = factor_.compute_selected_inverse();
  std::vector<std::pair<int, double>> read;
  for (const auto& [j, v] : w)
    if (v != 0.0 && static_cast<std::size_t>(j) < left_out_.size() && !left_out_[static_cast<std::size_t>(j)]) read.emplace_back(j, v);
  try {
    double sum = 0.0;
    for (std::size_t a = 0; a < read.size(); ++a)
      for (std::size_t b = 0; b <= a; ++b)
        sum += (a == b ? 1.0 : 2.0) * read[a].second * read[b].second *
               factor_.selected_inverse_entry(read[a].first, read[b].first);
    return sum;
  } catch (const std::out_of_range&) {  // two coefficients that no row of the fit reads together
    numbers p(left_out_.size(), 0.0);
    for (const auto& [j, v] : read) p[static_cast<std::size_t>(j)] = v;
    p = inverse_times(std::move(p));
    double sum = 0.0;
    for (const auto& [j, v] : read) sum += v * p[static_cast<std::size_t>(j)];
    return sum;
  }
}

std::vector<std::pair<std::size_t, double>> shown_weights(const fitted_model_data& f, std::size_t j) {
  const int c = static_cast<int>(j);
  if (detail_lowering::is_log_of_effect(f.description.content(), f.lowered, c)) return {{j, std::exp(f.x[j])}};
  std::vector<std::pair<std::size_t, double>> w{{j, f.lowered.coordinates[j].negated ? -1.0 : 1.0}};
  for (const centred_intercept& c : f.centred)
    if (static_cast<std::size_t>(c.coordinate) == j)
      for (const auto& [i, mean] : c.means) w.emplace_back(static_cast<std::size_t>(i), mean);
  return w;
}

}  // namespace detail_fit

named_covariance fitted_model::covariance(covariance_kind kind, const std::vector<std::string>& terms, bool hyper_equations) const {
  const fitted_model_data& f = *data_;
  refuse_break_points(f, "the covariance of the integrated coefficients",
                      "The covariance of the numbers on the criterion has that of the shared coefficients and of the "
                      "hyperparameters");
  check_converged(f);
  if (hyper_equations && kind == covariance_kind::conditional) refuse(known_hyperparameters, other_kind);
  const bool with_u = kind == covariance_kind::with_criterion_uncertainty && !f.u.empty();
  if (with_u && (f.mode_derivative.empty() || f.criterion_covariance.empty()))
    refuse("the fit lacks the mode derivative or the covariance of the numbers on the criterion",
           "Ask for the covariance of kind `conditional`");
  const texts& term = f.coefficients.text("term");
  for (const std::string& t : terms)
    if (std::ranges::find(term, t) == term.end()) {
      const std::set<std::string> known(term.begin(), term.end());
      throw model_error(model_error_code::unknown_name, {.term = t},
                        "there is no term " + quoted(t) + " with coefficients; the terms are " +
                            detail_names::listed_names({known.begin(), known.end()}, t));
    }
  std::vector<std::size_t> asked;
  texts equations, names, labels, hypers, of_terms;
  numbers error;  // with the numbers on the criterion taken as known: NaN for a coefficient without a variance
  for (std::size_t j = 0; j < f.x.size(); ++j) {
    const lowered_coordinate& c = f.lowered.coordinates[j];
    // the derivative of the mode has a unit row for a coordinate on the criterion
    if (f.roles[j] != coordinate_role::integrated && !(with_u && f.roles[j] == coordinate_role::on_criterion)) continue;
    if (!terms.empty() && std::ranges::find(terms, c.term) == terms.end()) continue;
    asked.push_back(j), error.push_back(f.conditional_errors[j]);
    equations.push_back(c.equation), names.push_back(c.term), labels.push_back(c.label);
    hypers.emplace_back(), of_terms.emplace_back();
  }
  for (std::size_t r = 0; hyper_equations && r < f.penalties.coordinates.size(); ++r) {
    const penalty_coordinate& c = f.penalties.coordinates[r];
    const penalized_block& b = f.penalties.blocks[static_cast<std::size_t>(c.block)];
    if (!c.coefficient || (!terms.empty() && std::ranges::find(terms, b.term) == terms.end())) continue;
    const auto k = static_cast<std::size_t>(c.hyperparameter);
    const equation_column& col = *std::ranges::find(b.sources[k].equation, static_cast<int>(r), &equation_column::coordinate);
    asked.push_back(f.x.size() + r);
    error.push_back(f.criterion_covariance[r * (f.u.size() + 1)] != 0.0 && !detail_fit::reaches_end(f.equation_ends, r) ? 0.0 : nan);
    equations.push_back(b.equation), names.push_back(b.term), labels.push_back(col.label);
    hypers.push_back(detail_fit::hyperparameter_label(b, k)), of_terms.push_back(col.term);
  }
  if (asked.empty())
    refuse(with_u ? "the coefficients asked for are held, so they have no covariance"
                  : "none of the coefficients asked for is integrated: they are held or on the criterion",
           with_u ? "" : "The covariance of kind `with_criterion_uncertainty` has those on the criterion too");

  const std::size_t n = asked.size();
  named_covariance out{hyper_equations ? result_table({{"equation", equations}, {"term", names}, {"label", labels},
                                                       {"name", hypers}, {"of_term", of_terms}})
                                       : result_table({{"equation", equations}, {"term", names}, {"label", labels}}),
                       square(n)};
  const auto exists = [&](std::size_t a) { return !std::isnan(error[a]); };
  if (std::ranges::all_of(error, [](double e) { return std::isnan(e); })) return out;
  const detail_fit::coefficient_curvature curvature(f);
  // empty for a coefficient of an equation, which is a number on the criterion itself
  std::vector<std::vector<std::pair<std::size_t, double>>> weights(n);
  for (std::size_t a = 0; a < n; ++a)
    if (exists(a) && asked[a] < f.x.size()) weights[a] = detail_fit::shown_weights(f, asked[a]);
  std::vector<numbers> slopes, w_slopes;
  if (with_u) {
    const std::size_t N = f.x.size(), A = f.u.size();
    slopes.resize(n), w_slopes.resize(n);
    for (std::size_t a = 0; a < n; ++a) {
      if (!exists(a)) continue;
      slopes[a].assign(A, 0.0);
      if (asked[a] >= N) slopes[a][asked[a] - N] = 1.0;
      for (std::size_t r = 0; r < A; ++r)
        for (const auto& [j, v] : weights[a]) slopes[a][r] += v * f.mode_derivative[r * N + j];
      w_slopes[a].assign(A, 0.0);
      for (std::size_t r = 0; r < A; ++r)
        for (std::size_t c = 0; c < A; ++c) w_slopes[a][r] += f.criterion_covariance[c * A + r] * slopes[a][c];
    }
  }
  for (std::size_t a = 0; a < n; ++a) {
    if (!exists(a)) continue;
    numbers w(f.x.size(), 0.0);
    for (const auto& [j, v] : weights[a]) w[j] += v;
    const numbers p = curvature.inverse_times(std::move(w));
    for (std::size_t b = 0; b <= a; ++b) {
      if (!exists(b)) continue;
      double c = 0.0;
      for (const auto& [j, v] : weights[b]) c += v * p[j];
      if (with_u)
        for (std::size_t r = 0; r < f.u.size(); ++r) c += slopes[b][r] * w_slopes[a][r];
      out.values[a * n + b] = out.values[b * n + a] = c;
    }
  }
  return out;
}

combination_estimates fitted_model::linear_combinations(const std::vector<std::vector<weighted_coefficient>>& combinations,
                                                        std::optional<covariance_kind> asked) const {
  const fitted_model_data& f = *data_;
  const covariance_kind kind = detail_fit::error_kind(f, asked);
  // the place of the coefficient of an equation of a hyperparameter, and its value
  const auto find_of_hyper = [&](const weighted_coefficient& w) {
    if (kind == covariance_kind::conditional) refuse(known_hyperparameters, other_kind);
    texts known;
    for (const penalized_block& b : f.penalties.blocks)
      for (std::size_t k = 0; k < b.sources.size(); ++k)
        for (const equation_column& c : b.sources[k].equation) {
          if (c.label.empty() || b.equation != w.equation || b.term != w.term) continue;
          const std::string name = detail_fit::hyperparameter_label(b, k);
          if (name == w.name && c.term == w.of_term && c.label == w.label)
            return std::pair(c.coordinate, c.coordinate < 0 ? c.value : f.u[static_cast<std::size_t>(c.coordinate)]);
          known.push_back(name + ", " + c.term + ", " + c.label);
        }
    const std::string asked_for = w.name + ", " + w.of_term + ", " + w.label;
    const std::string owner = detail_fit::owner_text(w.equation, w.term);
    throw model_error(model_error_code::unknown_name, {.parameter = w.equation, .term = w.term},
                      known.empty() ? "no hyperparameter of " + owner + " has an equation"
                                    : "no equation of a hyperparameter of " + owner + " has the coefficient " + quoted(asked_for) +
                                          "; they have " + detail_names::listed_names(known, asked_for));
  };
  const auto find = [&](const weighted_coefficient& w) {
    texts labels;
    for (std::size_t j = 0; j < f.x.size(); ++j) {
      const lowered_coordinate& c = f.lowered.coordinates[j];
      if (c.equation != w.equation || c.term != w.term) continue;
      if (c.label == w.name) return j;
      labels.push_back(c.label);
    }
    throw model_error(model_error_code::unknown_name, {.parameter = w.equation, .term = w.term},
                      "the fit has no coefficient " + quoted(w.name) + " in " + detail_fit::owner_text(w.equation, w.term) +
                          "; it has " + detail_names::listed_names(labels, w.name));
  };
  const numbers& shown = f.coefficients.numbers("estimate");
  numbers estimate;
  std::vector<std::map<int, double>> rows;
  for (const std::vector<weighted_coefficient>& combination : combinations) {
    double sum = 0.0;
    std::map<int, double> row;
    for (const weighted_coefficient& w : combination) {
      const bool of_hyper = !w.of_term.empty() || !w.label.empty();
      const auto [r, value] = of_hyper ? find_of_hyper(w) : std::pair(-1, 0.0);
      const std::size_t j = of_hyper ? 0 : find(w);
      if (!std::isfinite(w.weight))
        throw model_error(model_error_code::invalid_number, {.parameter = w.equation, .term = w.term},
                          "the weight of the coefficient " + quoted(w.name) + " is not a finite number");
      if (w.weight == 0.0) continue;
      if (of_hyper) {
        sum += w.weight * value;
        if (r >= 0) row[static_cast<int>(f.x.size()) + r] += w.weight;  // a held one has variance zero
        continue;
      }
      sum += w.weight * shown[j];
      for (const auto& [i, v] : detail_fit::shown_weights(f, j)) row[static_cast<int>(i)] += w.weight * v;
    }
    estimate.push_back(sum), rows.push_back(std::move(row));
  }
  const texts kinds(estimate.size(), covariance_name(kind));
  combination_estimates out{result_table({{"estimate", std::move(estimate)}, {"covariance", kinds}}), square(rows.size())};
  detail_fit::covariance_of_sums(f, rows, kind, out.covariance);
  return out;
}

named_covariance fitted_model::criterion_covariance() const {
  const fitted_model_data& f = *data_;
  check_converged(f);
  if (f.u.empty()) refuse("the fit has nothing on the criterion", "Ask for the covariance of the coefficients");
  if (f.criterion_covariance.empty())
    refuse("the second derivative of the criterion has no inverse at the estimate", "The certificate of the fit says why");
  texts equation, term, name, of_term, label;
  for (std::size_t a = 0; a < f.penalties.coordinates.size(); ++a) {
    const penalty_coordinate& c = f.penalties.coordinates[a];
    const penalized_block& b = f.penalties.blocks[static_cast<std::size_t>(c.block)];
    equation.push_back(b.equation), term.push_back(b.term);
    name.push_back(detail_fit::outer_label(f.penalties, a));
    if (c.coefficient) {
      const auto& eq = b.sources[static_cast<std::size_t>(c.hyperparameter)].equation;
      const auto col = std::ranges::find(eq, static_cast<int>(a), &equation_column::coordinate);
      of_term.push_back(col->term), label.push_back(col->label);
    } else {
      of_term.emplace_back(), label.emplace_back();
    }
  }
  for (const int j : f.on_criterion) {
    const lowered_coordinate& c = f.lowered.coordinates[static_cast<std::size_t>(j)];
    equation.push_back(c.equation), term.push_back(c.term), name.push_back(c.label);
    of_term.emplace_back(), label.emplace_back();
  }
  const std::size_t n = f.u.size(), N = f.x.size(), first = n - f.on_criterion.size();
  // A coefficient as coefficient_table() shows it: a constant beside smooths is a sum of coordinates, w'x, that moves with
  // u by J'w and has the variance w'Pw with u known.
  std::vector<char> exists(n, 1);
  std::vector<numbers> in_u(n, numbers(n, 0.0));
  std::vector<std::pair<std::size_t, numbers>> sums;  // the place of such a constant, and w
  for (std::size_t a = 0; a < n; ++a) {
    exists[a] = f.criterion_covariance[a * (n + 1)] != 0.0 && !detail_fit::reaches_end(f.equation_ends, a);
    in_u[a][a] = 1.0;
  }
  for (std::size_t k = 0; k < f.on_criterion.size(); ++k) {
    const std::size_t a = first + k;
    if (detail_fit::goes_to_infinity(f, static_cast<std::size_t>(f.on_criterion[k]))) exists[a] = 0;
    const auto shown = detail_fit::shown_weights(f, static_cast<std::size_t>(f.on_criterion[k]));
    if (shown.size() == 1) {
      in_u[a][a] = shown.front().second;
      continue;
    }
    exists[a] = exists[a] && !f.mode_derivative.empty();
    if (!exists[a]) continue;
    numbers w(N, 0.0);
    for (const auto& [j, v] : shown) w[j] += v;
    for (std::size_t b = 0; b < n; ++b) {
      in_u[a][b] = 0.0;
      for (const auto& [j, v] : shown) in_u[a][b] += v * f.mode_derivative[b * N + j];
    }
    sums.emplace_back(a, std::move(w));
  }
  named_covariance out{result_table({{"equation", equation}, {"term", term}, {"name", name}, {"of_term", of_term}, {"label", label}}),
                       numbers(n * n, 0.0)};
  for (std::size_t a = 0; a < n; ++a) {
    numbers row(n, 0.0);
    for (std::size_t c = 0; c < n; ++c)
      if (in_u[a][c] != 0.0)
        for (std::size_t b = 0; b < n; ++b) row[b] += in_u[a][c] * f.criterion_covariance[b * n + c];
    for (std::size_t b = 0; b <= a; ++b) {
      double v = 0.0;
      for (std::size_t c = 0; c < n; ++c) v += row[c] * in_u[b][c];
      out.values[a * n + b] = out.values[b * n + a] = v;
    }
  }
  if (!sums.empty()) {
    const detail_fit::coefficient_curvature curvature(f);
    for (const auto& [a, w] : sums) {
      const numbers p = curvature.inverse_times(w);
      for (const auto& [b, other] : sums) {
        if (b > a) continue;
        const double v = std::inner_product(p.begin(), p.end(), other.begin(), 0.0);
        out.values[a * n + b] += v;
        if (a != b) out.values[b * n + a] += v;
      }
    }
  }
  for (std::size_t a = 0; a < n; ++a)
    for (std::size_t b = 0; b < n; ++b)
      if (!exists[a] || !exists[b]) out.values[a * n + b] = nan;
  return out;
}

}  // namespace laplace::model
