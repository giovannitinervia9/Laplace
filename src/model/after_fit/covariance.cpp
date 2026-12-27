// The covariance of the coefficients given the numbers on the criterion, and that of these numbers.
#include "coefficient_curvature.hpp"

#include "../fit_setup.hpp"
#include "../name_list.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <new>
#include <set>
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

void check_converged(const fitted_model_data& f) {
  if (f.certificate.state == certificate_state::not_converged)
    refuse("the fit has not converged, so its estimates have no covariance", "`certificate()` says where it ended");
}

numbers square(std::size_t n) {
  try {
    return numbers(n * n, nan);
  } catch (const std::bad_alloc&) {
    throw model_error(model_error_code::capacity_exceeded, {},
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

}  // namespace detail_fit

named_covariance fitted_model::covariance(covariance_kind kind, const std::vector<std::string>& terms) const {
  const fitted_model_data& f = *data_;
  refuse_break_points(f, "the covariance of the integrated coefficients",
                      "`criterion_covariance()` has that of the shared coefficients and of the hyperparameters");
  check_converged(f);
  if (kind != covariance_kind::conditional)
    refuse("a covariance with the uncertainty of the numbers on the criterion is not computed in this version",
           "Ask for `covariance_kind::conditional`");
  const texts& term = f.coefficients.text("term");
  for (const std::string& t : terms)
    if (std::ranges::find(term, t) == term.end()) {
      const std::set<std::string> known(term.begin(), term.end());
      throw model_error(model_error_code::unknown_name, {.term = t},
                        "there is no term " + quoted(t) + " with coefficients; the terms are " +
                            detail_names::listed_names({known.begin(), known.end()}, t));
    }
  std::vector<std::size_t> asked;
  texts equations, names, labels;
  numbers error;  // the standard errors of the table
  for (std::size_t j = 0; j < f.x.size(); ++j) {
    const lowered_coordinate& c = f.lowered.coordinates[j];
    if (f.roles[j] != coordinate_role::integrated) continue;
    if (!terms.empty() && std::ranges::find(terms, c.term) == terms.end()) continue;
    asked.push_back(j), error.push_back(f.coefficients.numbers("standard_error")[j]);
    equations.push_back(c.equation), names.push_back(c.term), labels.push_back(c.label);
  }
  if (asked.empty())
    refuse("none of the coefficients asked for is integrated: they are held or on the criterion",
           "`criterion_covariance()` has those on the criterion");

  // the coefficients of the description: a centred constant is a sum of coordinates, a move between states minus one
  const auto as_shown = [&](std::size_t j) {
    std::vector<std::pair<std::size_t, double>> w{{j, f.lowered.coordinates[j].negated ? -1.0 : 1.0}};
    for (const centred_intercept& c : f.centred)
      if (static_cast<std::size_t>(c.coordinate) == j)
        for (const auto& [i, mean] : c.means) w.emplace_back(static_cast<std::size_t>(i), mean);
    return w;
  };
  const std::size_t n = asked.size();
  named_covariance out{result_table({{"equation", equations}, {"term", names}, {"label", labels}}), square(n)};
  const auto exists = [&](std::size_t a) { return !std::isnan(error[a]); };
  if (std::ranges::all_of(error, [](double e) { return std::isnan(e); })) return out;
  const detail_fit::coefficient_curvature curvature(f);
  for (std::size_t a = 0; a < n; ++a) {
    if (!exists(a)) continue;
    numbers w(f.x.size(), 0.0);
    for (const auto& [j, v] : as_shown(asked[a])) w[j] += v;
    const numbers p = curvature.inverse_times(std::move(w));
    for (std::size_t b = 0; b <= a; ++b) {
      if (!exists(b)) continue;
      double c = 0.0;
      for (const auto& [j, v] : as_shown(asked[b])) c += v * p[j];
      out.values[a * n + b] = out.values[b * n + a] = c;
    }
  }
  return out;
}

named_covariance fitted_model::criterion_covariance() const {
  const fitted_model_data& f = *data_;
  check_converged(f);
  if (f.u.empty()) refuse("the fit has nothing on the criterion", "`covariance()` has the coefficients");
  if (f.criterion_covariance.empty())
    refuse("the second derivative of the criterion has no inverse at the estimate", "`certificate()` says why");
  texts equation, term, name;
  for (const penalty_coordinate& c : f.penalties.coordinates) {
    const penalized_block& b = f.penalties.blocks[static_cast<std::size_t>(c.block)];
    equation.push_back(b.equation), term.push_back(b.term);
    name.push_back(detail_fit::hyperparameter_label(b, static_cast<std::size_t>(c.hyperparameter)));
  }
  for (const int j : f.on_criterion) {
    const lowered_coordinate& c = f.lowered.coordinates[static_cast<std::size_t>(j)];
    equation.push_back(c.equation), term.push_back(c.term), name.push_back(c.label);
  }
  named_covariance out{result_table({{"equation", equation}, {"term", term}, {"name", name}}), f.criterion_covariance};
  const std::size_t n = f.u.size(), first = n - f.on_criterion.size();
  for (std::size_t k = 0; k < f.on_criterion.size(); ++k) {
    if (!f.lowered.coordinates[static_cast<std::size_t>(f.on_criterion[k])].negated) continue;
    for (std::size_t b = 0; b < n; ++b) out.values[(first + k) * n + b] *= -1.0, out.values[b * n + first + k] *= -1.0;
  }
  for (std::size_t a = 0; a < n; ++a) {
    if (f.criterion_covariance[a * (n + 1)] != 0.0) continue;  // zero: at the end of its domain
    for (std::size_t b = 0; b < n; ++b) out.values[a * n + b] = out.values[b * n + a] = nan;
  }
  return out;
}

}  // namespace laplace::model
