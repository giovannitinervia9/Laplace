// The effective degrees of freedom of a fit, by term, and its information criteria.
//
// With I the information of the log-likelihood in the coefficients, P the inverse of the curvature given the numbers u on
// the criterion, J the derivative of the coefficients in u and W the covariance of u, coefficient j counts (P I)_jj when it
// is integrated and (J W J' I)_jj when it is on the criterion. The corrected count is (P I + J W J' I)_jj for both.
// The marginal criteria count the numbers in u and the integrated coefficients that have no law.
#include "coefficient_curvature.hpp"

#include "../break_point_values.hpp"
#include "../fit_setup.hpp"
#include "../shared_rules.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>
#include <optional>
#include <utility>

namespace laplace::model {

namespace {

using detail_fit::nan;
using numbers = std::vector<double>;

struct coefficient_counts {
  numbers given_u, corrected;
};

// (J W J' I)_jj for every j
numbers counts_of_criterion(const fitted_model_data& d) {
  const std::size_t n = d.x.size(), count = d.u.size();
  if (count == 0) return numbers(n, 0.0);
  if (d.criterion_covariance.size() != count * count || d.mode_derivative.size() != n * count) return numbers(n, nan);
  numbers jw(n * count, 0.0), ij(n * count, 0.0), out(n, 0.0);  // J W and I J, by columns
  for (std::size_t a = 0; a < count; ++a)
    for (std::size_t b = 0; b < count; ++b)
      for (std::size_t j = 0; j < n; ++j) jw[a * n + j] += d.mode_derivative[b * n + j] * d.criterion_covariance[a * count + b];
  for (std::size_t q = 0; q < d.information.value.size(); ++q) {
    const auto r = static_cast<std::size_t>(d.information.row[q]), c = static_cast<std::size_t>(d.information.column[q]);
    for (std::size_t a = 0; a < count; ++a) {
      ij[a * n + r] += d.information.value[q] * d.mode_derivative[a * n + c];
      if (r != c) ij[a * n + c] += d.information.value[q] * d.mode_derivative[a * n + r];
    }
  }
  for (std::size_t a = 0; a < count; ++a)
    for (std::size_t j = 0; j < n; ++j) out[j] += jw[a * n + j] * ij[a * n + j];
  return out;
}

coefficient_counts counts_of(const fitted_model_data& d) {
  const std::size_t n = d.x.size();
  coefficient_counts out{numbers(n, nan), numbers(n, nan)};
  if (d.certificate.state == certificate_state::not_converged) return out;
  try {
    out.given_u = out.corrected = detail_fit::coefficient_curvature(d).degrees_of_freedom(d.information);
  } catch (const model_error&) {
    return out;  // no factor, or a sum of coefficients at its kink
  }
  const numbers of_u = counts_of_criterion(d);
  for (std::size_t j = 0; j < n; ++j) {
    if (!d.roles[j]) continue;
    out.corrected[j] += of_u[j];
    if (d.roles[j] == on_criterion) out.given_u[j] = of_u[j];
  }
  return out;
}

// the numbers on the criterion, and the integrated coefficients in no penalized block
double marginal_count(const fitted_model_data& d) {
  if (d.certificate.state == certificate_state::not_converged) return nan;
  std::vector<char> counted(d.x.size(), 0);
  for (std::size_t j = 0; j < counted.size(); ++j) counted[j] = d.roles[j] == integrated;
  for (const penalized_block& b : d.penalties.blocks)
    for (const std::vector<int>& copy : b.replicates)
      for (const int j : copy) counted[static_cast<std::size_t>(j)] = 0;
  for (const int j : d.on_criterion) counted[static_cast<std::size_t>(j)] = 0;  // in `u`
  return static_cast<double>(d.u.size()) + static_cast<double>(std::ranges::count(counted, 1));
}

double total(const numbers& v) { return std::accumulate(v.begin(), v.end(), 0.0); }

void refuse_subject_break_points(const fitted_model_data& d) {
  refuse_break_points(d, "the table of the degrees of freedom",
                      "The effect of a subject on a position does not enter the predictor in a linear way, so it has no effective number of "
                      "coefficients: the information criteria count the numbers that the fit estimated");
}

}  // namespace

// The places of break-points common to all the rows count one each. That of a slope is a coefficient, unless the last fit held
// it; the others are counted here.
double detail_fit::places_without_coefficient(const fitted_model_data& d) {
  double count = 0.0;
  if (!detail_fit::has_common_break_points(d.lowered)) return count;
  for (const lowered_break_point& b : d.lowered.break_points)
    for (int k = 0; k < b.count; ++k) {
      const int j = detail_fit::working_coordinate(b, k);
      count += j < 0 || !d.roles[static_cast<std::size_t>(j)];
    }
  return count;
}

std::vector<double> detail_fit::coefficient_curvature::degrees_of_freedom(const engine::symmetric_entries& information) {
  if (!factor_.compute_selected_inverse()) return numbers(left_out_.size(), nan);
  return engine::degrees_of_freedom_by_coordinate(information, [&](int i, int j) {
    return left_out_[static_cast<std::size_t>(i)] || left_out_[static_cast<std::size_t>(j)] ? 0.0
                                                                                           : factor_.selected_inverse_entry(i, j);
  });
}

result_table fitted_model::degrees_of_freedom_table() const {
  const fitted_model_data& d = *data_;
  refuse_subject_break_points(d);
  const coefficient_counts k = counts_of(d);
  std::map<std::pair<std::string, std::string>, std::size_t> place;
  std::vector<std::string> equation, term;
  numbers coefficients, given_u, corrected;
  const auto add_row = [&](const std::string& e, const std::string& t) {
    equation.push_back(e), term.push_back(t);
    coefficients.push_back(0.0), given_u.push_back(0.0), corrected.push_back(0.0);
  };
  for (std::size_t j = 0; j < d.x.size(); ++j) {
    const lowered_coordinate& c = d.lowered.coordinates[j];
    const auto [at, is_new] = place.try_emplace({c.equation, c.term}, equation.size());
    if (is_new) add_row(c.equation, c.term);
    coefficients[at->second] += d.roles[j] ? 1.0 : 0.0;
    given_u[at->second] += k.given_u[j], corrected[at->second] += k.corrected[j];
  }
  // the place of a jump, or one that the last fit held, is a number that the search estimated
  for (const lowered_break_point& b : d.lowered.break_points)
    for (int p = 0; p < b.count; ++p) {
      const int j = detail_fit::working_coordinate(b, p);
      if (j < 0 || d.roles[static_cast<std::size_t>(j)]) continue;
      const lowered_coordinate& c = d.lowered.coordinates[static_cast<std::size_t>(j)];
      const std::size_t row = place.at({c.equation, c.term});
      coefficients[row] += 1.0, given_u[row] += 1.0, corrected[row] += 1.0;
    }
  const double places = detail_fit::places_without_coefficient(d);
  const double all = total(coefficients);
  add_row("", "total");
  coefficients.back() = all, given_u.back() = total(k.given_u) + places, corrected.back() = total(k.corrected) + places;
  return result_table({{"equation", equation}, {"term", term}, {"coefficients", coefficients},
                       {"degrees_of_freedom", given_u}, {"corrected_degrees_of_freedom", corrected}});
}

result_table fitted_model::degrees_of_freedom_by_column() const {
  const fitted_model_data& d = *data_;
  refuse_subject_break_points(d);
  std::vector<std::string> grouping, equation, term, column;
  numbers coefficients, given_u, corrected;
  std::optional<coefficient_counts> k;  // made for the first row
  // the coordinates `first + l * step`, l < count
  const auto add_row = [&](const std::string& factor, std::string part, int first, int count, int step) {
    if (!k) k = counts_of(d);
    const lowered_coordinate& c = d.lowered.coordinates[static_cast<std::size_t>(first)];
    grouping.push_back(factor), equation.push_back(c.equation), term.push_back(c.term), column.push_back(std::move(part));
    double number = 0.0, given = 0.0, corr = 0.0;
    for (int l = 0; l < count; ++l) {
      const auto j = static_cast<std::size_t>(first + l * step);
      number += d.roles[j] ? 1.0 : 0.0, given += k->given_u[j], corr += k->corrected[j];
    }
    coefficients.push_back(number), given_u.push_back(given), corrected.push_back(corr);
  };
  for (const lowered_grouping& g : d.lowered.groupings) {
    if (g.read_from >= 0 || g.levels.empty()) continue;
    for (int p = 0; p < g.width; ++p) {
      const int first = g.first_coordinate + p;
      add_row(g.factor, detail_shared::effect_column(g, 0, d.lowered.coordinates[static_cast<std::size_t>(first)]), first,
              static_cast<int>(g.levels.size()), g.width);
    }
  }
  // a smooth by a factor has a curve for each level, whose coefficients are its own
  for (const lowered_smooth& s : d.lowered.smooths)
    for (std::size_t l = 0; l < s.levels.size(); ++l)
      add_row("", s.levels[l], s.first + static_cast<int>(l) * s.columns, s.columns, 1);
  return result_table({{"grouping", std::move(grouping)},
                       {"equation", std::move(equation)},
                       {"term", std::move(term)},
                       {"column", std::move(column)},
                       {"coefficients", std::move(coefficients)},
                       {"degrees_of_freedom", std::move(given_u)},
                       {"corrected_degrees_of_freedom", std::move(corrected)}});
}

result_table fitted_model::information_criterion_table(std::optional<double> observations) const {
  return detail_fit::information_criteria(*data_, observations);
}

result_table detail_fit::information_criteria(const fitted_model_data& d, std::optional<double> observations) {
  const double m = observations.value_or(d.observation_count);
  if (!detail_shared::is_observation_count(m))
    throw model_error(model_error_code::invalid_number, {}, detail_shared::observation_count_text);
  std::vector<std::string> name;
  numbers likelihood, count, value;
  const auto add = [&](const char* criterion, double l, double degrees, double price) {
    name.push_back(criterion), likelihood.push_back(l), count.push_back(degrees), value.push_back(price * degrees - 2.0 * l);
  };
  const double bic = std::log(m), places = detail_fit::places_without_coefficient(d);
  if (d.plan.route != fit_route::break_points) {
    const coefficient_counts k = counts_of(d);
    const double l = d.conditional_log_likelihood;
    add("conditional_aic", l, total(k.given_u) + places, 2.0);
    add("conditional_aic_corrected", l, total(k.corrected) + places, 2.0);
    add("conditional_bic", l, total(k.given_u) + places, bic);
  }
  if (d.criterion.kind != criterion_kind::penalized_likelihood) {
    const double l = d.criterion.free_part_constant - d.criterion.value;
    add("marginal_aic", l, marginal_count(d) + places, 2.0);
    add("marginal_bic", l, marginal_count(d) + places, bic);
  }
  return result_table({{"criterion", name}, {"log_likelihood", likelihood}, {"degrees_of_freedom", count}, {"value", value}});
}

}  // namespace laplace::model
