// The quantile residuals of a response of several components.
//
// Each component has the residual of its marginal law. Together, with z the standardized components (the scores of a
// copula), R their correlation matrix and D the number of components observed in the row, delta = z' R^-1 z has the law
//   Gaussian           delta ~ chi-squared(D),
//   Student t          delta / D ~ F(D, nu),
//   power exponential  delta^beta / 2 ~ Gamma(D / (2 beta), 1),
// and `joint` is the standard Gaussian quantile of its distribution function.
#include "vector_residuals.hpp"

#include "correlations.hpp"
#include "row_laws.hpp"
#include "../name_list.hpp"

#include <laplace/distrib/generic_rng.hpp>
#include <laplace/distrib/generic_student_score.hpp>
#include <laplace/distrib/mvpowerexp_marginal.hpp>
#include <laplace/math/incomplete_beta.hpp>
#include <laplace/math/incomplete_gamma.hpp>
#include <laplace/math/normal.hpp>
#include <laplace/math/student.hpp>
#include <laplace/model/distrib_catalogue.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace laplace::model::detail_fit {

namespace {

constexpr double log_half = -0.69314718055994530942;

enum class radial_law { gaussian, student, powerexp };

radial_law radial_law_of(const distrib_description& law) {
  if (law.coupling) return law.coupling->name == "student" ? radial_law::student : radial_law::gaussian;
  if (law.name.starts_with("mvstudent")) return radial_law::student;
  return law.name.starts_with("mvpowerexp") ? radial_law::powerexp : radial_law::gaussian;
}

// The Gaussian quantile of a probability, from its logarithm and that of its complement.
double gaussian_quantile(double below, double above) {
  return below <= log_half ? math::Phi_inv_logp(below) : -math::Phi_inv_logp(above);
}

// The number z with the given two tails under the law of a score: `shape` is nu of a Student t.
double score_of(radial_law law, double below, double above, double shape) {
  if (law == radial_law::gaussian) return gaussian_quantile(below, above);
  double log_scale = 0.0;
  const bool lower = below <= log_half;
  const double t = distrib::detail_student_score::lower_quantile(lower ? below : above, shape, log_scale);
  return lower ? t : -t;
}

// The residual of a standardized component of a law of dimension d.
double component_residual(radial_law law, double z, int d, double shape) {
  if (law == radial_law::gaussian || std::isnan(z)) return z;
  const double tail = law == radial_law::student ? math::log_student_cdf(-std::fabs(z), shape)
                                                 : distrib::mvpowerexp_marginal_log_ccdf(std::fabs(z), d, shape);
  return std::copysign(math::Phi_inv_logp(tail), z);
}

double joint_residual(radial_law law, double delta, int d, double shape) {
  if (law == radial_law::student) {
    const double a = 0.5 * d, b = 0.5 * shape;
    if (delta <= shape) {
      const double x = delta / (shape + delta);
      return gaussian_quantile(math::log_ibeta(a, b, x), math::log_ibetac(a, b, x));
    }
    const double x = shape / (shape + delta);  // one minus the other, with its digits
    return gaussian_quantile(math::log_ibetac(b, a, x), math::log_ibeta(b, a, x));
  }
  const double a = law == radial_law::gaussian ? 0.5 * d : 0.5 * d / shape;
  const double w = 0.5 * (law == radial_law::gaussian ? delta : std::pow(delta, shape));
  return gaussian_quantile(math::log_gamma_p(a, w), math::log_gamma_q(a, w));
}

// z' R^-1 z over the components `at`, by the Cholesky factor of their block of the d x d matrix R; not set when the block
// is not positive definite.
std::optional<double> quadratic_form(const numbers& R, std::size_t d, const std::vector<std::size_t>& at, const numbers& z) {
  const std::size_t n = at.size();
  numbers L(n * n), v(n);
  double sum = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j <= i; ++j) {
      double a = R[at[i] * d + at[j]];
      for (std::size_t k = 0; k < j; ++k) a -= L[i * n + k] * L[j * n + k];
      if (i == j && !(a > 0.0)) return std::nullopt;
      L[i * n + j] = i == j ? std::sqrt(a) : a / L[j * n + j];
    }
    double a = z[at[i]];
    for (std::size_t k = 0; k < i; ++k) a -= L[i * n + k] * v[k];
    v[i] = a / L[i * n + i];
    sum += v[i] * v[i];
  }
  return sum;
}

// log F(y-), log F(y) and the logarithms of their complements, by rows; a missing response takes any other one.
numbers log_probabilities(const unit_laws& laws, numbers y) {
  const auto first = std::ranges::find_if(y, [](double v) { return !std::isnan(v); });
  if (first == y.end()) return numbers(4 * y.size(), nan);
  std::ranges::replace_if(y, [](double v) { return std::isnan(v); }, double{*first});
  return laws.operations->unit_log_probabilities(laws.law, laws.units, y);
}

}  // namespace

bool has_vector_residuals(const lowered_model& model) {
  return response_scale_matrix(model.law, model.response_coordinates).has_value();
}

std::vector<result_column> vector_quantile_residuals(const fitted_model_data& f, const std::vector<numbers>& read,
                                                     std::uint64_t seed) {
  const lowered_model& low = f.lowered;
  const std::vector<std::string>& names = low.response_coordinates;
  const std::vector<std::int64_t>& rows = f.plan.rows;
  const std::size_t d = names.size(), n = rows.size();
  const radial_law law = radial_law_of(low.law);
  const block_law_table matrix = response_scale_matrix(low.law, names).value();
  const std::vector<std::size_t> place = matrix_parameters(low, matrix);

  const std::vector<numbers> natural = natural_values(row_parameters(low), read);
  const auto column = [&](const std::string& name) -> const numbers& { return natural[parameter_index(low, name)]; };
  const numbers* const shape = law == radial_law::gaussian ? nullptr : &column(law == radial_law::student ? "nu" : "beta");
  const std::vector<margin_laws> margins = margins_of_rows(f, read);
  const numbers& upper = f.observed.upper;  // empty, or the upper end of each component
  const auto is_event = [&](std::size_t at) { return !upper.empty() && upper[at] != f.observed.response[at]; };
  const auto is_missing = [&](std::size_t at) {
    return std::isnan(f.observed.response[at]) ||
           (is_event(at) && (std::isnan(upper[at]) || (std::isinf(f.observed.response[at]) && std::isinf(upper[at]))));
  };
  std::vector<numbers> probabilities, at_upper;
  std::vector<char> discrete;
  const auto at_point = [&](std::size_t k, double y) {
    return std::ranges::find(low.law.margins[k].atoms, y, &atom_description::point) != low.law.margins[k].atoms.end();
  };
  for (std::size_t k = 0; k < margins.size(); ++k) {
    numbers y(n);
    for (std::size_t i = 0; i < n; ++i) y[i] = f.observed.response[d * i + k];
    probabilities.push_back(log_probabilities(margins[k].laws, std::move(y)));
    if (!upper.empty()) {
      numbers above(n);
      for (std::size_t i = 0; i < n; ++i) above[i] = upper[d * i + k];
      at_upper.push_back(log_probabilities(margins[k].laws, std::move(above)));
    }
    discrete.push_back(distrib_catalogue().entry(margins[k].name).kind == distrib_value_kind::discrete);
  }

  const auto all_rows = static_cast<std::size_t>(f.data_rows);
  std::vector<numbers> residual(d, numbers(all_rows, nan));
  numbers joint(all_rows, nan);
  std::vector<std::string> reason(all_rows, "the row is not in the fit");
  numbers free(place.size()), last, z(d);
  block_covariance scale;
  std::vector<std::size_t> seen;
  for (std::size_t i = 0; i < n; ++i) {
    const auto row = static_cast<std::size_t>(rows[i]);
    for (std::size_t k = 0; k < place.size(); ++k) free[k] = read[place[k]][i];
    if (i == 0 || free != last) scale = covariance_of_block(matrix, free), last = free;  // often the same in every row
    const double s = shape ? (*shape)[i] : 0.0;
    distrib::counter_uniform_source source{seed, static_cast<std::uint64_t>(row)};
    std::string why;
    seen.clear();
    for (std::size_t k = 0; k < d; ++k) {
      const double y = f.observed.response[d * i + k];
      const double v = margins.empty() ? 0.0 : distrib::open_unit_uniform(source);  // also where it is not read
      if (is_missing(d * i + k)) continue;
      seen.push_back(k);
      if (margins.empty()) {
        z[k] = (y - column(names[k] + ".mu")[i]) / scale.sd[k];
        residual[k][row] = component_residual(law, z[k], static_cast<int>(d), s);
        continue;
      }
      const double* const p = &probabilities[k][4 * i];
      const double* const q = upper.empty() ? p : &at_upper[k][4 * i];
      residual[k][row] = gaussian_quantile_between(p[0], q[1], p[2], q[3], v);
      if (is_event(d * i + k)) {
        if (why.empty()) why = "the response " + detail_names::quoted(names[k]) + " of the row is censored";
      } else if (!discrete[k] && !at_point(k, y)) z[k] = score_of(law, p[1], p[3], s);
      else if (why.empty())
        why = "the response " + detail_names::quoted(names[k]) + " of the row is " +
              (discrete[k] ? "discrete" : "at a point of mass");
    }
    if (seen.empty()) why = "the row has no response";
    if (why.empty()) {
      if (const std::optional<double> delta = quadratic_form(scale.correlation, d, seen, z))
        joint[row] = joint_residual(law, *delta, static_cast<int>(seen.size()), s);
      else
        why = "the matrix of the row has no inverse";
    }
    reason[row] = std::move(why);
  }

  std::vector<result_column> out;
  for (std::size_t k = 0; k < d; ++k) out.push_back({"residual(" + names[k] + ")", std::move(residual[k])});
  out.push_back({"joint", std::move(joint)});
  out.push_back({"no_joint_because", std::move(reason)});
  return out;
}

}  // namespace laplace::model::detail_fit
