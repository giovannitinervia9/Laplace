// The residuals of the rows of a fit.
#include "row_laws.hpp"

#include <laplace/distrib/generic_rng.hpp>
#include <laplace/math/normal.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>

namespace laplace::model {

namespace {

using detail_fit::numbers;

// log((1 - v) e^a + v e^b)
double log_between(double a, double b, double v) {
  const double m = std::max(a, b);
  if (!(m > -std::numeric_limits<double>::infinity())) return m;
  return m + std::log((1.0 - v) * std::exp(a - m) + v * std::exp(b - m));
}

// The standard Gaussian quantile of (1 - v) a + v b, from the logarithms of a and b and of their complements: the smaller of
// the two tails keeps its digits.
double gaussian_quantile_between(double a, double b, double a_above, double b_above, double v) {
  constexpr double log_half = -0.69314718055994530942;
  const bool same = a == b && a_above == b_above;
  const double below = same ? b : log_between(a, b, v);
  if (below <= log_half) return math::Phi_inv_logp(below);
  return -math::Phi_inv_logp(same ? b_above : log_between(a_above, b_above, v));
}

}  // namespace

result_table fitted_model::residual_table(residual_kind kind, std::uint64_t seed) const {
  const fitted_model_data& f = *data_;
  const lowered_model& low = f.lowered;
  const observed_rows& seen = f.observed;
  const std::vector<std::int64_t>& rows = f.plan.rows;
  if (low.law.components && low.law.components->kind == component_kind::latent_classes)
    throw model_error(model_error_code::not_applicable, {},
                      "a model with latent classes has no residuals: the rows of a level share a class that is not observed",
                      "");
  const detail_fit::unit_laws laws = detail_fit::laws_of_rows(f, detail_fit::parameters_of_fit(f), seen.data, seen.window);
  std::vector<result_column> columns;
  const auto add = [&](std::string name, const auto& value) {
    numbers all(static_cast<std::size_t>(f.data_rows), detail_fit::nan);
    for (std::size_t i = 0; i < rows.size(); ++i) all[static_cast<std::size_t>(rows[i])] = value(i);
    columns.push_back({std::move(name), std::move(all)});
  };

  if (kind == residual_kind::quantile) {
    if (!laws.operations->abilities().log_probabilities)
      throw model_error(model_error_code::not_applicable, {},
                        "a response of several numbers has no quantile residuals", "Ask for the response or the Pearson residuals");
    numbers response = seen.response;  // a row without a response has no residual, and the kernels are given a number there
    const auto first = std::ranges::find_if(response, [](double v) { return !std::isnan(v); });
    if (first != response.end())
      std::ranges::replace_if(response, [](double v) { return std::isnan(v); }, *first);
    const numbers lower = first == response.end() ? numbers{}
                                                  : laws.operations->unit_log_probabilities(laws.law, laws.units, response);
    const numbers other = first == response.end() || seen.upper.empty()
                              ? numbers{}
                              : laws.operations->unit_log_probabilities(laws.law, laws.units, seen.upper);
    const numbers& upper = seen.upper.empty() ? lower : other;
    add("residual", [&](std::size_t i) {
      if (std::isnan(seen.response[i])) return detail_fit::nan;
      distrib::counter_uniform_source source{seed, static_cast<std::uint64_t>(rows[i])};
      return gaussian_quantile_between(lower[4 * i], upper[4 * i + 1], lower[4 * i + 2], upper[4 * i + 3],
                                       distrib::open_unit_uniform(source));
    });
    add("probability_below", [&](std::size_t i) {
      return std::isnan(seen.response[i]) ? detail_fit::nan : std::exp(lower[4 * i]);
    });
    add("probability_at_most", [&](std::size_t i) {
      return std::isnan(seen.response[i]) ? detail_fit::nan : std::exp(upper[4 * i + 1]);
    });
    return result_table(std::move(columns));
  }

  const numbers moments = detail_fit::means_and_variances(f, laws);
  const std::vector<std::string> engine = detail_fit::engine_coordinates(low);
  const std::size_t d = engine.size();
  for (const std::string& name : low.response_coordinates.empty() ? engine : low.response_coordinates) {
    const auto k = static_cast<std::size_t>(std::ranges::find(engine, name) - engine.begin());
    add(name.empty() ? "residual" : "residual(" + name + ")", [&](std::size_t i) {
      if (!seen.upper.empty() && seen.upper[i] != seen.response[i]) return detail_fit::nan;
      const double r = seen.response[d * i + k] - moments[2 * d * i + k];
      return kind == residual_kind::response ? r : r / std::sqrt(moments[2 * d * i + d + k]);
    });
  }
  return result_table(std::move(columns));
}

}  // namespace laplace::model
