// The exponent of the transform of a response by row, and the inverse of the transform (response_transform.hpp).
#include "response_transform.hpp"

#include "row_laws.hpp"

#include <laplace/bijector/scalar.hpp>
#include <laplace/engine/unit_value_derivatives.hpp>

#include <cmath>
#include <cstddef>
#include <limits>
#include <utility>

namespace laplace::model::detail_fit {

namespace {

constexpr double infinity = std::numeric_limits<double>::infinity();

bijector::scalar_bijector transform_with(response_kind kind, double exponent) {
  bijector::scalar_bijector t;
  t.map = kind == response_kind::box_cox ? bijector::scalar_bijector_map::box_cox : bijector::scalar_bijector_map::yeo_johnson;
  t.exponent = exponent;
  return t;
}

// The ends of the response where u is outside the open range of the transform, NaN where it is inside.
double end_beyond_range(response_kind kind, double u, double e) {
  // Box-Cox reaches the u with 1 + e u > 0
  if (kind == response_kind::box_cox) return 1.0 + e * u <= 0.0 ? (e > 0.0 ? 0.0 : infinity) : nan;
  // for u > 0 Yeo-Johnson is the Box-Cox transform of 1 + y; for u < 0 minus that of 1 - y with exponent 2 - e
  if (u > 0.0) return 1.0 + e * u <= 0.0 ? infinity : nan;
  return 1.0 - (2.0 - e) * u <= 0.0 ? -infinity : nan;
}

// The two nodes of the transform are the last ones (add_transform_nodes()), and both read the exponent.
lowered_model with_exponent_alone(const lowered_model& low) {
  lowered_model out = low;
  engine::row_model_spec& s = out.spec;
  s.param_value = {s.nodes.at(static_cast<std::size_t>(s.response_value - s.n_predictors)).input[0]};
  s.nodes.resize(s.nodes.size() - 2);
  s.response_value = s.contribution_value = -1;
  s.distrib_data.clear();
  out.parameters = {low.parameters.back()};
  return out;
}

}  // namespace

double response_of_transform(response_kind kind, double u, double exponent) {
  const double end = end_beyond_range(kind, u, exponent);
  return std::isnan(end) ? transform_with(kind, exponent).inverse(u) : end;
}

response_slopes slopes_of_response(response_kind kind, double u, double exponent) {
  if (!std::isfinite(u) || !std::isnan(end_beyond_range(kind, u, exponent))) return {};
  const bijector::bijector_partials<1> d = transform_with(kind, exponent).inverse_partials_d1(u);
  return {d.c[0], d.c[1]};
}

transform_exponent_rows::transform_exponent_rows(const lowered_model& low)
    : only_(with_exponent_alone(low)), model_(engine::build_row_model(only_.spec, 1)) {}

numbers transform_exponent_rows::at(const numbers& x) const {
  return engine::row_model_value_derivatives(model_, x).parameter;
}

std::vector<coefficient_weights> transform_exponent_rows::weights(const numbers& x, const std::vector<int>& subjects,
                                                                  bool effects_at_zero,
                                                                  const std::vector<std::vector<coefficient_weights>>& beside) const {
  const numbers values = at(x);
  return std::move(gradients_of_rows(only_, model_, x, values, link_values_of_rows(only_, x, values), subjects, effects_at_zero, beside)
                       .read.front());
}

}  // namespace laplace::model::detail_fit
