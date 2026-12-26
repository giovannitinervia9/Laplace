// The laws of the units (row_model_unit_law_values()) against laws written on the host: the linear predictors are summed
// here from the design of the specification, and each test writes the parameters and the log-density of a unit from them.
#pragma once

#include <doctest/doctest.h>

#include <laplace/engine/unit_values.hpp>

#include "engine_models.hpp"

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

namespace unit_values_test {

namespace le = laplace::engine;
namespace ld = laplace::distrib;

inline constexpr double log_2pi = 1.83787706640934548356;

// what a test computes for one unit
struct host_unit {
  std::vector<double> parameters;
  double log_density;
  std::vector<double> components = {};
  double response = 0.0;
};

// the filtered state of every unit, added to a linear predictor
struct host_state {
  int predictor;
  std::vector<double> value;
};

// the linear predictors of every unit at the natural coordinates x, by rows
inline std::vector<double> host_predictors(const le::row_model_spec& s, const std::vector<double>& x) {
  const std::size_t R = static_cast<std::size_t>(s.n_predictors), n = s.design.at(0).value.size() / s.design[0].width;
  std::vector<double> eta(n * R, 0.0);
  for (std::size_t r = 0; r < s.offset.size(); ++r)
    for (std::size_t i = 0; i < s.offset[r].size(); ++i) eta[i * R + r] += s.offset[r][i];
  for (const auto& d : s.design)
    for (std::size_t e = 0; e < d.value.size(); ++e)
      if (d.coefficient[e] >= 0) eta[e / d.width * R + d.predictor] += d.value[e] * x[d.coefficient[e]];
  return eta;
}

// Largest |a - b| / (1 + |b|); NaN and infinities must be the same.
inline double error_of(const std::vector<double>& a, const std::vector<double>& b) {
  REQUIRE(a.size() == b.size());
  double e = 0.0;
  for (std::size_t j = 0; j < a.size(); ++j) {
    if (a[j] == b[j] || (std::isnan(a[j]) && std::isnan(b[j]))) continue;
    const double d = std::abs(a[j] - b[j]) / (1.0 + std::abs(b[j]));
    e = std::isfinite(d) ? std::max(e, d) : ld::distrib_infinity;
  }
  return e;
}

inline void check_error(const std::string& name, const std::string& what, double error, double bound) {
  INFO(name, ", ", what, ": ", error);
  CHECK(error <= bound);
  if (std::getenv("LAPLACE_PRINT_ERRORS") != nullptr) MESSAGE(name, ", ", what, ": ", error);
}

// minus the log-likelihood of the values: over the groups with a latent class, over the units otherwise
inline double minus_sum(const le::unit_law_values& v) {
  double f = 0.0;
  if (v.n_groups > 0)
    for (double g : v.group_log_density) f -= g;
  else
    for (int i = 0; i < v.n_units; ++i) f -= v.weight[i] * v.log_density[i];
  return f;
}

template <class List>
double value_pass(const le::row_model& m, const std::vector<double>& x) {
  Kokkos::View<double*, le::row_model_view::mem> xd("x", x.size());
  auto h = Kokkos::create_mirror_view(xd);
  for (std::size_t j = 0; j < x.size(); ++j) h(j) = x[j];
  Kokkos::deep_copy(xd, h);
  le::row_assembly a;
  le::assemble_row_model<List>(m, xd, le::row_quantity::value, a);
  return a.value;
}

// The values of model m of specification s at the coordinates x against law(i, eta), the host's unit i at its linear
// predictors, and their sum against the value pass. Returns the values.
template <class List, class Law>
le::unit_law_values check_units(const std::string& name, const le::row_model& m, const le::row_model_spec& s,
                                const std::vector<double>& x, const Law& law, double bound,
                                const std::vector<host_state>& states = {}) {
  const le::unit_law_values v = le::row_model_unit_law_values<List>(m, x);
  std::vector<double> eta = host_predictors(s, le::row_model_chart_values(m, x));
  const std::size_t R = static_cast<std::size_t>(s.n_predictors), n = eta.size() / R;
  for (const auto& z : states)
    for (std::size_t i = 0; i < n; ++i) eta[i * R + z.predictor] += z.value[i];
  std::vector<double> parameters, log_density, components, response;
  for (std::size_t i = 0; i < n; ++i) {
    const host_unit u = law(static_cast<int>(i), eta.data() + i * R);
    parameters.insert(parameters.end(), u.parameters.begin(), u.parameters.end());
    components.insert(components.end(), u.components.begin(), u.components.end());
    log_density.push_back(u.log_density);
    response.push_back(u.response);
  }
  REQUIRE(v.n_units == static_cast<int>(n));
  REQUIRE(v.n_params == m.view.P);
  CHECK(v.weight == (s.weight.empty() ? std::vector<double>(n, 1.0) : s.weight));
  check_error(name, "parameters", error_of(v.parameters, parameters), bound);
  check_error(name, "log-density", error_of(v.log_density, log_density), bound);
  check_error(name, "components", error_of(v.component_log_density, components), bound);
  if (s.response_value >= 0) check_error(name, "response", error_of(v.transformed_response, response), bound);
  else CHECK(v.transformed_response.empty());
  // the levels of a recursion are the states given, and the tables of other kinds of model are empty
  std::vector<double> level;
  for (std::size_t i = 0; i < n; ++i)
    for (const auto& z : states) level.push_back(z.value[i]);
  CHECK(v.n_levels == static_cast<int>(states.size()));
  check_error(name, "levels", error_of(v.recursion_level, level), bound);
  const std::size_t nK = n * static_cast<std::size_t>(v.n_components);
  CHECK(v.component_weight.size() == nK);
  CHECK(v.component_probability.size() == (v.n_groups > 0 ? 0 : nK));
  CHECK(v.state_probability.size() == (states.empty() ? 0 : nK));
  check_error(name, "sum against the value pass", error_of({minus_sum(v)}, {value_pass<List>(m, x)}), 1e-13);
  return v;
}

inline std::vector<double> padded(std::vector<double> x, const le::row_model& m) {
  for (int j = static_cast<int>(x.size()); j < m.n_coordinates(); ++j) x.push_back(0.2 * std::sin(1.0 + 2.0 * j));
  return x;
}

inline double log_normal(double y, double mu, double sigma) {
  const double z = (y - mu) / sigma;
  return -0.5 * (z * z + log_2pi) - std::log(sigma);
}

inline double log_poisson(double y, double mu) { return y * std::log(mu) - mu - std::lgamma(y + 1.0); }

inline double log_student(double y, double mu, double sigma, double nu) {
  const double z = (y - mu) / sigma;
  return std::lgamma(0.5 * (nu + 1.0)) - std::lgamma(0.5 * nu) - 0.5 * std::log(nu * 3.14159265358979323846) -
         std::log(sigma) - 0.5 * (nu + 1.0) * std::log1p(z * z / nu);
}

// sum_k exp(w_k + l_k) with the weights the alr coordinates a (reference the last class)
inline double log_mixture(const std::vector<double>& l, const double* a) {
  const std::size_t K = l.size();
  double total = 1.0, p = std::exp(l[K - 1]);
  for (std::size_t k = 0; k + 1 < K; ++k) total += std::exp(a[k]), p += std::exp(a[k] + l[k]);
  return std::log(p / total);
}

template <class F>
std::string refusal(const F& f) {
  try {
    f();
  } catch (const std::invalid_argument& e) {
    return e.what();
  }
  return "";
}

}  // namespace unit_values_test
