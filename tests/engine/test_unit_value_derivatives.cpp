// The first derivatives of the parameters of the units (row_model_value_derivatives()) against differences of the values.
#include "engine_instances.hpp"
#include "multi_smooth_models.hpp"
#include "unit_values_common.hpp"

#include <laplace/engine/unit_value_derivatives.hpp>

namespace {
using namespace unit_values_test;

// the derivative of every parameter of every unit in coordinate j, from the derivatives and the design
std::vector<double> in_coordinate(const le::unit_value_derivatives& d, const le::row_model_spec& s, std::size_t j) {
  const std::size_t n = d.n_units, P = d.n_params, R = d.n_predictors, S = d.n_smooths, w = d.row_width;
  std::vector<double> design(n * R, 0.0), out(n * P, 0.0);
  for (const auto& e : s.design)
    for (std::size_t k = 0; k < e.value.size(); ++k)
      if (e.coefficient[k] == static_cast<int>(j)) design[k / e.width * R + e.predictor] += e.value[k];
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t p = 0; p < P; ++p) {
      double& v = out[i * P + p];
      for (std::size_t r = 0; r < R; ++r) v += d.in_predictor[(i * P + p) * R + r] * design[i * R + r];
      for (std::size_t k = 0; k < S; ++k) {
        const int at = static_cast<int>(j) - d.first_coordinate[i * S + k];
        if (at >= 0 && at < static_cast<int>(w)) v += d.in_smooth[(i * P + p) * S + k] * d.basis_row[(i * S + k) * w + at];
      }
    }
  return out;
}

template <class List>
void check_derivatives(const std::string& name, const le::row_model& m, const le::row_model_spec& s,
                       const std::vector<double>& x, double bound) {
  const le::unit_value_derivatives d = le::row_model_value_derivatives(m, x);
  REQUIRE(d.n_units == static_cast<int>(s.design[0].value.size() / s.design[0].width));
  REQUIRE(d.n_params == m.view.P);
  CHECK(d.parameter == le::row_model_unit_law_values<List>(m, x).parameters);
  const auto moved = [&](std::size_t j, double h) {
    std::vector<double> at = x;
    at[j] += h;
    return le::row_model_unit_law_values<List>(m, at).parameters;
  };
  constexpr double h = 1e-3;
  double worst = 0.0;
  for (std::size_t j = 0; j < x.size(); ++j) {
    const auto a = moved(j, h), b = moved(j, -h), c = moved(j, 2 * h), e = moved(j, -2 * h);
    std::vector<double> slope(a.size());  // of fourth order
    for (std::size_t k = 0; k < a.size(); ++k) slope[k] = (8.0 * (a[k] - b[k]) - (c[k] - e[k])) / (12.0 * h);
    worst = std::max(worst, error_of(in_coordinate(d, s, j), slope));
  }
  check_error(name, "derivatives", worst, bound);
}
}  // namespace

TEST_CASE("engine unit values: derivatives through smooths of a value, one inside the other included") {
  for (const char* kind : {"one", "two", "nested"}) {
    const auto c = multi_smooth_test::make_model(kind, 60, 6, 11u);
    const le::row_model m = le::build_row_model(c.spec, 2);
    check_derivatives<engine_test::engine_smooth_distribs>(kind, m, c.spec, padded(c.x0, m), 1e-10);
  }
}

TEST_CASE("engine unit values: derivatives through a formula and links") {
  const auto s = engine_test::gamma_spec(60, 6, 19u);
  const le::row_model m = le::build_row_model(s, 2);
  check_derivatives<engine_test::engine_distribs>("formula", m, s, padded({3.0, 5.0, 0.4, -2.0}, m), 1e-10);
  CHECK_THROWS_AS(le::row_model_value_derivatives(m, {1.0}), std::invalid_argument);
}
