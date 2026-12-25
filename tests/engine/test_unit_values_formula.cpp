// The laws of the units with a parameter given by a formula: a logistic curve of time with a random asymptote.
#include "engine_instances.hpp"
#include "unit_values_common.hpp"

TEST_CASE("engine unit values: a parameter given by a formula") {
  using namespace unit_values_test;
  const auto s = engine_test::gamma_spec(160, 10, 19u);
  const le::row_model m = le::build_row_model(s, 2);
  const auto law = [&](int i, const double* eta) {
    const double mu = eta[0] / (1.0 + std::exp((eta[1] - s.data_column[0][i]) / std::exp(eta[2])));
    const double phi = std::exp(eta[3]), a = 1.0 / phi, y = s.y[i];
    return host_unit{{mu, phi}, a * std::log(a * y / mu) - a * y / mu - std::log(y) - std::lgamma(a)};
  };
  check_units<engine_test::engine_distribs>("formula", m, s, padded({3.0, 5.0, 0.4, -2.0}, m), law, 1e-13);
}
