// The laws of the units of plain models: weights, offsets, two crossed groupings, groups, and the refusals.
#include "engine_instances.hpp"
#include "unit_values_common.hpp"

namespace {
using namespace unit_values_test;
using engine_test::engine_distribs;
constexpr double bound = 1e-14;

const auto gaussian_law = [](const le::row_model_spec& s) {
  return [&s](int i, const double* eta) {
    const double sigma = std::exp(eta[1]);
    return host_unit{{eta[0], sigma}, log_normal(s.y[i], eta[0], sigma)};
  };
};
}  // namespace

TEST_CASE("engine unit values: Gaussian with groups, weights and an offset") {
  auto s = engine_test::gauss2_spec(200, 12, 5u);
  for (int i = 0; i < 200; ++i) s.weight.push_back(0.5 + 0.01 * (i % 150));
  s.offset.resize(2);
  for (int i = 0; i < 200; ++i) s.offset[0].push_back(0.3 * std::cos(i));
  const le::row_model m = le::build_row_model(s, 2);
  check_units<engine_distribs>("weights", m, s, padded({1.0, 0.5, -0.3, 0.8}, m), gaussian_law(s), bound);
}

TEST_CASE("engine unit values: two crossed groupings") {
  const auto s = engine_test::crossed_spec(300, 15, 9, 7u);
  const le::row_model m = le::build_row_model(s, 2);
  check_units<engine_distribs>("crossed", m, s, padded({1.0, 0.5, -0.3, 0.8}, m), gaussian_law(s), bound);
}

TEST_CASE("engine unit values: Student t, the third law of the list") {
  const auto s = engine_test::student_spec(150, 9u);
  const le::row_model m = le::build_row_model(s, 3);
  const auto law = [&](int i, const double* eta) {
    const double sigma = std::exp(eta[1]), nu = std::exp(eta[2]);
    return host_unit{{eta[0], sigma, nu}, log_student(s.y[i], eta[0], sigma, nu)};
  };
  check_units<engine_distribs>("student", m, s, {1.0, 0.5, -0.3, 0.8, 1.6}, law, bound);
}

TEST_CASE("engine unit values: refusals") {
  const auto s = engine_test::gauss_spec(40, 4, 3u);
  le::row_model m = le::build_row_model(s, 2);
  CHECK(refusal([&] { (void)le::row_model_unit_law_values<engine_distribs>(m, {1.0, 2.0}); }) != "");
  m.distrib = 7;
  CHECK(refusal([&] { (void)le::row_model_unit_law_values<engine_distribs>(m, padded({}, m)); })
            .find("the distrib index is outside the list") != std::string::npos);
  m.distrib = engine_test::STUDENT;  // three parameters, the model has two
  CHECK(refusal([&] { (void)le::row_model_unit_law_values<engine_distribs>(m, padded({}, m)); }) != "");
}
