// The scores of the units of vector-state recursions: gas_pq under the stationary chart, gas_joint with and without
// exogenous terms (nested and force_union), and gas_joint with explanatory variables on its step coefficients.
#include "recursion_coef_models.hpp"
#include "unit_scores_common.hpp"

namespace {
using namespace unit_scores_test;
using engine_test::held_student;
using engine_test::recursive_distribs;

constexpr double difference_bound = 1e-10;
constexpr double sum_bound = 2e-15;
}  // namespace

TEST_CASE("engine unit scores: gas_pq under the stationary chart") {
  std::vector<double> x;
  auto s = engine_test::gaspq_simulated_spec(5, 40, 2, 2, 0, false, 43u, &x);
  const auto& r = s.reduction.recursion;
  std::vector<int> slots;
  for (int j = 0; j < r.state_lags; ++j) slots.push_back(r.step_slot[static_cast<std::size_t>(r.score_lags + j)]);
  s.charts.push_back({le::row_chart_kind::pacf_ar, slots});
  const le::row_model m = le::build_row_model(s, held_student::n_params);
  x[static_cast<std::size_t>(slots[0])] = 0.8;
  x[static_cast<std::size_t>(slots[1])] = -0.3;
  REQUIRE(le::row_model_chart_values(m, x) != x);
  (void)check_scores<recursive_distribs>("gas_pq chart", m, x, difference_bound, sum_bound);
}

TEST_CASE("engine unit scores: gas_joint shapes 0 and 1, nested and force_union") {
  for (const int shape : {0, 1}) {
    std::vector<double> x;
    auto s = engine_test::joint_simulated_spec(3, 30, shape, 47u, &x);
    const std::string tag = "gas_joint shape " + std::to_string(shape);
    const le::row_model m_nested = le::build_row_model(s, held_student::n_params);
    const auto r_nested = check_scores<recursive_distribs>(tag + " nested", m_nested, x, difference_bound, sum_bound);
    s.reduction.recursion.force_union = true;
    const le::row_model m_union = le::build_row_model(s, held_student::n_params);
    const auto r_union =
        check_scores<recursive_distribs>(tag + " force_union", m_union, x, difference_bound, sum_bound);
    check_equal_dense(tag, r_nested, r_union);
  }
}

TEST_CASE("engine unit scores: gas_joint with coefficient terms") {
  using namespace recursion_coef_test;
  const std::vector<double> x0 = read_model(reference_file, "joint").x0;
  for (const bool crossed : {false, true}) {
    const le::row_model m = le::build_row_model(joint_coef_spec(crossed), 2, 16);
    REQUIRE(m.rec.crossed == crossed);
    (void)check_scores<recursive_distribs>(crossed ? "joint coef crossed" : "joint coef nested", m, x0,
                                           difference_bound, sum_bound);
  }
}
