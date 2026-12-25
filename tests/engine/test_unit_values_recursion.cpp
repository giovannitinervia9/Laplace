// The laws of the units of score-driven recursions: the parameters are those at the states of the path pass, for gas,
// gas_pq under the stationary chart and gas_joint; a series whose scaled score does not exist; a list of another kind.
#include "recursion_models.hpp"
#include "unit_values_common.hpp"

#include <laplace/engine/recursion_model.hpp>

namespace {
using namespace unit_values_test;
using engine_test::held_student;
using engine_test::recursive_distribs;
constexpr double bound = 1.6e-15;

auto student_law(const le::row_model_spec& s) {
  return [&s](int i, const double* eta) {
    const double sigma = std::exp(eta[1]);
    return host_unit{{eta[0], sigma}, log_student(s.y[i], eta[0], sigma, 5.0)};
  };
}
}  // namespace

TEST_CASE("engine unit values: gas") {
  std::vector<double> x;
  const auto s = engine_test::gas_simulated_spec(6, 40, true, 41u, &x);
  const le::row_model m = le::build_row_model(s, held_student::n_params);
  const host_state z{s.reduction.recursion.state_predictor, le::recursion_path<recursive_distribs>(m, x)};
  check_units<recursive_distribs>("gas", m, s, x, student_law(s), bound, {z});
}

TEST_CASE("engine unit values: gas_pq at the free coordinates of the stationary chart") {
  std::vector<double> x;
  auto s = engine_test::gaspq_simulated_spec(5, 40, 2, 2, 0, false, 43u, &x);
  const auto& r = s.reduction.recursion;
  std::vector<int> slots;
  for (int j = 0; j < r.state_lags; ++j) slots.push_back(r.step_slot[static_cast<std::size_t>(r.score_lags + j)]);
  s.charts.push_back({le::row_chart_kind::pacf_ar, slots});
  const le::row_model m = le::build_row_model(s, held_student::n_params);
  x[static_cast<std::size_t>(slots[0])] = 0.8, x[static_cast<std::size_t>(slots[1])] = -0.3;
  const std::vector<double> natural = le::row_model_chart_values(m, x);
  REQUIRE(natural != x);
  const host_state z{r.state_predictor, le::recursion_path<recursive_distribs>(m, natural)};
  check_units<recursive_distribs>("gas_pq", m, s, x, student_law(s), bound, {z});
}

TEST_CASE("engine unit values: gas_joint with two filtered levels") {
  std::vector<double> x;
  const auto s = engine_test::joint_simulated_spec(4, 40, 0, 47u, &x);
  const le::row_model m = le::build_row_model(s, held_student::n_params);
  Kokkos::View<double*, le::row_model_view::mem> xd("x", x.size());
  auto h = Kokkos::create_mirror_view(xd);
  for (std::size_t j = 0; j < x.size(); ++j) h(j) = x[j];
  Kokkos::deep_copy(xd, h);
  const auto z = le::detail_recursion::recursive_vector_level_paths<held_student>(
      m, le::detail_rows::model_instance<held_student>(m), xd);
  REQUIRE(z.size() == 2);
  check_units<recursive_distribs>("gas_joint", m, s, x, student_law(s), bound, {{0, z[0]}, {1, z[1]}});
}

TEST_CASE("engine unit values: the units after a scaled score that does not exist are NaN") {
  // log mu = -800 underflows, so the information of the Poisson law is 0 at the first unit of each series
  const auto s = engine_test::score_reference_spec("poisson", 1.0);
  const le::row_model m = le::build_row_model(s, 1);
  std::vector<double> x = engine_test::read_score_x0("poisson");
  using score_distribs = engine_test::score_distribs;
  const auto good = le::row_model_unit_law_values<score_distribs>(m, x);
  x[0] = -800.0;
  const auto v = le::row_model_unit_law_values<score_distribs>(m, x);
  const auto& r = s.reduction.recursion;
  for (int i = 0; i < v.n_units; ++i) {
    CHECK(std::isfinite(good.log_density[i]));
    bool first = true;
    for (int j = 0; j < v.n_units; ++j) first = first && !(r.series[j] == r.series[i] && r.order[j] < r.order[i]);
    CHECK(std::isnan(v.parameters[i]) == !first);
    if (!first) CHECK(std::isnan(v.log_density[i]));  // at a first unit with y = 0 the law itself gives 0 log 0
  }
}

TEST_CASE("engine unit values: a recursion needs a recursive list") {
  std::vector<double> x;
  const auto s = engine_test::gas_simulated_spec(3, 20, true, 41u, &x);
  const le::row_model m = le::build_row_model(s, held_student::n_params);
  CHECK(refusal([&] { (void)le::row_model_unit_law_values<le::distrib_list<held_student>>(m, x); })
            .find("recursive_distrib_list") != std::string::npos);
}
