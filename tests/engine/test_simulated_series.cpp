// Simulated responses of score-driven recursions (gas, gas_pq, gas_joint, coefficient terms, units without a response,
// counter indexing and refusals) with held Student t.
#include "recursion_coef_models.hpp"
#include "simulated_series_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace simulated_series_test;
using engine_test::held_student;
using engine_test::recursive_distribs;
constexpr double draw_bound = 1e-12;

template <class F>
std::string refusal(const F& f) {
  try {
    f();
  } catch (const std::invalid_argument& e) {
    return e.what();
  }
  return "";
}
}  // namespace

TEST_CASE("engine simulated series: gas") {
  std::vector<double> x;
  const auto s = engine_test::gas_simulated_spec(6, 40, true, 41u, &x);
  check_draws<recursive_distribs, held_student>("gas", s, held_student::n_params, x, 101u, 0u, draw_bound);
}

TEST_CASE("engine simulated series: gas_pq") {
  std::vector<double> x;
  auto s = engine_test::gaspq_simulated_spec(5, 40, 2, 2, 0, false, 43u, &x);
  check_draws<recursive_distribs, held_student>("gas_pq", s, held_student::n_params, x, 103u, 0u, draw_bound);
  s.reduction.recursion.score_power = 0.5;
  check_draws<recursive_distribs, held_student>("gas_pq, score_power 0.5", s, held_student::n_params, x, 107u, 0u,
                                                draw_bound);
}

TEST_CASE("engine simulated series: gas_joint") {
  std::vector<double> x;
  const auto s = engine_test::joint_simulated_spec(4, 40, 0, 47u, &x);
  check_draws<recursive_distribs, held_student>("gas_joint", s, held_student::n_params, x, 109u, 0u, draw_bound);
}

TEST_CASE("engine simulated series: coefficients with explanatory variables") {
  for (const bool crossed : {false, true}) {
    for (const int d : {0, 1}) {
      const std::string name = "pq_d" + std::to_string(d);
      const auto ref = recursion_reference::read_model(recursion_coef_test::reference_file, name);
      check_draws<recursive_distribs, held_student>(name + (crossed ? " crossed" : " nested"),
                                                    recursion_coef_test::pq_coef_spec(d, crossed),
                                                    held_student::n_params, ref.x0, 113u, 0u, draw_bound);
    }
    const auto ref = recursion_reference::read_model(recursion_coef_test::reference_file, "joint");
    check_draws<recursive_distribs, held_student>(crossed ? "joint crossed" : "joint nested",
                                                  recursion_coef_test::joint_coef_spec(crossed),
                                                  held_student::n_params, ref.x0, 127u, 0u, draw_bound);
  }
}

TEST_CASE("engine simulated series: rows without a response") {
  std::vector<double> x;
  auto s = engine_test::gas_simulated_spec(6, 40, true, 41u, &x);
  auto& r = s.reduction.recursion;
  r.no_response.assign(s.y.size(), 0);
  for (const std::size_t u : {std::size_t(3), std::size_t(4), std::size_t(50)}) {
    r.no_response[u] = 1;
    s.y[u] = std::numeric_limits<double>::quiet_NaN();
  }
  const std::vector<double> y1 =
      check_draws<recursive_distribs, held_student>("gas with gaps", s, held_student::n_params, x, 131u, 0u, draw_bound);
  for (std::size_t i = 0; i < s.y.size(); ++i)
    if (r.no_response[i] == 0) s.y[i] = 10.0 - 0.1 * static_cast<double>(i);
  const le::row_model m = le::build_row_model(s, held_student::n_params);
  const std::vector<double> y2 = le::row_model_simulated_responses<recursive_distribs>(m, x, 131u, 0u);
  REQUIRE(y2.size() == y1.size());
  for (std::size_t i = 0; i < y1.size(); ++i) {
    if (r.no_response[i] != 0) CHECK(std::isnan(y2[i]));
    else CHECK(y2[i] == y1[i]);
  }
}

TEST_CASE("engine simulated series: the numbers of a row go with its place in the data") {
  std::vector<double> x;
  auto s = engine_test::gas_simulated_spec(6, 40, true, 41u, &x);
  const std::vector<double> y1 = le::row_model_simulated_responses<recursive_distribs>(
      le::build_row_model(s, held_student::n_params), x, 137u, 0u);
  const std::vector<double> y2 = le::row_model_simulated_responses<recursive_distribs>(
      le::build_row_model(s, held_student::n_params), x, 137u, 0u);
  const std::vector<double> y_shifted = le::row_model_simulated_responses<recursive_distribs>(
      le::build_row_model(s, held_student::n_params), x, 137u, 1000u);
  CHECK(y1 == y2);
  CHECK(y1 != y_shifted);
  const int n_series = 6;
  for (int& g : s.reduction.recursion.series) g = n_series - 1 - g;
  const std::vector<double> y_rev = le::row_model_simulated_responses<recursive_distribs>(
      le::build_row_model(s, held_student::n_params), x, 137u, 0u);
  REQUIRE(y_rev.size() == y1.size());
  double worst = 0.0;
  for (std::size_t i = 0; i < y1.size(); ++i) {
    const double err = std::abs(y_rev[i] - y1[i]) / std::max(1.0, std::abs(y1[i]));
    worst = std::isnan(err) ? std::numeric_limits<double>::infinity() : std::max(worst, err);
  }
  MESSAGE("series reversed: ", worst);
  CHECK(worst <= draw_bound);
}

TEST_CASE("engine simulated series: no score without a recursion") {
  std::vector<double> x;
  auto s = engine_test::gas_simulated_spec(3, 20, true, 41u, &x);
  const le::row_model m_rec = le::build_row_model(s, held_student::n_params);
  CHECK(refusal([&] { (void)le::row_model_simulated_responses<le::distrib_list<held_student>>(m_rec, x, 1u, 0u); })
            .find("recursive_distrib_list") != std::string::npos);
  s.reduction = {};
  const le::row_model m_plain = le::build_row_model(s, held_student::n_params);
  CHECK(refusal([&] { (void)le::row_model_simulated_responses<recursive_distribs>(m_plain, x, 1u, 0u); })
            .find("neither a recursion nor a hidden chain") != std::string::npos);
}
