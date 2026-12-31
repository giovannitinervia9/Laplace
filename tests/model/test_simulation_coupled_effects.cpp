// Simulation of new random effects whose laws are joined by a Gaussian coupling: the quantiles of each effect and the
// correlation of the normal scores.
#include "coupled_effects_common.hpp"

#include <laplace/distrib/student_t1.hpp>
#include <laplace/math/normal.hpp>
#include <laplace/model/block_penalties.hpp>
#include <laplace/model/simulation.hpp>

#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

using namespace coupled_effects_test;

TEST_CASE("simulation: new effects joined by a coupling") {
  const student_data d;
  const auto law_a = lm::named_distrib("student_t1").hold("sigma", 0.7).hold("nu", 4.0);
  const auto law_b = lm::named_distrib("logistic").hold("sigma", 0.4);
  const lm::model_description m = coupled(law_a, law_b);
  constexpr int levels = 200, draws = 200;
  constexpr double rho = -0.6, count = levels * draws;

  std::vector<lm::start_value> values = lm::start_from(lm::fit(m, d.table));
  std::erase_if(values, [](const lm::start_value& v) { return v.label.starts_with("g["); });  // the effects are drawn
  bool named = false;
  for (lm::start_value& v : values) {
    if (v.parameter == "sigma") v.value = -30.0;
    else if (v.label == "correlation") v.value = rho, named = true;
    else v.value = 0.0;
  }
  REQUIRE(named);

  // the row 2 k has the effect a of the level k, and the row 2 k + 1 the sum a + b
  numbers x;
  std::vector<int> g;
  labels groups;
  for (int k = 0; k < levels; ++k) {
    groups.push_back("n" + std::to_string(k));
    for (const double v : {0.0, 1.0}) x.push_back(v), g.push_back(k);
  }
  lm::data_table rows;
  rows.add_column("x", x), rows.add_factor("g", g, groups);
  const lm::result_table out = lm::simulate(m, rows, values, draws, 17);

  const laplace::distrib::student_t1_distrib a_distrib{0.0, 0.7, 4.0};
  double below_a = 0.0, below_b = 0.0, saa = 0.0, sbb = 0.0, sab = 0.0;
  const double qa = lm::effect_quantile("student_t1", 0.0, {0.7, 4.0}, laplace::math::Phi_inv(0.9));
  const double qb = lm::effect_quantile("logistic", 0.0, {0.4}, laplace::math::Phi_inv(0.1));
  for (const auto& column : out.columns()) {
    const numbers& y = out.numbers(column.name);
    for (std::size_t k = 0; k < static_cast<std::size_t>(levels); ++k) {
      const double a = y[2 * k], b = y[2 * k + 1] - y[2 * k];
      below_a += a <= qa ? 1.0 : 0.0, below_b += b <= qb ? 1.0 : 0.0;
      const double za = laplace::math::Phi_inv(a_distrib.cdf(a)), zb = laplace::math::Phi_inv(1.0 / (1.0 + std::exp(-b / 0.4)));
      saa += za * za, sbb += zb * zb, sab += za * zb;
    }
  }
  const double bound = 4.5 * std::sqrt(0.09 / count);
  CHECK(std::fabs(below_a / count - 0.9) < bound);
  CHECK(std::fabs(below_b / count - 0.1) < bound);
  CHECK(std::fabs(saa / count - 1.0) < 4.5 * std::sqrt(2.0 / count));
  CHECK(std::fabs(sbb / count - 1.0) < 4.5 * std::sqrt(2.0 / count));
  CHECK(std::fabs(sab / std::sqrt(saa * sbb) - rho) < 4.5 * (1.0 - rho * rho) / std::sqrt(count));
}

TEST_CASE("simulation: new effects joined by a Student t copula") {
  const student_data d;
  const auto law_a = lm::named_distrib("student_t1").hold("sigma", 0.7).hold("nu", 4.0);
  const auto law_b = lm::named_distrib("logistic").hold("sigma", 0.4);
  const lm::model_description m = coupled(law_a, law_b, lm::student_coupling(lm::unstructured_correlation()), 3.0);
  constexpr int levels = 200, draws = 200;
  constexpr double rho = 0.5, count = levels * draws;

  std::vector<lm::start_value> values = lm::start_from(lm::fit(m, d.table));
  std::erase_if(values, [](const lm::start_value& v) { return v.label.starts_with("g["); });  // the effects are drawn
  bool named = false;
  for (lm::start_value& v : values) {
    if (v.parameter == "sigma") v.value = -30.0;
    else if (v.label == "correlation") v.value = rho, named = true;
    else v.value = 0.0;
  }
  REQUIRE(named);

  // the row 2 k has the effect a of the level k, and the row 2 k + 1 the sum a + b
  numbers x;
  std::vector<int> g;
  labels groups;
  for (int k = 0; k < levels; ++k) {
    groups.push_back("n" + std::to_string(k));
    for (const double v : {0.0, 1.0}) x.push_back(v), g.push_back(k);
  }
  lm::data_table rows;
  rows.add_column("x", x), rows.add_factor("g", g, groups);
  const lm::result_table out = lm::simulate(m, rows, values, draws, 17);

  const laplace::distrib::student_t1_distrib a_distrib{0.0, 0.7, 4.0};
  double below_a = 0.0, below_b = 0.0, both_tail = 0.0;
  const double qa = lm::effect_quantile("student_t1", 0.0, {0.7, 4.0}, laplace::math::Phi_inv(0.9));
  const double qb = lm::effect_quantile("logistic", 0.0, {0.4}, laplace::math::Phi_inv(0.1));
  for (const auto& column : out.columns()) {
    const numbers& y = out.numbers(column.name);
    for (std::size_t k = 0; k < static_cast<std::size_t>(levels); ++k) {
      const double a = y[2 * k], b = y[2 * k + 1] - y[2 * k];
      below_a += a <= qa ? 1.0 : 0.0, below_b += b <= qb ? 1.0 : 0.0;
      const double ua = a_distrib.cdf(a), ub = 1.0 / (1.0 + std::exp(-b / 0.4));
      both_tail += (ua > 0.95 && ub > 0.95) ? 1.0 : 0.0;
    }
  }
  const double bound = 4.5 * std::sqrt(0.09 / count);
  CHECK(std::fabs(below_a / count - 0.9) < bound);
  CHECK(std::fabs(below_b / count - 0.1) < bound);
  constexpr double joint_tail = 0.0182929731;  // P(both > 0.95), bivariate Student t, nu 3, correlation 0.5
  CHECK(std::fabs(both_tail / count - joint_tail) < 4.5 * std::sqrt(joint_tail * (1.0 - joint_tail) / count));
}
