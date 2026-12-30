// The derivative of the correlations of a block in each free coordinate, against central differences, exact zeros for
// scales and shapes, and out-of-range indices.
#include "block_common.hpp"

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

using namespace block_test;

namespace {

constexpr double fd_step = 1e-5;
constexpr double fd_bound = 1e-9;

std::vector<double> cycle_free(std::size_t n) {
  constexpr double pattern[6] = {0.3, -0.4, 0.5, -0.2, 0.6, 0.1};
  std::vector<double> u(n);
  for (std::size_t k = 0; k < n; ++k) u[k] = pattern[k % 6];
  return u;
}

lm::distrib_description over(const std::string& law, const lm::structure_description& s) {
  lm::distrib_description d = lm::named_distrib(law);
  d.structure = s;
  // a penalty with kinks estimates none of its numbers: they are held, and the free vector of the test is not theirs
  if (law == "mvpowerexp") d.hold("sd", 1.0).hold("correlation", 0.0).hold("beta", 0.5);
  return d;
}

std::string text(const lm::structure_description& s) {
  return s.correlation.empty() ? s.name : s.name + "(" + s.correlation.front().name + ")";
}

}  // namespace

TEST_CASE("block correlation d1: against central differences of covariance_of_block") {
  const std::vector<std::pair<std::string, lm::structure_description>> cases = {
      {"mvgaussian", lm::scaled_structure(lm::unstructured_correlation())},
      {"mvgaussian", lm::scaled_structure(lm::ar1_correlation())},
      {"mvgaussian", lm::scaled_structure(lm::compound_symmetry_correlation())},
      {"mvgaussian", lm::scaled_structure(lm::toeplitz_correlation())},
      {"mvgaussian", lm::scaled_structure(lm::graph_correlation({{1, 2}, {2, 3}}))},
      {"mvgaussian", lm::common_scale_structure(lm::ar1_correlation())},
      {"mvgaussian", lm::unstructured_structure()},
      {"mvgaussian", lm::matrix_log_structure()},
      {"mvgaussian", lm::factor_structure(1)},
      {"mvgaussian2", lm::scaled_structure(lm::unstructured_correlation())},
      {"mvpowerexp", lm::scaled_structure(lm::unstructured_correlation())},
  };
  double worst = 0.0;
  for (const auto& [law, structure] : cases) {
    const lm::block_law_table t = describe(over(law, structure), 3);
    const std::vector<double> free = cycle_free(t.hyperparameters.size());
    for (int k = 0; k < static_cast<int>(free.size()); ++k) {
      const std::vector<double> dr = lm::correlation_d1_of_block(t, free, k);
      REQUIRE(dr.size() == 9);
      std::vector<double> plus = free, minus = free;
      plus[static_cast<std::size_t>(k)] += fd_step;
      minus[static_cast<std::size_t>(k)] -= fd_step;
      const auto cp = lm::covariance_of_block(t, plus).correlation;
      const auto cm = lm::covariance_of_block(t, minus).correlation;
      for (std::size_t i = 0; i < 3; ++i) {
        CHECK(dr[i * 3 + i] == 0.0);
        for (std::size_t j = 0; j < 3; ++j) {
          if (i == j) continue;
          const std::size_t e = i * 3 + j;
          const double ref = (cp[e] - cm[e]) / (2.0 * fd_step);
          const double err = std::fabs(dr[e] - ref);
          INFO(law, " ", text(structure), " k=", k, " (", i, ",", j, ") err=", err);
          CHECK(err <= fd_bound);
          worst = std::fmax(worst, err);
        }
      }
    }
  }
  print_error("correlation_d1_of_block against differences", worst);
}

TEST_CASE("block correlation d1: exact zeros for scales and shape, and out-of-range k") {
  const auto check_zeros = [](const std::vector<double>& v) {
    REQUIRE(v.size() == 9);
    for (const double x : v) CHECK(x == 0.0);
  };
  const lm::block_law_table scaled = describe(over("mvgaussian", lm::scaled_structure(lm::unstructured_correlation())), 3);
  const std::vector<double> u_scaled = cycle_free(scaled.hyperparameters.size());
  for (int k = 0; k < 3; ++k) check_zeros(lm::correlation_d1_of_block(scaled, u_scaled, k));
  CHECK_THROWS_AS(lm::correlation_d1_of_block(scaled, u_scaled, -1), std::out_of_range);
  CHECK_THROWS_AS(lm::correlation_d1_of_block(scaled, u_scaled, static_cast<int>(scaled.hyperparameters.size())),
                  std::out_of_range);

  const lm::block_law_table common = describe(over("mvgaussian", lm::common_scale_structure(lm::ar1_correlation())), 3);
  const std::vector<double> u_common = cycle_free(common.hyperparameters.size());
  check_zeros(lm::correlation_d1_of_block(common, u_common, 0));

  const lm::block_law_table power = describe(over("mvpowerexp", lm::scaled_structure(lm::unstructured_correlation())), 3);
  const std::vector<double> u_power = cycle_free(power.hyperparameters.size());
  for (int k = 0; k < 3; ++k) check_zeros(lm::correlation_d1_of_block(power, u_power, k));
  check_zeros(lm::correlation_d1_of_block(power, u_power, static_cast<int>(power.hyperparameters.size()) - 1));
  CHECK_THROWS_AS(lm::correlation_d1_of_block(power, u_power, -1), std::out_of_range);
  CHECK_THROWS_AS(lm::correlation_d1_of_block(power, u_power, static_cast<int>(power.hyperparameters.size())),
                  std::out_of_range);
}

TEST_CASE("block standard deviation d1: against central differences of covariance_of_block") {
  constexpr double sd_fd_bound = 1e-8;
  const std::vector<std::pair<std::string, lm::structure_description>> cases = {
      {"mvgaussian", lm::scaled_structure(lm::unstructured_correlation())},
      {"mvgaussian", lm::scaled_structure(lm::ar1_correlation())},
      {"mvgaussian", lm::scaled_structure(lm::compound_symmetry_correlation())},
      {"mvgaussian", lm::scaled_structure(lm::toeplitz_correlation())},
      {"mvgaussian", lm::scaled_structure(lm::graph_correlation({{1, 2}, {2, 3}}))},
      {"mvgaussian", lm::common_scale_structure(lm::ar1_correlation())},
      {"mvgaussian", lm::unstructured_structure()},
      {"mvgaussian", lm::matrix_log_structure()},
      {"mvgaussian", lm::factor_structure(1)},
      {"mvgaussian", lm::diagonal_structure()},
      {"mvgaussian", lm::scaled_identity_structure()},
      {"mvgaussian2", lm::scaled_structure(lm::unstructured_correlation())},
      {"mvpowerexp", lm::scaled_structure(lm::unstructured_correlation())},
      {"mvstudent", lm::scaled_structure(lm::unstructured_correlation())},
      {"mvstudent2", lm::scaled_structure(lm::unstructured_correlation())},
  };
  double worst = 0.0;
  const auto check_table = [&](const std::string& label, const lm::block_law_table& t) {
    std::vector<double> free = cycle_free(t.hyperparameters.size());
    if (!t.hyperparameters.empty() && t.hyperparameters.back().name == "nu")
      free.back() = lm::hyperparameter_free_value(t.hyperparameters.back(), 6.0);
    for (int k = 0; k < static_cast<int>(free.size()); ++k) {
      const std::vector<double> ds = lm::standard_deviation_d1_of_block(t, free, k);
      REQUIRE(ds.size() == 3);
      std::vector<double> plus = free, minus = free;
      plus[static_cast<std::size_t>(k)] += fd_step;
      minus[static_cast<std::size_t>(k)] -= fd_step;
      const auto sp = lm::covariance_of_block(t, plus).sd;
      const auto sm = lm::covariance_of_block(t, minus).sd;
      for (std::size_t i = 0; i < 3; ++i) {
        const double ref = (sp[i] - sm[i]) / (2.0 * fd_step);
        const double err = std::fabs(ds[i] - ref);
        INFO(label, " k=", k, " i=", i, " err=", err);
        CHECK(err <= sd_fd_bound);
        worst = std::fmax(worst, err);
      }
    }
    CHECK_THROWS_AS(lm::standard_deviation_d1_of_block(t, free, -1), std::out_of_range);
    CHECK_THROWS_AS(lm::standard_deviation_d1_of_block(t, free, static_cast<int>(free.size())), std::out_of_range);
  };
  for (const auto& [law, structure] : cases)
    check_table(law + " " + text(structure), describe(over(law, structure), 3));
  // a shape held as a constant (group_lasso has mvpowerexp1 with constant beta = 0.5)
  check_table("group_lasso", describe(lm::group_lasso_law().hold("sigma", 0.7), 3));
  print_error("standard_deviation_d1_of_block against differences", worst);

  // Student t with nu <= 2: infinite standard deviations, NaN derivatives for every k
  const lm::block_law_table student = describe(over("mvstudent", lm::scaled_structure(lm::unstructured_correlation())), 3);
  std::vector<double> low = cycle_free(student.hyperparameters.size());
  low.back() = lm::hyperparameter_free_value(student.hyperparameters.back(), 1.5);
  const auto cov = lm::covariance_of_block(student, low);
  for (std::size_t i = 0; i < 3; ++i) CHECK((std::isinf(cov.sd[i]) && cov.sd[i] > 0.0));
  for (int k = 0; k < static_cast<int>(low.size()); ++k) {
    const std::vector<double> ds = lm::standard_deviation_d1_of_block(student, low, k);
    REQUIRE(ds.size() == 3);
    for (std::size_t i = 0; i < 3; ++i) CHECK(std::isnan(ds[i]));
  }
}
