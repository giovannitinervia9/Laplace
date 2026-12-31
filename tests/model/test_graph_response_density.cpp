// Log-likelihoods and correlations of vector laws and copulas with graph structures at held parameters against the reference file.
#include "fit_common.hpp"

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace fit_test;
using pairs = std::vector<std::pair<int, int>>;

constexpr double bound_likelihood = 1e-14;
constexpr double bound_correlation = 1e-15;

const pairs edges = {{1, 2}, {2, 3}, {1, 4}, {3, 4}};

lm::structure_description inverse(pairs p) {
  return lm::correlation_inverse_structure(lm::graph_correlation(std::move(p)));
}

std::map<std::string, numbers> read_reference() {
  std::ifstream in(std::string(LAPLACE_REFERENCE_DIR) + "/model_graph_responses.csv");
  REQUIRE(in.good());
  std::map<std::string, numbers> rows;
  for (std::string line; std::getline(in, line);) {
    if (line.empty()) continue;
    std::istringstream cells(line);
    std::string name, cell;
    std::getline(cells, name, ',');
    numbers values;
    while (std::getline(cells, cell, ',')) values.push_back(std::strtod(cell.c_str(), nullptr));
    rows.emplace(std::move(name), std::move(values));
  }
  return rows;
}

lm::data_table response_table(const numbers& data) {
  REQUIRE(data.size() == 24);
  lm::data_table table;
  for (std::size_t k = 0; k < 4; ++k) {
    numbers col(6);
    for (std::size_t i = 0; i < 6; ++i) col[i] = data[4 * i + k];
    table.add_column("y" + std::to_string(k + 1), std::move(col));
  }
  return table;
}

void check_case(const std::string& name, const lm::model_description& m, const lm::data_table& table,
                const std::map<std::string, numbers>& ref) {
  const lm::fitted_model f = lm::fit(m, table, {.method = lm::fit_method::penalized_likelihood});
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  const numbers& expected = ref.at(name);
  REQUIRE(expected.size() == 7);
  check_close(name + ": log-likelihood", f.conditional_log_likelihood(), expected[0], bound_likelihood);

  const lm::result_table c = f.correlation_table();
  REQUIRE(c.row_count() == 6);
  const numbers& estimate = c.numbers("estimate");
  const numbers& error = c.numbers("standard_error");
  const labels& state = c.text("state");
  for (std::size_t i = 0; i < 6; ++i) {
    CAPTURE(name);
    CAPTURE(i);
    if (std::getenv("LAPLACE_PRINT_ERRORS") != nullptr)
      std::printf("%-60s %.3g\n", (name + ": correlation").c_str(), std::fabs(estimate[i] - expected[1 + i]));
    CHECK(std::fabs(estimate[i] - expected[1 + i]) <= bound_correlation);
    CHECK(state[i] == "held");
    CHECK(std::isnan(error[i]));
  }
}

}  // namespace

TEST_CASE("graph response density: vector laws over the inverse of a graph") {
  const auto ref = read_reference();
  const lm::data_table table = response_table(ref.at("data"));
  const numbers& theta = ref.at("theta");
  const numbers& sd = ref.at("sd");
  const numbers& margin = ref.at("margin");
  const numbers& nu = ref.at("nu");
  REQUIRE(theta.size() == 4);
  REQUIRE(sd.size() == 4);
  REQUIRE(margin.size() == 8);
  REQUIRE(nu.size() == 1);

  const auto build = [&](lm::distrib_description law, bool student) {
    lm::model_description m;
    m.response({"y1", "y2", "y3", "y4"}, std::move(law));
    for (std::size_t k = 0; k < 4; ++k) {
      const std::string y = "y" + std::to_string(k + 1);
      m.parameter(y + ".mu") = lm::intercept_term().hold(margin[2 * k]);
      m.parameter("sd[" + y + "]") = lm::intercept_term().hold(std::log(sd[k]));
      m.parameter("precision_correlation[" + std::to_string(k + 1) + "]") = lm::intercept_term().hold(theta[k]);
    }
    if (student) m.parameter("nu") = lm::intercept_term().hold(std::log(nu[0]));
    return m;
  };

  check_case("mvgaussian2_inverse", build(lm::mvgaussian2_distrib(lm::scaled_structure(inverse(edges))), false), table,
             ref);
  check_case("mvstudent2_inverse", build(lm::mvstudent2_distrib(lm::scaled_structure(inverse(edges))), true), table,
             ref);
}

TEST_CASE("graph response density: copulas over a graph and its inverse") {
  const auto ref = read_reference();
  const lm::data_table table = response_table(ref.at("data"));
  const numbers& theta = ref.at("theta");
  const numbers& margin = ref.at("margin");
  const numbers& nu = ref.at("nu");
  REQUIRE(theta.size() == 4);
  REQUIRE(margin.size() == 8);
  REQUIRE(nu.size() == 1);

  const lm::distrib_description g = lm::named_distrib("gaussian1");
  const lm::distrib_description h = lm::named_distrib("gamma1");

  const auto build = [&](lm::coupling_description coupling, bool over_inverse, bool student) {
    lm::model_description m;
    m.response({"y1", "y2", "y3", "y4"}, lm::copula_distrib({g, h, g, h}, std::move(coupling)));
    for (std::size_t k = 0; k < 4; ++k) {
      const std::string y = "y" + std::to_string(k + 1);
      if (k % 2 == 0) {
        m.parameter(y + ".mu") = lm::intercept_term().hold(margin[2 * k]);
        m.parameter(y + ".sigma") = lm::intercept_term().hold(std::log(margin[2 * k + 1]));
      } else {
        m.parameter(y + ".mu") = lm::intercept_term().hold(std::log(margin[2 * k]));
        m.parameter(y + ".phi") = lm::intercept_term().hold(std::log(margin[2 * k + 1]));
      }
      const std::string corr = over_inverse ? "precision_correlation[" : "correlation[";
      m.parameter(corr + std::to_string(k + 1) + "]") = lm::intercept_term().hold(theta[k]);
    }
    if (student) m.parameter("nu") = lm::intercept_term().hold(std::log(nu[0]));
    return m;
  };

  check_case("gaussian_copula_graph", build(lm::gaussian_coupling(lm::graph_correlation(edges)), false, false), table,
             ref);
  check_case("gaussian_copula_inverse", build(lm::gaussian_coupling(inverse(edges)), true, false), table, ref);
  check_case("student_copula_graph", build(lm::student_coupling(lm::graph_correlation(edges)), false, true), table,
             ref);
  check_case("student_copula_inverse", build(lm::student_coupling(inverse(edges)), true, true), table, ref);
}
