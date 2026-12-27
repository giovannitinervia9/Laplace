// Ordinal fits against the reference CSV, reverse symmetry and K = 2 against Bernoulli.
#include "ordinal_common.hpp"

#include <laplace/model/distrib_catalogue.hpp>

#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace ordinal_test;

namespace {

constexpr double loglik_bound = 1e-14;
constexpr double estimate_bound = 3e-13;

struct oracle_row {
  int comparison = 0;
  int link = 0;
  int separate = 0;
  double loglik = 0.0;
  double a[3] = {};
  double b[3] = {};
};

std::vector<oracle_row> read_oracle() {
  std::ifstream in(std::string(LAPLACE_REFERENCE_DIR) + "/engine_ordinal_oracle.csv");
  REQUIRE(in.is_open());
  std::string line;
  REQUIRE(static_cast<bool>(std::getline(in, line)));
  std::vector<oracle_row> rows;
  while (std::getline(in, line)) {
    if (line.empty() || line == "\r") continue;
    std::stringstream ss(line);
    std::string field;
    std::vector<std::string> fields;
    while (std::getline(ss, field, ',')) fields.push_back(field);
    REQUIRE(fields.size() == 10);
    oracle_row r;
    r.comparison = std::stoi(fields[0]);
    r.link = std::stoi(fields[1]);
    r.separate = std::stoi(fields[2]);
    r.loglik = std::stod(fields[3]);
    for (int k = 0; k < 3; ++k) r.a[k] = std::stod(fields[4 + k]);
    for (int k = 0; k < 3; ++k) r.b[k] = std::stod(fields[7 + k]);
    rows.push_back(r);
  }
  return rows;
}

lm::ordinal_comparison comparison_of(int code_num) {
  if (code_num == 0) return lm::ordinal_comparison::cumulative;
  if (code_num == 1) return lm::ordinal_comparison::adjacent;
  return lm::ordinal_comparison::sequential;
}

lm::map_description link_of(int code_num) {
  if (code_num == 0) return lm::logit_map();
  if (code_num == 1) return lm::probit_map();
  if (code_num == 2) return lm::cauchit_map();
  if (code_num == 3) return lm::cloglog_map();
  return lm::loglog_map();
}

}  // namespace

TEST_CASE("ordinal oracle: all 22 models match the reference log-likelihood and estimates") {
  const std::vector<oracle_row> rows = read_oracle();
  REQUIRE(rows.size() == 22);
  const lm::data_table data = oracle_table();
  for (std::size_t idx = 0; idx < rows.size(); ++idx) {
    const oracle_row& r = rows[idx];
    const std::string tag = "row " + std::to_string(idx) + " (c=" + std::to_string(r.comparison) +
                            ", l=" + std::to_string(r.link) + ", s=" + std::to_string(r.separate) + ")";
    lm::model_description m = ordinal_model({.type = comparison_of(r.comparison), .link = link_of(r.link)});
    if (r.separate == 1) {
      m.parameter("mu") = lm::intercept_term() + lm::linear_term("x");
    } else {
      const auto common = m.value("common", lm::linear_term("x"));
      m.parameter("mu") = lm::intercept_term() + common;
    }
    const lm::fitted_model f = lm::fit(m, data, {.inner_tolerance = 1e-12});
    CHECK_MESSAGE(f.certificate().state == lm::certificate_state::converged, tag);
    check_close(tag + " loglik", f.conditional_log_likelihood(), r.loglik, loglik_bound);
    for (int k = 1; k <= 3; ++k) {
      const std::string eq = "mu[" + std::to_string(k) + "]";
      check_close(tag + " a" + std::to_string(k), coefficient(f, eq, "intercept"), r.a[k - 1], estimate_bound);
      const double slope = r.separate == 1 ? coefficient(f, eq, "x") : coefficient(f, "common", "x");
      check_close(tag + " b" + std::to_string(k), slope, r.b[k - 1], estimate_bound);
    }
  }
}

TEST_CASE("ordinal oracle: reverse logit flips the signs of the estimates") {
  const lm::data_table data = oracle_table();
  const auto fit_with = [&](bool reverse) {
    lm::model_description m = ordinal_model({.type = lm::ordinal_comparison::cumulative,
                                             .link = lm::logit_map(),
                                             .reverse = reverse});
    const auto common = m.value("common", lm::linear_term("x"));
    m.parameter("mu") = lm::intercept_term() + common;
    return lm::fit(m, data, {.inner_tolerance = 1e-12});
  };
  const lm::fitted_model plain = fit_with(false);
  const lm::fitted_model rev = fit_with(true);
  CHECK(plain.certificate().state == lm::certificate_state::converged);
  CHECK(rev.certificate().state == lm::certificate_state::converged);
  check_close("reverse loglik", rev.conditional_log_likelihood(), plain.conditional_log_likelihood(), loglik_bound);
  for (int k = 1; k <= 3; ++k) {
    const std::string eq = "mu[" + std::to_string(k) + "]";
    check_close("reverse a" + std::to_string(k), coefficient(rev, eq, "intercept"),
                -coefficient(plain, eq, "intercept"), estimate_bound);
  }
  check_close("reverse b", coefficient(rev, "common", "x"), -coefficient(plain, "common", "x"), estimate_bound);
}

TEST_CASE("ordinal oracle: two categories match Bernoulli") {
  if (lm::distrib_catalogue().entry("bernoulli").forms.empty()) return;

  const numbers x{-1.4, -1.0, -0.6, -0.2, 0.2, 0.6, 1.0, 1.4};
  const std::vector<numbers> counts{
      {21, 7}, {20, 9}, {18, 13}, {17, 15}, {13, 20}, {12, 22}, {8, 25}, {5, 26}};
  const lm::data_table ord_data = counts_table(x, counts, {"low", "high"});

  numbers bx, bn, by;
  for (std::size_t i = 0; i < x.size(); ++i) {
    bx.push_back(x[i]), bn.push_back(counts[i][0]), by.push_back(1.0);
    bx.push_back(x[i]), bn.push_back(counts[i][1]), by.push_back(0.0);
  }
  lm::data_table bern_data;
  bern_data.add_column("x", std::move(bx));
  bern_data.add_column("n", std::move(bn));
  bern_data.add_column("y", std::move(by));

  lm::model_description ord_m = ordinal_model();
  ord_m.parameter("mu") = lm::intercept_term() + lm::linear_term("x");
  lm::model_description bern_m;
  bern_m.response("y", lm::named_distrib("bernoulli"));
  bern_m.parameter("mu") = lm::intercept_term() + lm::linear_term("x");
  bern_m.weights("n");

  const lm::fitted_model fo = lm::fit(ord_m, ord_data, {.inner_tolerance = 1e-12});
  const lm::fitted_model fb = lm::fit(bern_m, bern_data, {.inner_tolerance = 1e-12});
  CHECK(fo.certificate().state == lm::certificate_state::converged);
  CHECK(fb.certificate().state == lm::certificate_state::converged);
  check_close("K=2 loglik", fo.conditional_log_likelihood(), fb.conditional_log_likelihood(), loglik_bound);
  check_close("K=2 intercept", coefficient(fo, "mu[1]", "intercept"), coefficient(fb, "mu", "intercept"),
              estimate_bound);
  check_close("K=2 slope", coefficient(fo, "mu[1]", "x"), coefficient(fb, "mu", "x"), estimate_bound);
}
