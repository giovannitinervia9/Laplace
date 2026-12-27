// Cumulative ordinal thresholds: plan remarks, meeting thresholds, crossing starts and smallest_threshold_gap().
#include "ordinal_common.hpp"

#include "../../src/model/ordinal_response.hpp"

#include <algorithm>
#include <string>

using namespace ordinal_test;

namespace {

bool remarked(const lm::model_plan& p, const std::string& part) {
  return std::ranges::any_of(p.remarks, [&](const std::string& r) { return r.find(part) != std::string::npos; });
}

}  // namespace

TEST_CASE("ordinal crossing: plan remark for separate cumulative slopes only") {
  const lm::data_table data = oracle_table();
  const std::string needle = "coefficients of their own besides the constants";

  lm::model_description separate = ordinal_model();
  separate.parameter("mu") = lm::intercept_term() + lm::linear_term("x");
  CHECK(remarked(lm::check(separate, data), needle));

  lm::model_description common_model = ordinal_model();
  const auto common = common_model.value("common", lm::linear_term("x"));
  common_model.parameter("mu") = lm::intercept_term() + common;
  CHECK_FALSE(remarked(lm::check(common_model, data), needle));

  lm::model_description adjacent = ordinal_model({.type = lm::ordinal_comparison::adjacent});
  adjacent.parameter("mu") = lm::intercept_term() + lm::linear_term("x");
  CHECK_FALSE(remarked(lm::check(adjacent, data), needle));
}

TEST_CASE("ordinal crossing: meeting thresholds end without converging") {
  const lm::data_table data = counts_table({-1.0, 0.0, 1.0}, {{2, 16, 2}, {6, 2, 6}, {5, 0, 5}}, {"low", "mid", "high"});
  lm::model_description m = ordinal_model();
  m.parameter("mu") = lm::intercept_term() + lm::linear_term("x");
  const lm::fitted_model f = lm::fit(m, data);
  CHECK(f.certificate().state == lm::certificate_state::not_converged);
  const bool has_event = std::ranges::any_of(
      f.certificate().events, [](const lm::certificate_event& e) { return e.name == "thresholds_meet"; });
  CHECK(has_event);
}

TEST_CASE("ordinal crossing: starting values whose thresholds cross are refused") {
  const lm::data_table data = counts_table({-1.0, 0.0, 1.0}, {{2, 16, 2}, {6, 2, 6}, {5, 0, 5}}, {"low", "mid", "high"});
  lm::model_description m = ordinal_model();
  m.parameter("mu") = lm::intercept_term() + lm::linear_term("x");
  const lm::fit_options opts{.starts = {{"mu[1]", "intercept", "intercept", 2.0},
                                        {"mu[2]", "intercept", "intercept", -2.0}}};
  const lm::model_error e = error_of([&] { (void)lm::fit(m, data, opts); });
  CHECK(e.code() == code::missing_statement);
  CHECK(std::string(e.what()).find("in row 1") != std::string::npos);
}

TEST_CASE("ordinal crossing: smallest_threshold_gap by hand") {
  const numbers predictors{0.0, 1.0, 3.0, 0.0, 0.5, 4.0};

  const auto plain = lm::detail_ordinal::smallest_threshold_gap(lm::ordinal_distrib(), predictors, 3);
  REQUIRE(plain.has_value());
  CHECK(plain->row == 1);
  CHECK(plain->category == 1);
  CHECK(plain->value == doctest::Approx(0.5));

  const auto rev = lm::detail_ordinal::smallest_threshold_gap(lm::ordinal_distrib({.reverse = true}), predictors, 3);
  REQUIRE(rev.has_value());
  CHECK(rev->row == 1);
  CHECK(rev->category == 2);
  CHECK(rev->value == doctest::Approx(-3.5));

  const auto adj = lm::detail_ordinal::smallest_threshold_gap(
      lm::ordinal_distrib({.type = lm::ordinal_comparison::adjacent}), predictors, 3);
  CHECK_FALSE(adj.has_value());
}
