// Shared by the tests of lower_plain_model(): the lowering of a validated model, the comparison of two models of the engine
// field by field, and the coordinates as one line of text each.
#pragma once

#include <doctest/doctest.h>

#include <laplace/model/plain_lowering.hpp>
#include <laplace/model/validate.hpp>

#include "validate_common.hpp"

#include <cstddef>
#include <string>
#include <vector>

namespace lower_test {

namespace lm = laplace::model;
namespace le = laplace::engine;
using validate_test::codes;
using validate_test::gaussian;
using validate_test::labels;
using validate_test::numbers;
using validate_test::small_table;
using code = lm::model_error_code;

inline lm::lowered_model lowered(const lm::model_description& m, const lm::data_table& data = small_table(),
                                 lm::missing_rule missing = lm::missing_rule::refuse) {
  return lm::lower_plain_model(m, data, lm::validate(m, data, missing));
}

// The same model for the engine, to the last bit; the compiled form of the law is not the lowering's.
inline void check_same_spec(const le::row_model_spec& a, const le::row_model_spec& b) {
  CHECK(a.n_predictors == b.n_predictors);
  REQUIRE(a.y.size() == b.y.size());
  for (std::size_t i = 0; i < a.y.size(); ++i) CHECK((a.y[i] == b.y[i] || (a.y[i] != a.y[i] && b.y[i] != b.y[i])));
  CHECK(a.weight == b.weight);
  CHECK(a.offset == b.offset);
  CHECK(a.n_global == b.n_global);
  CHECK(a.group == b.group);
  CHECK(a.n_groups == b.n_groups);
  CHECK(a.group_width == b.group_width);
  REQUIRE(a.crossed.size() == b.crossed.size());
  for (std::size_t k = 0; k < a.crossed.size(); ++k) {
    CHECK(a.crossed[k].group == b.crossed[k].group);
    CHECK(a.crossed[k].n_groups == b.crossed[k].n_groups);
    CHECK(a.crossed[k].width == b.crossed[k].width);
    CHECK(a.crossed[k].block == b.crossed[k].block);
  }
  REQUIRE(a.design.size() == b.design.size());
  for (std::size_t k = 0; k < a.design.size(); ++k) {
    CAPTURE(k);
    CHECK(a.design[k].predictor == b.design[k].predictor);
    CHECK(a.design[k].width == b.design[k].width);
    CHECK(a.design[k].value == b.design[k].value);
    CHECK(a.design[k].coefficient == b.design[k].coefficient);
  }
  CHECK(a.data_column == b.data_column);
  REQUIRE(a.nodes.size() == b.nodes.size());
  for (std::size_t k = 0; k < a.nodes.size(); ++k) {
    const auto &p = a.nodes[k], &q = b.nodes[k];
    CHECK(static_cast<int>(p.kind) == static_cast<int>(q.kind));
    CHECK(p.input[0] == q.input[0]);
    CHECK(p.formula == q.formula);
    CHECK(p.data_column == q.data_column);
    CHECK(static_cast<int>(p.link.map) == static_cast<int>(q.link.map));
    CHECK(p.link.inverted == q.link.inverted);
    CHECK(p.link.location == q.link.location);
    CHECK(p.link.scale == q.link.scale);
    CHECK(p.link.exponent == q.link.exponent);
    CHECK(p.link.sharpness == q.link.sharpness);
    CHECK(p.link.lower == q.link.lower);
    CHECK(p.link.upper == q.link.upper);
  }
  REQUIRE(a.smooths.size() == b.smooths.size());
  for (std::size_t k = 0; k < a.smooths.size(); ++k) {
    const auto &p = a.smooths[k], &q = b.smooths[k];
    CHECK(p.coefficient_first == q.coefficient_first);
    REQUIRE(static_cast<int>(p.basis) == static_cast<int>(q.basis));
    if (p.basis == le::smooth_basis_kind::legendre) {
      CHECK(p.legendre.lower == q.legendre.lower);
      CHECK(p.legendre.upper == q.legendre.upper);
      CHECK(p.legendre.max_degree == q.legendre.max_degree);
      CHECK(static_cast<int>(p.legendre.outside) == static_cast<int>(q.legendre.outside));
      continue;
    }
    CHECK(static_cast<int>(p.spline.outside) == static_cast<int>(q.spline.outside));
    REQUIRE(p.spline.dim == q.spline.dim);
    REQUIRE(p.spline.degree == q.spline.degree);
    for (int j = 0; j <= p.spline.dim + p.spline.degree; ++j) CHECK(p.spline.knots[j] == q.spline.knots[j]);
  }
  REQUIRE(a.formulas.size() == b.formulas.size());
  for (std::size_t k = 0; k < a.formulas.size(); ++k) {
    CAPTURE(k);
    CHECK(a.formulas[k].text == b.formulas[k].text);
    CHECK(a.formulas[k].input == b.formulas[k].input);
    CHECK(a.formulas[k].data_column == b.formulas[k].data_column);
    CHECK(a.formulas[k].param_names == b.formulas[k].param_names);
    CHECK(a.formulas[k].data_names == b.formulas[k].data_names);
  }
  CHECK(a.param_value == b.param_value);
  CHECK(a.response_value == b.response_value);
  CHECK(a.contribution_value == b.contribution_value);
  CHECK(a.distrib_data == b.distrib_data);
  CHECK(a.distrib_instance.bytes == b.distrib_instance.bytes);
  CHECK(static_cast<int>(a.reduction.kind) == static_cast<int>(b.reduction.kind));
  CHECK(a.latent_classes == b.latent_classes);
  CHECK(a.charts.size() == b.charts.size());
  CHECK(a.response_dimension == b.response_dimension);
}

// "equation | term | label" of every coordinate
inline labels coordinate_lines(const lm::lowered_model& m) {
  labels lines;
  for (const lm::lowered_coordinate& c : m.coordinates) lines.push_back(c.equation + " | " + c.term + " | " + c.label);
  return lines;
}

inline void check_coordinates(const lm::lowered_model& m, const labels& expected) {
  const labels lines = coordinate_lines(m);
  REQUIRE(lines.size() == expected.size());
  for (std::size_t j = 0; j < lines.size(); ++j) CHECK(lines[j] == expected[j]);
}

inline bool decided(const lm::lowered_model& m, const std::string& equation, const std::string& term,
                    const std::string& text) {
  for (const lm::lowering_decision& d : m.decisions)
    if (d.equation == equation && d.term == term && d.text == text) return true;
  return false;
}

// The lowering refuses the model, which is valid, with this code and this text.
inline void check_refused(const lm::model_description& m, code expected, const std::string& text,
                          const lm::data_table& data = small_table()) {
  const std::vector<std::int64_t> rows = lm::validate(m, data);
  try {
    lm::lower_plain_model(m, data, rows);
  } catch (const lm::model_error& error) {
    CHECK(static_cast<int>(error.code()) == static_cast<int>(expected));
    CHECK(std::string(error.what()) == text);
    return;
  }
  FAIL_CHECK("nothing was refused; expected: " << text);
}

}  // namespace lower_test
