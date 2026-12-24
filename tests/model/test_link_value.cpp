// link_value(): the inverse of every map that a description can name, against the formula written beside the map in
// distrib_description.hpp, and its derivative against differences.
#include <doctest/doctest.h>

#include <laplace/model/link_value.hpp>

#include <cmath>
#include <numbers>
#include <string>
#include <vector>

namespace lm = laplace::model;

TEST_CASE("link value: every map and its derivative") {
  struct one_map {
    lm::map_description map;
    double value, eta;  // the map takes `value` to `eta`
  };
  const double third = 1.0 / 3.0;
  const std::vector<one_map> maps = {
      {lm::identity_map(), -1.5, -1.5},
      {lm::log_map(), 2.5, std::log(2.5)},
      {lm::logit_map(), 0.2, std::log(0.25)},
      {lm::probit_map(), 0.5 * std::erfc(-1.0 / std::numbers::sqrt2), 1.0},
      {lm::cauchit_map(), 0.75, 1.0},
      {lm::cloglog_map(), 0.2, std::log(-std::log(0.8))},
      {lm::loglog_map(), 0.2, -std::log(-std::log(0.2))},
      {lm::inverse_map(), 4.0, 0.25},
      {lm::inverse_sq_map(), 2.0, 0.25},
      {lm::sqrt_map(), 2.25, 1.5},
      {lm::atanh_map(), 0.5, 0.5 * std::log(3.0)},
      {lm::asinh_map(), 0.75, std::log(2.0)},
      {lm::affine_map(1.0, -2.0), 4.0, -1.5},
      {lm::power_map(3.0), 1.5, 3.375},
      {lm::softplus_map(2.0), 0.7, 0.5 * std::log(std::exp(1.4) - 1.0)},
      {lm::bounded_map(-2.0, 7.0), 1.0, std::log(3.0) - std::log(6.0)},
      {lm::lower_bounded_map(-1.0), 2.0, std::log(3.0)},
      {lm::upper_bounded_map(9.0), 4.0, -std::log(5.0)},
      {lm::box_cox_map(0.5), 2.25, 1.0},
      {lm::yeo_johnson_map(third), -1.0, -(std::pow(2.0, 2.0 - third) - 1.0) / (2.0 - third)}};
  for (const auto& [map, value, eta] : maps) {
    CAPTURE(map.name);
    const lm::natural_value v = lm::link_value(map, eta);
    CHECK(std::fabs(v.value - value) <= 1e-14 * std::fabs(value) + 1e-15);
    const double h = 1e-5;
    const double slope = (lm::link_value(map, eta + h).value - lm::link_value(map, eta - h).value) / (2.0 * h);
    CHECK(std::fabs(v.derivative - slope) <= 1e-8 * std::fabs(slope));
  }
  CHECK(maps.size() == 20);
}

TEST_CASE("link value: what is not a map of one number") {
  const auto refused = [](const lm::map_description& map, lm::model_error_code expected, const std::string& text) {
    try {
      lm::link_value(map, 0.0);
    } catch (const lm::model_error& error) {
      CHECK(static_cast<int>(error.code()) == static_cast<int>(expected));
      CHECK(std::string(error.what()) == text);
      return;
    }
    FAIL_CHECK("nothing was refused; expected: " << text);
  };
  using code = lm::model_error_code;
  refused({"alr", {}}, code::not_applicable, "the map `alr` takes all the shares together and has no value for one of them");
  refused({"lgo", {}}, code::unknown_name, "there is no map `lgo`");
  refused({"bounded", {1.0}}, code::length_mismatch, "the map `bounded` takes 2 numbers, not 1");
  refused(lm::power_map(0.0), code::invalid_number, "the map `power`: the exponent must not be zero");
}
