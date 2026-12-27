// The maps that a description can name: how many numbers each takes, where it is defined and its value. Private to
// src/model. The formulas are those written beside the functions of laplace/model/distrib_description.hpp.
#pragma once

#include <laplace/model/distrib_description.hpp>

#include "name_list.hpp"

#include <cmath>
#include <limits>
#include <map>
#include <numbers>
#include <string>
#include <utility>
#include <vector>

namespace laplace::model::detail_maps {

// the maps by name, with how many numbers they take
inline const std::map<std::string, int>& map_table() {
  static const std::map<std::string, int> table = {
      {"identity", 0},   {"log", 0},      {"exp", 0},           {"logit", 0},         {"probit", 0},
      {"cauchit", 0},    {"cloglog", 0},  {"loglog", 0},        {"inverse", 0},       {"inverse_sq", 0},
      {"sqrt", 0},       {"atanh", 0},    {"asinh", 0},         {"affine", 2},        {"power", 1},
      {"softplus", 1},   {"bounded", 2},  {"box_cox", 1},       {"lower_bounded", 1}, {"upper_bounded", 1},
      {"yeo_johnson", 1}};
  return table;
}

// Whether the numbers of a map of the table, as many as it takes, define a map; the reason if not.
inline std::string map_fault(const map_description& m) {
  for (const double v : m.numbers)
    if (!std::isfinite(v)) return "its numbers must be finite";
  if (m.name == "affine" && m.numbers[1] == 0.0) return "the scale must not be zero";
  if (m.name == "power" && m.numbers[0] == 0.0) return "the exponent must not be zero";
  if (m.name == "softplus" && !(m.numbers[0] > 0.0)) return "the sharpness must be positive";
  if (m.name == "bounded" && !(m.numbers[0] < m.numbers[1])) return "the lower end must be below the upper one";
  return {};
}

// Refuses a map that is not in the table, or whose numbers do not define one.
inline void check_map(const map_description& m) {
  const auto known = map_table().find(m.name);
  if (known == map_table().end()) {
    std::vector<std::string> all;
    for (const auto& [name, count] : map_table()) all.push_back(name);
    throw model_error(model_error_code::unknown_name, {},
                      "there is no map " + detail_names::quoted(m.name) + "; the maps are " + detail_names::listed_names(all, m.name));
  }
  const std::string fault = static_cast<int>(m.numbers.size()) != known->second
                                ? "it takes " + std::to_string(known->second) + " numbers, not " + std::to_string(m.numbers.size())
                                : map_fault(m);
  if (!fault.empty()) throw model_error(model_error_code::invalid_number, {}, "the map " + detail_names::quoted(m.name) + ": " + fault);
}

// the open interval where the map is defined
inline std::pair<double, double> map_domain(const map_description& m) {
  constexpr double inf = std::numeric_limits<double>::infinity();
  const std::string& n = m.name;
  if (n == "identity" || n == "exp" || n == "asinh" || n == "affine" || n == "yeo_johnson") return {-inf, inf};
  if (n == "logit" || n == "probit" || n == "cauchit" || n == "cloglog" || n == "loglog") return {0.0, 1.0};
  if (n == "atanh") return {-1.0, 1.0};
  if (n == "bounded") return {m.numbers[0], m.numbers[1]};
  if (n == "lower_bounded") return {m.numbers[0], inf};
  if (n == "upper_bounded") return {-inf, m.numbers[0]};
  return {0.0, inf};
}

// The value of the map at v, or its limit at an end of its domain. Only the ends of the values of a law are asked for,
// so probit, defined on (0, 1), is needed at 0 and 1 alone.
// ponytail: probit inside (0, 1) is not a number here; add the quantile of the Gaussian if a law ends inside (0, 1)
inline double map_value(const map_description& m, double v) {
  constexpr double inf = std::numeric_limits<double>::infinity();
  const std::string& n = m.name;
  const auto a = [&](std::size_t i) { return m.numbers[i]; };
  const auto box_cox = [](double u, double p) { return p == 0.0 ? std::log(u) : (std::pow(u, p) - 1.0) / p; };
  const auto [lower, upper] = map_domain(m);
  if (n == "probit" || n == "cauchit") {
    if (v == lower) return -inf;
    if (v == upper) return inf;
    return n == "cauchit" ? std::tan(std::numbers::pi * (v - 0.5)) : std::numeric_limits<double>::quiet_NaN();
  }
  if (n == "log") return std::log(v);
  if (n == "exp") return std::exp(v);
  if (n == "logit") return std::log(v / (1.0 - v));
  if (n == "cloglog") return std::log(-std::log1p(-v));
  if (n == "loglog") return -std::log(-std::log(v));
  if (n == "inverse") return 1.0 / v;
  if (n == "inverse_sq") return 1.0 / (v * v);
  if (n == "sqrt") return std::sqrt(v);
  if (n == "atanh") return std::atanh(v);
  if (n == "asinh") return std::asinh(v);
  if (n == "affine") return (v - a(0)) / a(1);
  if (n == "power") return std::pow(v, a(0));
  if (n == "softplus") return std::isinf(v) ? v : std::log(std::expm1(a(0) * v)) / a(0);
  if (n == "bounded") return std::log(v - a(0)) - std::log(a(1) - v);
  if (n == "lower_bounded") return std::log(v - a(0));
  if (n == "upper_bounded") return -std::log(a(0) - v);
  if (n == "box_cox") return box_cox(v, a(0));
  if (n == "yeo_johnson") return v >= 0.0 ? box_cox(1.0 + v, a(0)) : -box_cox(1.0 - v, 2.0 - a(0));
  return v;
}

}  // namespace laplace::model::detail_maps
