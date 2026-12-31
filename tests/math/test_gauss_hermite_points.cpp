// Tests for laplace::math::quad::gauss_hermite_points (include/laplace/math/gauss_hermite_points.hpp)
// against mpmath reference values and basic rule properties on the host.
#include <doctest/doctest.h>

#include <laplace/math/gauss_hermite_points.hpp>

#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef LAPLACE_REFERENCE_DIR
#error "LAPLACE_REFERENCE_DIR must point to tests/data/reference"
#endif

namespace {

struct ref_row {
  std::size_t i;
  double point_hi;
  double point_lo;
  double weight_hi;
  double weight_lo;
};

double parse_hex_double(const std::string& field) {
  char* end = nullptr;
  const double value = std::strtod(field.c_str(), &end);
  REQUIRE(end != field.c_str());
  return value;
}

}  // namespace

TEST_CASE("Gauss-Hermite points and weights against mpmath") {
  const std::string path = std::string(LAPLACE_REFERENCE_DIR) + "/gauss_hermite_points.csv";
  std::ifstream in(path);
  REQUIRE_MESSAGE(in.is_open(), (std::string("could not open ") + path));

  std::string line;
  REQUIRE(static_cast<bool>(std::getline(in, line)));  // header

  std::map<int, std::vector<ref_row>> by_n;
  std::size_t rows = 0;
  while (std::getline(in, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.empty()) continue;

    std::stringstream ss(line);
    std::string field;
    std::vector<std::string> fields;
    while (std::getline(ss, field, ',')) fields.push_back(field);
    REQUIRE(fields.size() == 6);

    const int n = std::stoi(fields[0]);
    const ref_row row{
        static_cast<std::size_t>(std::stoull(fields[1])),
        parse_hex_double(fields[2]),
        parse_hex_double(fields[3]),
        parse_hex_double(fields[4]),
        parse_hex_double(fields[5]),
    };
    by_n[n].push_back(row);
    ++rows;
  }

  REQUIRE(rows == 503);
  REQUIRE(by_n.size() == 14);

  for (const auto& [n, ref_rows] : by_n) {
    const auto rule = laplace::math::quad::gauss_hermite_points(n);
    REQUIRE(rule.point.size() == static_cast<std::size_t>(n));
    REQUIRE(rule.weight.size() == static_cast<std::size_t>(n));

    double max_point_ulp = 0.0;
    double max_weight_rel = 0.0;
    for (const ref_row& row : ref_rows) {
      REQUIRE(row.i < static_cast<std::size_t>(n));
      const double x = rule.point[row.i];
      const double hi = row.point_hi;
      const double abs_hi = std::fabs(hi);
      const double u = (hi == 0.0)
          ? 1.0
          : (std::nextafter(abs_hi, std::numeric_limits<double>::infinity()) - abs_hi);
      const double point_ulp = std::fabs((x - hi) - row.point_lo) / u;
      if (point_ulp > max_point_ulp) max_point_ulp = point_ulp;

      const double w = rule.weight[row.i];
      const double weight_rel = std::fabs((w - row.weight_hi) - row.weight_lo) / row.weight_hi;
      if (weight_rel > max_weight_rel) max_weight_rel = weight_rel;
    }

    MESSAGE("n = " << n << ": max point error = " << max_point_ulp
                   << " ulp, max weight relative error = " << max_weight_rel);
    CHECK(max_point_ulp <= 1.6);
    CHECK(max_weight_rel <= 1.5e-13);
  }
}

TEST_CASE("Gauss-Hermite rule: symmetric, exact for polynomials, and refused sizes") {
  using laplace::math::quad::gauss_hermite_points;

  for (const int n : {1, 2, 3, 8, 15, 30}) {
    const auto rule = gauss_hermite_points(n);
    REQUIRE(rule.point.size() == static_cast<std::size_t>(n));
    REQUIRE(rule.weight.size() == static_cast<std::size_t>(n));

    for (int i = 0; i < n; ++i) {
      const std::size_t idx = static_cast<std::size_t>(i);
      const std::size_t mirror = static_cast<std::size_t>(n - 1 - i);
      CHECK(rule.point[idx] == -rule.point[mirror]);
      CHECK(rule.weight[idx] == rule.weight[mirror]);
    }

    const int max_j = (n - 1 < 7) ? (n - 1) : 7;
    double moment = 1.0;  // (2j - 1)!! for j = 0, 1, 2, ...
    for (int j = 0; j <= max_j; ++j) {
      if (j > 0) moment *= static_cast<double>(2 * j - 1);
      double sum = 0.0;
      for (std::size_t i = 0; i < rule.point.size(); ++i) {
        sum += rule.weight[i] * std::pow(rule.point[i], 2 * j);
      }
      CHECK(sum == doctest::Approx(moment).epsilon(1e-13));
    }
  }

  CHECK_THROWS_AS(gauss_hermite_points(0), std::invalid_argument);
  CHECK_THROWS_AS(gauss_hermite_points(-1), std::invalid_argument);
  CHECK_THROWS_AS(gauss_hermite_points(202), std::invalid_argument);
}
